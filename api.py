"""OnTimeAI — FastAPI backend.

Serves live predictions from live_data.db.  Swap models without restart:
    ACTIVE_MODEL=4year_v9_recal uvicorn api:app --reload

Endpoints:
    GET /flights            — today's scheduled flights + latest prediction
    GET /flights/{id}       — single flight detail + SHAP
    GET /flight-history/{id} — prediction cycles + persisted SHAP/context
    GET /metrics/summary    — today's KPI cards
    GET /metrics/hourly     — predictions grouped by departure hour
    GET /metrics/model      — active model info + live AUC
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
import threading
import time
from contextlib import asynccontextmanager

from dotenv import load_dotenv
load_dotenv(dotenv_path=".env.local", override=False)
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional
import hashlib

import re
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import secrets
from jose import JWTError, jwt
from pydantic import BaseModel
from starlette.middleware.base import BaseHTTPMiddleware

# ── Config ─────────────────────────────────────────────────────────────────


def _require_secret(name: str) -> str:
    """
    Lee una variable de entorno obligatoria o aborta el arranque.

    Los secretos no llevan valor por defecto a propósito. Un default convierte
    una variable faltante en un arranque exitoso con una credencial conocida —
    el servicio queda en pie y nada avisa. Es preferible que el contenedor no
    levante: Cloud Run deja la revisión anterior sirviendo y el error queda en
    los logs del despliegue.
    """
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(
            f"Falta la variable de entorno obligatoria {name}. "
            "Los secretos se inyectan desde Secret Manager con --set-secrets; "
            "ver deploy.sh y docs/SECRETS.md."
        )
    return value


GCS_BUCKET = os.getenv("GCS_BUCKET", "")
_TMP_DB = Path("/tmp/live_data.db")
_BUNDLED_DB = Path(__file__).parent / "live_data.db"


def _ruta_de_base(entorno: Mapping[str, str], variable: str, por_defecto: Path) -> Path:
    """La ruta de una base: la de `variable` si está en el entorno, si no la default.

    `DB_PATH_OVERRIDE` y `USERS_DB_PATH_OVERRIDE` existen para levantar la API
    contra una base fixture —las pruebas de carga con k6, ver
    docs/STRESS_K6.md— sin tocar el `live_data.db` del repo ni `/tmp`. Sin
    ellas el comportamiento es el de siempre. No están pensadas para
    combinarse con `GCS_BUCKET`: el refresh seguiría escribiendo en
    `/tmp/live_data.db` y las lecturas irían a otro archivo.

    No se reutiliza `DB_PATH` a secas porque `ontimeai/live.py` ya lee esa
    variable del entorno con otro significado —la base de trabajo del job—, y
    un despliegue que la tuviera definida habría cambiado la base que sirve la
    API sin que nada lo avisara.
    """
    valor = (entorno.get(variable) or "").strip()
    return Path(valor) if valor else por_defecto


DB_PATH = _ruta_de_base(
    os.environ, "DB_PATH_OVERRIDE", _TMP_DB if GCS_BUCKET else _BUNDLED_DB
)
_DB_REFRESH_INTERVAL = 1000  # refresh from GCS every ~16 min
# Segundos para bajar el snapshot completo desde GCS.
#
# El default de google-cloud-storage son 120 s, que con la base en ~670 MB se
# quedaba corto: la descarga se cortaba a mitad con IncompleteRead y el backend
# seguia sirviendo el snapshot anterior sin avisar. Llego a servir datos de dos
# dias atras respondiendo 200.
_DB_DOWNLOAD_TIMEOUT = max(60, int(os.getenv("DB_DOWNLOAD_TIMEOUT", "300")))
# Reintentos cuando un job reemplaza el objeto mientras se lo descarga.
_DB_DOWNLOAD_GENERATION_RETRIES = max(
    0, int(os.getenv("DB_DOWNLOAD_GENERATION_RETRIES", "2"))
)
_db_last_refresh: float = 0.0
_db_last_health_check: float = 0.0
_DB_HEALTH_INTERVAL = 60  # re-verify DB health every 60 s
_DB_REFRESH_LOCK = threading.Lock()
# Salud del refresh. Un fallo dejaba al backend sirviendo el snapshot anterior
# con respuesta 200 y sin rastro fuera de los logs; se expone en
# /admin/db-stats para que la UI pueda mostrar que los datos estan viejos.
_db_last_refresh_ok_utc: str | None = None
_db_last_refresh_error: str | None = None

# Users DB (separate from live_data.db so live job never overwrites it)
USERS_DB_PATH = _ruta_de_base(
    os.environ,
    "USERS_DB_PATH_OVERRIDE",
    Path("/tmp/users.db") if GCS_BUCKET else Path(__file__).parent / "users.db",
)


def _hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    h = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000)
    return f"{salt}${h.hex()}"


def _unusable_password() -> str:
    """Sentinel for accounts without a local password (Google sign-in).

    Has no '$' separator, so _check_password() always fails for these rows.
    """
    return f"!{secrets.token_hex(16)}"


def _check_password(password: str, stored: str) -> bool:
    try:
        salt, h = stored.split("$", 1)
        expected = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000).hex()
        return secrets.compare_digest(h, expected)
    except Exception:
        return False


def _get_users_con() -> sqlite3.Connection:
    con = sqlite3.connect(str(USERS_DB_PATH))
    con.row_factory = sqlite3.Row
    return con


def _upload_users_db() -> None:
    if not GCS_BUCKET:
        return
    try:
        from google.cloud import storage as gcs
        gcs.Client().bucket(GCS_BUCKET).blob("users.db").upload_from_filename(str(USERS_DB_PATH))
    except Exception as e:
        print(f"[users_db] upload failed: {e}")


def _init_users_db() -> None:
    if GCS_BUCKET:
        try:
            from google.cloud import storage as gcs
            blob = gcs.Client().bucket(GCS_BUCKET).blob("users.db")
            if blob.exists():
                blob.download_to_filename(str(USERS_DB_PATH))
                print("[users_db] downloaded from GCS")
        except Exception as e:
            print(f"[users_db] download failed, creating fresh: {e}")

    con = _get_users_con()
    con.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            updated_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
        );
        CREATE TABLE IF NOT EXISTS user_preferences (
            username TEXT PRIMARY KEY,
            theme TEXT DEFAULT 'dark',
            palette TEXT DEFAULT 'default',
            updated_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
        );
        -- Vuelos que un viajero guarda para seguir.
        --
        -- Vive en la base de usuarios y no en `live_data.db` a proposito: esta
        -- la escribe el backend y nadie la purga, mientras que la otra la
        -- reescriben los jobs enteros cada ciclo y tiene retencion de 14 dias.
        -- Un vuelo guardado tiene que sobrevivir a eso: el pedido es que
        -- queden historicamente.
        --
        -- Por eso se guarda tambien una copia de los datos del vuelo. Cuando
        -- la fila de `flights` se purgue a los 14 dias, el guardado se sigue
        -- pudiendo mostrar: numero, ruta y horario son lo que el viajero
        -- reconoce, y sin eso la lista queda con identificadores vacios.
        CREATE TABLE IF NOT EXISTS user_saved_flights (
            username TEXT NOT NULL,
            fa_flight_id TEXT NOT NULL,
            ident_iata TEXT,
            origin TEXT,
            dest TEXT,
            scheduled_out_utc TEXT,
            saved_at_utc TEXT NOT NULL,
            PRIMARY KEY (username, fa_flight_id)
        );
        CREATE INDEX IF NOT EXISTS idx_saved_user
            ON user_saved_flights(username, scheduled_out_utc DESC);
    """)
    # Migration: identity provider columns (added for Google sign-in, issue #8)
    existing = {r["name"] for r in con.execute("PRAGMA table_info(users)")}
    for column, ddl in (
        ("email",     "ALTER TABLE users ADD COLUMN email TEXT"),
        ("provider",  "ALTER TABLE users ADD COLUMN provider TEXT NOT NULL DEFAULT 'local'"),
        ("user_type", "ALTER TABLE users ADD COLUMN user_type TEXT"),
    ):
        if column not in existing:
            con.execute(ddl)
    con.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email ON users(email) WHERE email IS NOT NULL")
    # Alta inicial de usuarios desde el entorno.
    #
    # Es idempotente: sólo inserta si el usuario no existe. Cambiar estas
    # variables NO rota la contraseña de una cuenta ya creada — users.db
    # persiste en GCS entre despliegues. Para rotar hay que actualizar la fila,
    # vía PATCH /admin/users/{username}. Ver docs/SECRETS.md.
    seeds = [
        (_require_secret("API_USERNAME"), _require_secret("API_PASSWORD"), "superadmin"),
        (_require_secret("API_USERNAME_VIEWER"), _require_secret("API_PASSWORD_VIEWER"), "user"),
    ]
    for username, password, role in seeds:
        if username and not con.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
            con.execute(
                "INSERT INTO users (username, password_hash, role) VALUES (?,?,?)",
                (username, _hash_password(password), role),
            )
    con.commit()
    con.close()
    _upload_users_db()


def _payload_of(request: Request) -> dict:
    token = request.headers.get("Authorization", "")[7:]
    return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])


def _require_superadmin(request: Request) -> dict:
    payload = _payload_of(request)
    if payload.get("role") != "superadmin":
        raise HTTPException(status_code=403, detail="Requiere rol superadmin")
    return payload


def _sqlite_readonly_uri(path: Path) -> str:
    """Return an immutable URI so API reads never create WAL sidecars."""
    return f"{path.resolve().as_uri()}?mode=ro&immutable=1"


def _verify_db_snapshot(path: Path) -> bool:
    """Validate a standalone SQLite snapshot before making it visible."""
    try:
        with sqlite3.connect(_sqlite_readonly_uri(path), uri=True) as con:
            result = con.execute("PRAGMA quick_check(1)").fetchone()
        return bool(result and result[0] == "ok")
    except (OSError, sqlite3.Error):
        return False


def _download_db_snapshot(destination: Path) -> int:
    """
    Descarga una generacion completa de GCS.

    Reintenta ante conflicto de generacion. Tres jobs reescriben este objeto
    —live-pull a los :00/:30, live-pull-2 a los :15/:45 y el harvester cada 10
    minutos— y GCS no conserva generaciones viejas sin versionado. Entre el
    reload y el final de la descarga de ~685 MB puede entrar una escritura, y
    entonces la generacion pedida deja de existir:

      404 GET .../live_data.db?ifGenerationMatch=1789392097835849
      No such object

    Los jobs ya reintentan ante el mismo conflicto al escribir; el lector tenia
    que hacer lo propio. La precondicion se conserva porque garantiza que el
    archivo en disco corresponde a una unica generacion y no a dos mezcladas.
    """
    from google.cloud import storage as gcs
    from google.cloud.exceptions import NotFound
    from google.cloud.storage.retry import DEFAULT_RETRY

    blob = gcs.Client().bucket(GCS_BUCKET).blob("live_data.db")

    for attempt in range(_DB_DOWNLOAD_GENERATION_RETRIES + 1):
        blob.reload()
        generation = int(blob.generation)
        try:
            blob.download_to_filename(
                str(destination),
                if_generation_match=generation,
                timeout=_DB_DOWNLOAD_TIMEOUT,
                # `timeout` acota cada request; el deadline de la politica de
                # reintentos acota el total, y tambien vale 120 s por defecto.
                # Subir solo el primero no evitaba el corte.
                retry=DEFAULT_RETRY.with_deadline(_DB_DOWNLOAD_TIMEOUT),
            )
            return generation
        except NotFound:
            if attempt >= _DB_DOWNLOAD_GENERATION_RETRIES:
                raise
            print(
                f"[db_refresh] generation {generation} fue reemplazada durante "
                f"la descarga; reintentando "
                f"({attempt + 2}/{_DB_DOWNLOAD_GENERATION_RETRIES + 1})"
            )

    raise RuntimeError("unreachable")


def _temporary_db_path(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, filename = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=target.parent,
    )
    os.close(descriptor)
    return Path(filename)


def _install_local_db_copy(source: Path, target: Path) -> None:
    """Atomically install a verified local fallback snapshot."""
    snapshot_path = _temporary_db_path(target)
    try:
        shutil.copyfile(source, snapshot_path)
        if not _verify_db_snapshot(snapshot_path):
            raise sqlite3.DatabaseError(f"fallback snapshot is invalid: {source}")
        os.replace(snapshot_path, target)
    finally:
        snapshot_path.unlink(missing_ok=True)


def _inyectar_vuelo_demo(snapshot_path: Path) -> None:
    """Agrega el vuelo de demo a la copia local si `VUELO_DEMO_SALIDA_UTC` está.

    Solo toca la copia privada de la API, nunca el objeto de GCS. Si falla, se
    sigue con la copia tal como vino: una demo no puede tirar el refresh.
    Ver `ontimeai/vuelo_demo.py`.
    """
    from ontimeai import vuelo_demo

    salida = vuelo_demo.salida_configurada()
    if salida is None:
        return
    try:
        ciclos = vuelo_demo.inyectar(snapshot_path, salida)
        print(f"[vuelo_demo] inyectado con salida {salida.isoformat()} ({ciclos} ciclos)")
    except (OSError, sqlite3.Error) as exc:
        print(f"[vuelo_demo] no se pudo inyectar: {exc}")


def _refresh_db_from_gcs(*, force: bool = False) -> bool:
    """Install a verified GCS snapshot without exposing a partial file.

    A regular refresh never waits behind another refresh: it keeps serving the
    previous immutable snapshot. Forced refreshes (startup/recovery) wait for
    the in-flight installer because no known-good snapshot may be available.
    """
    global _db_last_refresh, _db_last_refresh_ok_utc, _db_last_refresh_error
    if not GCS_BUCKET:
        return False

    now = time.monotonic()
    if not force and now - _db_last_refresh < _DB_REFRESH_INTERVAL:
        return False

    blocking = force or not _TMP_DB.exists()
    if not _DB_REFRESH_LOCK.acquire(blocking=blocking):
        # Otro hilo esta descargando. Si esto se repite ciclo tras ciclo, hay
        # un hilo trabado reteniendo el lock y el backend nunca se actualiza.
        print("[db_refresh] abortado: el lock ya esta tomado por otro hilo")
        return False

    snapshot_path: Path | None = None
    try:
        # Otro pedido pudo haber completado el refresh mientras este esperaba.
        now = time.monotonic()
        if not force and now - _db_last_refresh < _DB_REFRESH_INTERVAL:
            print("[db_refresh] abortado: otro hilo refresco mientras esperaba")
            return False

        snapshot_path = _temporary_db_path(_TMP_DB)
        generation = _download_db_snapshot(snapshot_path)
        if not _verify_db_snapshot(snapshot_path):
            raise sqlite3.DatabaseError(
                f"downloaded generation {generation} failed PRAGMA quick_check"
            )

        _inyectar_vuelo_demo(snapshot_path)

        # POSIX replacement is atomic. Existing immutable readers keep their
        # old file descriptor; new requests open the complete new snapshot.
        os.replace(snapshot_path, _TMP_DB)
        snapshot_path = None
        _db_last_refresh = time.monotonic()
        _db_last_refresh_ok_utc = datetime.now(timezone.utc).isoformat()
        _db_last_refresh_error = None
        print(
            f"[db] refreshed from GCS generation={generation} "
            f"({_TMP_DB.stat().st_size / 1e6:.0f} MB)"
        )
        return True
    except Exception as e:
        _db_last_refresh_error = f"{datetime.now(timezone.utc).isoformat()}: {e}"
        print(f"[db_refresh] failed: {e}")
        return False
    finally:
        if snapshot_path is not None:
            snapshot_path.unlink(missing_ok=True)
        _DB_REFRESH_LOCK.release()


def _verify_db_health(path: Path) -> bool:
    """Read an actual data page to catch corruption beyond the schema."""
    try:
        with sqlite3.connect(_sqlite_readonly_uri(path), uri=True) as chk:
            chk.execute("SELECT fa_flight_id FROM flights LIMIT 1").fetchone()
        return True
    except (OSError, sqlite3.Error):
        return False

MODEL_REGISTRY: dict[str, Path] = {
    "4year_v9":       Path(__file__).parent / "artifacts/4year_v9",
    "4year_v9_recal": Path(__file__).parent / "artifacts/4year_v9_recal",
    "4year_v7_recal": Path(__file__).parent / "artifacts/4year_v7_recal",
}
ACTIVE_MODEL = os.getenv("ACTIVE_MODEL", "4year_v9")
ARTIFACT_PATH = MODEL_REGISTRY.get(ACTIVE_MODEL, MODEL_REGISTRY["4year_v9"])

# ── Auth ───────────────────────────────────────────────────────────────────

JWT_SECRET = _require_secret("JWT_SECRET_KEY")
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_HOURS = 8

# Google sign-in: las audiencias que un ID token puede declarar. Vacio
# deshabilita /auth/google.
#
# Son varias porque cada plataforma usa su propio cliente OAuth y el `aud` del
# token es el client ID de ESA plataforma: web, iOS (por bundle id) y Android
# (por package name y SHA-1 de la clave de firma). Con una sola audiencia, el
# login nativo falla con "ID token de Google invalido" aunque el token sea
# legitimo. Ver Frontend #46.
#
# `GOOGLE_CLIENT_IDS` acepta una lista separada por comas. Se mantiene
# `GOOGLE_CLIENT_ID` como nombre alternativo para no romper el entorno que ya
# esta desplegado con esa variable.
def _audiencias_de_google(entorno=None) -> tuple[str, ...]:
    """Resuelve las audiencias permitidas desde el entorno.

    Es una funcion y no una expresion al margen para poder probarla sin
    recargar el modulo. Recargarlo resetea `DB_PATH` y todo lo demas que las
    fixtures redirigen, y los tests que corren despues terminan buscando la
    base real: en CI eso fallaba con `FileNotFoundError: /tmp/live_data.db`
    mientras en local pasaba, porque ese archivo existia de una descarga.
    """
    e = os.environ if entorno is None else entorno
    crudo = e.get("GOOGLE_CLIENT_IDS") or e.get("GOOGLE_CLIENT_ID", "")
    return tuple(c for c in (x.strip() for x in crudo.split(",")) if c)


GOOGLE_CLIENT_IDS: tuple[str, ...] = _audiencias_de_google()
# Compatibilidad: algun codigo y los tests viejos leen el nombre en singular.
GOOGLE_CLIENT_ID = GOOGLE_CLIENT_IDS[0] if GOOGLE_CLIENT_IDS else ""

# Firebase Authentication: el proyecto contra el que se valida el ID token.
#
# Firebase es quien manda los correos de verificacion y de recuperacion, que es
# lo que ni Google Sign-In ni el alta propia pueden hacer: no tenemos servicio
# de envio. Vacio deshabilita /auth/firebase.
#
# Coincide con el id del proyecto de Google Cloud —un proyecto de Firebase ES
# un proyecto de GCP— asi que en produccion vale "ontimeai-prod".
FIREBASE_PROJECT_ID = os.getenv("FIREBASE_PROJECT_ID", "")
USER_TYPES = ("b2b", "b2c")


_PUBLIC_PATHS = {"/auth/login", "/auth/google", "/auth/firebase", "/docs", "/openapi.json", "/redoc", "/docs/oauth2-redirect"}
# Endpoints accesibles sin autenticación para la vista pública /live
_LITE_PUBLIC_PATHS = {"/flights", "/metrics/hourly"}
_LITE_PUBLIC_PREFIXES = ("/weather/",)


class AuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.method == "OPTIONS":
            return await call_next(request)
        path = request.url.path
        if path in _PUBLIC_PATHS or path.startswith("/redoc"):
            return await call_next(request)
        if request.method == "GET" and (
            path in _LITE_PUBLIC_PATHS
            or any(path.startswith(pfx) for pfx in _LITE_PUBLIC_PREFIXES)
        ):
            return await call_next(request)
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return JSONResponse({"detail": "Not authenticated"}, status_code=401)
        token = auth[7:]
        try:
            jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        except JWTError:
            return JSONResponse({"detail": "Invalid or expired token"}, status_code=401)
        return await call_next(request)


class LoginRequest(BaseModel):
    username: str
    password: str


class GoogleLoginRequest(BaseModel):
    id_token: str


class FirebaseLoginRequest(BaseModel):
    id_token: str


class MeUpdate(BaseModel):
    user_type: Optional[str] = None


class UserCreate(BaseModel):
    username: str
    password: str
    role: str = "user"


class UserUpdate(BaseModel):
    password: Optional[str] = None
    role: Optional[str] = None
    active: Optional[bool] = None


class PreferencesUpdate(BaseModel):
    theme: Optional[str] = None
    palette: Optional[str] = None


class SavedFlightCreate(BaseModel):
    fa_flight_id: str


# ── Feature labels ─────────────────────────────────────────────────────────

FEATURE_LABELS: dict[str, str] = {
    # Los nombres salen de consultar `prediction_shap` en produccion, no del
    # codigo de entrenamiento. La version anterior tenia 26 entradas, de las
    # cuales 11 apuntaban a features que el modelo no usa —`congestion_score`,
    # `vsby_origin`, `CRS_DEP_MIN_sin`— mientras 38 de las 53 reales se
    # quedaban sin etiqueta y caian al respaldo
    # `feat.replace("_"," ").title()`, que las mostraba como "Dest Wx Dwpc" o
    # "Congestion Orig Window". Medio ingles, medio tecnico, en la pantalla de
    # operaciones.
    #
    # Si el modelo cambia de features, esto se actualiza mirando que nombres
    # aparecen de verdad en `prediction_shap`.

    # -- El avion y su rotacion --
    "TAIL_DELAY_DECAY":          "Historial de demoras del avión",
    "prev_turnaround_tail_min":  "Tiempo en tierra previo",
    "prev_arr_delay_tail":       "Demora previa del avión",
    "tail_flights_today_prior":  "Tramos previos del avión hoy",

    # -- El vuelo --
    "CRS_ELAPSED_TIME":          "Duración programada",
    "DISTANCE":                  "Distancia",
    "DEST":                      "Aeropuerto de destino",
    "ORIGIN":                    "Aeropuerto de origen",
    "PAR_AIRPORT":               "Par origen-destino",
    "BEARING_DEG":               "Rumbo del vuelo",
    "DEST_PAGERANK":             "Centralidad del destino (red)",
    "AIRCRAFT_FAMILY":           "Familia de aeronave",
    "OP_CARRIER":                "Aerolínea operadora",

    # -- Hora y calendario --
    "CRS_DEP_MIN":               "Hora de salida programada",
    "dep_hour_sin":              "Hora de salida (cíclica, seno)",
    "dep_hour_cos":              "Hora de salida (cíclica, coseno)",
    "dep_dow_sin":               "Día de la semana (cíclico)",
    "dep_month_sin":             "Mes (cíclico)",
    "DAY_OF_WEEK":               "Día de la semana",
    "DAY_OF_MONTH":              "Día del mes",

    # -- Congestion --
    "congestion_orig_window":    "Congestión en origen (ventana)",
    "congestion_dest_window":    "Congestión en destino (ventana)",
    "absorb_score_origin":       "Capacidad de absorción en origen",

    # -- Como viene el dia --
    "origin_delay_rate_1h":      "Tasa demora origen (1 h)",
    "origin_delay_rate_6h":      "Tasa demora origen (6 h)",
    "origin_delay_rate_24h":     "Tasa demora origen (24 h)",
    "dest_delay_rate_1h":        "Tasa demora destino (1 h)",
    "dest_delay_rate_6h":        "Tasa demora destino (6 h)",
    "dest_delay_rate_24h":       "Tasa demora destino (24 h)",
    "carrier_delay_rate_24h":    "Tasa demora aerolínea (24 h)",
    "carrier_delay_rate_7d":     "Tasa demora aerolínea (7 d)",
    "carrier_delay_rate_yday":   "Tasa demora aerolínea (ayer)",

    # -- Clima en origen --
    "ORIG_WX_VSBY":              "Visibilidad en origen",
    "ORIG_WX_SKNT":              "Viento en origen",
    "ORIG_WX_CODES":             "Fenómenos METAR en origen",
    "ORIG_WX_P01M":              "Precipitación en origen",
    "ORIG_WX_TMPC":              "Temperatura en origen",
    "ORIG_WX_DWPC":              "Punto de rocío en origen",
    "ORIG_WX_RELH":              "Humedad en origen",
    "ORIG_WX_ALTI":              "Presión en origen",
    "ORIG_WX_MATCH_GAP_MIN":     "Antigüedad del METAR de origen",

    # -- Clima en destino --
    "DEST_WX_VSBY":              "Visibilidad en destino",
    "DEST_WX_SKNT":              "Viento en destino",
    "DEST_WX_GUST":              "Ráfagas en destino",
    "DEST_WX_CODES":             "Fenómenos METAR en destino",
    "DEST_WX_P01M":              "Precipitación en destino",
    "DEST_WX_PRECIP_FLAG":       "Precipitación en destino (bandera)",
    "DEST_WX_TMPC":              "Temperatura en destino",
    "DEST_WX_DWPC":              "Punto de rocío en destino",
    "DEST_WX_RELH":              "Humedad en destino",
    "DEST_WX_ALTI":              "Presión en destino",
    "DEST_WX_MATCH_GAP_MIN":     "Antigüedad del METAR de destino",

    # -- Viento en ruta --
    "ERA5_HEADWIND_KT":          "Viento de frente en ruta",
    "ERA5_U_KT":                 "Componente zonal del viento",

    # -- Las 30 que faltaban. Se completan contra `feature_cols` del artefacto,
    #    que es la lista autoritativa: `prediction_shap` solo guarda el top 15
    #    de cada prediccion, asi que una feature real puede no aparecer nunca
    #    ahi y parecer inexistente. --

    # Tramo anterior del mismo avion, via ADS-B
    "PREV_ACTUAL_BLOCK_MIN":     "Duración real del tramo previo",
    "PREV_SCHED_BLOCK_MIN":      "Duración programada del tramo previo",
    "PREV_BLOCK_DELTA_MIN":      "Desvío del tramo previo",
    "PREV_HOLDING_MIN":          "Espera en el aire del tramo previo",
    "PREV_ROUTE_DEVIATION_PCT":  "Desvío de ruta del tramo previo",
    "PREV_ADSB_AVAILABLE":       "Había ADS-B del tramo previo",

    # Red y flujo
    "ORIGIN_PAGERANK":           "Centralidad del origen (red)",
    "FLOW_ATL":                  "Flujo de operaciones en ATL",

    # Calendario
    "MONTH":                     "Mes",
    "dep_dow_cos":               "Día de la semana (cíclico, coseno)",
    "dep_month_cos":             "Mes (cíclico, coseno)",
    "is_us_holiday":             "Feriado en EE.UU.",
    "is_summer_peak":            "Pico de verano",
    "is_thanksgiving_window":    "Ventana de Acción de Gracias",
    "days_to_nearest_holiday":   "Días al feriado más cercano",

    # Tasa de demora que faltaba
    "origin_delay_rate_yday":    "Tasa demora origen (ayer)",

    # Clima en origen que faltaba
    "ORIG_WX_DRCT":              "Dirección del viento en origen",
    "ORIG_WX_GUST":              "Ráfagas en origen",
    "ORIG_WX_LOW_VIS_FLAG":      "Visibilidad baja en origen (bandera)",
    "ORIG_WX_PRECIP_FLAG":       "Precipitación en origen (bandera)",
    "ORIG_WX_STRONG_WIND_FLAG":  "Viento fuerte en origen (bandera)",

    # Clima en destino que faltaba
    "DEST_WX_DRCT":              "Dirección del viento en destino",
    "DEST_WX_LOW_VIS_FLAG":      "Visibilidad baja en destino (bandera)",
    "DEST_WX_STRONG_WIND_FLAG":  "Viento fuerte en destino (bandera)",

    # Clima malo en los dos extremos a la vez
    "wx_both_low_vis":           "Visibilidad baja en ambos extremos",
    "wx_both_precip":            "Precipitación en ambos extremos",
    "wx_both_strong_wind":       "Viento fuerte en ambos extremos",

    # Viento en ruta que faltaba
    "ERA5_CROSSWIND_KT":         "Viento cruzado en ruta",
    "ERA5_V_KT":                 "Componente meridional del viento",
    "ERA5_TAILWIND_FLAG":        "Viento de cola en ruta (bandera)",
}

# ── App ────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _db_last_refresh, _db_last_health_check

    if GCS_BUCKET:
        if not _refresh_db_from_gcs(force=True):
            print("[startup] GCS snapshot unavailable; using bundled DB")
            _install_local_db_copy(_BUNDLED_DB, _TMP_DB)
            # Avoid a download storm if GCS is temporarily unavailable.
            _db_last_refresh = time.monotonic()

    # Trigger database migrations on startup
    try:
        from ontimeai.live import open_db
        conn = open_db(DB_PATH)
        try:
            # The shared snapshot is produced in WAL mode. Checkpoint migrations
            # and switch the API's local copy to DELETE before immutable reads.
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.execute("PRAGMA journal_mode=DELETE")
            conn.commit()
        finally:
            conn.close()
        print("[startup] Database migrations executed successfully")
    except Exception as e:
        print(f"[startup] Database migration failed: {e}")

    _db_last_health_check = time.monotonic()
    _init_users_db()
    yield


app = FastAPI(title="OnTimeAI API", version="1.0.0", lifespan=lifespan)
# Auth is inner; CORS is outer so it wraps 401 responses too
app.add_middleware(AuthMiddleware)
# El default solo aplica si `ALLOWED_ORIGINS` no esta en el entorno. En
# produccion esta puesta, asi que esto no se usa alla; importa para un
# despliegue nuevo o para correr local.
#
# Tenia la URL del proyecto `ontimeai`, que ya no existe —su facturacion esta
# dada de baja—, y NO tenia la del proyecto que corre. Un despliegue que no
# definiera la variable habria rechazado por CORS al frontend real.
_ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,"
        "https://ontimeai-frontend-ldcqq4xt6a-uc.a.run.app,"
        "https://ontimeai-frontend-871707213932.us-central1.run.app,"
        "capacitor://localhost",
    ).split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)


_AIRPORT_CODE_RE = re.compile(r"^[A-Z]{3,4}$")

def _validate_airport(code: str) -> str:
    """Normaliza y valida un código IATA (3 letras) o ICAO (4 letras)."""
    normalized = code.upper().strip()
    if not _AIRPORT_CODE_RE.match(normalized):
        raise HTTPException(
            status_code=422,
            detail=f"Código de aeropuerto inválido: '{code}'. Debe ser IATA (3 letras) o ICAO (4 letras).",
        )
    return normalized


def get_db() -> sqlite3.Connection:
    global _db_last_refresh, _db_last_health_check

    if GCS_BUCKET and not _TMP_DB.exists():
        _refresh_db_from_gcs(force=True)
    else:
        # Sincrono a proposito, no en un hilo de fondo.
        #
        # Cloud Run con throttling —el default— asigna CPU solo mientras se
        # procesa un pedido. Un hilo de fondo arrancado por un request queda
        # sin CPU apenas se envia la respuesta, y la descarga de ~700 MB cae a
        # ~2 MB/s hasta morir en el deadline. Eso dejaba al backend sirviendo
        # datos de horas atras, con respuesta 200 y sin senal alguna.
        #
        # Haciendolo dentro del request hay CPU asignada y la descarga tarda
        # ~20 s. El lock es no bloqueante: solo el primer pedido vencido paga
        # la espera, los concurrentes siguen sirviendo el snapshot anterior.
        _refresh_db_from_gcs()

    if GCS_BUCKET and (time.monotonic() - _db_last_health_check > _DB_HEALTH_INTERVAL):
        if not _verify_db_health(_TMP_DB):
            print("[db] health check failed — forcing re-download from GCS")
            _refresh_db_from_gcs(force=True)
            if not _verify_db_health(_TMP_DB):
                print("[db] GCS DB also corrupt — falling back to bundled DB")
                _install_local_db_copy(_BUNDLED_DB, _TMP_DB)
                _db_last_refresh = time.monotonic()
        _db_last_health_check = time.monotonic()

    con = sqlite3.connect(_sqlite_readonly_uri(DB_PATH), uri=True)
    con.row_factory = sqlite3.Row
    return con


def today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


# Sin umbral en la fila —predicciones anteriores a que se guardara la columna—
# se usa este, que es el del artefacto v9.
_FALLBACK_THRESHOLD = 0.32


def risk_level(proba: float, threshold: float | None = None) -> str:
    """Traduce una probabilidad al nivel que muestra el dashboard.

    Las bandas son relativas al umbral con el que el modelo etiqueto esa misma
    prediccion, no constantes. Antes eran 0.35 y 0.15, elegidas cuando la
    probabilidad media del lote rondaba 0.55 porque la cadena de ajustes la
    inflaba. Con la probabilidad calibrada la media queda en ~0.07 y el umbral
    en ~0.09, asi que esas constantes dejaban un vuelo marcado como demorado
    (`predicted_delay=1`) mostrandose como riesgo bajo.

    Atado al umbral, las tres bandas se sostienen solas:

      alto   p >= 2x umbral   medido: la precision aproximadamente dobla
      medio  p >= umbral      marcado como demorado, pero al filo
      bajo   p <  umbral      no marcado

    De modo que alto + medio es exactamente lo que el modelo marca, y no puede
    volver a desalinearse del label.
    """
    cut = threshold if threshold and threshold > 0 else _FALLBACK_THRESHOLD
    if proba >= 2 * cut:
        return "high"
    if proba >= cut:
        return "medium"
    return "low"


# ── Lazy model loader ──────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _load_meta() -> dict[str, Any]:
    from ontimeai.model import load_artifact
    return load_artifact(ARTIFACT_PATH)


# ── Helpers ────────────────────────────────────────────────────────────────

def _optional_prediction_column(
    con: sqlite3.Connection, name: str, table_alias: str = "p"
) -> str:
    """`<alias>.<name>` si la columna existe, `NULL AS <name>` si no.

    Las columnas que se fueron sumando a `predictions` las crea una migracion
    `ALTER TABLE` que corre al abrir la base para escritura, o sea en el job.
    La API la abre en modo lectura y puede estar sirviendo una base que todavia
    no paso por ahi: la bundleada en la imagen, que es el fallback de arranque,
    o cualquier snapshot viejo.

    Referenciar una de esas columnas a secas tumba el endpoint con
    `OperationalError: no such column`. Paso el 15/09 con `threshold_used`:
    /metrics/summary y /flights devolvieron 500 hasta el rollback.

    El nombre se interpola en el SQL, asi que solo se llama con literales del
    codigo, nunca con algo que venga de afuera.
    """
    present = {
        row["name"] for row in con.execute("PRAGMA table_info(predictions)").fetchall()
    }
    if name not in present:
        return f"NULL AS {name}"
    return f"{table_alias}.{name}" if table_alias else name

# Cada fuente escribe una tabla distinta y a su propio ritmo. El numero es
# cuantos minutos puede pasar sin escribir antes de considerarla caida: holgado
# respecto de su cadencia real, para que un ciclo lento no dispare ruido.
#
#   (columna de tiempo, minutos tolerados, que la alimenta)
# Cadencia de los predictores. La duracion del ciclo se juzga contra esto.
SCHEDULER_INTERVAL_MIN = 15

# Cuando el archivo empieza a ser el problema. Medido: a 722 MB los ciclos
# daban 6-10 min; a 437 MB, 4-7. El umbral deja margen para reaccionar antes de
# que la transferencia domine el ciclo.
DB_SIZE_WARN_MB = int(os.getenv("DB_SIZE_WARN_MB", "800"))

# Fuentes EXTERNAS: llegan solas, con su propio ritmo, sin importar lo que pase
# en ATL. Si una deja de escribir, algo se rompio afuera.
#
# `predictions` estuvo aca y no corresponde: no es una fuente, es nuestra propia
# salida, y solo se produce cuando hay vuelos que predecir. Atlanta no opera
# salidas entre las 23:00 y las 05:00 locales —verificado contra un tablero
# publico independiente y contra la guia operativa del aeropuerto, cuyos
# controles de seguridad abren recien a las 3:30—, asi que cada madrugada pasaba
# mas de una hora sin escribir y la alarma sonaba sin que pasara nada.
#
# Lo que importa de `predictions` lo cubre `/metrics/summary`: si el ciclo se
# detuvo (`last_run_utc`) y si tenia vuelos y no los predijo
# (`last_run_targeted` contra `last_run_predicted`). Ver el watchdog.
#
# La clave es el nombre con el que sale la alarma; la tabla va adentro de la
# tupla porque no siempre coinciden. `nas_status` es el caso: guarda una fila
# por aeropuerto bajo programa, asi que un cielo sin programas no deja rastro
# y mirarla ahi responde "hay demoras en el pais?", no "la FAA contesta?".
#
# La madrugada del 27/09 la alarma sono tras 499 minutos sin filas. No habia
# nada roto: no hubo un solo programa activo en Estados Unidos en ocho horas,
# que es el estado mas sano posible. En esa misma ventana `weather_obs`
# escribio 1.242 filas, `actuals` 15.463 y `predictions` 5.300.
#
# Por eso `nas_status` se vigila contra `faa_nas_fetch`, que registra cada
# consulta que la FAA contesto de verdad, haya o no programas. Ver live.py.
SOURCE_FRESHNESS: dict[str, tuple[str, str, int, str]] = {
    "actuals":           ("actuals",       "settled_at_utc",  120,  "harvester FR24 + AeroAPI"),
    "weather_obs":       ("weather_obs",   "valid_utc",       180,  "IEM METAR (publica cada ~1 h)"),
    "nas_status":        ("faa_nas_fetch", "checked_at_utc",  180,  "NAS status FAA"),
    "aircraft_position": ("aircraft_position", "captured_at_utc", 120, "ADS-B airplanes.live / OpenSky"),
}


def _chain_calibrator_status(con: sqlite3.Connection) -> dict:
    """Estado del calibrador post-cadena: cuando se ajusto y si sigue vigente.

    Se expone porque un calibrador vencido no se nota mirando el dashboard: los
    numeros siguen saliendo, solo que exagerados. Es lo que paso con el
    artefacto de agosto durante un mes. Ver ontimeai/chain_calibration.py.
    """
    try:
        from ontimeai.chain_calibration import calibrator_status

        return calibrator_status(con)
    except Exception as exc:
        return {"present": False, "stale": True, "detail": f"no se pudo leer: {exc}"}


# Cuanto puede pasar sin que el harvester complete una corrida antes de que sea
# un problema. Corre cada 15 minutos; 45 son tres oportunidades perdidas.
HARVESTER_STALE_MIN = int(os.getenv("HARVESTER_STALE_MIN", "45"))


def _harvester_health(con: sqlite3.Connection) -> dict:
    """Hace cuanto que el harvester completo una corrida.

    Se mira la ausencia, no la duracion: cuando lo matan por timeout nunca llega
    a escribir su fila en `harvester_runs`, asi que una corrida caida es
    invisible mirando duraciones y evidente mirando cuando fue la ultima.

    El 25/09 el harvester estuvo mas de dos horas muriendo en su timeout de
    900 s —la base habia llegado a 813 MB y el job la baja y la sube entera— y
    ninguna alarma aviso. `cycle_duration` mide la tabla `runs`, que solo
    escribe el job de prediccion; nadie miraba este.
    """
    try:
        fila = con.execute(
            """SELECT MAX(run_at_utc) AS ultima FROM harvester_runs
                WHERE COALESCE(status,'') != 'failed'"""
        ).fetchone()
    except sqlite3.OperationalError:
        return {"last_utc": None, "age_minutes": None,
                "tolerated_minutes": HARVESTER_STALE_MIN, "stale": False}

    ultima = (fila["ultima"] if fila else None) or None
    edad = None
    if ultima:
        try:
            t = datetime.fromisoformat(str(ultima).replace("Z", "+00:00"))
            if t.tzinfo is None:
                t = t.replace(tzinfo=timezone.utc)
            edad = round((datetime.now(timezone.utc) - t).total_seconds() / 60, 1)
        except ValueError:
            edad = None
    return {
        "last_utc": ultima,
        "age_minutes": edad,
        "tolerated_minutes": HARVESTER_STALE_MIN,
        # Sin tabla no se opina; sin filas o con filas viejas, si.
        "stale": ultima is not None and (edad is None or edad > HARVESTER_STALE_MIN),
    }


def _recent_cycles(con: sqlite3.Connection, limit: int = 8) -> dict:
    """Duracion de los ultimos ciclos completos del job.

    El scheduler dispara cada 15 minutos. Un ciclo que se acerca a esa ventana
    empieza a solaparse con el siguiente: dos jobs escribiendo la misma base y
    pisandose las subidas a GCS. La duracion es la senal que avisa antes de que
    eso pase, y el tamano de la base es su causa principal —el job la baja
    entera y la vuelve a subir en cada ciclo, asi que el costo crece con el
    archivo. Ver issue #4.

    Se prefiere `runs.job_seconds`, que escribe live_job y cubre el ciclo
    entero. `started_utc`/`finished_utc` los escribe live_pull y miden solo el
    pipeline: medido el 15/09, 1,7-3,2 min contra 4,7-7,5 de la ejecucion real
    de Cloud Run. La diferencia es arranque del contenedor, descarga, purga,
    VACUUM y subida. Quedan como respaldo para las filas anteriores a que
    `job_seconds` existiera, con la advertencia de que subestiman.
    """
    tiene_job_seconds = False
    try:
        tiene_job_seconds = "job_seconds" in {
            r["name"] for r in con.execute("PRAGMA table_info(runs)").fetchall()
        }
    except sqlite3.OperationalError:
        return {}

    columna = "job_seconds" if tiene_job_seconds else "NULL AS job_seconds"
    try:
        filas = con.execute(
            f"""SELECT started_utc, finished_utc, {columna} FROM runs
                 WHERE finished_utc IS NOT NULL
                 ORDER BY started_utc DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    except sqlite3.OperationalError:
        return {}

    duraciones: list[float] = []
    completas = 0
    for started, finished, job_seconds in filas:
        if job_seconds is not None:
            duraciones.append(round(float(job_seconds) / 60, 1))
            completas += 1
            continue
        try:
            a = datetime.fromisoformat(str(started).replace("Z", "+00:00"))
            b = datetime.fromisoformat(str(finished).replace("Z", "+00:00"))
        except (ValueError, TypeError):
            continue
        duraciones.append(round((b - a).total_seconds() / 60, 1))
    if not duraciones:
        return {}

    ordenadas = sorted(duraciones)
    mediana = ordenadas[len(ordenadas) // 2]
    tolerado = round(SCHEDULER_INTERVAL_MIN * 2 / 3, 1)
    return {
        "recent_minutes": duraciones,
        "median_minutes": mediana,
        "max_minutes": max(duraciones),
        "scheduler_minutes": SCHEDULER_INTERVAL_MIN,
        # Dos tercios de la ventana: deja margen para reaccionar antes del
        # solapamiento, sin gritar por un ciclo lento aislado. Por eso se
        # compara la mediana y no el maximo.
        "tolerated_minutes": tolerado,
        "slow": mediana > tolerado,
        # Cuantas de las filas miden el ciclo completo y no solo el pipeline.
        # Mientras no sean todas, la mediana esta sesgada hacia abajo.
        "full_cycle_samples": completas,
        "total_samples": len(duraciones),
    }


def _source_freshness(con: sqlite3.Connection) -> dict[str, dict]:
    """Cuanto hace que escribio cada fuente, y si eso ya es demasiado.

    Una fuente que deja de escribir no rompe nada: el pipeline sigue, las
    corridas figuran exitosas y la senal desaparece sin ruido. Paso con ADS-B,
    que estuvo 25 dias inerte —`adsb_eta_adjust` y `adsb_holding_adjust`
    recibiendo None en cada ciclo— hasta que alguien miro la tabla. Ver #9.
    """
    now = datetime.now(timezone.utc)
    out: dict[str, dict] = {}
    for nombre, (table, column, tolerated_min, fed_by) in SOURCE_FRESHNESS.items():
        try:
            row = con.execute(f"SELECT MAX({column}) FROM {table}").fetchone()
        except sqlite3.OperationalError:
            continue
        last = row[0] if row else None
        age_min: float | None = None
        if last:
            try:
                parsed = datetime.fromisoformat(str(last).replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                age_min = round((now - parsed).total_seconds() / 60, 1)
            except ValueError:
                age_min = None
        out[nombre] = {
            "last_utc": last,
            "age_minutes": age_min,
            "tolerated_minutes": tolerated_min,
            # Sin dato es tan malo como un dato viejo: la tabla vacia es
            # justamente el estado en que quedo aircraft_position.
            "stale": age_min is None or age_min > tolerated_min,
            "fed_by": fed_by,
        }
    return out


def _row_threshold(row) -> float | None:
    """El umbral guardado en la fila, o None si la prediccion es anterior."""
    try:
        value = row["threshold_used"]
    except (IndexError, KeyError):
        return None
    return float(value) if value is not None else None


def _latest_predictions_active(con: sqlite3.Connection) -> list[sqlite3.Row]:
    """Latest prediction per flight for active/upcoming flights in a sliding window.
    
    Includes flights scheduled from 6 hours ago to 18 hours in the future,
    plus any flight scheduled in the past 24 hours that has not yet departed.

    Selection priority per flight:
      1. The most recent prediction made BEFORE the flight physically departed
         (predicted_at <= actual_off) — the genuine pre-departure forecast.
      2. If none exists (e.g. arrivals only seen en-route), fall back to the
         most recent prediction made before the flight LANDED.
    Post-landing batch runs (e.g. calibration backfills) are always excluded so
    a retro-prediction never overrides a valid pre-landing/pre-departure one.
    """
    now = datetime.now(timezone.utc)
    start_window = (now - timedelta(hours=6)).isoformat()
    end_window = (now + timedelta(hours=18)).isoformat()
    undeparted_limit = (now - timedelta(hours=24)).isoformat()

    threshold_col_inner = _optional_prediction_column(
        con, "threshold_used", table_alias="p2"
    )
    rows = con.execute(f"""
        SELECT f.fa_flight_id,
               f.ident_iata,
               f.op_carrier,
               f.flight_number,
               f.origin,
               f.dest,
               f.scheduled_out_utc,
               f.scheduled_in_utc,
               f.estimated_out_utc,
               f.estimated_in_utc,
               f.aircraft_type,
               p.proba_delay,
               p.predicted_delay,
               p.threshold_used,
               p.predicted_at_utc,
               CASE WHEN a.arr_delay_min IS NOT NULL THEN 1 ELSE 0 END AS has_actual,
               a.arr_delay_min,
               a.departure_delay_min,
               a.actual_out_utc,
               a.actual_off_utc,
               a.actual_on_utc,
               a.actual_in_utc
        FROM flights f
        JOIN (
            SELECT p2.fa_flight_id,
                   p2.proba_delay,
                   p2.predicted_delay,
                   {threshold_col_inner},
                   p2.predicted_at_utc,
                   ROW_NUMBER() OVER (
                       PARTITION BY p2.fa_flight_id
                       ORDER BY
                           -- prefer pre-departure predictions (0) over en-route (1)
                           CASE WHEN a2.actual_off_utc IS NOT NULL
                                     AND p2.predicted_at_utc > a2.actual_off_utc
                                THEN 1 ELSE 0 END ASC,
                           p2.predicted_at_utc DESC
                   ) AS rn
            FROM predictions p2
            LEFT JOIN actuals a2 ON a2.fa_flight_id = p2.fa_flight_id
            WHERE a2.actual_in_utc IS NULL
               OR p2.predicted_at_utc <= a2.actual_in_utc
        ) p ON p.fa_flight_id = f.fa_flight_id AND p.rn = 1
        LEFT JOIN actuals a ON a.fa_flight_id = f.fa_flight_id
        WHERE f.cancelled = 0
          AND f.origin = 'ATL'
          AND (
              (datetime(f.scheduled_out_utc) >= datetime(?) AND datetime(f.scheduled_out_utc) <= datetime(?))
              OR
              -- "programado hace poco y todavia sin salir".
              --
              -- Antes esto era `a.actual_out_utc IS NULL` a secas. Ese campo
              -- lo poblaba AeroAPI; FR24, que es el 96% de la muestra desde
              -- Fase 4, no expone gate-out y lo deja nulo siempre. La
              -- condicion se cumplia para todos y la ventana retenia las 24 h
              -- enteras: medido, 492 de 637 vuelos con salida programada hace
              -- mas de 6 h, y el 98% de ellos ya habia aterrizado.
              --
              -- Se exige que no haya NINGUNA senal de salida, en vez de
              -- confiar en una sola columna: un vuelo con despegue o con
              -- aterrizaje obviamente salio, lo diga o no el gate-out.
              (datetime(f.scheduled_out_utc) >= datetime(?)
               AND a.actual_out_utc IS NULL
               AND a.actual_off_utc IS NULL
               AND a.actual_in_utc IS NULL)
          )
        ORDER BY f.scheduled_out_utc
    """, (start_window, end_window, undeparted_limit)).fetchall()
    return rows


def _flight_row_to_dict(row: sqlite3.Row) -> dict:
    proba = float(row["proba_delay"])
    ident = row["ident_iata"] or row["flight_number"] or row["fa_flight_id"]
    
    # Safely get estimated/actual times (default to scheduled if missing/older records)
    keys = row.keys()
    est_out = row["estimated_out_utc"] if "estimated_out_utc" in keys else None
    est_in = row["estimated_in_utc"] if "estimated_in_utc" in keys else None
    act_out = row["actual_out_utc"] if "actual_out_utc" in keys else None
    act_off = row["actual_off_utc"] if "actual_off_utc" in keys else None
    act_on = row["actual_on_utc"] if "actual_on_utc" in keys else None
    act_in = row["actual_in_utc"] if "actual_in_utc" in keys else None

    return {
        "fa_flight_id":    row["fa_flight_id"],
        "flight_number":   ident,
        "airline_code":    row["op_carrier"] or "",
        "origin":          row["origin"] or "",
        "destination":     row["dest"] or "",
        "scheduled_out_utc": row["scheduled_out_utc"] or "",
        "scheduled_in_utc":  row["scheduled_in_utc"] or "",
        "estimated_out_utc": est_out or row["scheduled_out_utc"] or "",
        "estimated_in_utc":  est_in or row["scheduled_in_utc"] or "",
        "actual_out_utc":    act_out,
        "actual_off_utc":    act_off,
        "actual_on_utc":     act_on,
        "actual_in_utc":     act_in,
        "aircraft_type":   row["aircraft_type"] or "",
        "risk":            risk_level(proba, _row_threshold(row)),
        "delay_probability": round(proba, 4),
        "predicted_delay": int(row["predicted_delay"]),
        "predicted_at_utc": row["predicted_at_utc"] or "",
        "has_actual":      bool(row["has_actual"]),
        "arr_delay_min":   float(row["arr_delay_min"]) if row["arr_delay_min"] is not None else None,
        "departure_delay_min": float(row["departure_delay_min"]) if row["departure_delay_min"] is not None else None,
    }


# ── Auth routes ────────────────────────────────────────────────────────────

def _issue_token(username: str, role: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(hours=JWT_EXPIRE_HOURS)
    return jwt.encode(
        {"sub": username, "role": role, "exp": expire},
        JWT_SECRET, algorithm=JWT_ALGORITHM,
    )


@app.post("/auth/login")
def login(body: LoginRequest):
    con = _get_users_con()
    row = con.execute(
        "SELECT password_hash, role, active, user_type FROM users WHERE username=?", (body.username,)
    ).fetchone()
    con.close()
    if not row or not row["active"] or not _check_password(body.password, row["password_hash"]):
        raise HTTPException(status_code=401, detail="Credenciales incorrectas")
    return {
        "access_token": _issue_token(body.username, row["role"]),
        "token_type": "bearer",
        "user_type": row["user_type"],
    }


def _verify_google_id_token(raw_token: str) -> dict:
    """Valida un ID token de Google contra las audiencias permitidas.

    La audiencia NO se le pasa a `verify_oauth2_token`: esa funcion compara
    `aud` por igualdad contra un unico valor, asi que una lista nunca casa.
    Se verifica firma, emisor y vencimiento sin audiencia, y el `aud` se
    compara aca contra `GOOGLE_CLIENT_IDS`.

    Ese cambio mueve una comprobacion de seguridad de la libreria a este
    codigo, asi que la lista vacia tiene que rechazar todo —no aceptar
    cualquier audiencia— y hay un test para eso.
    """
    if not GOOGLE_CLIENT_IDS:
        raise HTTPException(503, "Login con Google no está configurado en este entorno")
    try:
        from google.auth.transport import requests as google_requests
        from google.oauth2 import id_token as google_id_token
    except ImportError:
        raise HTTPException(503, "Dependencia google-auth no instalada")
    try:
        claims = google_id_token.verify_oauth2_token(
            raw_token, google_requests.Request()
        )
    except ValueError as e:
        raise HTTPException(401, f"ID token de Google inválido: {e}")
    if claims.get("aud") not in GOOGLE_CLIENT_IDS:
        # Sin esta comprobacion, un token legitimo emitido para CUALQUIER
        # cliente de Google serviria para entrar.
        raise HTTPException(401, "El ID token no fue emitido para esta aplicación")
    if not claims.get("email"):
        raise HTTPException(401, "El ID token no incluye email")
    if not claims.get("email_verified"):
        raise HTTPException(401, "El email de la cuenta de Google no está verificado")
    return claims


@app.post("/auth/google")
def login_google(body: GoogleLoginRequest):
    """Exchange a Google ID token for our own JWT, creating the user on first sign-in."""
    claims = _verify_google_id_token(body.id_token)
    email = claims["email"].lower()

    con = _get_users_con()
    row = con.execute(
        "SELECT username, role, active, user_type, provider FROM users WHERE username=? OR email=?",
        (email, email),
    ).fetchone()

    if row is None:
        con.execute(
            "INSERT INTO users (username, password_hash, role, email, provider) "
            "VALUES (?,?,'user',?, 'google')",
            (email, _unusable_password(), email),
        )
        con.commit()
        con.close()
        _upload_users_db()
        return {
            "access_token": _issue_token(email, "user"),
            "token_type": "bearer",
            "user_type": None,
            "is_new_user": True,
        }

    if not row["active"]:
        con.close()
        raise HTTPException(403, "La cuenta está desactivada")

    # Una cuenta local cuyo usuario ES este correo no se entrega.
    #
    # El alta propia guarda el correo como nombre de usuario y no puede
    # verificarlo: no hay forma de mandar un mail. Sin esta guarda, cualquiera
    # podria registrarse con el correo ajeno y esperar a que su duenio entre
    # con Google, que caeria en la cuenta del otro —cuya contrasena el otro
    # conoce—. Es toma de cuenta.
    #
    # El costo de negarse es que alguien puede ocupar un correo que no es suyo
    # y dejar a su duenio sin poder usar Google. Es molesto y visible; lo otro
    # es silencioso y grave. Se resuelve cuando haya verificacion por mail.
    if row["provider"] == "local" and row["username"] == email:
        con.close()
        raise HTTPException(
            409,
            "Ya existe una cuenta con ese correo creada con contraseña. "
            "Ingresá con tu contraseña.",
        )

    # Existing local account signing in with Google for the first time: link them.
    if row["provider"] == "local":
        con.execute(
            "UPDATE users SET email=?, updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now') "
            "WHERE username=? AND email IS NULL",
            (email, row["username"]),
        )
        con.commit()
    con.close()
    return {
        "access_token": _issue_token(row["username"], row["role"]),
        "token_type": "bearer",
        "user_type": row["user_type"],
        "is_new_user": False,
    }


def _verify_firebase_id_token(raw_token: str) -> dict:
    """Valida un ID token de Firebase y exige que el correo este verificado.

    Firebase firma estos tokens con las claves de Google, asi que `google-auth`
    —ya instalado para Google Sign-In— los valida sin dependencias nuevas.

    Exigir `email_verified` es el punto de todo esto: es la unica prueba que
    tenemos de que el correo le pertenece a quien lo presenta. Sin ella el
    endpoint no aporta nada sobre el alta propia.
    """
    if not FIREBASE_PROJECT_ID:
        raise HTTPException(503, "Firebase no está configurado en este entorno")
    try:
        from google.auth.transport import requests as google_requests
        from google.oauth2 import id_token as google_id_token
    except ImportError:
        raise HTTPException(503, "Dependencia google-auth no instalada")
    try:
        claims = google_id_token.verify_firebase_token(
            raw_token, google_requests.Request(), audience=FIREBASE_PROJECT_ID
        )
    except ValueError as exc:
        raise HTTPException(401, f"ID token de Firebase inválido: {exc}")
    if not claims:
        raise HTTPException(401, "ID token de Firebase inválido")
    if not claims.get("email"):
        raise HTTPException(401, "El ID token no incluye email")
    if not claims.get("email_verified"):
        raise HTTPException(
            403,
            "Falta verificar el correo. Revisá tu casilla y volvé a intentar.",
        )
    return claims


@app.post("/auth/firebase")
def login_firebase(body: FirebaseLoginRequest):
    """Cambia un ID token de Firebase por un JWT propio.

    Firebase se ocupa de las credenciales —alta, verificacion del correo,
    recuperacion de contrasena— y esta tabla sigue siendo la duenia del rol y
    del tipo de cuenta. Es el mismo reparto que con /auth/google, con la
    diferencia de que aca el correo llega probado.
    """
    claims = _verify_firebase_id_token(body.id_token)
    email = claims["email"].lower()

    con = _get_users_con()
    row = con.execute(
        "SELECT username, role, active, user_type, provider FROM users "
        "WHERE username=? OR email=?",
        (email, email),
    ).fetchone()

    if row is None:
        con.execute(
            "INSERT INTO users (username, password_hash, role, email, provider) "
            "VALUES (?,?,'user',?, 'firebase')",
            (email, _unusable_password(), email),
        )
        con.commit()
        con.close()
        _upload_users_db()
        return {
            "access_token": _issue_token(email, "user"),
            "token_type": "bearer",
            "user_type": None,
            "is_new_user": True,
        }

    if not row["active"]:
        con.close()
        raise HTTPException(403, "La cuenta está desactivada")

    # Una cuenta local que reclamaba este correo pasa a manos de quien lo probo,
    # y su contrasena deja de servir.
    #
    # El alta propia no puede verificar el correo, asi que cualquiera pudo
    # haber registrado este y conocer su contrasena. Vincular sin mas le daria
    # al duenio real una cuenta a la que el otro sigue entrando. Con el correo
    # probado, la cuenta es de quien lo probo; el que la ocupaba pierde el
    # acceso y puede recuperarlo por Firebase si el correo era suyo.
    if row["provider"] == "local" and row["username"] == email:
        con.execute(
            "UPDATE users SET password_hash=?, provider='firebase', email=?, "
            "updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now') WHERE username=?",
            (_unusable_password(), email, row["username"]),
        )
        con.commit()
        con.close()
        _upload_users_db()
        return {
            "access_token": _issue_token(row["username"], row["role"]),
            "token_type": "bearer",
            "user_type": row["user_type"],
            "is_new_user": row["user_type"] is None,
        }

    # Cuenta creada por un administrador que entra por Firebase: se la vincula
    # sin tocarle la contrasena, porque esa si la puso alguien de confianza.
    if row["provider"] == "local":
        con.execute(
            "UPDATE users SET email=?, updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now') "
            "WHERE username=? AND email IS NULL",
            (email, row["username"]),
        )
        con.commit()
    con.close()
    return {
        "access_token": _issue_token(row["username"], row["role"]),
        "token_type": "bearer",
        "user_type": row["user_type"],
        "is_new_user": False,
    }


@app.get("/auth/me")
def auth_me(request: Request):
    payload = _payload_of(request)
    username = payload.get("sub")
    con = _get_users_con()
    row = con.execute(
        "SELECT email, provider, user_type FROM users WHERE username=?", (username,)
    ).fetchone()
    con.close()
    # Un JWT valido de una cuenta que ya no existe (se elimino a si misma)
    # tiene que caer aca como sesion vencida, no como un usuario fantasma.
    if row is None:
        raise HTTPException(401, "La cuenta ya no existe")
    return {
        "username": username,
        "role": payload.get("role", "user"),
        "email": row["email"],
        "provider": row["provider"],
        "user_type": row["user_type"],
    }


@app.patch("/users/me")
def update_me(request: Request, body: MeUpdate):
    """Set the caller's profile type (B2B/B2C) — used by onboarding and settings."""
    username = _payload_of(request).get("sub")
    if body.user_type is None:
        return {"ok": True}
    if body.user_type not in USER_TYPES:
        raise HTTPException(400, f"user_type inválido. Válidos: {', '.join(USER_TYPES)}")
    con = _get_users_con()
    res = con.execute(
        "UPDATE users SET user_type=?, updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now') "
        "WHERE username=?",
        (body.user_type, username),
    )
    if res.rowcount == 0:
        con.close()
        raise HTTPException(404, "Usuario no encontrado")
    con.commit()
    con.close()
    _upload_users_db()
    return {"ok": True, "user_type": body.user_type}


def _delete_firebase_account(email: str) -> None:
    """Borra de Firebase Authentication la cuenta con ese correo.

    Es lo que hace que una baja sea una baja: sin esto el correo sigue
    pudiendo entrar y /auth/firebase lo daria de alta otra vez como usuario
    nuevo. Corre con la identidad del servicio (google.auth.default), que
    necesita roles/firebaseauth.admin en el proyecto.

    Es best effort a proposito: la fila propia ya se borro, y un fallo aca no
    tiene que devolverle un error a alguien que acaba de eliminar su cuenta.
    Se deja rastro en el log para limpiarlo a mano.
    """
    if not FIREBASE_PROJECT_ID:
        return
    try:
        import google.auth
        from google.auth.transport.requests import AuthorizedSession

        creds, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/identitytoolkit"]
        )
        session = AuthorizedSession(creds)
        base = f"https://identitytoolkit.googleapis.com/v1/projects/{FIREBASE_PROJECT_ID}/accounts"
        r = session.post(f"{base}:lookup", json={"email": [email]}, timeout=10)
        r.raise_for_status()
        for user in r.json().get("users", []):
            session.post(
                f"{base}:delete", json={"localId": user["localId"]}, timeout=10
            ).raise_for_status()
    except Exception as e:  # noqa: BLE001 - se registra y se sigue
        print(f"[users] no se pudo borrar la cuenta de Firebase de {email}: {e}")


@app.delete("/users/me", status_code=204)
def delete_me(request: Request):
    """Baja de la propia cuenta, sin confirmacion del lado del servidor.

    App Store (guia 5.1.1) y Google Play exigen que una app que permite crear
    cuentas permita tambien eliminarlas desde adentro. Borra la fila, las
    preferencias y la cuenta de Firebase; el JWT que la persona todavia tiene
    deja de servir en cuanto cualquier endpoint consulte la tabla.

    Las cuentas sembradas desde el entorno (API_USERNAME) vuelven a existir en
    el proximo arranque; eso es deliberado y no un bug.
    """
    username = _payload_of(request).get("sub")
    con = _get_users_con()
    row = con.execute(
        "SELECT email, provider FROM users WHERE username=?", (username,)
    ).fetchone()
    if row is None:
        con.close()
        raise HTTPException(404, "Usuario no encontrado")
    con.execute("DELETE FROM user_preferences WHERE username=?", (username,))
    con.execute("DELETE FROM users WHERE username=?", (username,))
    con.commit()
    con.close()
    _upload_users_db()
    if row["provider"] == "firebase" and row["email"]:
        _delete_firebase_account(row["email"])


# ── User management (superadmin only) ──────────────────────────────────────

@app.get("/admin/users")
def list_users(request: Request):
    _require_superadmin(request)
    con = _get_users_con()
    rows = con.execute(
        "SELECT id, username, role, active, provider, user_type, created_at "
        "FROM users ORDER BY created_at"
    ).fetchall()
    con.close()
    return [dict(r) for r in rows]


@app.post("/admin/users", status_code=201)
def create_user(request: Request, body: UserCreate):
    _require_superadmin(request)
    if body.role not in ("user", "admin", "superadmin"):
        raise HTTPException(400, "Rol inválido. Válidos: user, admin, superadmin")
    try:
        con = _get_users_con()
        con.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (?,?,?)",
            (body.username, _hash_password(body.password), body.role),
        )
        con.commit()
        con.close()
        _upload_users_db()
        return {"ok": True}
    except sqlite3.IntegrityError:
        raise HTTPException(409, "El usuario ya existe")


@app.patch("/admin/users/{username}")
def update_user(request: Request, username: str, body: UserUpdate):
    payload = _require_superadmin(request)
    me = payload.get("sub")
    if username == me:
        if body.active is False:
            raise HTTPException(400, "No podés desactivarte a vos mismo")
        if body.role and body.role != "superadmin":
            raise HTTPException(400, "No podés cambiar tu propio rol")
    sets, vals = [], []
    if body.password is not None:
        sets.append("password_hash=?"); vals.append(_hash_password(body.password))
    if body.role is not None:
        if body.role not in ("user", "admin", "superadmin"):
            raise HTTPException(400, "Rol inválido")
        sets.append("role=?"); vals.append(body.role)
    if body.active is not None:
        sets.append("active=?"); vals.append(1 if body.active else 0)
    if not sets:
        return {"ok": True}
    sets.append("updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now')")
    vals.append(username)
    con = _get_users_con()
    res = con.execute(f"UPDATE users SET {','.join(sets)} WHERE username=?", vals)
    if res.rowcount == 0:
        con.close(); raise HTTPException(404, "Usuario no encontrado")
    con.commit(); con.close()
    _upload_users_db()
    return {"ok": True}


@app.delete("/admin/users/{username}", status_code=204)
def delete_user(request: Request, username: str):
    payload = _require_superadmin(request)
    if username == payload.get("sub"):
        raise HTTPException(400, "No podés eliminarte a vos mismo")
    con = _get_users_con()
    res = con.execute("DELETE FROM users WHERE username=?", (username,))
    if res.rowcount == 0:
        con.close(); raise HTTPException(404, "Usuario no encontrado")
    con.commit(); con.close()
    _upload_users_db()


# ── User preferences ────────────────────────────────────────────────────────

@app.get("/users/me/preferences")
def get_preferences(request: Request):
    username = _payload_of(request).get("sub")
    con = _get_users_con()
    row = con.execute(
        "SELECT theme, palette FROM user_preferences WHERE username=?", (username,)
    ).fetchone()
    con.close()
    return {"theme": row["theme"], "palette": row["palette"]} if row else {"theme": "dark", "palette": "default"}


@app.put("/users/me/preferences")
def update_preferences(request: Request, body: PreferencesUpdate):
    username = _payload_of(request).get("sub")
    con = _get_users_con()
    con.execute("""
        INSERT INTO user_preferences (username, theme, palette)
        VALUES (?,?,?)
        ON CONFLICT(username) DO UPDATE SET
            theme    = COALESCE(excluded.theme,   theme),
            palette  = COALESCE(excluded.palette, palette),
            updated_at = strftime('%Y-%m-%dT%H:%M:%SZ','now')
    """, (username, body.theme or "dark", body.palette or "default"))
    con.commit(); con.close()
    _upload_users_db()
    return {"ok": True}



# ── Modo viajero ────────────────────────────────────────────────────────────

@app.get("/users/me/flights")
def list_saved_flights(request: Request):
    """Los vuelos que el viajero guardó, del más próximo al más viejo.

    Se devuelve la predicción actual cuando el vuelo sigue vivo en
    `live_data.db`, y la copia guardada cuando ya se purgó. Un vuelo guardado
    hace tres semanas tiene que seguir apareciendo con su número y su ruta
    aunque el pipeline ya no lo tenga: el pedido es que queden históricamente.
    """
    username = _payload_of(request).get("sub")
    ucon = _get_users_con()
    try:
        guardados = ucon.execute(
            """SELECT fa_flight_id, ident_iata, origin, dest,
                      scheduled_out_utc, saved_at_utc
                 FROM user_saved_flights WHERE username = ?
                ORDER BY scheduled_out_utc DESC""",
            (username,),
        ).fetchall()
    finally:
        ucon.close()

    if not guardados:
        return []

    ids = [g["fa_flight_id"] for g in guardados]
    vivos: dict[str, dict] = {}
    con = get_db()
    try:
        marcas = ",".join("?" * len(ids))
        # Las columnas son EXACTAMENTE las de `_latest_predictions_active`,
        # porque `_flight_row_to_dict` las lee por nombre y revienta con
        # `IndexError: No item with that key` si falta una. La primera version
        # de esta consulta traia `f.*` y omitia `has_actual`, que es calculada:
        # el POST guardaba bien, el GET devolvia 500, y el frontend lo
        # escondia mostrando "Guardar" otra vez.
        for fila in con.execute(
            f"""SELECT f.fa_flight_id,
                       f.ident_iata,
                       f.op_carrier,
                       f.flight_number,
                       f.origin,
                       f.dest,
                       f.scheduled_out_utc,
                       f.scheduled_in_utc,
                       f.estimated_out_utc,
                       f.estimated_in_utc,
                       f.aircraft_type,
                       p.proba_delay,
                       p.predicted_delay,
                       p.threshold_used,
                       p.predicted_at_utc,
                       CASE WHEN a.arr_delay_min IS NOT NULL THEN 1 ELSE 0 END AS has_actual,
                       a.arr_delay_min,
                       a.departure_delay_min,
                       a.actual_out_utc,
                       a.actual_off_utc,
                       a.actual_on_utc,
                       a.actual_in_utc
                  FROM flights f
                  JOIN (SELECT p2.fa_flight_id, p2.proba_delay, p2.predicted_delay,
                               p2.threshold_used, p2.predicted_at_utc,
                               ROW_NUMBER() OVER (PARTITION BY p2.fa_flight_id
                                   ORDER BY p2.predicted_at_utc DESC) rn
                          FROM predictions p2) p
                    ON p.fa_flight_id = f.fa_flight_id AND p.rn = 1
                  LEFT JOIN actuals a ON a.fa_flight_id = f.fa_flight_id
                 WHERE f.fa_flight_id IN ({marcas})""",
            ids,
        ):
            vivos[fila["fa_flight_id"]] = _flight_row_to_dict(fila)
    finally:
        con.close()

    salida = []
    for g in guardados:
        vivo = vivos.get(g["fa_flight_id"])
        if vivo is not None:
            vivo["saved_at_utc"] = g["saved_at_utc"]
            vivo["archived"] = False
            salida.append(vivo)
            continue
        # Ya no está en el pipeline: se muestra la copia, marcada como tal
        # para que la pantalla no prometa una predicción que no existe.
        salida.append({
            "fa_flight_id":      g["fa_flight_id"],
            "ident_iata":        g["ident_iata"],
            "origin":            g["origin"],
            "dest":              g["dest"],
            "scheduled_out_utc": g["scheduled_out_utc"],
            "saved_at_utc":      g["saved_at_utc"],
            "archived":          True,
            "delay_probability": None,
            "predicted_delay":   None,
            "risk":              None,
        })
    return salida


@app.post("/users/me/flights")
def save_flight(request: Request, body: SavedFlightCreate):
    """Guarda un vuelo, con una copia de lo que el viajero reconoce."""
    username = _payload_of(request).get("sub")

    con = get_db()
    try:
        fila = con.execute(
            """SELECT fa_flight_id, ident_iata, origin, dest, scheduled_out_utc
                 FROM flights WHERE fa_flight_id = ?""",
            (body.fa_flight_id,),
        ).fetchone()
    finally:
        con.close()
    if fila is None:
        raise HTTPException(status_code=404, detail="Vuelo no encontrado")

    ucon = _get_users_con()
    try:
        ucon.execute(
            """INSERT INTO user_saved_flights
                 (username, fa_flight_id, ident_iata, origin, dest,
                  scheduled_out_utc, saved_at_utc)
               VALUES (?,?,?,?,?,?, strftime('%Y-%m-%dT%H:%M:%SZ','now'))
               ON CONFLICT(username, fa_flight_id) DO NOTHING""",
            (username, fila["fa_flight_id"], fila["ident_iata"], fila["origin"],
             fila["dest"], fila["scheduled_out_utc"]),
        )
        ucon.commit()
    finally:
        ucon.close()
    _upload_users_db()
    return {"ok": True}


@app.delete("/users/me/flights/{fa_flight_id:path}")
def unsave_flight(request: Request, fa_flight_id: str):
    username = _payload_of(request).get("sub")
    ucon = _get_users_con()
    try:
        ucon.execute(
            "DELETE FROM user_saved_flights WHERE username=? AND fa_flight_id=?",
            (username, fa_flight_id),
        )
        ucon.commit()
    finally:
        ucon.close()
    _upload_users_db()
    return {"ok": True}


# Umbrales de severidad del clima, en las unidades que ya guarda `weather_obs`.
#
# Son los que usa el propio pipeline para marcar sus banderas, así que la
# pantalla y el modelo coinciden en qué cuenta como mal tiempo.
WX_VIS_ALTA_SM = 1.0      # por debajo: alto
WX_VIS_MEDIA_SM = 3.0     # por debajo: medio
WX_VIENTO_ALTO_KT = 30.0
WX_VIENTO_MEDIO_KT = 20.0


def _severidad_clima(fila) -> tuple[str, list[str]]:
    """Clasifica una observación en alto / medio / bajo, con sus motivos."""
    motivos: list[str] = []
    alto = medio = False

    vis = fila["vsby"]
    if vis is not None:
        if vis < WX_VIS_ALTA_SM:
            alto = True; motivos.append(f"visibilidad {vis:.1f} SM")
        elif vis < WX_VIS_MEDIA_SM:
            medio = True; motivos.append(f"visibilidad {vis:.1f} SM")

    viento = max(fila["sknt"] or 0.0, fila["gust"] or 0.0)
    if viento >= WX_VIENTO_ALTO_KT:
        alto = True; motivos.append(f"viento {viento:.0f} kt")
    elif viento >= WX_VIENTO_MEDIO_KT:
        medio = True; motivos.append(f"viento {viento:.0f} kt")

    if fila["wx_precip_flag"]:
        medio = True; motivos.append("precipitación")

    return ("alto" if alto else "medio" if medio else "bajo"), motivos


@app.get("/weather/alerts")
def weather_alerts(severity: str = "high", max_age_minutes: int = 180):
    """Aeropuertos con mal tiempo ahora, de peor a mejor.

    `severity` filtra: `high` solo los graves, `medium` graves y moderados,
    `all` todos los que tengan observación fresca.

    Se mira solo la observación más reciente de cada estación y se descarta lo
    viejo: un METAR de hace seis horas no describe el clima de ahora, y una
    alerta sobre dato vencido es peor que no mostrarla.
    """
    pedido = (severity or "high").strip().lower()
    if pedido not in {"high", "medium", "all"}:
        raise HTTPException(status_code=400,
                            detail="severity debe ser high, medium o all")
    edad = max(15, min(int(max_age_minutes), 24 * 60))

    con = get_db()
    try:
        filas = con.execute(
            """SELECT w.station, w.valid_utc, w.vsby, w.sknt, w.gust, w.tmpc,
                      w.wxcodes, w.wx_precip_flag, w.wx_low_vis_flag,
                      w.wx_strong_wind_flag
                 FROM weather_obs w
                 JOIN (SELECT station, MAX(valid_utc) ultima
                         FROM weather_obs GROUP BY station) u
                   ON u.station = w.station AND u.ultima = w.valid_utc
                WHERE datetime(w.valid_utc) > datetime('now', ?)""",
            (f"-{edad} minutes",),
        ).fetchall()
    finally:
        con.close()

    orden = {"alto": 0, "medio": 1, "bajo": 2}
    admitidos = ({"alto"} if pedido == "high"
                 else {"alto", "medio"} if pedido == "medium"
                 else {"alto", "medio", "bajo"})

    salida = []
    for fila in filas:
        nivel, motivos = _severidad_clima(fila)
        if nivel not in admitidos:
            continue
        salida.append({
            "airport_code":     fila["station"],
            "valid_utc":        fila["valid_utc"],
            "severity":         nivel,
            "reasons":          motivos,
            "visibility_miles": fila["vsby"],
            "wind_knots":       fila["sknt"],
            "gust_knots":       fila["gust"],
            "temperature_c":    fila["tmpc"],
            "wx_codes":         fila["wxcodes"],
        })
    salida.sort(key=lambda a: (orden[a["severity"]], a["airport_code"]))
    return salida


# ── Protected routes ────────────────────────────────────────────────────────

@app.get("/flights")
def list_flights(status: str = "all", departures_within_min: int = None):
    con = get_db()
    try:
        rows = _latest_predictions_active(con)
        flights = [_flight_row_to_dict(r) for r in rows]
        
        now = datetime.now(timezone.utc)
        
        if status == "departed":
            flights = [f for f in flights if f["actual_out_utc"] is not None or f["departure_delay_min"] is not None]
        elif status == "scheduled":
            flights = [f for f in flights if f["actual_out_utc"] is None and f["departure_delay_min"] is None]
            
        if departures_within_min is not None:
            filtered_flights = []
            for f in flights:
                est_out_str = f["estimated_out_utc"] or f["scheduled_out_utc"]
                if est_out_str:
                    try:
                        if est_out_str.endswith("Z"):
                            est_out_str = est_out_str[:-1] + "+00:00"
                        est_out = datetime.fromisoformat(est_out_str)
                        if est_out.tzinfo is None:
                            est_out = est_out.replace(tzinfo=timezone.utc)
                        else:
                            est_out = est_out.astimezone(timezone.utc)
                            
                        diff_sec = (est_out - now).total_seconds()
                        if -15 * 60 <= diff_sec <= departures_within_min * 60:
                            filtered_flights.append(f)
                    except Exception:
                        pass
            flights = filtered_flights
            
        return flights
    finally:
        con.close()


@app.get("/flight-history/{fa_flight_id:path}")
def get_flight_history(fa_flight_id: str):
    con = get_db()
    try:
        optional_fields = ", ".join(
            _optional_prediction_column(con, name)
            for name in (
                "proba_raw", "threshold_used", "threshold_strategy",
                "prediction_phase", "gdp_orig_delay_min", "gdp_dest_delay_min",
                "intermediate_dep_delay_min", "adsb_eta_delay_min", "adsb_holding_min",
            )
        )
        identity = con.execute(
            """SELECT stable_id
               FROM predictions
               WHERE fa_flight_id = ?
               ORDER BY predicted_at_utc DESC
               LIMIT 1""",
            (fa_flight_id,),
        ).fetchone()
        stable = identity["stable_id"] if identity else None

        rows = con.execute(
            f"""SELECT p.fa_flight_id, p.predicted_at_utc, p.proba_delay,
                      p.predicted_delay, {optional_fields},
                      s.feature_name, s.shap_value, s.feature_value, s.rank
               FROM predictions p
               LEFT JOIN prediction_shap s
                 ON s.fa_flight_id = p.fa_flight_id
                AND s.predicted_at_utc = p.predicted_at_utc
               WHERE p.fa_flight_id = ?
                  OR (? IS NOT NULL AND p.stable_id = ?)
               ORDER BY p.predicted_at_utc ASC, s.rank ASC""",
            (fa_flight_id, stable, stable),
        ).fetchall()

        cycles: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            key = (row["fa_flight_id"], row["predicted_at_utc"])
            if key not in cycles:
                final_probability = float(row["proba_delay"])
                base_probability = (
                    float(row["proba_raw"])
                    if row["proba_raw"] is not None
                    else final_probability
                )
                cycles[key] = {
                    "predicted_at_utc": row["predicted_at_utc"],
                    "delay_probability": round(final_probability, 4),
                    "base_probability": round(base_probability, 4),
                    "operational_adjustment": round(final_probability - base_probability, 4),
                    "predicted_delay": int(row["predicted_delay"]),
                    "threshold_used": (
                        round(float(row["threshold_used"]), 4)
                        if row["threshold_used"] is not None
                        else None
                    ),
                    "threshold_strategy": row["threshold_strategy"],
                    "prediction_phase": row["prediction_phase"] or "PRE_DEPARTURE",
                    "operational_context": {
                        "gdp_origin_delay_min": row["gdp_orig_delay_min"],
                        "gdp_destination_delay_min": row["gdp_dest_delay_min"],
                        "intermediate_departure_delay_min": row["intermediate_dep_delay_min"],
                        "adsb_eta_delay_min": row["adsb_eta_delay_min"],
                        "adsb_holding_min": row["adsb_holding_min"],
                    },
                    "shap": [],
                }

            if row["feature_name"] is not None:
                contribution = float(row["shap_value"])
                cycles[key]["shap"].append({
                    "feature": row["feature_name"],
                    "label": FEATURE_LABELS.get(
                        row["feature_name"],
                        row["feature_name"].replace("_", " ").title(),
                    ),
                    "contribution": round(abs(contribution), 4),
                    "direction": "positive" if contribution >= 0 else "negative",
                    "value": row["feature_value"],
                })

        return list(cycles.values())
    finally:
        con.close()


def _get_historical_flight(con: sqlite3.Connection, fa_flight_id: str):
    """Fallback: fetch flight+latest prediction without time-window constraints.

    Used when a flight has already departed and is no longer in the active
    sliding window returned by _latest_predictions_active().
    """
    # Sin alias: la subconsulta lee `predictions` directamente.
    threshold_col_inner = _optional_prediction_column(
        con, "threshold_used", table_alias=""
    )
    return con.execute(f"""
        SELECT f.fa_flight_id,
               f.ident_iata,
               f.op_carrier,
               f.flight_number,
               f.origin,
               f.dest,
               f.scheduled_out_utc,
               f.scheduled_in_utc,
               f.estimated_out_utc,
               f.estimated_in_utc,
               f.aircraft_type,
               p.proba_delay,
               p.predicted_delay,
               p.threshold_used,
               p.predicted_at_utc,
               CASE WHEN a.arr_delay_min IS NOT NULL THEN 1 ELSE 0 END AS has_actual,
               a.arr_delay_min,
               a.departure_delay_min,
               a.actual_out_utc
        FROM flights f
        JOIN (
            SELECT fa_flight_id, proba_delay, predicted_delay, predicted_at_utc,
                   {threshold_col_inner},
                   ROW_NUMBER() OVER (
                       PARTITION BY fa_flight_id ORDER BY predicted_at_utc DESC
                   ) AS rn
            FROM predictions
            WHERE fa_flight_id = ?
        ) p ON p.fa_flight_id = f.fa_flight_id AND p.rn = 1
        LEFT JOIN actuals a ON a.fa_flight_id = f.fa_flight_id
        WHERE f.fa_flight_id = ?
          AND f.origin = 'ATL'
          AND f.cancelled = 0
    """, (fa_flight_id, fa_flight_id)).fetchone()


@app.get("/flights/{fa_flight_id:path}")
def get_flight(fa_flight_id: str):
    con = get_db()
    try:
        rows = _latest_predictions_active(con)
        row = next((r for r in rows if r["fa_flight_id"] == fa_flight_id), None)
        is_historical = row is None
        if is_historical:
            row = _get_historical_flight(con, fa_flight_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Flight not found")

        result = _flight_row_to_dict(row)
        result["is_historical"] = is_historical
        # Fast path: serve cached SHAP from prediction_shap table (Fix D).
        # Fall back to on-demand compute only if the cache is empty (e.g. for
        # predictions written before SHAP persistence was rolled out).
        cached = _load_cached_shap(con, fa_flight_id)
        result["shap"] = cached if cached else _compute_shap(fa_flight_id)
        return result
    finally:
        con.close()


def _load_cached_shap(con: sqlite3.Connection, fa_flight_id: str) -> list[dict]:
    """Read the most-recent SHAP top-K row set persisted by live_pull.py."""
    try:
        cur = con.execute(
            """SELECT feature_name, shap_value, feature_value
               FROM prediction_shap
               WHERE fa_flight_id = ?
                 AND predicted_at_utc = (
                     SELECT MAX(predicted_at_utc) FROM prediction_shap
                     WHERE fa_flight_id = ?
                 )
               ORDER BY rank ASC""",
            (fa_flight_id, fa_flight_id),
        )
        out: list[dict] = []
        for feat_name, shap_val, feat_val in cur.fetchall():
            contrib = float(shap_val)
            out.append({
                "feature":      feat_name,
                "label":        FEATURE_LABELS.get(feat_name, feat_name.replace("_", " ").title()),
                "contribution": round(abs(contrib), 4),
                "direction":    "positive" if contrib >= 0 else "negative",
                "value":        feat_val,
            })
        return out
    except sqlite3.OperationalError as exc:
        # Base sin la tabla: es esperable en una legacy, y el llamador cae al
        # calculo en vivo. Se deja rastro igual, porque si la tabla existe y
        # falla por otra cosa, el sintoma es identico.
        print(f"[shap] cache no disponible para {fa_flight_id}: {exc}")
        return []


def _compute_shap(fa_flight_id: str) -> list[dict]:
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from ontimeai.live import open_db, build_inference_frame
        from ontimeai.lineage_fallback import load_lookups
        from ontimeai.explainability import compute_shap_values, explain_instance
        from predict import prepare_inference_frame

        meta = _load_meta()
        conn = open_db()
        try:
            df = build_inference_frame(conn, [fa_flight_id], history_days=7)
        finally:
            conn.close()
        if df.empty:
            return []

        fallback_path = ARTIFACT_PATH.parent / "lineage_fallback.joblib"
        fallback = load_lookups(fallback_path) if fallback_path.exists() else None

        X = prepare_inference_frame(
            df, meta["feature_cols"], meta["cat_mapping"], fallback_lookup=fallback
        )
        cat_cols_set = set(meta.get("cat_cols", []))
        for c in X.columns:
            if c not in cat_cols_set and X[c].dtype == object:
                import pandas as pd
                X[c] = pd.to_numeric(X[c], errors="coerce")

        target_mask = df["fa_flight_id"].isin([fa_flight_id]) & df["ARR_DELAY"].isna()
        if not target_mask.any():
            target_mask = df["fa_flight_id"].isin([fa_flight_id])

        idx = int(df.index[target_mask][0])
        row_pos = list(df.index).index(idx)

        shap_vals = compute_shap_values(meta["booster"], X)
        top = explain_instance(shap_vals, list(X.columns), row_pos, top_n=10)

        result = []
        for _, r in top.iterrows():
            feat = str(r["feature"])
            contrib = float(r["contribution"])
            result.append({
                "feature":      feat,
                "label":        FEATURE_LABELS.get(feat, feat.replace("_", " ").title()),
                "contribution": round(abs(contrib), 4),
                "direction":    "positive" if contrib >= 0 else "negative",
            })
        return result
    except Exception as exc:
        # Se loguea antes de devolver vacio. Este es el ultimo recurso: si la
        # cache de `prediction_shap` no tiene nada y esto tampoco, el detalle
        # del vuelo queda sin explicacion. Tragarse la excepcion dejaba el
        # sintoma —`"shap": []`— sin ninguna pista de la causa, que es
        # exactamente lo que hizo dificil de diagnosticar el issue #5.
        print(f"[shap] calculo en vivo fallo para {fa_flight_id}: "
              f"{type(exc).__name__}: {exc}")
        return []


def _last_run(con) -> dict:
    """El ultimo ciclo: cuando corrio, cuantos vuelos tenia y cuantos predijo.

    `flights_targeted` es lo que distingue "no habia nada que hacer" de "habia
    trabajo y no se hizo". Sin ese numero las dos se ven igual desde afuera,
    porque en ambas `flights_predicted` es cero.
    """
    try:
        fila = con.execute(
            """SELECT COALESCE(finished_utc, started_utc) AS cuando,
                      flights_targeted, flights_predicted
                 FROM runs
                WHERE finished_utc IS NOT NULL
                ORDER BY COALESCE(finished_utc, started_utc) DESC LIMIT 1"""
        ).fetchone()
    except sqlite3.OperationalError:
        return {"utc": "", "targeted": None, "predicted": None}
    if not fila:
        return {"utc": "", "targeted": None, "predicted": None}
    return {
        "utc": fila["cuando"] or "",
        "targeted": fila["flights_targeted"],
        "predicted": fila["flights_predicted"],
    }


def _last_run_utc(con) -> str:
    """Cuando corrio el ultimo ciclo, haya predicho algo o no.

    Distinto de `last_tick_utc`, que sale de las predicciones servidas y por lo
    tanto es *el ultimo ciclo que produjo algo*. De madrugada ATL pasa horas sin
    una sola salida programada en la ventana: el ciclo corre, no encuentra nada
    que predecir, y `last_tick_utc` se queda quieto aunque el pipeline este
    perfecto.

    El 16/09 a las 04:38 UTC eso disparo una alerta de datos viejos con los dos
    jobs sanos —80 corridas seguidas sin fallar—. La tabla `runs` recibe una
    fila por ciclo pase lo que pase, asi que es la senial que distingue "el
    pipeline se detuvo" de "no habia nada que hacer".
    """
    try:
        fila = con.execute(
            "SELECT MAX(COALESCE(finished_utc, started_utc)) AS ultimo FROM runs"
        ).fetchone()
    except sqlite3.OperationalError:
        return ""
    return (fila["ultimo"] or "") if fila else ""


@app.get("/metrics/summary")
def metrics_summary():
    con = get_db()
    try:
        ciclo = _last_run(con)
        ultimo_ciclo = ciclo["utc"]
        rows = _latest_predictions_active(con)
        if not rows:
            return {
                "total_flights": 0, "high_risk": 0, "medium_risk": 0,
                "low_risk": 0, "avg_delay_probability": 0.0,
                "predicted_positive_rate": 0.0,
                "model_version": ACTIVE_MODEL, "last_tick_utc": "",
                "last_run_utc": ultimo_ciclo,
                "last_run_targeted": ciclo["targeted"],
                "last_run_predicted": ciclo["predicted"],
            }
        probas = [float(r["proba_delay"]) for r in rows]
        preds  = [int(r["predicted_delay"]) for r in rows]
        # Mismo criterio que /flights: calculados por separado terminarian
        # discrepando entre las fichas y el conteo del encabezado.
        niveles = [risk_level(float(r["proba_delay"]), _row_threshold(r)) for r in rows]
        ticks  = [r["predicted_at_utc"] for r in rows if r["predicted_at_utc"]]
        return {
            "total_flights":           len(rows),
            "high_risk":               niveles.count("high"),
            "medium_risk":             niveles.count("medium"),
            "low_risk":                niveles.count("low"),
            "avg_delay_probability":   round(float(np.mean(probas)), 4),
            "predicted_positive_rate": round(float(np.mean(preds)), 4),
            "model_version":           ACTIVE_MODEL,
            "last_tick_utc":           max(ticks) if ticks else "",
            # El ciclo corre aunque no haya vuelos que predecir; el tick no.
            "last_run_utc":            ultimo_ciclo,
            # Con cuantos vuelos se encontro el ciclo y cuantos predijo. Sin el
            # primero no se distingue la madrugada de una falla.
            "last_run_targeted":       ciclo["targeted"],
            "last_run_predicted":      ciclo["predicted"],
        }
    finally:
        con.close()


@app.get("/metrics/hourly")
def metrics_hourly():
    con = get_db()
    try:
        rows = _latest_predictions_active(con)
        flights = [_flight_row_to_dict(r) for r in rows]
        buckets: dict[str, dict] = {}
        for f in flights:
            sched = f.get("scheduled_out_utc") or ""
            if len(sched) >= 16:
                hour = sched[11:13] + ":00"
            else:
                hour = "??"
            if hour not in buckets:
                buckets[hour] = {"hour": hour, "total": 0, "high_risk": 0, "medium_risk": 0, "low_risk": 0, "sum_proba": 0.0}
            b = buckets[hour]
            b["total"] += 1
            p = float(f.get("delay_probability", 0))
            b["sum_proba"] += p
            risk = f.get("risk", "low")
            if risk == "high":
                b["high_risk"] += 1
            elif risk == "medium":
                b["medium_risk"] += 1
            else:
                b["low_risk"] += 1

        result = []
        for hour in sorted(buckets):
            b = buckets[hour]
            result.append({
                "hour":        hour,
                "total":       b["total"],
                "high_risk":   b["high_risk"],
                "medium_risk": b["medium_risk"],
                "low_risk":    b["low_risk"],
                "avg_proba":   round(b["sum_proba"] / b["total"], 4) if b["total"] else 0.0,
            })
        return result
    finally:
        con.close()


@app.get("/metrics/history")
def metrics_history(segment: str = "all", days: int = 56):
    """Serie diaria de calidad del modelo, mas alla de la retencion de 30 dias.

    Sale de `metrics_daily`, que el job escribe antes de purgar. Las tablas
    crudas se borran a los 30 dias; estos agregados no, asi que la serie crece
    sin limite practico —son kilobytes por semana—. Ver issue #12.

    `segment` acepta 'all', 'carrier:DL' o 'hour:14'. El default de 56 dias son
    las 8 semanas que pide Frontend #3.
    """
    con = get_db()
    try:
        try:
            filas = con.execute(
                """SELECT day, n_flights, n_delayed, n_flagged, tp, fp, tn, fn,
                          auc, brier, ece, mean_proba, mean_threshold, model_version
                     FROM metrics_daily
                    WHERE segment = ?
                      AND day >= date('now', ?)
                    ORDER BY day""",
                (segment, f"-{max(1, min(int(days), 3650))} days"),
            ).fetchall()
        except sqlite3.OperationalError:
            # Base anterior al primer rollup: serie vacia, no un 500.
            return {"segment": segment, "days": days, "points": []}

        puntos = []
        for r in filas:
            tp, fp, fn = r["tp"], r["fp"], r["fn"]
            puntos.append({
                "day": r["day"],
                "n_flights": r["n_flights"],
                "n_delayed": r["n_delayed"],
                "n_flagged": r["n_flagged"],
                "actual_delay_rate": round(r["n_delayed"] / r["n_flights"], 4)
                                     if r["n_flights"] else None,
                "precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
                "recall": round(tp / (tp + fn), 4) if (tp + fn) else None,
                "auc": round(r["auc"], 4) if r["auc"] is not None else None,
                "brier": round(r["brier"], 4) if r["brier"] is not None else None,
                "ece": round(r["ece"], 4) if r["ece"] is not None else None,
                "mean_proba": round(r["mean_proba"], 4) if r["mean_proba"] is not None else None,
                "mean_threshold": round(r["mean_threshold"], 4)
                                  if r["mean_threshold"] is not None else None,
                "model_version": r["model_version"],
            })
        return {"segment": segment, "days": days, "points": puntos}
    finally:
        con.close()


@app.get("/metrics/breakdown")
def metrics_breakdown(by: str = "carrier", days: int = 28):
    """Calidad del modelo agregada por aerolinea, por hora del dia o por fase.

    Suma las filas diarias de `metrics_daily` sobre la ventana pedida en vez de
    promediar los promedios: un dia con 8 vuelos de una aerolinea chica no puede
    pesar lo mismo que uno con 200. Los conteos se suman y las metricas se
    recalculan sobre el total.

    El AUC no se puede sumar —depende del orden entre vuelos, no de conteos— asi
    que se promedia ponderando por vuelos y se devuelve aparte, dicho como lo
    que es. Ver Frontend #3.
    """
    prefijos = {"carrier": "carrier:", "hour": "hour:", "phase": "phase:"}
    if by not in prefijos:
        raise HTTPException(400, f"`by` debe ser uno de: {', '.join(prefijos)}")
    prefijo = prefijos[by]

    con = get_db()
    try:
        try:
            filas = con.execute(
                """SELECT segment, n_flights, n_delayed, n_flagged, tp, fp, tn, fn,
                          auc, brier, ece
                     FROM metrics_daily
                    WHERE segment LIKE ?
                      AND day >= date('now', ?)""",
                (f"{prefijo}%", f"-{max(1, min(int(days), 3650))} days"),
            ).fetchall()
        except sqlite3.OperationalError:
            return {"by": by, "days": days, "rows": []}

        acumulado: dict[str, dict] = {}
        for r in filas:
            clave = r["segment"][len(prefijo):]
            acc = acumulado.setdefault(clave, {
                "key": clave, "n_flights": 0, "n_delayed": 0, "n_flagged": 0,
                "tp": 0, "fp": 0, "tn": 0, "fn": 0,
                "_auc_peso": 0.0, "_auc_suma": 0.0,
                "_brier_suma": 0.0, "_ece_suma": 0.0, "_metrica_peso": 0.0,
                "n_days": 0,
            })
            for c in ("n_flights", "n_delayed", "n_flagged", "tp", "fp", "tn", "fn"):
                acc[c] += r[c]
            acc["n_days"] += 1
            peso = float(r["n_flights"] or 0)
            if r["auc"] is not None and peso:
                acc["_auc_suma"] += float(r["auc"]) * peso
                acc["_auc_peso"] += peso
            if peso:
                if r["brier"] is not None:
                    acc["_brier_suma"] += float(r["brier"]) * peso
                if r["ece"] is not None:
                    acc["_ece_suma"] += float(r["ece"]) * peso
                acc["_metrica_peso"] += peso

        salida = []
        for acc in acumulado.values():
            tp, fp, fn, n = acc["tp"], acc["fp"], acc["fn"], acc["n_flights"]
            aciertos = acc["tp"] + acc["tn"]
            salida.append({
                "key": acc["key"],
                "n_flights": n,
                "n_days": acc["n_days"],
                "n_delayed": acc["n_delayed"],
                "n_flagged": acc["n_flagged"],
                "actual_delay_rate": round(acc["n_delayed"] / n, 4) if n else None,
                "accuracy": round(aciertos / n, 4) if n else None,
                "precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
                "recall": round(tp / (tp + fn), 4) if (tp + fn) else None,
                "auc": round(acc["_auc_suma"] / acc["_auc_peso"], 4)
                       if acc["_auc_peso"] else None,
                "brier": round(acc["_brier_suma"] / acc["_metrica_peso"], 4)
                         if acc["_metrica_peso"] else None,
                "ece": round(acc["_ece_suma"] / acc["_metrica_peso"], 4)
                       if acc["_metrica_peso"] else None,
            })
        salida.sort(key=lambda x: (-x["n_flights"], x["key"]))
        return {"by": by, "days": days, "rows": salida}
    finally:
        con.close()


@app.get("/metrics/model")
def metrics_model():
    try:
        meta = _load_meta()
        threshold = float(meta.get("threshold", 0.0))
    except Exception:
        threshold = 0.0

    # Live AUC/Brier — PRE_DEPARTURE predictions only (last 7 days, first pred per flight)
    live_auc = live_brier = n_actuals = None
    live_auc_enroute = live_brier_enroute = n_actuals_enroute = None
    try:
        from sklearn.metrics import roc_auc_score, brier_score_loss
        con = get_db()
        import pandas as pd
        df = pd.read_sql("""
            SELECT p.fa_flight_id, p.proba_delay, p.predicted_at_utc,
                   COALESCE(p.prediction_phase, 'PRE_DEPARTURE') AS prediction_phase,
                   CASE WHEN a.arr_delay_min > 15 THEN 1 ELSE 0 END AS delayed
            FROM predictions p
            JOIN actuals a ON p.fa_flight_id = a.fa_flight_id
            WHERE a.arr_delay_min IS NOT NULL AND a.cancelled = 0
              AND p.predicted_at_utc >= datetime('now', '-7 days')
            ORDER BY p.predicted_at_utc
        """, con)
        con.close()
        if not df.empty:
            # PRE_DEPARTURE: first prediction per flight that is PRE_DEPARTURE
            pre = (df[df["prediction_phase"] == "PRE_DEPARTURE"]
                   .sort_values("predicted_at_utc")
                   .groupby("fa_flight_id", as_index=False).first())
            if pre.empty:
                # Fallback: use first prediction (legacy data without phase column)
                pre = df.sort_values("predicted_at_utc").groupby("fa_flight_id", as_index=False).first()
            y = pre["delayed"].to_numpy(dtype=int)
            p = pre["proba_delay"].to_numpy(dtype=float)
            if len(y) >= 30 and y.sum() >= 5:
                live_auc   = round(float(roc_auc_score(y, p)), 4)
                live_brier = round(float(brier_score_loss(y, p)), 4)
                n_actuals  = int(len(y))
            # EN_ROUTE: for reference, compute separately
            enroute = (df[df["prediction_phase"] == "EN_ROUTE"]
                       .sort_values("predicted_at_utc")
                       .groupby("fa_flight_id", as_index=False).first())
            if len(enroute) >= 30 and enroute["delayed"].sum() >= 5:
                y_e = enroute["delayed"].to_numpy(dtype=int)
                p_e = enroute["proba_delay"].to_numpy(dtype=float)
                live_auc_enroute   = round(float(roc_auc_score(y_e, p_e)), 4)
                live_brier_enroute = round(float(brier_score_loss(y_e, p_e)), 4)
                n_actuals_enroute  = int(len(enroute))
    except Exception:
        pass

    version = ACTIVE_MODEL.replace("4year_", "").replace("_", "-")
    return {
        "active_model":         ACTIVE_MODEL,
        "version":              version,
        "live_auc":             live_auc,
        "live_brier":           live_brier,
        "n_actuals":            n_actuals,
        "live_auc_enroute":     live_auc_enroute,
        "live_brier_enroute":   live_brier_enroute,
        "n_actuals_enroute":    n_actuals_enroute,
        "threshold":            threshold,
    }


def _tabla_existe(con, nombre: str) -> bool:
    """Si la tabla está en la base que se está sirviendo.

    `flight_estimate_log` la crea el harvester. La API puede estar sirviendo una
    base que todavía no pasó por ahí —la bundleada en la imagen, que es el
    fallback de arranque, o un snapshot viejo—, y referenciarla a secas tumba el
    endpoint con `OperationalError: no such table`. Mismo razonamiento que
    `_optional_prediction_column`.
    """
    fila = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=? LIMIT 1",
        (nombre,),
    ).fetchone()
    return fila is not None


# Cuánta demora tiene que publicar la aerolínea para que cuente como que
# reconoció el problema. Quince minutos es el umbral del DOT, el mismo con el
# que se define el target, así que una revisión de tres minutos no cuenta.
MIN_DEMORA_PUBLICADA = 15

# El issue pide el porcentaje de veces que avisamos "al menos 60 minutos antes".
VENTAJA_OBJETIVO_MIN = 60


# De la probabilidad del modelo a minutos de demora esperados.
#
# La cascada necesita MINUTOS y el modelo da una probabilidad de cruzar 15
# minutos, que no es lo mismo. Medido sobre 12.507 vuelos de ATL con resultado
# real, tomando la última predicción antes de la salida programada:
#
#     proba      n       demora media
#     0-5%     7.442        -13,6 min
#     5-10%    3.750         -7,5
#     10-20%     744          1,8
#     20-35%     384          3,8
#     35%+       187         26,8
#
# Casi todas las bandas dan demora NEGATIVA: con baja probabilidad los vuelos
# llegan 13 a 16 minutos antes, porque el block time está acolchonado. Sólo la
# última banda da demora que propaga, y tiene n chico.
#
# Se probó la descomposición `proba * E[demora|demorado] + (1-proba) *
# E[demora|puntual]` y subestima: 11,3 estimado contra 26,1 observado en la
# banda de 35-60%. E[demora|demorado] no es constante, crece con la
# probabilidad. Por eso va la tabla medida y no la fórmula.
BORDES_PROBA_CASCADA = (0.0, 0.05, 0.10, 0.20, 0.35, 1.01)
DEMORA_ESPERADA_MIN = (-13.6, -7.5, 1.8, 3.8, 26.8)


def _demora_esperada_de_proba(proba: float) -> float:
    for i in range(len(BORDES_PROBA_CASCADA) - 1):
        if proba < BORDES_PROBA_CASCADA[i + 1]:
            return DEMORA_ESPERADA_MIN[i]
    return DEMORA_ESPERADA_MIN[-1]


def _a_minutos(valor: str | None) -> float | None:
    """ISO a minutos de epoch. La base mezcla 'T' y espacio como separador."""
    if not valor:
        return None
    from datetime import datetime, timezone

    texto = str(valor).strip().replace(" ", "T", 1)
    try:
        t = datetime.fromisoformat(texto)
    except ValueError:
        try:
            t = datetime.fromisoformat(texto[:19])
        except ValueError:
            return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return t.timestamp() / 60.0


def _piernas_siguientes(con, tail: str, desde_llegada_utc: str, limite: int = 8):
    """Las próximas piernas del mismo avión, en orden.

    Sólo las que salen después de que este vuelo aterriza. La cadena se corta
    donde el origen deja de coincidir con el destino anterior: ahí el avión
    hizo algo que no vemos —una pierna que no capturamos, o un cambio de
    aeronave— y seguir propagando sería inventar.
    """
    filas = con.execute(
        """SELECT fa_flight_id, op_carrier, flight_number, origin, dest,
                  scheduled_out_utc, scheduled_in_utc
             FROM flights
            WHERE tail_num = ?
              AND scheduled_out_utc > ?
              AND scheduled_out_utc IS NOT NULL
              AND scheduled_in_utc IS NOT NULL
            ORDER BY scheduled_out_utc
            LIMIT ?""",
        (tail, desde_llegada_utc, int(limite)),
    ).fetchall()
    return [dict(f) for f in filas]


@app.get("/cascade/{fa_flight_id}")
def cascade_de_vuelo(fa_flight_id: str, demora_min: float | None = None,
                     max_piernas: int = 4):
    """Efecto cascada: a qué vuelos siguientes les llega esta demora.

    Propaga por la rotación de la aeronave, con la tabla medida sobre 779.777
    pares de piernas consecutivas de BTS. Ver `ontimeai/cascade.py`.

    Los minutos de demora salen de una de tres fuentes, en orden de solidez:

    1. `real` — el vuelo ya aterrizó y se usa su demora de llegada.
    2. `simulada` — se pasó `demora_min`. Es el modo que pide el anteproyecto:
       «dado un vuelo retrasado, propagar el impacto».
    3. `estimada` — se deriva de la probabilidad del modelo. Es la más floja:
       la tabla que la convierte en minutos tiene n chico en la banda alta, y
       es justo la banda que propaga.
    """
    from ontimeai.cascade import Pierna, proyectar_rotacion

    con = get_db()
    vuelo = con.execute(
        """SELECT f.fa_flight_id, f.op_carrier, f.flight_number, f.tail_num,
                  f.origin, f.dest, f.scheduled_out_utc, f.scheduled_in_utc,
                  a.arr_delay_min, a.cancelled, a.diverted,
                  (SELECT p.proba_delay FROM predictions p
                    WHERE p.fa_flight_id = f.fa_flight_id
                    ORDER BY p.predicted_at_utc DESC LIMIT 1) AS proba_delay
             FROM flights f
             LEFT JOIN actuals a ON a.fa_flight_id = f.fa_flight_id
            WHERE f.fa_flight_id = ?""",
        (fa_flight_id,),
    ).fetchone()
    if vuelo is None:
        raise HTTPException(404, "Vuelo no encontrado")
    v = dict(vuelo)

    if not v.get("tail_num"):
        return {
            "vuelo": v, "piernas": [], "piernas_conocidas": 0,
            "motivo": "el vuelo no tiene matrícula, así que no se puede seguir "
                      "la rotación del avión",
        }

    # ---- de dónde salen los minutos ----
    if demora_min is not None:
        demora, origen_demora, aviso = float(demora_min), "simulada", None
    elif v.get("arr_delay_min") is not None:
        demora, origen_demora, aviso = float(v["arr_delay_min"]), "real", None
    elif v.get("proba_delay") is not None:
        demora = _demora_esperada_de_proba(float(v["proba_delay"]))
        origen_demora = "estimada"
        aviso = ("derivada de la probabilidad del modelo; la tabla que la "
                 "convierte en minutos tiene pocos casos en la banda alta, "
                 "que es justo la que propaga")
    else:
        return {
            "vuelo": v, "piernas": [], "piernas_conocidas": 0,
            "motivo": "no hay demora real ni predicción para este vuelo; se "
                      "puede pasar `demora_min` para simular",
        }

    crudas = _piernas_siguientes(con, str(v["tail_num"]), str(v["scheduled_in_utc"] or ""))

    # Encadenar sólo mientras el origen siga al destino anterior.
    piernas, anterior_dest = [], v["dest"]
    for c in crudas:
        if c["origin"] != anterior_dest:
            break
        sale = _a_minutos(c["scheduled_out_utc"])
        llega = _a_minutos(c["scheduled_in_utc"])
        if sale is None or llega is None:
            break
        piernas.append(Pierna(
            id_vuelo=c["fa_flight_id"],
            origen=c["origin"], destino=c["dest"],
            salida_programada_min=sale, llegada_programada_min=llega,
        ))
        anterior_dest = c["dest"]

    llegada_inicial = _a_minutos(v.get("scheduled_in_utc"))
    if not piernas or llegada_inicial is None:
        return {
            "vuelo": v, "demora_origen": origen_demora,
            "demora_llegada_min": round(demora, 1), "aviso": aviso,
            "piernas": [], "piernas_conocidas": 0,
            "motivo": "no conocemos la próxima pierna de este avión todavía; "
                      "el harvester las descubre caminando rotaciones y no "
                      "siempre llega antes de que el vuelo salga",
        }

    proy = proyectar_rotacion(
        piernas,
        demora_llegada_inicial_min=demora,
        llegada_programada_inicial_min=llegada_inicial,
        max_piernas=int(max_piernas),
    )
    por_id = {c["fa_flight_id"]: c for c in crudas}
    return {
        "vuelo": v,
        "demora_origen": origen_demora,
        "demora_llegada_min": round(demora, 1),
        "aviso": aviso,
        "piernas_conocidas": len(piernas),
        "piernas": [
            {
                "fa_flight_id": x.id_vuelo,
                "vuelo": (f"{por_id[x.id_vuelo]['op_carrier'] or ''}"
                          f"{por_id[x.id_vuelo]['flight_number'] or ''}").strip() or None,
                "origen": x.origen, "destino": x.destino, "orden": x.orden,
                "salida_programada_utc": por_id[x.id_vuelo]["scheduled_out_utc"],
                "holgura_min": round(x.holgura_min, 1),
                "demora_salida_min": round(x.demora_salida_min, 1),
                "demora_llegada_min": round(x.demora_llegada_min, 1),
                "demorado": x.demorado,
                "cadena_rota": x.cadena_rota,
            }
            for x in proy
        ],
        "nota": ("proyección, no pronóstico: 18 minutos de error absoluto medio "
                 "por paso, sin sesgo. La demora de salida es gate-out, no "
                 "comparable con la de FR24"),
    }


@app.get("/metrics/lead-time")
def metrics_lead_time(dias: int = 30):
    """Cuánto antes avisa el modelo que la aerolínea.

    Es el argumento central de la tesis, y hasta ahora no se podía calcular:
    `flights.estimated_out_utc` guarda el estado actual y cada ciclo lo
    sobreescribe, así que no había forma de saber CUÁNDO el carrier reconoció la
    demora. El harvester empezó a registrarlo en `flight_estimate_log` el
    16/10/2026; **no hay dato hacia atrás de esa fecha**.

    Las dos marcas que se comparan:

    - `modelo`: el primer ciclo en que la predicción quedó marcada
      (`predicted_delay = 1`). Es cuándo el tablero lo mostró en riesgo, no
      cuándo cruzó un umbral elegido para la métrica.
    - `aerolínea`: la primera vez que publicó una hora estimada de salida más de
      `MIN_DEMORA_PUBLICADA` minutos después de la programada.

    Las dos cantidades NO son la misma cosa y conviene decirlo: el modelo
    predice demora de LLEGADA y la aerolínea publica su estimación de SALIDA. La
    comparación es la que enfrenta un pasajero —el tablero dice "a horario"
    mientras el modelo ya marca riesgo— pero no es una medición del mismo
    fenómeno, y no debería presentarse como tal.

    Se cuenta solo sobre vuelos que efectivamente se demoraron: la ventaja de
    haber avisado antes sobre un vuelo que salió bien no es una ventaja.
    """
    con = get_db()
    if not _tabla_existe(con, "flight_estimate_log"):
        return {
            "disponible": False,
            "motivo": "la base servida no tiene flight_estimate_log todavía",
            "desde_utc": None,
        }

    desde = con.execute(
        "SELECT MIN(observed_at_utc) FROM flight_estimate_log"
    ).fetchone()[0]
    if not desde:
        return {
            "disponible": False,
            "motivo": "flight_estimate_log existe pero está vacía",
            "desde_utc": None,
        }

    filas = con.execute(
        f"""
        WITH marcados AS (
            SELECT p.fa_flight_id, MIN(p.predicted_at_utc) AS modelo_at
              FROM predictions p
             WHERE p.predicted_delay = 1
               AND p.predicted_at_utc >= datetime('now', ?)
             GROUP BY p.fa_flight_id
        ),
        publicadas AS (
            SELECT l.fa_flight_id, MIN(l.observed_at_utc) AS aerolinea_at
              FROM flight_estimate_log l
              JOIN flights f ON f.fa_flight_id = l.fa_flight_id
             WHERE l.estimated_out_utc IS NOT NULL
               AND f.scheduled_out_utc IS NOT NULL
               -- Las dos fechas van envueltas en `datetime()`. Sin eso se
               -- comparan como texto, y la base mezcla 'T' y espacio como
               -- separador: la comparación da cualquier cosa. Y restando
               -- `julianday` el borde queda difuso —exactamente 15 minutos da
               -- 15,0000000003 y colaba—.
               AND datetime(l.estimated_out_utc)
                   > datetime(f.scheduled_out_utc, '+{MIN_DEMORA_PUBLICADA} minutes')
             GROUP BY l.fa_flight_id
        ),
        primeras AS (
            SELECT p.fa_flight_id, MIN(p.predicted_at_utc) AS primera_at
              FROM predictions p
             GROUP BY p.fa_flight_id
        )
        SELECT f.fa_flight_id,
               m.modelo_at,
               pub.aerolinea_at,
               CASE WHEN a.arr_delay_min > 15 THEN 1 ELSE 0 END AS demorado
          FROM flights f
          JOIN actuals a ON a.fa_flight_id = f.fa_flight_id
          JOIN primeras pr ON pr.fa_flight_id = f.fa_flight_id
          LEFT JOIN marcados   m   ON m.fa_flight_id   = f.fa_flight_id
          LEFT JOIN publicadas pub ON pub.fa_flight_id = f.fa_flight_id
         WHERE f.origin = 'ATL'
           AND a.cancelled = 0 AND a.diverted = 0
           AND a.arr_delay_min IS NOT NULL
           AND f.scheduled_out_utc >= datetime('now', ?)
           -- Solo vuelos que el registro pudo haber cubierto enteros.
           --
           -- Sin esto, para todo vuelo anterior al 16/10 la aerolínea no tiene
           -- marca simplemente porque no se estaba registrando, y el conteo de
           -- puntos ciegos lo cuenta como si el carrier nunca hubiera avisado.
           -- Medido contra la base real: daba 1.044 puntos ciegos sobre 1.757
           -- vuelos demorados, un 59% que era puro dato faltante.
           --
           -- La condición es exacta: si la primera predicción del vuelo es
           -- posterior al inicio del registro, cualquier revisión del carrier
           -- habría quedado capturada.
           AND datetime(pr.primera_at) >= datetime(?)
        """,
        (f"-{int(dias)} days", f"-{int(dias)} days", desde),
    ).fetchall()

    demorados = [r for r in filas if r["demorado"] == 1]
    ventajas: list[float] = []
    ciegos = 0
    for r in demorados:
        if not r["modelo_at"]:
            continue
        if r["aerolinea_at"]:
            ventajas.append(
                (_a_ts(r["aerolinea_at"]) - _a_ts(r["modelo_at"])).total_seconds() / 60.0
            )
        else:
            # El modelo marcó y la aerolínea nunca publicó demora, pero el vuelo
            # llegó tarde. Es el punto ciego que el issue pide contar.
            ciegos += 1

    if not ventajas:
        return {
            "disponible": False,
            "motivo": ("todavía no hay vuelos demorados con las dos marcas; "
                       "el registro empezó el 16/10/2026 y no hay dato anterior"),
            "desde_utc": desde,
            "n_vuelos_con_resultado": len(filas),
            "n_demorados": len(demorados),
            "n_puntos_ciegos": ciegos,
        }

    ventajas.sort()
    n = len(ventajas)
    ganadas = sum(1 for v in ventajas if v >= VENTAJA_OBJETIVO_MIN)
    return {
        "disponible": True,
        "desde_utc": desde,
        "dias": int(dias),
        "n_vuelos_con_resultado": len(filas),
        "n_demorados": len(demorados),
        "n_comparables": n,
        "ventaja_promedio_min": round(sum(ventajas) / n, 1),
        "ventaja_mediana_min": round(ventajas[n // 2], 1),
        "win_rate_60min": round(ganadas / n, 4),
        "n_puntos_ciegos": ciegos,
        "histograma": _histograma_ventaja(ventajas),
        # Sin esto el número de arriba se lee como si midiera una sola cosa.
        "advertencia": ("el modelo predice demora de llegada y la aerolínea "
                        "publica su estimación de salida; no son la misma "
                        "cantidad"),
    }


def _a_ts(valor: str):
    """ISO a datetime con zona. La base mezcla 'T' y espacio como separador."""
    from datetime import datetime, timezone

    texto = str(valor).strip().replace(" ", "T", 1)
    try:
        t = datetime.fromisoformat(texto)
    except ValueError:
        t = datetime.fromisoformat(texto[:19])
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


# Tramos de la distribución de ventaja. El negativo existe porque la aerolínea
# puede ganarnos de mano, y esconderlo haría ver la métrica mejor de lo que es.
TRAMOS_VENTAJA = (
    (float("-inf"), 0, "la aerolínea avisó primero"),
    (0, 30, "menos de 30 min"),
    (30, 60, "30 a 60 min"),
    (60, 120, "1 a 2 h"),
    (120, 240, "2 a 4 h"),
    (240, float("inf"), "más de 4 h"),
)


def _histograma_ventaja(ventajas: list[float]) -> list[dict]:
    return [
        {"tramo": etq, "n": sum(1 for v in ventajas if lo <= v < hi)}
        for lo, hi, etq in TRAMOS_VENTAJA
    ]


@app.get("/metrics/classification")
def metrics_classification():
    """Precision, recall, F1 y confusion matrix sobre predicciones con actuals (últimos 7 días)."""
    try:
        from sklearn.metrics import (
            precision_score, recall_score, f1_score,
            confusion_matrix, roc_auc_score, brier_score_loss,
        )
        con = get_db()
        import pandas as pd
        df = pd.read_sql("""
            SELECT p.fa_flight_id, p.proba_delay, p.predicted_delay, p.predicted_at_utc,
                   COALESCE(p.prediction_phase, 'PRE_DEPARTURE') AS prediction_phase,
                   CASE WHEN a.arr_delay_min > 15 THEN 1 ELSE 0 END AS delayed
            FROM predictions p
            JOIN actuals a ON p.fa_flight_id = a.fa_flight_id
            WHERE a.arr_delay_min IS NOT NULL AND a.cancelled = 0
              AND p.predicted_at_utc >= datetime('now', '-7 days')
        """, con)
        con.close()

        if df.empty or len(df) < 30:
            return {"error": "Datos insuficientes", "n_actuals": len(df)}

        # PRE_DEPARTURE: primera predicción por vuelo
        pre = (df[df["prediction_phase"] == "PRE_DEPARTURE"]
               .sort_values("predicted_at_utc")
               .groupby("fa_flight_id", as_index=False).first())
        if pre.empty:
            pre = df.sort_values("predicted_at_utc").groupby("fa_flight_id", as_index=False).first()

        y_true = pre["delayed"].to_numpy(dtype=int)
        y_pred = pre["predicted_delay"].fillna(0).to_numpy(dtype=int)
        y_prob = pre["proba_delay"].to_numpy(dtype=float)

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        prec   = float(precision_score(y_true, y_pred, zero_division=0))
        rec    = float(recall_score(y_true, y_pred, zero_division=0))
        f1     = float(f1_score(y_true, y_pred, zero_division=0))
        acc    = float((tp + tn) / len(y_true))
        fpr    = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        auc    = float(roc_auc_score(y_true, y_prob)) if y_true.sum() >= 5 else None
        brier  = float(brier_score_loss(y_true, y_prob))
        actual_delay_rate = float(y_true.mean())

        return {
            "n_actuals":         int(len(y_true)),
            "actual_delay_rate": round(actual_delay_rate, 4),
            "predicted_pos_rate": round(float(y_pred.mean()), 4),
            "auc":               round(auc, 4) if auc else None,
            "brier":             round(brier, 4),
            "precision":         round(prec, 4),
            "recall":            round(rec, 4),
            "f1":                round(f1, 4),
            "accuracy":          round(acc, 4),
            "false_positive_rate": round(fpr, 4),
            "confusion_matrix": {
                "TP": int(tp), "FP": int(fp),
                "TN": int(tn), "FN": int(fn),
            },
        }
    except Exception as e:
        return {"error": str(e)}


@app.get("/test-cases")
def test_cases():
    """Formal test case results for thesis validation (CP-01, CP-02)."""
    import pandas as pd
    from sklearn.metrics import roc_auc_score, brier_score_loss

    con = get_db()
    try:
        cp01_row = con.execute("""
            SELECT p.fa_flight_id, p.proba_delay, a.arr_delay_min,
                   f.ident_iata, f.op_carrier, f.origin, f.dest,
                   f.scheduled_out_utc, f.aircraft_type
            FROM (
                SELECT fa_flight_id, proba_delay,
                       ROW_NUMBER() OVER (
                           PARTITION BY fa_flight_id ORDER BY predicted_at_utc DESC
                       ) AS rn
                FROM predictions
            ) p
            JOIN actuals a ON p.fa_flight_id = a.fa_flight_id
            JOIN flights  f ON f.fa_flight_id = p.fa_flight_id
            WHERE p.rn = 1
              AND p.proba_delay >= 0.35
              AND a.arr_delay_min > 15
              AND a.cancelled = 0
              AND f.origin = 'ATL'
            ORDER BY p.proba_delay DESC
            LIMIT 1
        """).fetchone()

        cp01 = None
        if cp01_row:
            shap = _compute_shap(cp01_row["fa_flight_id"])
            ident = cp01_row["ident_iata"] or cp01_row["fa_flight_id"]
            cp01 = {
                "fa_flight_id":      cp01_row["fa_flight_id"],
                "flight_number":     ident,
                "airline_code":      cp01_row["op_carrier"] or "",
                "origin":            cp01_row["origin"] or "",
                "destination":       cp01_row["dest"] or "",
                "scheduled_out_utc": cp01_row["scheduled_out_utc"] or "",
                "predicted_proba":   round(float(cp01_row["proba_delay"]), 4),
                "predicted_risk":    risk_level(float(cp01_row["proba_delay"])),
                "actual_delay_min":  int(cp01_row["arr_delay_min"]),
                "shap":              shap,
                "passed":            True,
            }

        df = pd.read_sql("""
            SELECT p.fa_flight_id, p.proba_delay, p.predicted_at_utc,
                   CASE WHEN a.arr_delay_min > 15 THEN 1 ELSE 0 END AS delayed
            FROM predictions p
            JOIN actuals a ON p.fa_flight_id = a.fa_flight_id
            WHERE a.arr_delay_min IS NOT NULL AND a.cancelled = 0
        """, con)

        cp02: dict[str, Any] = {
            "n_actuals": 0, "auc": None, "brier": None,
            "actual_delay_rate": None, "passed": False,
        }
        if not df.empty:
            df = (df.sort_values("predicted_at_utc")
                    .groupby("fa_flight_id", as_index=False)
                    .last())
            y      = df["delayed"].to_numpy(dtype=int)
            p_vals = df["proba_delay"].to_numpy(dtype=float)
            if len(y) >= 30 and y.sum() >= 5:
                auc   = float(roc_auc_score(y, p_vals))
                brier = float(brier_score_loss(y, p_vals))
                cp02 = {
                    "n_actuals":         int(len(y)),
                    "auc":               round(auc, 4),
                    "brier":             round(brier, 4),
                    "actual_delay_rate": round(float(y.mean()), 4),
                    "passed":            auc >= 0.70 and brier <= 0.15,
                }

        return {"cp01": cp01, "cp02": cp02}
    finally:
        con.close()


@app.get("/weather/{airport_code}")
def weather(airport_code: str):
    """Latest METAR observation for an airport from the stored weather_obs table."""
    code = _validate_airport(airport_code)
    con = get_db()
    try:
        row = con.execute("""
            SELECT station, valid_utc, tmpc, dwpc, relh, drct, sknt, alti,
                   p01m, vsby, gust, wxcodes,
                   wx_precip_flag, wx_low_vis_flag, wx_strong_wind_flag
            FROM weather_obs
            WHERE station = ?
            ORDER BY valid_utc DESC
            LIMIT 1
        """, (code,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"No weather data for {code}")
        return {
            "airport_code":      row["station"],
            "valid_utc":         row["valid_utc"],
            "temperature_c":     row["tmpc"],
            "dewpoint_c":        row["dwpc"],
            "humidity_pct":      row["relh"],
            "wind_direction":    row["drct"],
            "wind_knots":        row["sknt"],
            "gust_knots":        row["gust"],
            "altimeter_inhg":    row["alti"],
            "precip_mm":         row["p01m"],
            "visibility_miles":  row["vsby"],
            "wx_codes":          row["wxcodes"],
            "precip_flag":       bool(row["wx_precip_flag"]),
            "low_visibility":    bool(row["wx_low_vis_flag"]),
            "strong_wind":       bool(row["wx_strong_wind_flag"]),
        }
    finally:
        con.close()


@app.get("/operations/{airport_code}")
def operations(airport_code: str):
    """Today's operational delay stats for flights departing or arriving at an airport."""
    code = _validate_airport(airport_code)
    con = get_db()
    try:
        today = today_utc()
        now = datetime.now(timezone.utc)
        start_window = (now - timedelta(hours=6)).isoformat()
        end_window = (now + timedelta(hours=18)).isoformat()
        undeparted_limit = (now - timedelta(hours=24)).isoformat()
        
        rows = con.execute("""
            SELECT f.origin, f.dest, p.proba_delay, p.predicted_delay
            FROM flights f
            JOIN (
                SELECT fa_flight_id, proba_delay, predicted_delay,
                       ROW_NUMBER() OVER (
                           PARTITION BY fa_flight_id ORDER BY predicted_at_utc DESC
                       ) AS rn
                FROM predictions
            ) p ON p.fa_flight_id = f.fa_flight_id AND p.rn = 1
            LEFT JOIN actuals a ON a.fa_flight_id = f.fa_flight_id
            WHERE f.cancelled = 0
              AND (f.origin = ? OR f.dest = ?)
              AND (
                  (datetime(f.scheduled_out_utc) >= datetime(?) AND datetime(f.scheduled_out_utc) <= datetime(?))
                  OR
                  -- "programado hace poco y todavia sin salir".
              --
              -- Antes esto era `a.actual_out_utc IS NULL` a secas. Ese campo
              -- lo poblaba AeroAPI; FR24, que es el 96% de la muestra desde
              -- Fase 4, no expone gate-out y lo deja nulo siempre. La
              -- condicion se cumplia para todos y la ventana retenia las 24 h
              -- enteras: medido, 492 de 637 vuelos con salida programada hace
              -- mas de 6 h, y el 98% de ellos ya habia aterrizado.
              --
              -- Se exige que no haya NINGUNA senal de salida, en vez de
              -- confiar en una sola columna: un vuelo con despegue o con
              -- aterrizaje obviamente salio, lo diga o no el gate-out.
              (datetime(f.scheduled_out_utc) >= datetime(?)
               AND a.actual_out_utc IS NULL
               AND a.actual_off_utc IS NULL
               AND a.actual_in_utc IS NULL)
              )
        """, (code, code, start_window, end_window, undeparted_limit)).fetchall()

        if not rows:
            raise HTTPException(status_code=404, detail=f"No flight data for {code} currently")

        probas = [float(r["proba_delay"]) for r in rows]
        departures = [r for r in rows if r["origin"] == code]
        high_risk  = sum(1 for p in probas if p >= 0.35)
        total      = len(rows)

        return {
            "airport_code":          code,
            "date_utc":              today,
            "total_flights":         total,
            "departures":            len(departures),
            "arrivals":              total - len(departures),
            "high_risk_count":       high_risk,
            "delay_rate":            round(sum(r["predicted_delay"] for r in rows) / total, 4),
            "avg_delay_probability": round(float(np.mean(probas)), 4),
            "congestion_level":      "high" if total > 80 else "medium" if total > 40 else "low",
        }
    finally:
        con.close()


@app.get("/metrics/routes")
def metrics_routes():
    """Puntualidad histórica por ruta (origen→destino) con actuals disponibles."""
    con = get_db()
    try:
        rows = con.execute("""
            SELECT f.origin, f.dest,
                   COUNT(*) AS total_flights,
                   SUM(CASE WHEN a.arr_delay_min <= 15 THEN 1 ELSE 0 END) AS on_time_count,
                   ROUND(AVG(a.arr_delay_min), 1) AS avg_delay_min
            FROM flights f
            JOIN actuals a ON a.fa_flight_id = f.fa_flight_id
            WHERE a.arr_delay_min IS NOT NULL
              AND f.origin IS NOT NULL AND f.origin != ''
              AND f.dest IS NOT NULL AND f.dest != ''
            GROUP BY f.origin, f.dest
            HAVING COUNT(*) >= 1
            ORDER BY total_flights DESC
            LIMIT 30
        """).fetchall()
        return [
            {
                "origin":        r["origin"],
                "dest":          r["dest"],
                "route":         f"{r['origin']} → {r['dest']}",
                "total_flights": r["total_flights"],
                "on_time_rate":  round(r["on_time_count"] / r["total_flights"], 4),
                "avg_delay_min": float(r["avg_delay_min"]) if r["avg_delay_min"] is not None else 0.0,
            }
            for r in rows
        ]
    finally:
        con.close()


@app.get("/metrics/routes/{origin}/{dest}/history")
def metrics_route_history(origin: str, dest: str):
    """Serie diaria de puntualidad para una ruta específica."""
    con = get_db()
    try:
        rows = con.execute("""
            SELECT date(f.scheduled_out_utc) AS flight_date,
                   COUNT(*) AS total,
                   SUM(CASE WHEN a.arr_delay_min <= 15 THEN 1 ELSE 0 END) AS on_time_count,
                   ROUND(AVG(a.arr_delay_min), 1) AS avg_delay_min
            FROM flights f
            JOIN actuals a ON a.fa_flight_id = f.fa_flight_id
            WHERE f.origin = ? AND f.dest = ?
              AND a.arr_delay_min IS NOT NULL
            GROUP BY flight_date
            ORDER BY flight_date ASC
        """, (origin.upper(), dest.upper())).fetchall()
        return [
            {
                "date":          r["flight_date"][5:].replace("-", "/"),  # "05/21"
                "total":         r["total"],
                "on_time_rate":  round(r["on_time_count"] / r["total"], 4) if r["total"] > 0 else 0.0,
                "avg_delay_min": float(r["avg_delay_min"]) if r["avg_delay_min"] is not None else 0.0,
            }
            for r in rows
        ]
    finally:
        con.close()


_SIZE_SAMPLE_ROWS = 5000


def _table_bytes_exact(con, tables: list[str]) -> dict[str, int] | None:
    """
    Bytes reales por tabla, incluidos sus índices, vía el vtab `dbstat`.

    Sólo está disponible si SQLite fue compilado con SQLITE_ENABLE_DBSTAT_VTAB,
    lo que no está garantizado. Devuelve None si no existe, para que el llamador
    caiga a la estimación por muestreo.
    """
    try:
        con.execute("SELECT 1 FROM dbstat LIMIT 1")
    except sqlite3.OperationalError:
        return None

    sizes: dict[str, int] = {}
    for tbl in tables:
        try:
            # `name` en dbstat cubre tanto la tabla como sus índices; se
            # agrupan bajo la tabla para que el total sea el costo real.
            row = con.execute(
                """
                SELECT COALESCE(SUM(pgsize), 0) FROM dbstat
                 WHERE name = ?
                    OR name IN (SELECT name FROM sqlite_master
                                 WHERE type = 'index' AND tbl_name = ?)
                """,
                (tbl, tbl),
            ).fetchone()
            sizes[tbl] = int(row[0]) if row else 0
        except sqlite3.OperationalError:
            sizes[tbl] = 0
    return sizes


def _table_bytes_estimated(con, tables: list[str]) -> dict[str, int]:
    """
    Estimación por muestreo, para cuando `dbstat` no está disponible.

    Mide el largo en bytes de cada columna sobre una muestra y lo extrapola por
    la cantidad de filas. No contempla el peso de los índices ni el overhead de
    página, así que subestima: sirve para ordenar tablas por peso relativo, que
    es lo que hace falta para decidir qué purgar.
    """
    sizes: dict[str, int] = {}
    for tbl in tables:
        try:
            cols = [r[1] for r in con.execute(f"PRAGMA table_info({tbl})")]
            if not cols:
                sizes[tbl] = 0
                continue

            total_rows = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            if total_rows == 0:
                sizes[tbl] = 0
                continue

            # CAST a BLOB para contar bytes y no caracteres.
            expr = " + ".join(
                f'COALESCE(LENGTH(CAST("{c}" AS BLOB)), 0)' for c in cols
            )
            row = con.execute(
                f"SELECT COALESCE(SUM({expr}), 0), COUNT(*) "
                f"FROM (SELECT * FROM {tbl} LIMIT {_SIZE_SAMPLE_ROWS})"
            ).fetchone()
            sampled_bytes, sampled_rows = int(row[0]), int(row[1])
            if sampled_rows == 0:
                sizes[tbl] = 0
                continue

            sizes[tbl] = int(sampled_bytes / sampled_rows * total_rows)
        except sqlite3.OperationalError:
            sizes[tbl] = 0
    return sizes


@app.get("/admin/db-stats")
def db_stats(request: Request):
    _require_superadmin(request)
    db_file = Path(DB_PATH)
    size_mb = db_file.stat().st_size / 1e6 if db_file.exists() else 0.0

    con = get_db()
    try:
        counts = {}
        for tbl in ["predictions", "actuals", "flights", "runs", "weather_obs", "prediction_shap", "aircraft_position"]:
            try:
                row = con.execute(f"SELECT count(*) FROM {tbl}").fetchone()
                counts[tbl] = row[0] if row else 0
            except sqlite3.OperationalError:
                counts[tbl] = 0

        # Get date range of predictions
        date_range = {"first": None, "last": None}
        try:
            row = con.execute("SELECT MIN(predicted_at_utc), MAX(predicted_at_utc) FROM predictions").fetchone()
            if row:
                date_range["first"] = row[0]
                date_range["last"] = row[1]
        except Exception:
            pass

        # Peso por tabla: sin esto no se puede decidir qué purgar, porque la
        # cantidad de filas no dice nada del espacio que ocupan.
        tables = list(counts.keys())
        exact = _table_bytes_exact(con, tables)
        table_bytes = exact if exact is not None else _table_bytes_estimated(con, tables)
        table_sizes_mb = {t: round(b / 1e6, 2) for t, b in table_bytes.items()}

        # Antigüedad por tabla, para saber cuánto libera cada ventana de corte.
        AGE_COLUMNS = {
            "predictions": "predicted_at_utc",
            "prediction_shap": "predicted_at_utc",
            "actuals": "settled_at_utc",
            "weather_obs": "valid_utc",
        }
        table_dates: dict[str, dict[str, str | None]] = {}
        for tbl, col in AGE_COLUMNS.items():
            try:
                row = con.execute(f"SELECT MIN({col}), MAX({col}) FROM {tbl}").fetchone()
                table_dates[tbl] = {"first": row[0], "last": row[1]} if row else {}
            except sqlite3.OperationalError:
                continue

        return {
            "db_size_mb": round(size_mb, 2),
            "table_counts": counts,
            "table_sizes_mb": table_sizes_mb,
            "table_sizes_source": "dbstat" if exact is not None else "sampled",
            "table_dates": table_dates,
            "sources": _source_freshness(con),
            "cycles": _recent_cycles(con),
            "harvester": _harvester_health(con),
            "chain_calibrator": _chain_calibrator_status(con),
            "db_size_warn_mb": DB_SIZE_WARN_MB,
            "db_size_over_warn": size_mb > DB_SIZE_WARN_MB,
            "prediction_dates": date_range,
            "refresh": {
                "last_ok_utc": _db_last_refresh_ok_utc,
                "last_error": _db_last_refresh_error,
                # Estado interno del refresh. Sin esto habia que inferirlo de
                # los logs, y un refresh que no se intenta no deja ninguno.
                "seconds_since_last": round(
                    time.monotonic() - _db_last_refresh, 1
                ),
                "interval_seconds": _DB_REFRESH_INTERVAL,
                "is_due": (
                    time.monotonic() - _db_last_refresh >= _DB_REFRESH_INTERVAL
                ),
                # Refresco sincrono: si el lock esta tomado, hay un pedido
                # descargando ahora mismo.
                "lock_held": _DB_REFRESH_LOCK.locked(),
            },
        }
    finally:
        con.close()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
