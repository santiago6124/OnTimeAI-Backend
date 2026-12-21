"""Vuelo de demostración: se activa por variable y solo vive en la copia de la API.

Lo que se protege:
  1. apagado por defecto: sin la variable no se escribe nada;
  2. el vuelo se ve entero por los mismos endpoints que un vuelo real
     (listado, detalle con SHAP, historial por ciclo y cascada);
  3. no queda nada en la base original más allá de la copia que se le pasa,
     y repetir la inyección no duplica filas;
  4. si la inyección falla, el refresh sigue con la copia tal como vino.
"""
from __future__ import annotations

import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api  # noqa: E402
from ontimeai import vuelo_demo  # noqa: E402
from ontimeai.live import SCHEMA  # noqa: E402

SALIDA = datetime(2026, 12, 21, 15, 35, tzinfo=timezone.utc)
# La demo corre a las 11:25 UTC: 4 h 10 min antes de la salida.
AHORA = SALIDA - timedelta(hours=4, minutes=10)
PRINCIPAL = "DEMO-OT2112-ATL-FLL"


@pytest.fixture
def base(tmp_path: Path) -> Path:
    path = tmp_path / "copia.db"
    with sqlite3.connect(path) as con:
        con.executescript(SCHEMA)
    return path


def _abrir(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    return con


def test_apagado_sin_variable() -> None:
    assert vuelo_demo.salida_configurada({}) is None
    assert vuelo_demo.salida_configurada({vuelo_demo.VARIABLE: "  "}) is None


def test_variable_invalida_queda_apagado() -> None:
    assert vuelo_demo.salida_configurada({vuelo_demo.VARIABLE: "mañana"}) is None


def test_variable_valida_en_utc() -> None:
    salida = vuelo_demo.salida_configurada({vuelo_demo.VARIABLE: "2026-12-21T15:35:00Z"})
    assert salida == SALIDA


def test_ciclos_cada_15_min_desde_6_h_antes_hasta_ahora(base: Path) -> None:
    ciclos = vuelo_demo.inyectar(base, SALIDA, ahora=AHORA)
    # De salida-6h a salida-4h10: 110 minutos, 8 ciclos enteros incluido el primero.
    assert ciclos == 8
    with _abrir(base) as con:
        filas = con.execute(
            "SELECT proba_delay FROM predictions WHERE fa_flight_id=? "
            "ORDER BY predicted_at_utc", (PRINCIPAL,)).fetchall()
    probas = [f["proba_delay"] for f in filas]
    assert probas == sorted(probas)
    assert probas[0] == pytest.approx(0.21)


def test_repetir_no_duplica(base: Path) -> None:
    vuelo_demo.inyectar(base, SALIDA, ahora=AHORA)
    vuelo_demo.inyectar(base, SALIDA, ahora=AHORA)
    with _abrir(base) as con:
        assert con.execute("SELECT COUNT(*) FROM flights").fetchone()[0] == 4
        assert con.execute(
            "SELECT COUNT(*) FROM predictions WHERE fa_flight_id=?", (PRINCIPAL,)
        ).fetchone()[0] == 8


def test_todo_lo_inyectado_es_identificable(base: Path) -> None:
    vuelo_demo.inyectar(base, SALIDA, ahora=AHORA)
    with _abrir(base) as con:
        for tabla in ("flights", "predictions", "prediction_shap"):
            ids = {r[0] for r in con.execute(f"SELECT fa_flight_id FROM {tabla}")}
            assert ids and all(i.startswith(vuelo_demo.PREFIJO) for i in ids)
        assert {r[0] for r in con.execute("SELECT tail_num FROM flights")} == {"N0DEMO"}


@pytest.fixture
def api_con(base: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    vuelo_demo.inyectar(base, SALIDA, ahora=AHORA)
    monkeypatch.setattr(api, "get_db", lambda: _abrir(base))

    class _Reloj(datetime):
        @classmethod
        def now(cls, tz=None):
            return AHORA if tz else AHORA.replace(tzinfo=None)

    monkeypatch.setattr(api, "datetime", _Reloj)
    return base


def test_aparece_en_el_listado_con_riesgo_alto(api_con: Path) -> None:
    vuelos = api.list_flights()
    demo = [v for v in vuelos if v["fa_flight_id"] == PRINCIPAL]
    assert len(demo) == 1
    assert demo[0]["flight_number"] == "OT2112"
    assert demo[0]["risk"] == "high"
    # Las otras piernas no salen de ATL o no tienen predicción: no se listan.
    assert len(vuelos) == 1


def test_detalle_trae_shap_desde_la_cache(api_con: Path) -> None:
    detalle = api.get_flight(PRINCIPAL)
    assert detalle["is_historical"] is False
    nombres = [s["feature"] for s in detalle["shap"]]
    assert nombres[0] == "prev_arr_delay_tail"


def test_historial_tiene_un_punto_por_ciclo(api_con: Path) -> None:
    historial = api.get_flight_history(PRINCIPAL)
    assert len(historial) == 8
    assert all(p["shap"] for p in historial)


def test_cascada_sigue_la_rotacion(api_con: Path) -> None:
    respuesta = api.cascade_de_vuelo(PRINCIPAL, demora_min=60)
    assert respuesta["demora_origen"] == "simulada"
    assert [p["destino"] for p in respuesta["piernas"]] == ["ATL", "MIA"]


def test_si_la_inyeccion_falla_el_refresh_sigue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(vuelo_demo.VARIABLE, "2026-12-21T15:35:00Z")

    def falla(*_a, **_k):
        raise sqlite3.OperationalError("disco lleno")

    monkeypatch.setattr(vuelo_demo, "inyectar", falla)
    api._inyectar_vuelo_demo(tmp_path / "no-importa.db")  # no levanta
