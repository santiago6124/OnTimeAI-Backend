"""Vuelo de demostración para presentaciones en vivo.

Sirve para mostrar el producto completo —tablero, detalle con SHAP, evolución
por ciclo y cascada— cuando ningún vuelo real del momento cuenta bien la
historia. Es un vuelo INVENTADO y se presenta como tal: aerolínea `OT`
(OnTimeAI), matrícula `N0DEMO` e identificadores que empiezan con `DEMO-`.

Se activa con la variable de entorno `VUELO_DEMO_SALIDA_UTC` (hora de salida
programada en ISO 8601, p. ej. `2026-12-21T15:35:00Z`). Sin la variable no hace
nada.

Las filas se escriben SOLO en la copia privada de la base que descarga la API,
antes de instalarla. Nunca llegan a `live_data.db` en GCS: el harvester, los
predictores y el training store no las ven, y no entran en ninguna métrica de
evaluación porque el vuelo no tiene resultado real. Para apagarlo alcanza con
quitar la variable; el próximo refresh de la API instala una copia limpia.
"""
from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

VARIABLE = "VUELO_DEMO_SALIDA_UTC"
PREFIJO = "DEMO-"
MATRICULA = "N0DEMO"
AEROLINEA = "OT"

# Umbral con el que se marca el vuelo. Del orden del que usa el modelo en
# producción, para que el nivel de riesgo se calcule igual que en un vuelo real.
UMBRAL = 0.09
CICLO = timedelta(minutes=15)
HORIZONTE = timedelta(hours=6)

# (feature, valor mostrado inicial, valor final, SHAP inicial, SHAP final)
# Los nombres son features reales del modelo, para que la pantalla los muestre
# con su etiqueta en castellano.
_SHAP = (
    ("prev_arr_delay_tail", 0.0, 42.0, 0.05, 0.95),
    ("origin_delay_rate_1h", 0.12, 0.31, 0.04, 0.32),
    ("congestion_orig_window", 31.0, 48.0, 0.08, 0.18),
    ("prev_turnaround_tail_min", 65.0, 23.0, 0.02, 0.21),
    ("CRS_DEP_MIN", 635.0, 635.0, 0.10, 0.10),
    ("tail_flights_today_prior", 1.0, 1.0, 0.07, 0.07),
    ("DISTANCE", 581.0, 581.0, -0.09, -0.09),
    ("dep_dow_sin", 0.0, 0.0, -0.05, -0.05),
)


def salida_configurada(entorno: dict[str, str] | None = None) -> datetime | None:
    """La salida programada del vuelo de demo, o None si está apagado."""
    crudo = (entorno if entorno is not None else os.environ).get(VARIABLE, "").strip()
    if not crudo:
        return None
    try:
        salida = datetime.fromisoformat(crudo.replace("Z", "+00:00"))
    except ValueError:
        print(f"[vuelo_demo] {VARIABLE} inválida: {crudo!r}; queda apagado")
        return None
    if salida.tzinfo is None:
        salida = salida.replace(tzinfo=timezone.utc)
    return salida.astimezone(timezone.utc)


def _iso(momento: datetime) -> str:
    return momento.astimezone(timezone.utc).isoformat(timespec="seconds")


def _piernas(salida: datetime) -> list[dict]:
    """La rotación del avión: llega a ATL, sale (el vuelo de la demo) y sigue."""

    def pierna(numero, origen, destino, sale, dura_min, distancia, **extra):
        llega = sale + timedelta(minutes=dura_min)
        fila = {
            "fa_flight_id": f"{PREFIJO}{AEROLINEA}{numero}-{origen}-{destino}",
            "ident_iata": f"{AEROLINEA}{numero}",
            "op_carrier": AEROLINEA,
            "flight_number": str(numero),
            "tail_num": MATRICULA,
            "origin": origen,
            "dest": destino,
            "fl_date": sale.strftime("%Y-%m-%d"),
            "crs_dep_min": sale.hour * 60 + sale.minute,
            "scheduled_out_utc": _iso(sale),
            "scheduled_off_utc": _iso(sale + timedelta(minutes=15)),
            "scheduled_on_utc": _iso(llega - timedelta(minutes=8)),
            "scheduled_in_utc": _iso(llega),
            "crs_elapsed_min": dura_min,
            "distance": distancia,
            "aircraft_type": "A321",
            "cancelled": 0,
            "diverted": 0,
            "estimated_out_utc": _iso(sale),
            "estimated_in_utc": _iso(llega),
            "stable_id": f"{PREFIJO}{AEROLINEA}{numero}-{origen}-{destino}",
        }
        fila.update(extra)
        return fila

    entrada = salida - timedelta(minutes=65 + 90)
    llegada_entrada = entrada + timedelta(minutes=90)
    return [
        # Llega de Jacksonville con demora estimada: es lo que empuja el riesgo.
        pierna(2111, "JAX", "ATL", entrada, 90, 270,
               estimated_out_utc=_iso(entrada + timedelta(minutes=40)),
               estimated_in_utc=_iso(llegada_entrada + timedelta(minutes=42))),
        pierna(2112, "ATL", "FLL", salida, 115, 581,
               inbound_fa_flight_id=f"{PREFIJO}{AEROLINEA}2111-JAX-ATL"),
        pierna(2113, "FLL", "ATL", salida + timedelta(minutes=115 + 50), 120, 581),
        pierna(2114, "ATL", "MIA", salida + timedelta(minutes=115 + 50 + 120 + 55), 125, 595),
    ]


def _avance(ciclo: datetime, salida: datetime) -> float:
    """0 al primer ciclo (salida - 6 h) y 1 a las 4 h; después se mantiene."""
    transcurrido = (ciclo - (salida - HORIZONTE)) / timedelta(hours=2)
    return max(0.0, min(1.0, transcurrido))


def _ciclos(salida: datetime, ahora: datetime) -> list[datetime]:
    """Un ciclo cada 15 min desde 6 h antes de la salida hasta ahora."""
    tope = min(ahora, salida - timedelta(minutes=1))
    ciclo, ciclos = salida - HORIZONTE, []
    while ciclo <= tope:
        ciclos.append(ciclo)
        ciclo += CICLO
    return ciclos


def _insertar(con: sqlite3.Connection, tabla: str, fila: dict) -> None:
    columnas = {r[1] for r in con.execute(f"PRAGMA table_info({tabla})")}
    usadas = [c for c in fila if c in columnas]
    marcas = ",".join("?" * len(usadas))
    con.execute(
        f"INSERT OR REPLACE INTO {tabla} ({','.join(usadas)}) VALUES ({marcas})",
        [fila[c] for c in usadas],
    )


def inyectar(path: Path, salida: datetime, ahora: datetime | None = None) -> int:
    """Escribe el vuelo de demo en la copia de la base `path`.

    Devuelve cuántos ciclos de predicción quedaron. Borra antes cualquier fila
    `DEMO-` previa, así que llamarlo dos veces deja lo mismo que una.
    """
    ahora = ahora or datetime.now(timezone.utc)
    piernas = _piernas(salida)
    principal = piernas[1]
    con = sqlite3.connect(str(path))
    try:
        for tabla in ("prediction_shap", "predictions", "flights"):
            con.execute(f"DELETE FROM {tabla} WHERE fa_flight_id LIKE ?", (PREFIJO + "%",))
        for fila in piernas:
            fila = dict(fila, first_seen_utc=_iso(salida - HORIZONTE),
                        last_updated_utc=_iso(ahora))
            _insertar(con, "flights", fila)

        ciclos = _ciclos(salida, ahora)
        for ciclo in ciclos:
            f = _avance(ciclo, salida)
            proba = round(0.21 + 0.43 * f, 4)
            momento = ciclo.astimezone(timezone.utc).isoformat()
            _insertar(con, "predictions", {
                "fa_flight_id": principal["fa_flight_id"],
                "predicted_at_utc": momento,
                "proba_delay": proba,
                "proba_raw": round(proba * 0.88, 4),
                "predicted_delay": int(proba >= UMBRAL),
                "threshold_used": UMBRAL,
                "stable_id": principal["stable_id"],
                "prediction_phase": "PRE_DEPARTURE",
            })
            valores = []
            for nombre, v0, v1, s0, s1 in _SHAP:
                valores.append((nombre, v0 + (v1 - v0) * f, s0 + (s1 - s0) * f))
            valores.sort(key=lambda x: abs(x[2]), reverse=True)
            for rango, (nombre, valor, shap) in enumerate(valores, start=1):
                _insertar(con, "prediction_shap", {
                    "fa_flight_id": principal["fa_flight_id"],
                    "predicted_at_utc": momento,
                    "feature_name": nombre,
                    "shap_value": round(shap, 4),
                    "feature_value": f"{valor:g}",
                    "rank": rango,
                })
        con.commit()
        # La copia llega en WAL; se deja en un solo archivo para que la API la
        # abra inmutable sin archivos laterales.
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        con.execute("PRAGMA journal_mode=DELETE")
        return len(ciclos)
    finally:
        con.close()
