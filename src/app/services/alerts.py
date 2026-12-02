from __future__ import annotations

import logging
from datetime import datetime
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from ..predictor import RAIN_MM, TEST_START, _X, _master, _models, rango_fechas

log = logging.getLogger(__name__)

# Deben coincidir con exp_ai/cfg.py
H = 1                         # cfg.H
RAIN_SRC = "precipitation_mm" # cfg.TARGETS["rain_occ"]["src"]; confírmalo

WINDOW = 90          # días de la ventana móvil de skill
MIN_EVENTS = 3       # días lluviosos mínimos en la ventana para que el skill tenga sentido
CLIM_HALF_WIDTH = 15 # ±días del día del año para la climatología
MIN_CLIM_OBS = 30    # observaciones mínimas por día en la climatología

NAN_GROUPS = {
    "nasa_power": ["T2M", "T2M_MAX", "T2M_MIN", "RH2M", "WS2M", "PS",
                   "ALLSKY_SFC_SW_DWN", "PRECTOTCORR"],
    "chirps": ["precipitation_mm"],
    "maiac_aod": ["aod_055_mean"],
}


@lru_cache(maxsize=1)
def _rain_table() -> pd.DataFrame:
    """Probabilidad predicha (día t) y ocurrencia observada (día t+H) para todo el master."""
    rain, _ = _models()
    df = _master()
    p = rain.predict_proba(_X(rain, df))[:, 1]
    out = df[["municipio", "date"]].copy()
    out["p"] = p
    nxt = df.groupby("municipio", observed=True)[RAIN_SRC].shift(-H)
    out["y"] = (nxt >= RAIN_MM).astype(float).where(nxt.notna())
    return out.dropna(subset=["y"]).reset_index(drop=True)


def _bss(tab: pd.DataFrame, municipio: str, end: pd.Timestamp) -> float | None:
    """Skill de Brier vs climatología en [end-90d, end). None si no hay datos suficientes."""
    start = end - pd.Timedelta(days=WINDOW)
    t = tab[tab["municipio"] == municipio]
    w = t[(t["date"] >= start) & (t["date"] < end)]
    h = t[t["date"] < start]  # solo pasado de la ventana: sin fuga
    if len(w) < 0.8 * WINDOW or len(h) < 365:
        return None

    dw = w["date"].dt.dayofyear.to_numpy()[:, None]
    dh = h["date"].dt.dayofyear.to_numpy()[None, :]
    d = np.abs(dw - dh)
    mask = np.minimum(d, 365 - d) <= CLIM_HALF_WIDTH
    n = mask.sum(1)
    if n.min() < MIN_CLIM_OBS:
        return None
    clim = (mask * h["y"].to_numpy()[None, :]).sum(1) / n

    y, p = w["y"].to_numpy(), w["p"].to_numpy()
    if y.sum() < MIN_EVENTS:
        return None
    bs_base = float(np.mean((clim - y) ** 2))
    if bs_base <= 0:
        return None
    return 1.0 - float(np.mean((p - y) ** 2)) / bs_base


def _status(today: float | None, prev: float | None) -> tuple[str, str]:
    if today is None:
        return "SIN_DATOS", "Not enough rain events or history in the 90-day window."
    if today >= 0:
        return "OK", "Skill positive today" + (" and 90 days ago." if prev is not None and prev >= 0 else ".")
    if prev is not None and prev < 0:
        return "RETIRAR", "Skill negative today and 90 days ago. Retire."
    if prev is None:
        return "ALERTA", "Skill negative today; previous window not available."
    return "ALERTA", "Skill negative today, positive 90 days ago."


def _nan_pct(base: pd.Timestamp) -> dict[str, float]:
    df = _master()
    w = df[(df["date"] > base - pd.Timedelta(days=WINDOW)) & (df["date"] <= base)]
    out = {}
    for fuente, cols in NAN_GROUPS.items():
        cols = [c for c in cols if c in w.columns]
        out[fuente] = round(float(w[cols].isna().mean().mean() * 100), 2) if cols else None
    return out


def current_alerts(fecha: str | None = None) -> dict[str, Any]:
    lo, hi = rango_fechas()
    base = hi if fecha is None else pd.Timestamp(fecha)
    if not (lo <= base <= hi):
        raise ValueError(f"Fecha fuera de rango: {lo.date()} a {hi.date()}")

    tab = _rain_table()
    items = []
    for m in sorted(tab["municipio"].unique()):
        today = _bss(tab, m, base)
        prev = _bss(tab, m, base - pd.Timedelta(days=WINDOW))
        status, reason = _status(today, prev)
        items.append({
            "municipio": m,
            "variable": "rain_occurrence",
            "status": status,
            "skill_90d": None if today is None else round(today, 3),
            "skill_90d_previous": None if prev is None else round(prev, 3),
            "reason": reason,
        })

    return {
        "generated_at": datetime.now().strftime("%d/%m/%Y %H:%M"),
        "base_date": str(base.date()),
        "in_sample": base < pd.Timestamp(TEST_START),
        "error": None,
        "items": items,
        "nan_pct": _nan_pct(base),
        "min_date": str(lo.date()),
        "max_date": str(hi.date()),
    }