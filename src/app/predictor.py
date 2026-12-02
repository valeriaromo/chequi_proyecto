from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
MODELS = REPO / "src" / "pipeline" / "exp_ai" / "outputs" / "models"
MASTER = REPO / "data" / "master" / "master_table.parquet"

# Deben coincidir con exp_ai/cfg.py
RAIN_MM = 1.0
TEST_START = "2026-01-01"  # f"{cfg.TEST_YEAR}-01-01"

# Skill de la evaluación walk-forward (README); no cambia con la fecha seleccionada
SKILL_T2M_MIN = 0.19
SKILL_RAIN = 0.24

VENTANA_MIN_DIAS = 90  # rain_90d necesita ventana completa

# Criterios para decidir si el pronóstico de ayer "acertó" (definidos aquí, no vienen del pipeline)
UMBRAL_LLUVIA = 0.5   # probabilidad desde la cual se considera que se esperaba lluvia
TOL_TEMP = 1.5        # °C de diferencia máxima para considerar acertada la mínima


def _engineered(df: pd.DataFrame) -> pd.DataFrame:
    """Copia de exp_ai/data.py::_engineered. Si cambias una, cambia la otra."""
    g = df.groupby("municipio", observed=True)
    new = {}
    for col, tag in (("precipitation_mm", "precip"), ("PRECTOTCORR", "prectot")):
        if col in df.columns:
            new[f"dom_{tag}_mean"] = df.groupby("date")[col].transform("mean")
            wet = (df[col] >= RAIN_MM).astype(float).where(df[col].notna())
            new[f"dom_{tag}_wet"] = wet.groupby(df["date"]).transform("mean")
    for col, k in (("PS", 1), ("RH2M", 1), ("T2M_MIN", 1), ("T2M_MIN", 3)):
        if col in df.columns:
            new[f"d{k}_{col}"] = g[col].diff(k)
    if {"T2M_MIN", "T2M_mean30d"} <= set(df.columns):
        new["T2M_MIN_anom30d"] = df["T2M_MIN"] - df["T2M_mean30d"]
    if {"T2M", "RH2M"} <= set(df.columns):
        a, b = 17.62, 243.12
        gam = np.log(df["RH2M"].clip(1, 100) / 100) + a * df["T2M"] / (b + df["T2M"])
        td = b * gam / (a - gam)
        new["dewpt"], new["dew_dep"] = td, df["T2M"] - td
    return pd.concat([df, pd.DataFrame(new)], axis=1)


@lru_cache(maxsize=1)
def _models():
    return joblib.load(MODELS / "rain_occ.joblib"), joblib.load(MODELS / "t2m_min.joblib")


@lru_cache(maxsize=1)
def _master() -> pd.DataFrame:
    df = pd.read_parquet(MASTER)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["municipio", "date"]).reset_index(drop=True)  # mismo orden que data.load
    return _engineered(df)


def _X(model, rows: pd.DataFrame) -> pd.DataFrame:
    feats = getattr(model, "feature_names_in_", None)
    feats = [str(c) for c in feats] if feats is not None else list(model.get_booster().feature_names)
    faltan = [c for c in feats if c not in rows.columns]
    if faltan:
        raise ValueError(f"El master no tiene las features del modelo: {faltan}")
    return rows[feats]


def rango_fechas() -> tuple[pd.Timestamp, pd.Timestamp]:
    """Fechas 'de hoy' simulables: ventana de 90d completa y día siguiente disponible."""
    d = _master()["date"]
    return d.min() + pd.Timedelta(days=VENTANA_MIN_DIAS), d.max() - pd.Timedelta(days=1)


def _num(v, nd: int = 1):
    return None if pd.isna(v) else round(float(v), nd)


def _baseline_tmin(df: pd.DataFrame, municipio: str, base: pd.Timestamp, objetivo: pd.Timestamp):
    """Climatología de T2M_MIN (±7 días del día del año) usando solo datos hasta 'base'."""
    h = df[(df["municipio"] == municipio) & (df["date"] <= base)]
    d = (h["date"].dt.dayofyear - objetivo.dayofyear).abs()
    d = np.minimum(d, 365 - d)
    return _num(h.loc[d <= 7, "T2M_MIN"].mean())


def _filas(df: pd.DataFrame, dia: pd.Timestamp) -> pd.DataFrame:
    return df[df["date"] == dia].sort_values("municipio").reset_index(drop=True)


def _predecir(rows: pd.DataFrame):
    rain, tmin = _models()
    return rain.predict_proba(_X(rain, rows))[:, 1], tmin.predict(_X(tmin, rows))


def _evaluar_ayer(municipio: str, p: float, t_pred: float, hoy: pd.DataFrame, fecha: pd.Timestamp):
    """Compara el pronóstico hecho el día anterior contra lo observado en 'fecha'."""
    if municipio not in hoy.index:
        return None
    t_obs = hoy.at[municipio, "T2M_MIN"]
    pr_obs = hoy.at[municipio, "precipitation_mm"]

    esperaba = bool(p >= UMBRAL_LLUVIA)
    llovio = None if pd.isna(pr_obs) else bool(pr_obs >= RAIN_MM)
    lluvia_ok = None if llovio is None else bool(esperaba == llovio)

    err = None if pd.isna(t_obs) else float(t_pred - t_obs)
    temp_ok = None if err is None else bool(abs(err) <= TOL_TEMP)

    oks = [x for x in (lluvia_ok, temp_ok) if x is not None]
    if not oks:
        veredicto = None
    elif all(oks):
        veredicto = "acerto"
    elif any(oks):
        veredicto = "parcial"
    else:
        veredicto = "fallo"

    return {
        "date": str(fecha.date()),
        "p_rain": round(float(p), 3),
        "esperaba_lluvia": esperaba,
        "llovio": llovio,
        "lluvia_ok": lluvia_ok,
        "t2m_min_pred": _num(t_pred),
        "t2m_min_obs": _num(t_obs),
        "t2m_err": None if err is None else round(abs(err), 1),
        "temp_ok": temp_ok,
        "veredicto": veredicto,
    }


def snapshot(fecha: str | None = None) -> dict:
    df = _master()
    lo, hi = rango_fechas()

    base = hi if fecha is None else pd.Timestamp(fecha)
    if not (lo <= base <= hi):
        raise ValueError(f"Fecha fuera de rango: {lo.date()} a {hi.date()}")
    objetivo = base + pd.Timedelta(days=1)
    prev = base - pd.Timedelta(days=1)

    rows = _filas(df, base)
    p_rain, t_min = _predecir(rows)

    # Pronóstico de ayer (hecho con datos hasta 'prev') contra lo observado hoy ('base')
    ayer: dict[str, dict | None] = {}
    if prev >= lo:
        rows_a = _filas(df, prev)
        pa, ta = _predecir(rows_a)
        hoy = df[df["date"] == base].set_index("municipio")
        for i, m in enumerate(rows_a["municipio"]):
            ayer[m] = _evaluar_ayer(m, float(pa[i]), float(ta[i]), hoy, base)

    in_sample = base < pd.Timestamp(TEST_START)

    out = {}
    for i, r in rows.iterrows():
        m = r["municipio"]
        out[m] = {
            "municipio": m,
            "date": str(objetivo.date()),
            "t2m_min_pred": _num(t_min[i]),
            "t2m_min_baseline": _baseline_tmin(df, m, base, objetivo),
            "p_rain": round(float(p_rain[i]), 3),
            "skill_t2m_min": SKILL_T2M_MIN,
            "skill_rain": SKILL_RAIN,
            "status": "TRAIN" if in_sample else "OK",
            "ayer": ayer.get(m),
        }

    next_d = base + pd.Timedelta(days=1)
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "base_date": str(base.date()),
        "target_date": str(objetivo.date()),
        "min_date": str(lo.date()),
        "max_date": str(hi.date()),
        "prev_date": str(prev.date()) if prev >= lo else None,
        "next_date": str(next_d.date()) if next_d <= hi else None,
        "in_sample": in_sample,
        "umbral_lluvia": UMBRAL_LLUVIA,
        "tol_temp": TOL_TEMP,
        "error": None,
        "by_municipality": out,
    }