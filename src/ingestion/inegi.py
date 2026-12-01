from __future__ import annotations
import json
import logging
import math
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests
from INEGIpy import MarcoGeoestadistico
from shapely.geometry import LineString, Point

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config.settings import (
    INEGI_ENTIDAD_AGS,
    INEGI_MUNICIPIOS_AGS,
    OPEN_ELEVATION_URL,
    OVERPASS_URL,
    RIO_SEARCH_RADIUS_M,
    PROCESSED_DIR,
    RAW_DIR,
    PARQUET_COMPRESSION,
)
from src.utils.geo_utils import municipios_iter
from src.utils.io_utils import save_parquet

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MAX_RETRIES = 3
OVERPASS_RETRIES = 6

OVERPASS_ENDPOINTS = list(dict.fromkeys([
    OVERPASS_URL,
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]))

OVERPASS_HEADERS = {
    "User-Agent": "chequi-proyecto-ags/1.0 (ingesta de riesgo hidrologico)",
    "Accept": "application/json",
}

RIOS_RAW = Path(RAW_DIR) / "overpass_rios.json"

mg = MarcoGeoestadistico()


def _retry(fn, *args, **kwargs):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except (requests.RequestException, AssertionError) as e:
            logger.warning(f"INEGI intento {attempt}/{MAX_RETRIES} falló: {e}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"INEGI: no se pudo completar la consulta tras {MAX_RETRIES} intentos")


def _ingest_municipios() -> tuple[pd.DataFrame, pd.DataFrame]:
    claves = list(INEGI_MUNICIPIOS_AGS.values())
    gdf = _retry(mg.Municipios, entidades=INEGI_ENTIDAD_AGS, municipios=claves)

    df = pd.DataFrame(gdf.drop(columns="geometry"))
    df["geometry_wkt"] = gdf["geometry"].apply(lambda g: g.wkt)

    clave_a_nombre = {v: k for k, v in INEGI_MUNICIPIOS_AGS.items()}
    if "cve_agem" in df.columns:
        df["municipio"] = df["cve_agem"].astype(str).str.zfill(3).map(clave_a_nombre)
    else:
        logger.warning(
            f"INEGI: no se encontró 'cve_agem' entre {list(df.columns)}. "
            f"Usando 'nom_agem' como respaldo para mapear el nombre."
        )
        df["municipio"] = df.get("nom_agem")

    no_mapeados = df["municipio"].isna().sum()
    if no_mapeados:
        logger.warning(f"INEGI: {no_mapeados} municipios no se pudieron mapear a un nombre conocido")

    df_geom = df[["municipio", "cve_agem", "nom_agem", "geometry_wkt"]].copy()

    cols_pob = [c for c in ["pob", "pob_fem", "pob_mas", "viv"] if c in df.columns]
    if not cols_pob:
        logger.error(f"INEGI: no se encontraron columnas de población entre {list(df.columns)}")
        df_pob = pd.DataFrame(columns=["municipio"])
    else:
        df_pob = df[["municipio"] + cols_pob].copy()
        for c in cols_pob:
            df_pob[c] = pd.to_numeric(df_pob[c], errors="coerce")

    return df_geom, df_pob


def _ingest_elevacion() -> pd.DataFrame:
    puntos = list(municipios_iter())
    locations = [{"latitude": lat, "longitude": lon} for _, lat, lon in puntos]

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(OPEN_ELEVATION_URL, json={"locations": locations}, timeout=30)
            resp.raise_for_status()
            results = resp.json().get("results", [])
            break
        except requests.RequestException as e:
            logger.warning(f"Elevación intento {attempt}/{MAX_RETRIES} falló: {e}")
            time.sleep(2 * attempt)
    else:
        logger.error("Elevación: Open-Elevation no respondió tras reintentos")
        return pd.DataFrame(columns=["municipio", "elevacion_msnm"])

    return pd.DataFrame([
        {"municipio": municipio, "elevacion_msnm": r.get("elevation")}
        for (municipio, lat, lon), r in zip(puntos, results)
    ])


def _bbox_ags(margin_m: float) -> tuple[float, float, float, float]:
    pts = list(municipios_iter())
    lats = [p[1] for p in pts]
    lons = [p[2] for p in pts]
    m = margin_m / 111_000
    return min(lats) - m, min(lons) - m, max(lats) + m, max(lons) + m


def _fetch_rios_raw() -> list[dict]:
    if RIOS_RAW.exists():
        logger.info(f"Ríos: usando archivo local {RIOS_RAW}")
        return json.loads(RIOS_RAW.read_text(encoding="utf-8")).get("elements", [])

    s, w, n, e = _bbox_ags(RIO_SEARCH_RADIUS_M)
    query = (
        f'[out:json][timeout:180];'
        f'way["waterway"~"^(river|stream)$"]({s:.5f},{w:.5f},{n:.5f},{e:.5f});'
        f'out geom qt;'
    )

    for attempt in range(1, OVERPASS_RETRIES + 1):
        endpoint = OVERPASS_ENDPOINTS[(attempt - 1) % len(OVERPASS_ENDPOINTS)]
        try:
            logger.info(f"Overpass bbox: intento {attempt}/{OVERPASS_RETRIES} en {endpoint}")
            resp = requests.post(
                endpoint, data={"data": query}, headers=OVERPASS_HEADERS, timeout=(10, 200)
            )
            resp.raise_for_status()
            payload = resp.json()
            RIOS_RAW.parent.mkdir(parents=True, exist_ok=True)
            RIOS_RAW.write_text(json.dumps(payload), encoding="utf-8")
            return payload.get("elements", [])
        except (requests.RequestException, ValueError) as ex:
            wait = min(15 * 2 ** (attempt - 1), 120)
            logger.warning(f"Overpass intento {attempt} falló: {ex}. Espera {wait}s")
            if attempt < OVERPASS_RETRIES:
                time.sleep(wait)

    raise RuntimeError(
        f"Overpass no respondió. Descarga manualmente a {RIOS_RAW} con esta consulta:\n{query}"
    )


def _distance_m(lat: float, lon: float, ways: list[dict]) -> float | None:
    kx = 111_320 * math.cos(math.radians(lat))
    ky = 110_540
    origin = Point(0, 0)
    best = None
    for way in ways:
        geom = way.get("geometry")
        if not geom or len(geom) < 2:
            continue
        line = LineString([((p["lon"] - lon) * kx, (p["lat"] - lat) * ky) for p in geom])
        d = line.distance(origin)
        if best is None or d < best:
            best = d
    return best if best is not None and best <= RIO_SEARCH_RADIUS_M else None


def _ingest_rios() -> pd.DataFrame:
    ways = _fetch_rios_raw()
    logger.info(f"Ríos: {len(ways)} cauces cargados")
    return pd.DataFrame(
        [
            {"municipio": m, "distancia_rio_m": _distance_m(lat, lon, ways)}
            for m, lat, lon in municipios_iter()
        ]
    )


def ingest_inegi() -> None:
    year = date.today().year

    df_geom, df_pob = _ingest_municipios()

    datasets = {
        "inegi_geometria_municipios": df_geom,
        "inegi_poblacion": df_pob,
        "inegi_elevacion": _ingest_elevacion(),
        "inegi_rios": _ingest_rios(),
    }

    for nombre, df in datasets.items():
        if df.empty:
            logger.warning(f"{nombre}: sin filas, no se guarda")
            continue
        df["source"] = nombre
        df["year"] = year
        out_path = PROCESSED_DIR / f"{nombre}.parquet"
        save_parquet(df, out_path, partition_cols=["source", "year"], compression=PARQUET_COMPRESSION)
        logger.info(f"{nombre}: {len(df)} filas guardadas en {out_path}")


if __name__ == "__main__":
    ingest_inegi()