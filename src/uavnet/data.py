"""Demand data: OpenStreetMap building footprints for Antakya (cached) and a
synthetic clustered generator used for scaling experiments.

All coordinates are returned in a local metric frame (metres, origin at the
south-west corner of the study area).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

# Central Antakya (Hatay), ~4.5 km x 4.4 km, both banks of the Orontes (Asi).
ANTAKYA_BBOX = dict(north=36.2220, south=36.1820, east=36.1850, west=36.1350)
DEFAULT_LEVELS = 4          # typical mid-rise stock when building:levels is missing
M2_PER_PERSON = 30.0        # residential floor area per inhabitant (assumption)


def _to_local_xy(lon, lat, lon0, lat0):
    R = 6_371_000.0
    x = np.radians(lon - lon0) * R * np.cos(np.radians(lat0))
    y = np.radians(lat - lat0) * R
    return x, y


def download_antakya_buildings(force=False):
    """Download building footprints from OSM (Overpass) once and cache them.

    Returns path to a CSV with columns lon, lat, area_m2, levels.
    """
    out = RAW / "antakya_buildings.csv"
    if out.exists() and not force:
        return out
    import osmnx as ox

    b = ANTAKYA_BBOX
    gdf = ox.features_from_bbox(bbox=(b["west"], b["south"], b["east"], b["north"]),
                                tags={"building": True})
    gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])].copy()
    proj = gdf.to_crs(gdf.estimate_utm_crs())
    area = proj.geometry.area.values
    cent = proj.geometry.centroid.to_crs(4326)
    lv = gdf.get("building:levels")
    levels = np.full(len(gdf), np.nan) if lv is None else \
        np.array([_parse_levels(v) for v in lv.values])
    RAW.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write("lon,lat,area_m2,levels\n")
        for x, y, a, l in zip(cent.x.values, cent.y.values, area, levels):
            f.write(f"{x:.7f},{y:.7f},{a:.1f},{'' if np.isnan(l) else l}\n")
    return out


def _parse_levels(v):
    try:
        return float(str(v).split(";")[0].replace(",", "."))
    except (TypeError, ValueError):
        return np.nan


def load_antakya_demand(cell=100.0):
    """Aggregate buildings into `cell`-metre cells -> (xy[n,2], w[n], meta).

    Weight = estimated residents = sum(area * levels) / M2_PER_PERSON.
    """
    path = download_antakya_buildings()
    d = np.genfromtxt(path, delimiter=",", names=True)
    b = ANTAKYA_BBOX
    x, y = _to_local_xy(d["lon"], d["lat"], b["west"], b["south"])
    levels = np.where(np.isnan(d["levels"]), DEFAULT_LEVELS, d["levels"])
    levels = np.clip(levels, 1, 30)
    people = d["area_m2"] * levels / M2_PER_PERSON
    W, H = _to_local_xy(b["east"], b["north"], b["west"], b["south"])
    keep = (x >= 0) & (x <= W) & (y >= 0) & (y <= H) & (d["area_m2"] >= 20)
    x, y, people = x[keep], y[keep], people[keep]
    ix, iy = np.floor(x / cell).astype(int), np.floor(y / cell).astype(int)
    keys = ix * 100_000 + iy
    uniq, inv = np.unique(keys, return_inverse=True)
    w = np.bincount(inv, weights=people)
    cx = np.bincount(inv, weights=people * x) / w
    cy = np.bincount(inv, weights=people * y) / w
    meta = dict(width=float(W), height=float(H), n_buildings=int(keep.sum()),
                levels_tagged=float(np.mean(~np.isnan(d["levels"][keep]))),
                population=float(w.sum()), source="OpenStreetMap")
    return np.column_stack([cx, cy]), w, meta


def synthetic_demand(n_points=400, width=4000.0, height=4000.0, n_clusters=6,
                     total_pop=200_000, seed=0):
    """Gaussian-mixture 'city': dense clusters plus a uniform background."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform([0.15 * width, 0.15 * height],
                          [0.85 * width, 0.85 * height], size=(n_clusters, 2))
    spreads = rng.uniform(250, 700, size=n_clusters)
    n_bg = n_points // 5
    lab = rng.integers(0, n_clusters, n_points - n_bg)
    pts = centers[lab] + rng.normal(size=(len(lab), 2)) * spreads[lab, None]
    pts = np.vstack([pts, rng.uniform([0, 0], [width, height], size=(n_bg, 2))])
    pts = np.clip(pts, 0, [width, height])
    w = rng.lognormal(0, 0.6, n_points)
    w = w / w.sum() * total_pop
    meta = dict(width=width, height=height, population=float(w.sum()),
                source=f"synthetic(seed={seed})")
    return pts, w, meta
