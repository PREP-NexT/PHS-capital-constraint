#!/usr/bin/env python3
"""Fig. 6 grid layer: existing transmission lines of mainland Southeast Asia from OpenStreetMap.

Source : planet OSM power-line extract (May 2026) of the planet project, dataset/05_transmission_grid/transmission_osm_planet/
         planet_transmission_lines.geojson (power = line / cable), the same extract that feeds the planet transmission inputs.
Rule   : keep a line if its voltage is 110 kV or above, or if it carries no (usable) voltage tag. Lines tagged below
         110 kV are dropped. A multi-value tag (e.g. 220000;110000) counts with its highest value; numbers below
         1,000 are read as kV; a tag of 0 counts as no tag.
Range  : clipped to the five countries of the MSEA base map (China territory of GS(2024)0650 removed).
Output : ../00_data/processed/osm_lines_110kv_msea.gpkg (layer `lines`, EPSG:4326: osm_id, power, voltage, kv, untagged),
         ../00_data/processed/osm_lines_110kv_msea.log. Used for the map, the grid connection and the reinforcement path.
Usage  : python3 prepare_grid_layer.py   (about 3-4 min)
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

FIG = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("OSM_TRANSMISSION_GEOJSON", "planet_transmission_lines.geojson"))  # OpenStreetMap power lines (planet extract)
BASEMAP = FIG / "00_data" / "raw" / "map" / "msea_basemap_GS2024-0650.gpkg"
OUT = FIG / "00_data" / "processed"
BBOX = (91.5, 4.5, 110.5, 29.5)
KV_MIN = 110.0
METRIC = "ESRI:54009"


def voltage_kv(raw) -> float:
    """Highest voltage of an OSM tag in kV; nan if there is none."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return np.nan
    values = []
    for part in re.split(r"[;|]", str(raw)):
        part = part.strip().replace(" ", "")
        part = part.replace(",", "") if re.fullmatch(r"\d{1,3}(,\d{3})+", part) else part.split(",")[0]
        found = re.search(r"\d+(\.\d+)?", part)
        if not found:
            continue
        v = float(found.group())
        if v <= 0:
            continue
        values.append(v / 1000.0 if v >= 1000 else v)             # volts; a bare number below 1,000 is kV
    return max(values) if values else np.nan


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = gpd.read_file(SOURCE, bbox=BBOX)[["osm_id", "power", "voltage", "geometry"]]
    lines = lines[lines.geom_type.isin(["LineString", "MultiLineString"])].copy()
    lines["kv"] = lines["voltage"].map(voltage_kv)
    lines["untagged"] = lines["kv"].isna()
    n_all = len(lines)
    keep = lines[lines["untagged"] | (lines["kv"] >= KV_MIN)].copy()
    countries = gpd.read_file(BASEMAP, layer="countries")
    clipped = gpd.clip(keep, countries.union_all()).reset_index(drop=True)
    clipped = clipped[~clipped.is_empty]
    clipped.to_file(OUT / "osm_lines_110kv_msea.gpkg", layer="lines", driver="GPKG")
    m = gpd.overlay(clipped, countries[["name", "geometry"]].rename(columns={"name": "country"}), how="intersection")
    m["km"] = m.to_crs(METRIC).length / 1000
    per = m.pivot_table(index="country", columns="untagged", values="km", aggfunc="sum").fillna(0).round(0)
    per.columns = ["tagged >= 110 kV [km]" if not c else "no voltage tag [km]" for c in per.columns]
    per["total [km]"] = per.sum(axis=1)
    md5 = hashlib.md5(SOURCE.read_bytes()).hexdigest()
    text = (f"source {SOURCE} md5 {md5}\nOSM lines in the box {n_all}; tagged below {KV_MIN:.0f} kV dropped "
            f"{int((~lines.untagged & (lines.kv < KV_MIN)).sum())}; no tag {int(lines.untagged.sum())}\n"
            f"kept after clipping: {len(clipped)} lines\n{per.to_string()}\n")
    (OUT / "osm_lines_110kv_msea.log").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
