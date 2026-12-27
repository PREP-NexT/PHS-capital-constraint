#!/usr/bin/env python3
"""Top-10 mountain ranges for Fig. 2a labels: GMBA v2 ranges clipped to the five MSEA countries, ranked by the
energy capacity of the Fig. 2a candidate PHS sites inside them.
Input : ../00_data/raw/mountains/GMBA_Inventory_v2.0_standard_basic.* (hard links, see SOURCES.md),
        ../00_data/processed/map_layers.gpkg (countries), ../00_data/processed/phs_sites.csv
Output: ../00_data/processed/mountain_ranges.gpkg: layer ranges (all ranges touching MSEA, clipped; rank_energy)
        layer systems (GMBA level 4 mountain systems, dissolved and clipped) and systems_display (tidied)
Usage : python prepare_mountain_ranges.py
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

FIG = Path(__file__).resolve().parents[1]
RAW = FIG / "00_data" / "raw" / "mountains" / "GMBA_Inventory_v2.0_standard_basic.shp"
PROC = FIG / "00_data" / "processed"


def main() -> None:
    c = gpd.read_file(PROC / "map_layers.gpkg", layer="countries")
    u = c[c["msea"]].to_crs(4326).union_all()
    g = gpd.read_file(RAW, bbox=(90, 4, 112, 30)).to_crs(4326)
    g = g[g.intersects(u)].copy()
    g = g.set_geometry(g.geometry.intersection(u))
    s = pd.read_csv(PROC / "phs_sites.csv")
    p = gpd.GeoDataFrame(s, geometry=gpd.points_from_xy(s.longitude, s.latitude), crs=4326)
    j = gpd.sjoin(p, g[["GMBA_V2_ID", "geometry"]], predicate="within")
    agg = j.groupby("GMBA_V2_ID").agg(sites=("energy_GWh", "size"), energy_GWh=("energy_GWh", "sum"))
    g = g.merge(agg, left_on="GMBA_V2_ID", right_index=True, how="left").fillna({"sites": 0, "energy_GWh": 0})
    g["label"] = g["MapName"].str.replace(r"\s*\(nn\)", "", regex=True).str.strip()
    g = g.sort_values("energy_GWh", ascending=False).reset_index(drop=True)
    g["rank_energy"] = range(1, len(g) + 1)
    keep = ["GMBA_V2_ID", "MapName", "label", "Name_ZH", "Level_04", "Countries", "sites", "energy_GWh",
            "rank_energy", "geometry"]
    g[keep].to_file(PROC / "mountain_ranges.gpkg", layer="ranges", driver="GPKG")
    # mountain systems (GMBA level 4), dissolved and clipped to MSEA (Fig. 2a, user 2026-11-29)
    sy = g.dissolve(by="Level_04", aggfunc={"sites": "sum", "energy_GWh": "sum"}).reset_index()
    sy["area_km2"] = sy.to_crs(6933).area / 1e6
    sy = sy.sort_values("area_km2", ascending=False).rename(columns={"Level_04": "system"})
    sy.to_file(PROC / "mountain_ranges.gpkg", layer="systems", driver="GPKG")
    # display version: GMBA mountain areas are patchy at map scale, so close small gaps (0.1 deg buffer in and
    # out), drop parts < 0.15 deg2 (~1,800 km2) and holes < 0.3 deg2, then clip to MSEA again
    from shapely.geometry import MultiPolygon, Polygon

    def tidy(geom):
        geom = geom.buffer(0.1).buffer(-0.1)
        parts = [q for q in getattr(geom, "geoms", [geom]) if q.area >= 0.15]
        parts = [Polygon(q.exterior, [h for h in q.interiors if Polygon(h).area >= 0.3]) for q in parts]
        return MultiPolygon(parts).intersection(u) if parts else None

    disp = sy.assign(geometry=sy.geometry.apply(tidy)).dropna(subset=["geometry"])
    disp.to_file(PROC / "mountain_ranges.gpkg", layer="systems_display", driver="GPKG")
    print(sy.drop(columns="geometry").to_string())
    print(g[keep[:-1]].head(10).to_string())


if __name__ == "__main__":
    main()
