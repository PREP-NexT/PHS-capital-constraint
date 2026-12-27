#!/usr/bin/env python3
"""Existing PHS plants in mainland Southeast Asia (Fig. 5, user rules 2026-11-16): operating plants and plants under
construction (Bac Ai); pre-construction and announced projects are dropped.

Source: Global Energy Monitor, Global Hydropower Tracker (March 2026), Technology Type = 'pumped storage', MSEA
countries. v3 (2026-12-23, user): all four plants are EXISTING PHS of the model from 2030: the PREP-SHOT technology
'6-hour PSH' holds Srinagarind 360 MW, Bhumibol 171 MW and Lam Ta Khong 1,000 MW (Thailand, 1.53 GW) and Bac Ai
1,200 MW (Vietnam, commission 2029, first unit Dec 2029; designed for 7 h = 8.4 GWh, held at 6 h = 7.2 GWh), see
1_data/input_v3_20261223 tech_existing.csv and README 5.5. Their capacity is therefore not in the new-build targets
(technologies with ' CL ' / ' OL ' in the name) and nothing is deducted. The plants are drawn in grey on the maps
('Existing PHS'), left out of the LCOS and of the new-capacity inset. New sites must not overlap them: a candidate is
excluded when its footprint lies within BUFFER_M of a plant point (no reservoir outlines available).
Writes ../00_data/processed/existing_planned_phs.csv. Usage (from 01_script/): python3 existing_phs.py
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

FIG = Path(__file__).resolve().parents[1]
RAW, PROC = FIG / "00_data" / "raw", FIG / "00_data" / "processed"
MSEA = {"Thailand", "Vietnam", "Laos", "Myanmar", "Cambodia"}
BUFFER_M = 5_000.0
DURATION_H = {}                                                # v3: all plants at the model's 6 h (Bac Ai design 7 h)
DESIGN_DURATION_H = {"Bac Ai": 7.0}                            # user, 2026-11-16 (8.4 GWh), for reference only
LOOP = {"Bac Ai": "OL"}                                        # user, 2026-11-16: Bac Ai is open loop
DEFAULT_DURATION_H = 6.0                                       # operating Thai plants: PREP-SHOT '6-hour PSH' (as Fig. 2)
KEEP_STATUS = {"operating", "construction"}                    # user 2026-11-16: drop pre-construction and announced


def overlaps_existing(fp: gpd.GeoDataFrame, plants: gpd.GeoDataFrame, buffer_m: float = BUFFER_M) -> set:
    """Ids of candidate footprints (metric CRS, column 'id') within buffer_m of any plant point."""
    if plants.empty:
        return set()
    zone = gpd.GeoDataFrame(geometry=plants.to_crs(fp.crs).buffer(buffer_m), crs=fp.crs)
    hit = gpd.sjoin(fp[["id", "geometry"]], zone, predicate="intersects", how="inner")
    return set(hit["id"])


def load_plants() -> pd.DataFrame:
    d = pd.read_excel(RAW / "gem" / "Global-Hydropower-Tracker-March-2026.xlsx", sheet_name="Data")
    d = d[d["Country/Area 1"].isin(MSEA) & (d["Technology Type"] == "pumped storage") & d["Status"].isin(KEEP_STATUS)]
    d = d.rename(columns={"Project Name": "name", "Country/Area 1": "country", "Capacity (MW)": "power_MW",
                          "Status": "status", "Start Year": "start_year", "Latitude": "latitude",
                          "Longitude": "longitude"})
    d["name"] = d["name"].str.replace(r" (Pumped Storage )?hydroelectric plant$", "", regex=True)
    d["duration_h"] = d["name"].map(DURATION_H).fillna(DEFAULT_DURATION_H)
    d["energy_GWh"] = d["power_MW"] * d["duration_h"] / 1e3
    d["site_type"] = d["name"].map(LOOP)
    d["design_duration_h"] = d["name"].map(DESIGN_DURATION_H).fillna(d["duration_h"])
    # v3: PREP-SHOT holds all four as existing '6-hour PSH' (Bac Ai from its 2029 commission), nothing is deducted
    d["in_model"] = True
    d["existing_from"] = d["start_year"].clip(lower=2029).where(d["status"] == "construction", d["start_year"])
    return d[["name", "country", "status", "start_year", "existing_from", "power_MW", "duration_h",
              "design_duration_h", "energy_GWh", "site_type", "in_model", "latitude", "longitude"]].reset_index(drop=True)


def main() -> None:
    p = load_plants()
    p.to_csv(PROC / "existing_planned_phs.csv", index=False)
    print(p.to_string(index=False))


if __name__ == "__main__":
    main()
