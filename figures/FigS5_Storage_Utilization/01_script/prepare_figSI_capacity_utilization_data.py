#!/usr/bin/env python3
"""Supplementary Figs. 5-6 (storage, solar PV, wind and gas capacity and operation in 2050): data preparation from the
v3 PREP-SHOT runs (2026-12-23).

Uses the v3 builders of ../../Fig3_Impact/01_script/prepare_fig3_data.py (v3_results.open_run: costs in 2025 present
value; inputs from 1_data/input_v3_20261223). The scenario key of the CONSTRAINED run is written as BASELINE, the key
FigSI_lib/utilization.py expects (labels say CONSTRAINED).
Writes ../00_data/processed/: cost_components.csv, fleet.csv, vre_curtailment.csv (hard links in
../../FigS6_VRE_Gas_Utilization/00_data/processed), hydro_diurnal_2050.csv, hydro_operation.csv,
generation_profile_2050.csv.
Usage (from 01_script/): python3 prepare_figSI_capacity_utilization_data.py   (about 1 min)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

FIG = Path(__file__).resolve().parents[1]
OUT = FIG / "00_data" / "processed"
sys.path.insert(0, str(FIG.parent / "Fig3_Impact" / "01_script"))
import prepare_fig3_data as P  # noqa: E402

KEY = {"CONSTRAINED": "BASELINE", "UNCONSTRAINED": "UNCONSTRAINED"}
BUILDERS = {"cost_components": P.cost_components, "fleet": P.fleet, "vre_curtailment": P.curtailment,
            "hydro_diurnal_2050": P.hydro_diurnal, "hydro_operation": P.hydro_operation,
            "generation_profile_2050": P.generation_profile}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    parts: dict[str, list[pd.DataFrame]] = {k: [] for k in BUILDERS}
    for scen, key in KEY.items():
        ds = P.open_run(scen)
        for name, f in BUILDERS.items():
            parts[name].append(f(ds, key))
        ds.close()
    for name, frames in parts.items():
        pd.concat(frames, ignore_index=True).to_csv(OUT / f"{name}.csv", index=False)   # in place (keeps links)
    c = pd.concat(parts["cost_components"]).pivot_table(index="scenario", values="bnUSD", aggfunc="sum")
    print("system cost (bn USD, 2025 PV):", c["bnUSD"].round(2).to_dict())
    v = pd.concat(parts["vre_curtailment"]).groupby(["scenario", "year"])[["available_TWh", "curtailed_TWh"]].sum()
    print((100 * v["curtailed_TWh"] / v["available_TWh"]).round(1).unstack())


if __name__ == "__main__":
    main()
