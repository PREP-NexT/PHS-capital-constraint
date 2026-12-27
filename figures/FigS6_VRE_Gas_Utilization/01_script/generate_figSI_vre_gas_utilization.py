#!/usr/bin/env python3
"""Supplementary Fig. 6: capacity of solar PV, wind and gas with curtailment (solar PV, wind) and capacity factor (gas)
in 2050, CONSTRAINED and UNCONSTRAINED.
Data: hard links of the processed files of FigS5_Storage_Utilization. Usage (from 01_script/): python3 generate_figSI_vre_gas_utilization.py
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
sys.path.insert(0, str(FIG.parent / "FigSI_lib"))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import utilization as u  # noqa: E402

DATA = FIG / "00_data" / "processed"
STEM, H = "figSI_vre_gas_utilization", 92.0


def main() -> None:
    out = FIG / "02_runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    f = pd.read_csv(DATA / "fleet.csv")
    cur = pd.read_csv(DATA / "vre_curtailment.csv")
    gcf = u.v50(f, "Gas", "capacity_factor_pct")
    fig = plt.figure(figsize=(u.W * u.MM, H * u.MM))
    specs = (("a", "Solar PV", dict(top=u.v50(f, "Solar", "capacity_GW"), tticks=[0, 400, 800],
                                   bottom=u.curt50(cur, ["SolarPV"]), blabel="Curtailment [%]")),
             ("b", "Wind", dict(top=u.v50(f, "Wind", "capacity_GW"), tticks=[0, 150, 300],                    # v3 ranges
                               bottom=u.curt50(cur, ["OnshoreWind", "OffshoreWind_Fixed", "OffshoreWind_Floating"]), blabel="Curtailment [%]")),
             ("c", "Gas", dict(top=u.v50(f, "Gas", "capacity_GW"), tticks=[0, 60, 120], bottom=gcf,
                              blabel="Capacity factor [%]",
                              bottom_diff=f"{gcf['BASELINE'] - gcf['UNCONSTRAINED']:+.1f}%", bottom_side="above")))
    rows = []
    for k, (letter, name, spec) in enumerate(specs):
        x = 16.0 + 61.0 * k
        spec = dict(spec, name="", tlabel="Capacity [GW]", bticks=[0, 15, 30], bdecimals=1)
        found = u.provider(u.axes_mm(fig, x, 46, 36, 36), u.axes_mm(fig, x, 18, 36, 22), spec)
        rows += [{**r, "provider": name} for r in found]
        u.title(fig, x - 13.0, H - 0.8, letter, name)
    table = pd.DataFrame(rows)
    sheets = {"vre_gas_2050": table, "fleet_all_years": f, "curtailment": cur}
    u.save_pub(fig, out, STEM)
    u.write_outputs(FIG, out, STEM, Path(__file__).resolve(), sheets)
    u.sync_uptodate(FIG, out, Path(__file__).resolve())
    print(table.round(2).to_string())
    print(f"wrote {out}; 03_uptodate synced")


if __name__ == "__main__":
    main()
