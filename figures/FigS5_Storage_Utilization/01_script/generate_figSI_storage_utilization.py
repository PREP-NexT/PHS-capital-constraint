#!/usr/bin/env python3
"""Supplementary Fig. 5: energy capacity, full cycles per year and duration of PHS, battery storage and combined storage
in 2050, CONSTRAINED and UNCONSTRAINED.
Run prepare_figSI_capacity_utilization_data.py first. Usage (from 01_script/): python3 generate_figSI_storage_utilization.py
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
STEM, H = "figSI_storage_utilization", 126.0


def combined_storage(f: pd.DataFrame) -> pd.DataFrame:
    """PHS and battery storage as one fleet: sums of power, energy and discharge; duration and cycles from the sums."""
    g = f[f.group.isin(["PHS", "BESS"])].groupby(["scenario", "year"], as_index=False)[
        ["capacity_GW", "energy_GWh", "generation_TWh"]].sum()
    return g.assign(group="Storage", full_cycles_per_year=g.generation_TWh * 1e3 / g.energy_GWh)


def duration_row(ax: plt.Axes, values: dict[str, float], ticks: list[float], name: str) -> dict:
    """Third row of a storage column: duration [h] in 2050, each value written above its marker."""
    for j, scen in enumerate(u.SCEN):
        ax.scatter(j, values[scen], marker="D", s=18, color=u.SC[scen][0], edgecolors="white", linewidths=0.4, zorder=5)
    ax.set_ylim(0, ticks[-1]); ax.set_yticks(ticks)
    u.dot_labels(ax, values, " h")
    ax.set_ylabel("Duration [h]", fontsize=u.FS_SMALL, labelpad=1.5)
    ax.tick_params(axis="y", labelsize=u.FS_SMALL, length=2)
    ax.grid(axis="y", **u.GRID); ax.set_axisbelow(True)
    u.scenario_axis(ax)
    return dict(provider=name, metric="Duration [h]", **{u.NAMES[k]: v for k, v in values.items()})


def main() -> None:
    out = FIG / "02_runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    f = pd.read_csv(DATA / "fleet.csv")
    fleet = pd.concat([f, combined_storage(f)], ignore_index=True)
    fleet["duration_h"] = fleet["energy_GWh"] / fleet["capacity_GW"]
    fig = plt.figure(figsize=(u.W * u.MM, H * u.MM))
    columns = (("a", "PHS", "PHS", [0, 3000, 6000], [0, 50, 100], [0, 40, 80], "left"),
               ("b", "Battery storage", "BESS", [0, 500, 1000], [0, 200, 400], [0, 4, 8], "right"),     # v3 ranges
               ("c", "Combined storage (PHS and battery storage)", "Storage", [0, 3000, 6000], [0, 100, 200], [0, 20, 40], "left"))
    rows = []
    for k, (letter, name, group, e_ticks, c_ticks, d_ticks, side) in enumerate(columns):
        x = 16.0 + 61.0 * k
        energy = u.v50(fleet, group, "energy_GWh")
        ax_e, ax_c = u.axes_mm(fig, x, 80, 36, 36), u.axes_mm(fig, x, 49, 36, 24)
        spec = dict(name="", top=energy, tticks=e_ticks, tlabel="Energy capacity [GWh]",
                    bottom=u.v50(fleet, group, "full_cycles_per_year"), bticks=c_ticks, blabel="Cycles per year",
                    top_diff=f"{energy['BASELINE'] - energy['UNCONSTRAINED']:+,.0f}\nGWh".replace("-", "−"), side=side)
        rows += [{**r, "provider": name} for r in u.provider(ax_e, ax_c, spec)]
        ax_c.set_xticks([])                                      # scenario names sit under the duration row
        rows.append(duration_row(u.axes_mm(fig, x, 18, 36, 24), u.v50(fleet, group, "duration_h"), d_ticks, name))
        u.title(fig, x - 13.0, H - 0.8, letter, name)
    table = pd.DataFrame(rows)
    sheets = {"storage_2050": table, "fleet_all_years": f}
    u.save_pub(fig, out, STEM)
    u.write_outputs(FIG, out, STEM, Path(__file__).resolve(), sheets)
    u.sync_uptodate(FIG, out, Path(__file__).resolve())
    print(table.round(2).to_string())
    print(f"wrote {out}; 03_uptodate synced")


if __name__ == "__main__":
    main()
