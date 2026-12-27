#!/usr/bin/env python3
"""Supplementary Figure 12 (country breakdown of Fig. 3b; folder FigS10): monthly operation of each country's storage fleet (PHS and
battery storage combined), UNCONSTRAINED (top) and CONSTRAINED (bottom), moderate battery costs.

Monthly generation (discharge; black, solid) and charging (gray, dashed), each divided by its annual mean; the
dotted box marks the wet season (May-Oct). Design follows Fig. 4b.
Input : v3 runs MSEA_{CONSTRAINED,UNCONSTRAINED}_v3.nc (2026-12-23; opened with data_v3_20261223/v3_results.py,
        hard links in ../00_data/raw/results).
Output: ../02_runs/<ts>/figSI_storage_operation.{pdf,png}, _data.xlsx, provenance/; 03_uptodate mirrors it.
Usage : python3 generate_figSI_storage_operation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "FigSI_lib"))
import si_common as c  # noqa: E402
import si_panels as p  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

FIG = Path(__file__).resolve().parents[1]
RAW = FIG / "00_data" / "raw" / "results"
RUNS = {"UNCONSTRAINED": "MSEA_UNCONSTRAINED_v3.nc", "CONSTRAINED": "MSEA_CONSTRAINED_v3.nc"}
GEN, CHG = "#000000", "#9A9A9A"                               # as Fig. 4b
W, H = 180.0, 157.0
PANEL_W, PANEL_H = 43.0, 28.0
MONTHS = list("JFMAMJJASOND")


def monthly(ds, zone: str) -> pd.DataFrame:
    """Monthly storage-fleet generation and charging, each divided by its annual mean."""
    storage = [t for t in c.techs(ds) if c.group(t) in ("PHS", "BESS")]
    gen = ds.gen.sel(year=2050, zone=zone, tech=storage).sum("tech").isel(month=0).values
    chg = ds.charge.sel(year=2050, zone=zone, tech=storage).sum("tech").isel(month=0).values
    d = pd.DataFrame({"generation": gen, "charging": chg}).groupby(c.MONTH).sum()
    return d / d.mean() if d["generation"].sum() > 1 else d * float("nan")


def draw(data: dict) -> plt.Figure:
    fig = plt.figure(figsize=(W * c.MM, H * c.MM))
    for i, country in enumerate(c.COUNTRIES):
        # y range per country (v3, 2026-12-23): Laos's small CONSTRAINED fleet (0.13 GW PHS) peaks at 3.5 x mean
        values = pd.concat([data[(s_, country)] for s_ in RUNS]).stack()
        ymin = min(0.4, values.min() - 0.05) if len(values) else 0.4
        ymax = max(1.6, values.max() + 0.05) if len(values) else 1.6
        if ymax > 2.0:
            ymin = 0.0
        yt = [0.5, 1.0, 1.5] if ymax <= 2.0 else list(range(0, int(ymax) + 1))
        col, row = i % 3, i // 3
        x = 20.0 + col * 54.5
        top = H - 12.0 - row * 74.0
        axes = []
        for k, scen in enumerate(RUNS):
            ax = c.axes_mm(fig, x, top - (k + 1) * PANEL_H - k * 3.0, PANEL_W, PANEL_H)
            axes.append(ax)
            d = data[(scen, country)]
            ax.axhline(1.0, color=c.INK, lw=0.5, ls=(0, (3, 2)), zorder=2)
            if d["generation"].notna().any():
                ax.plot(range(12), d["generation"], color=GEN, lw=1.0, marker="o", ms=1.8, zorder=4)
                ax.plot(range(12), d["charging"], color=CHG, lw=1.0, ls=(0, (2.5, 1.2)), marker="o", ms=1.8,
                        zorder=3)
            ax.set_xlim(-0.4, 11.4)
            ax.set_ylim(ymin, ymax)
            ax.set_yticks(yt, [f"{t:.1f}" if ymax <= 2.0 else f"{t:.0f}" for t in yt])
            ax.set_xticks(range(12), MONTHS if k else [""] * 12, fontsize=c.FS - 1)
            ax.text(-0.17, 0.5, scen, transform=ax.transAxes, rotation=90, ha="center", va="center",
                    fontsize=c.FS - 1, fontweight="bold", color=c.SC_TXT[scen])
        axes[1].set_xlabel("Month", labelpad=1)
        axes[0].set_title(country, fontsize=c.FS_HEAD, fontweight="bold", pad=4)
        if all(data[(scen, country)]["generation"].isna().all() for scen in RUNS):
            continue                                          # no storage fleet: no wet-season box
        (x0, y1), (x1, _) = (axes[0].transData.transform((3.55, ymax - 0.03)),
                             axes[0].transData.transform((9.45, ymax)))
        y0 = axes[1].transData.transform((3.55, ymin + 0.02))[1]
        inv = fig.transFigure.inverted()
        (fx0, fy0), (fx1, fy1) = inv.transform((x0, y0)), inv.transform((x1, y1))
        fig.add_artist(Rectangle((fx0, fy0), fx1 - fx0, fy1 - fy0, transform=fig.transFigure, fill=False,
                                 edgecolor=c.INK, lw=0.6, ls=(0, (1, 1.2)), zorder=10))   # wet-season box (Fig. 3)
    for row in range(2):
        mid = H - 12.0 - row * 74.0 - PANEL_H - 1.5
        fig.text(4.0 / W, mid / H, "Operation profile of storage fleet (normalized)", rotation=90, ha="center",
                 va="center", fontsize=c.FS, fontweight="bold")
    handles = [Line2D([], [], color=GEN, lw=1.0, marker="o", ms=1.8),
               Line2D([], [], color=CHG, lw=1.0, ls=(0, (2.5, 1.2)), marker="o", ms=1.8),
               Line2D([], [], color=c.INK, lw=0.6, ls=(0, (1, 1.2)))]
    fig.legend(handles, ["Generation (discharge)", "Charging", "Wet season (May–Oct)"], loc="center",
               bbox_to_anchor=((129 + PANEL_W / 2) / W, (H - 12.0 - 74.0 - PANEL_H) / H), handlelength=2.2,
               labelspacing=0.8, fontsize=c.FS)
    return fig


def main() -> None:
    run = c.Run(__file__, "figSI_storage_operation")
    data, rows = {}, []
    for scen, f in RUNS.items():
        ds = c.open_v3(scen)
        for country in c.COUNTRIES:
            data[(scen, country)] = monthly(ds, country)
            rows.append(data[(scen, country)].reset_index(names="month").assign(scenario=scen, country=country))
    run.save(draw(data))
    run.finish({"monthly_normalized": pd.concat(rows).round(4)},
               [RAW / f for f in RUNS.values()] + [p.LIB_SCRIPT])


if __name__ == "__main__":
    main()
