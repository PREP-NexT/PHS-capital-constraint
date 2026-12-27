#!/usr/bin/env python3
"""Supplementary Fig. 15: country-level levelized cost of storage (LCOS) of new PHS, CONSTRAINED and UNCONSTRAINED,
drawn with the code of Fig. 6b (2026-12-03).

Input : ../00_data/raw/lcos_sites.csv (Fig. 6 siting) and lcos_sites_unconstrained.csv (case UNCONSTRAINED of
Fig6_PHS_Siting/01_script/run_unconstrained_case.py).
Usage : python3 generate_figSI_country_lcos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(RESULTS / "FigSI_lib"), str(RESULTS / "Fig6_PHS_Siting" / "01_script")]

import si_common as c  # noqa: E402
import generate_fig6 as g  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

RAW = Path(__file__).resolve().parents[1] / "00_data" / "raw"
SCEN = ("CONSTRAINED", "UNCONSTRAINED")
W, H = 120.0, 142.0                              # figure size [mm]
AX_X, AX_W = 36.0, 70.0
X_LEFT, X_RIGHT = 55.0, (70.0, 110.0)          # broken x axis [USD/MWh] (v3, 2026-12-23; as Fig. 6b)
TICKS = (0, 10, 20, 30, 40, 50, 80, 90, 100)
X_PLOT_MAX = 99.5
SHORT = {"Construction cost": "Construction", "Financing cost": "Financing",
         "Operation & maintenance cost": "Operation & maintenance",
         "Grid & road connection cost": "Grid & road connection"}


def draw(lc: pd.DataFrame) -> tuple[plt.Figure, pd.DataFrame]:
    g.W, g.XB_L, g.XB_R, g.NOTE_X = W, X_LEFT, X_RIGHT, 33.0
    g.SC = {**g.SC, "UNCONSTRAINED": "#B8860B"}
    cv = g.Canvas(H)
    countries = [k for k in g.LCOS_COUNTRIES if (lc["country"] == k).any()]
    groups = {k: [(s, g.lcos_summary(lc, k, s)) for s in SCEN if ((lc["country"] == k) & (lc["scenario"] == s)).any()]
              for k in countries}
    handles = [Patch(color=col, lw=0, label=SHORT[lab]) for _, lab, col in g.NC] + [
        Line2D([], [], ls="", marker="D", markersize=4.5, color="#F0E442", markeredgecolor="#9A7D00",
               markeredgewidth=0.6, label="Including charging")]
    cv.fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - 1.0 / H), ncol=3, fontsize=g.FS,
                  handlelength=1.0, handleheight=0.8, columnspacing=1.0, frameon=False)
    y_top, y_bottom, gap = H - 12.0, 13.0, 0.8
    spans = {k: (len(v) - 1) * (g.B_PAD_ROWS + 1.0) + g.B_PAD_ROWS + 1.2 for k, v in groups.items()}
    row = (y_top - y_bottom - gap * (len(countries) - 1)) / sum(spans.values())
    rows, top = [], y_top
    for k, country in enumerate(countries):
        span = spans[country]
        block = span * row
        ax = cv.ax(AX_X, top - block, AX_W, block)
        extent = g.inset_summary(ax, groups[country], X_PLOT_MAX, show_x=k == len(countries) - 1, note=k == 0,
                                 alt="UNCONSTRAINED", ticks_x=TICKS)
        assert abs(extent - span) < 1e-6
        ax.set_xlim(0, float(g.bx(X_RIGHT[1])))
        to_mm = lambda v: top - block + block * (span - 0.6 - v) / span          # noqa: E731
        y0, y1 = to_mm(-0.45), to_mm((len(groups[country]) - 1) * (g.B_PAD_ROWS + 1.0) + 0.45)
        cv.fig.add_artist(Line2D([8 / W, 7 / W, 7 / W, 8 / W], [y0 / H, y0 / H, y1 / H, y1 / H], color=g.INK, lw=0.6))
        cv.fig.text(5.6 / W, (y0 + y1) / 2 / H, country, rotation=90, fontsize=g.FS_HEAD, fontweight="bold",
                    ha="right", va="center", color=g.INK)
        rows += [d.assign(scenario=s) for s, d in groups[country]]
        top -= block + gap
    return cv.fig, pd.concat(rows, ignore_index=True)


def main() -> None:
    inputs = [RAW / "lcos_sites.csv", RAW / "lcos_sites_unconstrained.csv"]
    base, unc = (pd.read_csv(p) for p in inputs)
    lc = pd.concat([base[base["scenario"] == SCEN[0]], unc], ignore_index=True)
    run = c.Run(__file__, "figSI_country_lcos")
    fig, table = draw(lc)
    run.save(fig)
    run.finish({"lcos_summary": table.round(3)}, inputs)
    print(table[["country", "scenario", "lcos_USD_per_MWh"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
