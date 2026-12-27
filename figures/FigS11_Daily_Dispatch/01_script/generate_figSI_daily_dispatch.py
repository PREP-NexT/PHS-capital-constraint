#!/usr/bin/env python3
"""Supplementary Figure 13 (country breakdown of Fig. 3c; folder FigS11): mean hourly generation (+) and storage charging (-) by
technology in the dry season (Nov-Apr) and the wet season (May-Oct), UNCONSTRAINED and CONSTRAINED, for each country
in 2050 (moderate battery costs).

Design and label rules of Fig. 4c (Fig3_Impact/01_script/variant_fig3_split.c_labels4). The label rules work in the
units of Fig. 4c (peak about 400 GW in the v3 runs), so each country is drawn scaled to that height and its y ticks are written in
true GW; labels give the true daily energy. Net imports (+) and exports (-), which Fig. 4c does not have, are grey
cross-hatched.
Input : v3 runs MSEA_{CONSTRAINED,UNCONSTRAINED}_v3.nc (2026-12-23; opened with data_v3_20261223/v3_results.py,
        hard links in ../00_data/raw/results).
Output: ../02_runs/<ts>/figSI_daily_dispatch.{pdf,png}, _data.xlsx, provenance/; 03_uptodate mirrors the latest run.
Usage : python3 generate_figSI_daily_dispatch.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "FigSI_lib"))
import si_common as c  # noqa: E402
import si_panels as p  # noqa: E402
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

import generate_fig3 as g3  # noqa: E402  (path added by si_panels)
import variant_fig3_split as vs  # noqa: E402

mpl.rcParams.update(p._style)

FIG = Path(__file__).resolve().parents[1]
RAW = FIG / "00_data" / "raw" / "results"
RUNS = {"UNCONSTRAINED": "MSEA_UNCONSTRAINED_v3.nc", "CONSTRAINED": "MSEA_CONSTRAINED_v3.nc"}
SEASONS = [("Dry (Nov–Apr)", "Dry season\n(Nov–Apr)"), ("Wet (May–Oct)", "Wet season\n(May–Oct)")]
IMPORT_STYLE = dict(facecolor="#F2F2F2", edgecolor="#8C8C8C", hatch="xxxx", lw=0)
W, H = 180.0, 212.0
PANEL_W, PANEL_H = 34.0, 26.0
PITCH = 68.5                                                    # mm between rows of countries
PEAK = 400.0                                                    # v3: as Fig. 4c; drawing height of a country's highest hour
LABEL_SHARE = 0.07                                              # smaller bands are left to the legend


def profiles(ds, scen: str, country: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Long table (scenario, season, hour, group, flow, GW) and net imports (season, hour, GW)."""
    gen, chg, imp = c.hourly_zone(ds, country)
    rows, imports = [], []
    for season, mask in zip((s for s, _ in SEASONS), c.season_masks().values()):
        for flow, frame, sign in (("generation", gen, 1.0), ("charging", chg, -1.0)):
            mean = frame[mask].groupby(c.HOUR[mask]).mean() * sign
            rows += [dict(scenario=scen, season=season, hour=int(h), group=k, flow=flow, GW=float(v))
                     for k in mean.columns for h, v in mean[k].items()]
        mean = pd.Series(imp[mask]).groupby(c.HOUR[mask]).mean()
        imports += [dict(scenario=scen, season=season, hour=int(h), GW=float(v)) for h, v in mean.items()]
    return pd.DataFrame(rows), pd.DataFrame(imports)


def extent(prof: pd.DataFrame, imports: pd.DataFrame) -> tuple[float, float]:
    """Highest stacked generation plus imports and lowest charging plus exports [GW] over all panels."""
    key = ["scenario", "season", "hour"]
    up = prof[prof.flow == "generation"].groupby(key).GW.sum() + imports.set_index(key).GW.clip(lower=0)
    down = prof[prof.flow == "charging"].groupby(key).GW.sum() + imports.set_index(key).GW.clip(upper=0)
    return float(up.max()), float(down.min())


def panel(fig, ax: plt.Axes, prof: pd.DataFrame, imports: pd.DataFrame, daily: pd.Series, scen: str, season: str,
          factor: float, limits: tuple[float, float]) -> None:
    scaled = prof.assign(GW=prof.GW * factor)
    g3.panel_profile(ax, scaled, scen, season, show_y=True, labels=False, header=False)
    imp = imports[(imports.scenario == scen) & (imports.season == season)].set_index("hour").GW * factor
    imp = imp.reindex(range(24)).values
    bands = vs.bands_of(scaled, scen, season)
    hours = np.arange(24)
    top = bands["_top"].copy()
    ax.fill_between(hours, top, top + np.clip(imp, 0, None), zorder=2.2, **IMPORT_STYLE)
    charge_low = bands["BESS_chg"][0].copy()
    ax.fill_between(hours, charge_low, charge_low + np.clip(imp, None, 0), zorder=2.2, **IMPORT_STYLE)
    bands["_top"] = top + np.clip(imp, 0, None)
    peak = float(bands["_top"].max())
    must = []
    for k in ("BESS", "BESS_chg", "Solar", "Wind", "PHS", "PHS_chg", "Hydro", "Coal", "Gas"):
        low, high = bands[k]
        if np.abs(high - low).max() >= LABEL_SHARE * peak:
            must.append(k)
    energy = lambda g: f"({daily.get((scen, season, g), 0.0):,.0f} GWh)"
    texts = {k: f"{vs.LAB_NAME[k]}\n{energy(k)}" for k in ("Solar", "Hydro", "Gas", "Wind", "Coal")}
    ax.grid(False)
    ax.set_xlim(0, 23)
    ax.set_ylim(*[v * factor for v in limits])
    for key in vs.c_labels4(fig, ax, bands, must, texts):
        print(f"  label not placed: {scen} {season} {key}")
    ticks = [t for t in MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(*limits)
             if limits[0] <= t <= limits[1]]
    ax.set_yticks([t * factor for t in ticks], [f"{t:g}" for t in ticks])
    ax.tick_params(axis="y", labelsize=c.FS - 1.5)


def draw(data: dict) -> plt.Figure:
    g3.W, g3.H = W, H
    fig = plt.figure(figsize=(W * c.MM, H * c.MM))
    for i, country in enumerate(c.COUNTRIES):
        col, row = i % 2, i // 2
        x0 = 17.0 + col * 90.0
        top = H - 12.5 - row * PITCH
        prof, imports = data[country]
        high, low = extent(prof, imports)
        factor = PEAK / high
        limits = (low * 1.0 - 0.34 * high, 1.30 * high)         # head and foot room for the outside labels
        daily = prof[prof.flow == "generation"].groupby(["scenario", "season", "group"]).GW.sum()
        fig.text((x0 + PANEL_W + 1.0) / W, (top + 6.6) / H, country, ha="center", va="bottom", fontsize=c.FS_HEAD,
                 fontweight="bold")
        for j, (season, head) in enumerate(SEASONS):
            for k, scen in enumerate(RUNS):
                ax = c.axes_mm(fig, x0 + j * (PANEL_W + 2.0), top - (k + 1) * PANEL_H - k * 1.5, PANEL_W, PANEL_H)
                panel(fig, ax, prof, imports, daily, scen, season, factor, limits)
                ax.set_xticks([0, 6, 12, 18], ["0", "6", "12", "18"] if k else [""] * 4)
                if j:
                    ax.set_yticklabels([])
                else:
                    fig.text((x0 - 9.0) / W, (top - k * (PANEL_H + 1.5) - PANEL_H / 2) / H, scen, rotation=90,
                             ha="center", va="center", fontsize=c.FS - 1, fontweight="bold", color=c.SC_TXT[scen])
                if k == 0:
                    ax.set_title(head, fontsize=c.FS - 1, fontweight="bold", pad=2, linespacing=1.05)
        if i + 2 >= len(c.COUNTRIES):                              # lowest block of each column
            fig.text((x0 + PANEL_W + 1.0) / W, (top - 2 * PANEL_H - 7.6) / H, "Hour of day", ha="center",
                     va="bottom", fontsize=c.FS, fontweight="bold")
    for row in range(3):
        mid = H - 12.5 - row * PITCH - PANEL_H - 0.75
        fig.text(2.8 / W, mid / H, "Generation (+) and charging (−) [GW]", rotation=90, ha="center", va="center",
                 fontsize=c.FS, fontweight="bold")
    keys = ["PHS", "BESS", "Solar", "Wind", "Hydro", "Other", "Gas", "Coal"]
    handles = [Patch(color=g3.STACK_COL[k], alpha=1.0 if k in ("PHS", "BESS") else c.PALE, lw=0) for k in keys]
    handles += [Patch(facecolor="white", edgecolor=g3.STACK_COL[k], hatch="//////", lw=0.4) for k in ("PHS", "BESS")]
    handles += [Patch(**IMPORT_STYLE)]
    labels = [c.NAMES[k] for k in keys] + ["PHS charging", "Battery storage charging",
                                           "Net imports (+) / exports (−)"]
    fig.legend(handles, labels, loc="center", bbox_to_anchor=((107 + PANEL_W + 1.0) / W, (H - 12.5 - 2 * PITCH - PANEL_H) / H),
               ncol=2, handlelength=1.2, handleheight=0.9, columnspacing=1.2, labelspacing=0.5, fontsize=c.FS)
    return fig


def main() -> None:
    run = c.Run(__file__, "figSI_daily_dispatch")
    sets = {s: c.open_v3(s) for s in RUNS}
    data = {}
    for country in c.COUNTRIES:
        parts = [profiles(ds, s, country) for s, ds in sets.items()]
        data[country] = (pd.concat([a for a, _ in parts]), pd.concat([b for _, b in parts]))
    run.save(draw(data))
    run.finish({"generation_charging_GW": pd.concat([a.assign(country=k) for k, (a, _) in data.items()]).round(4),
                "net_import_GW": pd.concat([b.assign(country=k) for k, (_, b) in data.items()]).round(4)},
               [RAW / f for f in RUNS.values()] + [p.LIB_SCRIPT, p.FIG3_SCRIPT, p.FIG3_SCRIPT.with_name(
                   "variant_fig3_split.py")])


if __name__ == "__main__":
    main()
