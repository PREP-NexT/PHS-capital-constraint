#!/usr/bin/env python3
"""Supplementary Fig. (plant-level Fig. 6b): levelized cost of storage (LCOS) of every sited PHS plant, CONSTRAINED
(a) and MITIGATION (b), by country, stacked by cost component, with the LCOS including charging (diamond).

Components and colours as Fig. 6b (including-charging diamond yellow); continuous x axis since v3 (2026-12-23); countries in the SI order;
sites cheapest first within each country, followed by the country average (total discounted cost / total discounted
discharge, as Fig. 6b).
Input : ../00_data/raw/lcos_sites.csv (hard link of Fig6_PHS_Siting/00_data/processed/lcos_sites.csv).
        Site names as in Fig. 6a (v3, 2026-12-23): designs on the same two reservoirs are one site
        (site_identity.canonical_ids) and the Roman numerals are those of the Fig. 6a map (generate_fig6.renumber).
        v3 values: no axis break (all costs fit 0-130 USD/MWh).
Output: ../02_runs/<ts>/figSI_plant_lcos.{pdf,png}, _data.xlsx, provenance/; 03_uptodate mirrors the latest run.
Usage : python3 generate_figSI_plant_lcos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "FigSI_lib"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Fig6_PHS_Siting" / "01_script"))
import si_common as c  # noqa: E402
from site_identity import canonical_ids  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

FIG = Path(__file__).resolve().parents[1]
RAW = FIG / "00_data" / "raw" / "lcos_sites.csv"
PHS_LIGHT, DARK_YELLOW = "#56B4E9", "#E69F00"
COMP = [(["lcos_construction"], "Construction cost", c.PHS),             # as Fig. 6b (generate_fig6.py COMP)
        (["lcos_financing"], "Financing cost", PHS_LIGHT),
        (["lcos_fixed_om", "lcos_variable_om"], "Operation & maintenance cost", "#8C8C8C"),
        (["lcos_grid", "lcos_reinforcement", "lcos_road"], "Grid & road connection cost", DARK_YELLOW)]
CHARGE = "lcos_charging"
COUNTRIES = list(c.COUNTRIES)                                     # SI order; countries without sites are skipped
LOOP = {"CL": "closed-loop", "OL": "open-loop"}
DIAMOND = dict(marker="D", s=11, color="#F0E442", edgecolors="#9A7D00", linewidths=0.5)     # as Fig. 6b
X_LEFT, X_RIGHT, X_GAP = 135.0, (135.0, 135.0), 0.0                # v3: one continuous axis 0-135 USD/MWh
TICKS = [0, 20, 40, 60, 80, 100, 120]
SCEN = ["CONSTRAINED", "MITIGATION"]
W, H = 183.0, 215.0
AX_W = 40.0


ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def fig6_names(d: pd.DataFrame) -> pd.DataFrame:
    """Site names of the Fig. 6a map: one name per physical site (same reservoirs = same site, the CONSTRAINED design's
    position), Roman numerals north to south within one administrative unit (as generate_fig6.renumber)."""
    site = d["id"].map(canonical_ids(d))
    u = d[d["id"].isin(set(site))].drop_duplicates("id")[["id", "country", "admin_label", "latitude", "longitude"]]
    out = {}
    for _, g in u.groupby(["country", "admin_label"]):
        g = g.sort_values(["latitude", "longitude"], ascending=[False, True])
        for k, r in enumerate(g.itertuples()):
            out[r.id] = r.admin_label if len(g) == 1 else f"{r.admin_label} {ROMAN[k]}"
    return d.assign(fig6_label=site.map(out))


def rows(d: pd.DataFrame) -> pd.DataFrame:
    """Per scenario and country: sites (cheapest first) and the discharge-weighted country average."""
    d = d.copy()
    for cols, lab, _ in COMP:
        d[lab] = d[cols].fillna(0).sum(axis=1)
    labs = [lab for _, lab, _ in COMP]
    d["no_charge"] = d[labs].sum(axis=1)
    d["with_charge"] = d["no_charge"] + d[CHARGE].fillna(0)
    out = []
    for s in SCEN:
        for k in COUNTRIES:
            g = d[(d["scenario"] == s) & (d["country"] == k)].sort_values("no_charge")
            if g.empty:
                continue
            w = g["disc_discharge_MWh"].values
            avg = {x: float(np.sum(g[x].values * w) / w.sum()) for x in labs + ["no_charge", "with_charge"]}
            g = g.assign(is_avg=False, label=[f"{r.fig6_label} ({r.energy_GWh:,.0f} GWh, {r.duration_h:.0f} h, "
                                              f"{LOOP[r.site_type]})" for r in g.itertuples()])
            out += [g, pd.DataFrame([dict(scenario=s, country=k, is_avg=True, label=f"{k} average",
                                          energy_GWh=g["energy_GWh"].sum(), **avg)])]
    return pd.concat(out, ignore_index=True)


def bx(x: float) -> float:
    """Data -> plotted x on the broken axis."""
    if x <= X_LEFT:
        return x
    assert x >= X_RIGHT[0], f"{x} falls in the axis break"
    return X_LEFT + X_GAP + (x - X_RIGHT[0])


def row_positions(t: pd.DataFrame) -> list[float]:
    y, ys = 0.0, []
    for i, r in t.iterrows():
        if i and t.loc[i - 1, "country"] != r["country"]:
            y += 0.9
        ys.append(y)
        y += 1.0
    return ys


def panel(fig: plt.Figure, x_mm: float, t: pd.DataFrame, scen: str, y_max: float) -> None:
    t = t[t["scenario"] == scen].reset_index(drop=True)
    ys = row_positions(t)
    ax = c.axes_mm(fig, x_mm, 17, AX_W, H - 27)
    for yy, (_, r) in zip(ys, t.iterrows()):
        left = 0.0
        for _, lab, col in COMP:
            ax.barh(yy, r[lab], left=left, height=0.72, color=col, lw=0, zorder=3)
            left += r[lab]
        if r["is_avg"]:
            ax.barh(yy, left, height=0.72, facecolor="none", edgecolor=c.INK, lw=0.7, zorder=4)
        assert left <= X_LEFT - 4, f"bar of {r['label']} reaches the axis break"
        ax.scatter(bx(r["with_charge"]), yy, zorder=5, **DIAMOND)
        ax.text(left + 0.9, yy, f"{left:.1f}", va="center", ha="left", fontsize=c.FS - 2,
                fontweight="bold" if r["is_avg"] else "normal")
    ax.set_yticks(ys, t["label"], fontsize=c.FS - 1.7)
    for lab, yy in zip(ax.get_yticklabels(), ys):
        if lab.get_text().endswith("average"):
            lab.set_fontweight("bold")
    ax.set_ylim(y_max + 0.7, -1.2)                                  # same row height in both panels
    ax.set_xlim(0, bx(X_RIGHT[1]))
    ticks = TICKS
    ax.set_xticks([bx(v) for v in ticks], [str(v) for v in ticks], fontsize=c.FS - 1.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    for v in ticks[1:]:
        ax.axvline(bx(v), **c.GRID, zorder=0)
    ax.set_axisbelow(True)
    if X_GAP > 0:                                                     # break marks on the x axis (as Fig. 6b)
        tr = ax.get_xaxis_transform()
        edges = (X_LEFT + 0.6, X_LEFT + X_GAP - 0.6)
        ax.plot(edges, [0, 0], transform=tr, color="white", lw=2.0, zorder=10, clip_on=False)
        for xb in edges:
            ax.plot([xb - 0.8, xb + 0.8], [-0.006, 0.006], transform=tr, color=c.INK, lw=0.6, zorder=11,
                    clip_on=False)
    ax.set_xlabel("Levelized cost of storage [USD/MWh]", labelpad=2)
    for k in COUNTRIES:
        idx = [yy for yy, cc in zip(ys, t["country"]) if cc == k]
        if idx:
            ax.annotate(k, xy=(bx(X_RIGHT[1]), idx[0] - 0.55), xycoords="data", ha="right", va="bottom",
                        fontsize=c.FS - 0.5, fontweight="bold", color=c.GREY)
    box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    fig.text((box.x0 + box.x1) / 2, 1 - 6.0 / H, scen, ha="center", va="center", fontsize=c.FS_HEAD,
             fontweight="bold", color=c.SC_TXT[scen])              # centred over the whole panel, names included


def draw(t: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(W * c.MM, H * c.MM))
    y_max = max(row_positions(t[t["scenario"] == s].reset_index(drop=True))[-1] for s in SCEN)
    panel(fig, 51, t, "CONSTRAINED", y_max)
    panel(fig, 140, t, "MITIGATION", y_max)
    h = [Patch(color=col, lw=0) for _, _, col in COMP] + [
        Line2D([], [], marker="D", ls="", ms=4, color=DIAMOND["color"], markeredgecolor=DIAMOND["edgecolors"],
               markeredgewidth=0.5)]
    fig.legend(h, ["Construction", "Financing", "Operation & maintenance", "Grid & road connection",
                   "Including charging at 40 USD/MWh"], loc="lower center", bbox_to_anchor=(0.5, 1.0 / H), ncol=5,
               handlelength=1.0, handleheight=0.8, columnspacing=1.0, labelspacing=0.25, fontsize=c.FS - 0.5)
    return fig


def main() -> None:
    run = c.Run(__file__, "figSI_plant_lcos")
    t = rows(fig6_names(pd.read_csv(RAW)))
    assert (t[~t["is_avg"]].groupby("scenario").size() == pd.Series({"CONSTRAINED": 10, "MITIGATION": 34})).all()
    run.save(draw(t))
    keep = ["scenario", "country", "is_avg", "label", "id", "site_type", "duration_h", "energy_GWh", "power_MW",
            "build_year", "used_fraction"] + [lab for _, lab, _ in COMP] + ["no_charge", "with_charge"]
    run.finish({"lcos_USD_per_MWh": t[keep].round(3)}, [RAW])


if __name__ == "__main__":
    main()
