#!/usr/bin/env python3
"""Supplementary Fig. 2: a, capital cost of candidate PHS sites (box chart, loops merged);
b, number of sites; c, energy capacity (loops merged); d, storage duration of the sites (box chart with the average, 2026-12-03).

Input : ../00_data/raw/phs_sites.csv (hard link of Fig2_Finance_in_MSEA/00_data/processed/phs_sites.csv;
        the same 3,527 sites as Fig. 2a: ANU closed-loop pairs AAA-A non-overlapping, both reservoirs in the
        site's country (2026-12-14) + open-loop sites after
        the 250 USD/MWh screening, outside protected areas).
Output: ../02_runs/<ts>/figS1.{pdf,png}, figS1_data.xlsx, provenance/; 03_uptodate mirrors the latest run.
Boxes: 25th-75th percentile with median; whiskers: 1st-99th percentile (the range quoted in the text).
Usage: python generate_figS1.py
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from datetime import datetime
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

mpl.use("Agg")
HERE = Path(__file__).resolve().parent
FIG = HERE.parent
RAW = FIG / "00_data" / "raw" / "phs_sites.csv"
OUT = FIG / "02_runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
MM = 1 / 25.4
W, H = 183.0, 142.0
INK, GREY = "#333333", "#777777"
PHS = "#0072B2"
BOX_FILL = "#C6DBEF"                                   # paler box fill, no frame (user 2026-11-29)
MEAN_COL = "#D55E00"                                   # average duration marker (d), colour-blind safe
RAW_CL = FIG / "00_data" / "raw" / "cl_msea_planet_aaa_a_nonoverlap.csv"
RAW_OL = FIG / "00_data" / "raw" / "ol_phs_combined_202510.xlsx"
MEDIAN = "#08306B"                                     # dark-blue median line
LOOP = {"Closed-loop": ("#0072B2", "Closed loop"), "Open-loop": ("#9ECAE9", "Open loop")}   # b only
COUNTRIES = ["Thailand", "Vietnam", "Myanmar", "Laos"]                # SI order (user 2026-11-30); Cambodia: no site
SYSTEMS_GPKG = FIG / "00_data" / "raw" / "mountain_ranges.gpkg"
OUTSIDE = "Outside mountain systems"
ROWS: list[str] = []                     # set in main(): MSEA, countries, mountain systems (user 2026-11-29)
GROUP_END: list[int] = []                # last row index of each group (dashed separators)
FS, FS_HEAD, FS_LETTER = 7, 8, 9
PCT = (0.01, 0.25, 0.5, 0.75, 0.99)
mpl.rcParams.update({
    "font.family": "Myriad Pro", "axes.labelweight": "bold", "pdf.fonttype": 42, "svg.fonttype": "none",
    "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "xtick.major.size": 2.5, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
})
Y0, AH = 11.0, 125.0                                 # axes bottom and height [mm]
X_LEFT = -28.0                                       # USD/kWh: room left of 0 for the 1st-percentile labels


def sel(s: pd.DataFrame, row: str) -> pd.DataFrame:
    if row == ROWS[0]:
        return s
    return s[s["country"] == row] if row in COUNTRIES else s[s["system"] == row]


def add_system(s: pd.DataFrame) -> pd.DataFrame:
    """GMBA level-4 mountain system of each site (point in polygon); OUTSIDE when in none."""
    import geopandas as gpd
    sy = gpd.read_file(SYSTEMS_GPKG, layer="systems").to_crs(4326)
    p = gpd.GeoDataFrame(s, geometry=gpd.points_from_xy(s.longitude, s.latitude), crs=4326)
    j = gpd.sjoin(p, sy[["system", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated()]
    return s.assign(system=j["system"].fillna(OUTSIDE).str.replace(" (SE Asia)", "", regex=False).values)


def add_duration(s: pd.DataFrame) -> pd.DataFrame:
    """Storage duration [h] of each site (Adjusted_Duration of the source datasets), matched on type, position and energy."""
    cl = pd.read_csv(RAW_CL).rename(columns={"mid_lat": "latitude", "mid_lon": "longitude", "Energy (GWh)": "energy_GWh"})
    ol = pd.read_excel(RAW_OL).rename(columns={"Energy [GWh]": "energy_GWh"})

    def keys(d: pd.DataFrame) -> list[tuple]:
        return list(zip(d.latitude.round(5), d.longitude.round(5), d.energy_GWh.round(3)))

    lookup = {(kind, *k): v for kind, d in (("Closed-loop", cl), ("Open-loop", ol))
              for k, v in zip(keys(d), d["Adjusted_Duration [h]"])}
    return s.assign(duration_h=[lookup[(kind, *k)] for kind, k in zip(s.site_type, keys(s))])


def duration_stats(s: pd.DataFrame) -> pd.DataFrame:
    out = []
    for row in ROWS:
        d = sel(s, row)["duration_h"]
        q = d.quantile(PCT)
        out.append(dict(row=row, sites=len(d), p01=q[0.01], p25=q[0.25], median=q[0.5], p75=q[0.75], p99=q[0.99],
                        mean=float(d.mean())))
    return pd.DataFrame(out)


def panel_duration(fig, t: pd.DataFrame, x0: float, width: float) -> None:
    """d: box (25th-75th percentile, median, 1st-99th whiskers) of site duration, with the average as a diamond and number."""
    ax = fig.add_axes([x0 / W, Y0 / H, width / W, AH / H])
    bh = 0.40
    for i_, r in t.iterrows():
        i = ypos(i_)
        ax.plot([r["p01"], r["p99"]], [i, i], color=INK, lw=0.6, zorder=2)
        for x in (r["p01"], r["p99"]):
            ax.plot([x, x], [i - bh / 3, i + bh / 3], color=INK, lw=0.6, zorder=2)
        if r["p75"] > r["p25"]:
            ax.add_patch(mpl.patches.Rectangle((r["p25"], i - bh / 2), r["p75"] - r["p25"], bh, facecolor=BOX_FILL,
                                               edgecolor="none", lw=0, zorder=3))
        ax.plot([r["median"]] * 2, [i - bh / 2, i + bh / 2], color=MEDIAN, lw=1.0, zorder=4)
        ax.plot([r["mean"]], [i], marker="D", ms=3.2, color=MEAN_COL, mec="white", mew=0.4, zorder=5)
        ax.text(r["mean"], i - bh / 2 - 0.03, f"{r['mean']:.0f}", fontsize=FS, color=MEAN_COL, va="bottom", ha="center",
                fontweight="bold")
    rows_axis(ax, False)
    ax.set_xscale("log"); ax.set_xlim(4.5, 260)
    ax.set_xticks([6, 18, 50, 200], ["6", "18", "50", "200"])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlabel("Storage duration [h]", labelpad=2)
    title(fig, x0 - 4.0, "d", "Average duration")


def stats(s: pd.DataFrame) -> pd.DataFrame:
    """Per row (MSEA or country): cost percentiles of all sites, and sites / energy by loop type."""
    out = []
    for row in ROWS:
        d = sel(s, row)
        q = d["capex_kUSD_per_MWh"].quantile(PCT)
        rec = dict(row=row, sites=len(d), energy_GWh=float(d["energy_GWh"].sum()),
                   p01=q[0.01], p25=q[0.25], median=q[0.5], p75=q[0.75], p99=q[0.99])
        for loop in LOOP:
            g = d[d["site_type"] == loop]
            rec[f"sites_{loop}"] = len(g)
            rec[f"energy_GWh_{loop}"] = float(g["energy_GWh"].sum())
        out.append(rec)
    return pd.DataFrame(out)


GROUP_GAP = 0.6                          # extra space between groups (rows), so separators clear the numbers


def ypos(i: int) -> float:
    """Row position: one unit per row plus GROUP_GAP after each group."""
    return i + GROUP_GAP * sum(i > e for e in GROUP_END[:-1])


def sep_y(e: int) -> float:
    """Dashed separator just above the numbers of the first row of the next group."""
    return ypos(e + 1) - 0.78


def rows_axis(ax, show_labels: bool) -> None:
    ax.set_ylim(ypos(len(ROWS) - 1) + 0.5, -0.6)
    ax.set_yticks([ypos(i) for i in range(len(ROWS))],
                  ["Mainland Southeast\nAsia (MSEA)"] + ROWS[1:] if show_labels else [])
    if show_labels:
        ax.get_yticklabels()[0].set_fontweight("bold")
        for k in range(GROUP_END[1] + 1, len(ROWS)):
            ax.get_yticklabels()[k].set_fontstyle("italic")       # mountain systems in italics, as Fig. 2a
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    for e in GROUP_END[:-1]:
        ax.axhline(sep_y(e), color="#BBBBBB", lw=0.5, ls=(0, (3, 2)))
    ax.set_axisbelow(True)                               # no vertical grid lines (user 2026-11-29)


def title(fig, x: float, letter: str, text: str) -> None:
    fig.text(x / W, (H - 3.5) / H, letter, fontsize=FS_LETTER, fontweight="bold", va="baseline")
    fig.text((x + 4.0) / W, (H - 3.5) / H, text, fontsize=FS_HEAD, fontweight="bold", va="baseline")


def draw(t: pd.DataFrame, td: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(W * MM, H * MM))
    # a: capital cost, closed and open loop merged
    ax = fig.add_axes([30 / W, Y0 / H, 54 / W, AH / H])
    bh = 0.40
    for i_, r in t.iterrows():
        i = ypos(i_)
        ax.plot([r["p01"], r["p25"]], [i, i], color=INK, lw=0.6, zorder=2)
        ax.plot([r["p75"], r["p99"]], [i, i], color=INK, lw=0.6, zorder=2)
        for x in (r["p01"], r["p99"]):
            ax.plot([x, x], [i - bh / 3, i + bh / 3], color=INK, lw=0.6, zorder=2)
        ax.add_patch(mpl.patches.Rectangle((r["p25"], i - bh / 2), r["p75"] - r["p25"], bh, facecolor=BOX_FILL,
                                           edgecolor="none", lw=0, zorder=3))
        ax.plot([r["median"]] * 2, [i - bh / 2, i + bh / 2], color=MEDIAN, lw=1.0, zorder=4)
        ax.text(r["median"], i - bh / 2 - 0.03, f"{r['median']:.0f}", fontsize=FS, color=INK, va="bottom",
                ha="center", fontweight="bold")                          # median above the box
        for x, side in ((r["p01"], -1), (r["p99"], 1)):                  # 1st percentile left of its whisker end,
            ax.text(x + side * 3, i, f"{x:.0f}", fontsize=FS, color=INK, va="center",   # 99th right of it (user)
                    ha="left" if side > 0 else "right")
    rows_axis(ax, True)
    ax.set_xlim(X_LEFT, 300); ax.set_xticks(range(0, 301, 50))
    ax.spines["bottom"].set_bounds(0, 300)                  # axis from 0; the space left of it holds the labels
    ax.set_xlabel("Capital cost [USD/kWh of storage capacity]", labelpad=2)
    title(fig, 2.0, "a", "Capital cost of candidate sites")
    for (y_lab, txt) in ((sep_y(GROUP_END[0]), "By country"), (sep_y(GROUP_END[1]), "By mountain system")):
        ax.annotate(txt, xy=(0, y_lab), xycoords=("axes fraction", "data"), xytext=(-3, 0),   # on the dashed line's level
                    textcoords="offset points", ha="right", va="center_baseline", fontsize=FS - 1, color=GREY)
    # b: number of sites and energy capacity, stacked by loop type
    specs = [("sites", 1.0, "Number of sites", (0, 4000), range(0, 4001, 2000), lambda v: f"{v:,.0f}", 93.0,
              "b", "Number"),
             ("energy_GWh", 1e6, "Energy capacity\n[million GWh]", (0, 3.5), np.arange(0, 3.6, 1.0),
              lambda v: f"{v:.3f}" if v < 0.01 else (f"{v:.2f}" if v < 0.1 else f"{v:.1f}"), 121.0,
              "c", "Energy capacity")]
    for k, (col, scale, xlabel, xlim, ticks, fmt, x0, letter, head) in enumerate(specs):
        bx = fig.add_axes([x0 / W, Y0 / H, 22 / W, AH / H])
        for i_, r in t.iterrows():                                  # closed and open loop merged (user 2026-11-24)
            i = ypos(i_)
            left = r[col] / scale
            bx.barh(i, left, height=bh, color=BOX_FILL, edgecolor=INK, lw=0.4, zorder=3)   # paler, as a
            bx.text(left + xlim[1] * 0.03, i, fmt(r[col] / scale), fontsize=FS, va="center", ha="left",
                    color=INK, fontweight="bold" if i_ == 0 else "normal")
        rows_axis(bx, False)
        bx.set_xlim(*xlim); bx.set_xticks(list(ticks))
        bx.set_xticklabels([f"{v:,.0f}" for v in ticks])
        bx.set_xlabel(xlabel, labelpad=2)
        title(fig, x0 - 4.0, letter, head)                         # b and c split (user 2026-11-29)
    panel_duration(fig, td, 151.0, 29.0)
    return fig


def main() -> None:
    OUT.mkdir(parents=True)
    s = add_duration(add_system(pd.read_csv(RAW)))
    order = (s[s["system"] != OUTSIDE]["system"].value_counts().index.tolist())   # most sites first
    ROWS[:] = ["Mainland Southeast Asia"] + COUNTRIES + order + [OUTSIDE]
    GROUP_END[:] = [0, len(COUNTRIES), len(ROWS) - 1]
    t = stats(s)
    assert len(s) == 3527 and int(t.loc[0, "sites"]) == len(s) and not (s["country"] == "Cambodia").any()
    td = duration_stats(s)
    fig = draw(t, td)
    for ext, kw in (("pdf", {"dpi": 600}), ("png", {"dpi": 300})):
        fig.savefig(OUT / f"figS1.{ext}", facecolor="white", **kw)
    plt.close(fig)
    with pd.ExcelWriter(OUT / "figS1_data.xlsx") as xw:
        t.round(2).to_excel(xw, sheet_name="box_stats_USD_per_kWh", index=False)
        td.round(2).to_excel(xw, sheet_name="d_duration_stats_h", index=False)
    cap = FIG / "figS1_caption.md"
    if cap.exists():
        shutil.copy2(cap, OUT / cap.name)
    prov = OUT / "provenance"; prov.mkdir()
    shutil.copy2(Path(__file__), prov / Path(__file__).name)
    (prov / "run.log").write_text(
        f"run: {OUT.name}\ninput: {RAW.name} md5 {hashlib.md5(RAW.read_bytes()).hexdigest()}\n"
        f"python {sys.version.split()[0]}, matplotlib {mpl.__version__}, pandas {pd.__version__}\n")
    dst = FIG / "03_uptodate"
    dst.mkdir(exist_ok=True)
    for f in dst.iterdir():
        if f.is_file() and f.name != "UPTODATE.md":
            f.unlink()
    files = sorted(p for p in OUT.iterdir() if p.is_file())
    for f in files:
        shutil.copy2(f, dst / f.name)
    (dst / "UPTODATE.md").write_text(f"# Up-to-date Supplementary Fig. 2\n\n- Run: `02_runs/{OUT.name}`\n- Files: "
                                     + ", ".join(f"`{f.name}`" for f in files) + "\n")
    print(f"wrote {OUT}; 03_uptodate synced")


if __name__ == "__main__":
    main()
