#!/usr/bin/env python3
"""Fig. 6 (Fig. 5 until 2026-11-25): optimized deployment of pumped hydro storage (PHS) in mainland Southeast Asia.

Output fig6.{pdf,png}:
  a  map of the new sites of the CONSTRAINED and MITIGATION scenarios (colour: both / one scenario only) and existing
     PHS, labelled with their smallest administrative unit. Markers closer than their size are shifted apart; label
     positions and orthogonal leader lines come from leader_layout.py. Inset: new PHS energy capacity in 2050 by
     country and scenario.
  b  levelized cost of storage of the new PHS by country and scenario, stacked by cost component, with the value of
     each component [USD/MWh] below the bar and a diamond for the cost including charging.
Text 7-8 pt, panel letters 9 pt (user, 2026-11-17). The two-scenario version (fig6_two_scenarios) was dropped on
2026-11-29; its code is in ../99_legacy/20261129_drop_two_scenarios/.
Reads ../00_data/processed/. Writes ../02_runs/<timestamp>/ and syncs ../03_uptodate/ (--tag: case run only).
Usage (from 01_script/): python3 generate_fig6.py [--tag THA]
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from shapely.geometry import Point

from leader_layout import (Column, Label, LayoutConfig, Placement, conflicts, solve_layout,
                           spread_markers)
from site_identity import canonical_ids

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
RAW, PROC = FIG / "00_data" / "raw", FIG / "00_data" / "processed"
DATA = PROC                                                   # set per case in main()
OUT = FIG / "02_runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
MM = 1 / 25.4
W = 183.0
PHS, PHS_LIGHT, INK, GREY = "#0072B2", "#56B4E9", "#333333", "#777777"
SC = {"CONSTRAINED": "#3B3B3B", "MITIGATION": "#7B3294"}
PALE_SC = {"CONSTRAINED": "#9D9D9D", "MITIGATION": "#BD98CF"}      # 50 % tints for the panel-a inset (2026-11-18)
COUNTRIES = ["Myanmar", "Thailand", "Laos", "Vietnam", "Cambodia"]
LCOS_COUNTRIES = ["Thailand", "Vietnam", "Myanmar", "Cambodia", "Laos"]   # panel b, SI order (v3, 2026-12-23)
DARK_YELLOW, EXIST_GREY = "#E69F00", "#8C8C8C"
# LCOS components (column(s), label, colour); grid reinforcement merged into grid connection (user, 2026-11-17)
COMP = [(["lcos_construction"], "Construction cost", PHS),     # capital split (user 2026-11-18), see split_capital()
        (["lcos_financing"], "Financing cost", PHS_LIGHT),
        (["lcos_fixed_om", "lcos_variable_om"], "Operation & maintenance cost", "#8C8C8C"),   # merged (2026-11-18)
        (["lcos_grid", "lcos_reinforcement", "lcos_road"], "Grid & road connection cost", DARK_YELLOW),  # merged
        (["lcos_charging"], "Charging cost", "#F0E442")]               # 40 USD/MWh charging (user 2026-11-18)
SHARES = [(lab, {"#F0E442": "#9A7D00", "#A8D5D1": "#3E8E87"}.get(colr, colr)) for _, lab, colr in COMP]   # text colours
FS, FS_HEAD, FS_LETTER = 7, 8, 9                       # text, titles / headers, panel letters
LON, LAT = (88.3, 113.3), (5.3, 29.2)                  # map window incl. label columns
MAP_W = 100.0
MAP_H = MAP_W * (LAT[1] - LAT[0]) / np.cos(np.deg2rad(17)) / (LON[1] - LON[0])
COL_NAME_X, COL_AX_X, COL_AX_W = 104.0, 127.0, 52.0    # LCOS: vertical country + bracket | site names | bars
E_TOP = 23.3                                           # highest east label [deg N], below the inset
KX, KY = MAP_W / (LON[1] - LON[0]), MAP_H / (LAT[1] - LAT[0])   # mm of paper per degree on the map
MARKER_GAP = 2.0                                       # mm between marker centres (marker 1.4 mm wide)
GULF_X, GULF_LAT = 101.95, (6.9, 8.6)                   # label column in the Gulf of Thailand, text right of leaders
CENTRAL_SITES = (100.5, 101.9, 12.0, 18.5)             # lon, lat window of sites that may be labelled east of them
NEAR_LAT = (15.95, 18.8)                               # short-leader column beside the northern central sites
# v3 (2026-12-23): a column east of the dense north-western Thai cluster, text to the right over northern Thailand,
# for sites in NW_CLUSTER (lon, lat window); they may still be labelled in the west column
NW_COL_X, NW_COL_LAT, NW_CLUSTER = 99.95, (19.75, 21.6), (98.3, 99.7, 18.5, 20.0)
SW_COL_X, SW_COL_LAT, SW_CLUSTER = 99.55, (17.55, 19.05), (97.6, 99.5, 17.0, 18.5)     # southern part of the cluster
INSET_ZONE = (0.46, 0.765)                             # lower left of the inset area (fraction of the map)
COUNTRY_NAMES = (("Myanmar", 94.9, 23.2), ("Thailand", 101.9, 15.35), ("Laos", 105.3, 16.35),
                 ("Cambodia", 104.0, 12.7), ("Vietnam", 106.0, 11.0))
LAYOUT_SEEDS = {"west": 10, "east": 2}                 # the two sides never meet and are laid out separately
LAYOUT_ITERATIONS = 1_200_000
B_PAD_ROWS = 2.05                                      # rows below the average bar for the share numbers
mpl.rcParams.update({
    "font.family": "Myriad Pro", "axes.labelweight": "bold", "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
})


class Canvas:
    """Figure in mm coordinates (origin bottom left)."""

    def __init__(self, h: float):
        self.h = h
        self.fig = plt.figure(figsize=(W * MM, h * MM))

    def ax(self, x, y, w, h):
        return self.fig.add_axes([x / W, y / self.h, w / W, h / self.h])

    def title(self, x, y, letter, text):
        f = self.fig
        f.text(x / W, y / self.h, letter, fontsize=FS_LETTER, fontweight="bold", va="baseline", ha="left")
        f.text((x + 4.5) / W, y / self.h, text, fontsize=FS_HEAD, fontweight="bold", va="baseline", ha="left")


def gwh(v: float) -> str:
    """Thousands commas (user 2026-11-18); one decimal only below 10 GWh when it is not .0 (5.0 -> 5, 4.9 -> 4.9)."""
    return f"{v:.1f}" if (v < 10 and abs(v - round(v)) >= 0.05) else f"{v:,.0f}"


def renumber(sel: pd.DataFrame) -> pd.Series:
    """Roman numerals among the sites shown (north to south) when several share one administrative unit."""
    roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
    out = {}
    u = sel.drop_duplicates("id")
    for _, g in u.groupby(["country", "admin_label"]):
        g = g.sort_values(["latitude", "longitude"], ascending=[False, True])
        for k, r in enumerate(g.itertuples()):
            out[r.id] = r.admin_label if len(g) == 1 else f"{r.admin_label} {roman[k]}"
    return sel["id"].map(out)


# ---------------------------------------------------------------- map
def base_layers():
    countries = gpd.read_file(RAW / "map" / "msea_basemap_GS2024-0650.gpkg", layer="countries")
    rivers = gpd.read_file(RAW / "map" / "msea_basemap_GS2024-0650.gpkg", layer="rivers")
    grid = gpd.read_file(PROC / "osm_lines_110kv_msea.gpkg", layer="lines")      # OSM, >= 110 kV or untagged (prepare_grid_layer.py)
    ex = pd.read_csv(PROC / "existing_planned_phs.csv")
    return countries, rivers, grid, ex


def to_mm(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Map coordinates -> mm on paper from the lower left corner of the map."""
    return np.column_stack([(np.asarray(lon) - LON[0]) * KX, (np.asarray(lat) - LAT[0]) * KY])


def to_deg(x: float, y: float) -> tuple[float, float]:
    return x / KX + LON[0], y / KY + LAT[0]


def marker_positions(g: pd.DataFrame, countries: gpd.GeoDataFrame) -> pd.DataFrame:
    """Where each marker is drawn: sites closer than MARKER_GAP are shifted apart, staying in their country."""
    true = to_mm(g["lon"], g["lat"])
    shapes = dict(zip(countries["name"], countries.geometry))

    def allowed(i: int, p: np.ndarray) -> bool:
        shape = shapes[g["country"].iloc[i]]
        return (not shape.contains(Point(g["lon"].iloc[i], g["lat"].iloc[i]))) or shape.contains(Point(*to_deg(*p)))

    moved = spread_markers(true, MARKER_GAP, allowed)
    lon, lat = to_deg(moved[:, 0], moved[:, 1])
    return g.assign(px=moved[:, 0], py=moved[:, 1], plot_lon=lon, plot_lat=lat,
                    offset_mm=np.hypot(*(moved - true).T))


def text_width_mm(ax, text: str, weight: str = "normal") -> float:
    t = ax.text(0, 0, text, fontsize=FS, fontweight=weight)
    width = t.get_window_extent(ax.figure.canvas.get_renderer()).width / ax.figure.dpi / MM
    t.remove()
    return width


def label_layout(ax, g: pd.DataFrame) -> tuple[list[Placement], dict[str, Column], list[tuple]]:
    """Label heights and leader routes of all sites outside the "S" side (labelled beside their marker)."""
    d = g[g["side"] != "S"]
    xy = lambda lon, lat: tuple(to_mm([lon], [lat])[0])
    cols = {"W": Column(xy(d.loc[d["side"] == "W", "lon"].min() - 0.9, 0)[0], xy(0, 6.0)[1],
                        xy(0, LAT[1] - 0.6)[1], 1),
            "E": Column(xy(d.loc[d["side"] == "E", "lon"].max() + 0.9, 0)[0], xy(0, LAT[0] + 0.7)[1],
                        xy(0, E_TOP)[1], -1),
            "G": Column(xy(GULF_X, 0)[0], xy(0, GULF_LAT[0])[1], xy(0, GULF_LAT[1])[1], -1),
            "N": Column(xy(GULF_X, 0)[0], xy(0, NEAR_LAT[0])[1], xy(0, NEAR_LAT[1])[1], -1),
            "C": Column(xy(NW_COL_X, 0)[0], xy(0, NW_COL_LAT[0])[1], xy(0, NW_COL_LAT[1])[1], -1),
            "D": Column(xy(SW_COL_X, 0)[0], xy(0, SW_COL_LAT[0])[1], xy(0, SW_COL_LAT[1])[1], -1)}
    labels = []
    for r in d.itertuples():
        sides = (r.side,)
        west, east, south, north = CENTRAL_SITES
        if west <= r.lon < east and south < r.lat < north:
            sides = ("N", "G", "W") if r.lat > NEAR_LAT[0] else ("G", "W")
        cw, ce, cs, cn = NW_CLUSTER
        if cw <= r.lon < ce and cs < r.lat < cn:
            sides = ("C", "W")
        sw, se, ss, sn = SW_CLUSTER
        if sw <= r.lon < se and ss < r.lat <= sn:
            sides = ("D", "W")
        labels.append(Label(r.label, (r.px, r.py), sides, text_width_mm(ax, r.label)))
    obstacles = [(INSET_ZONE[0] * MAP_W, INSET_ZONE[1] * MAP_H, MAP_W, MAP_H)]        # inset and its legend
    for name, lon, lat in COUNTRY_NAMES:
        x, y = xy(lon, lat)
        obstacles.append((x, y - 1.3, x + text_width_mm(ax, name, "bold"), y + 1.3))
    for r in g[g["side"] == "S"].itertuples():
        x, y = xy(r.plot_lon + 0.45, r.plot_lat)
        obstacles.append((x, y - 1.3, x + text_width_mm(ax, r.label), y + 1.3))
    markers = list(zip(g["px"], g["py"]))
    config = LayoutConfig()
    groups = {part: [lab for lab in labels if (lab.sides == ("E",)) == (part == "east")] for part in LAYOUT_SEEDS}
    placed = [p for part, seed in LAYOUT_SEEDS.items()
              for p in solve_layout(groups[part], cols, markers, obstacles, config, seed=seed,
                                    iterations=LAYOUT_ITERATIONS)]
    ordered = [lab for group in groups.values() for lab in group]                       # same order as `placed`
    return placed, cols, conflicts(placed, markers, obstacles, config, ordered, cols)


def panel_map(ax, layers, s: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    countries, rivers, grid, ex = layers
    countries.plot(ax=ax, color="#EFEFEF", edgecolor="#9A9A9A", lw=0.8, zorder=1)
    rivers[rivers["ORD_STRA"] >= 7].plot(ax=ax, color="#9CC3DE", lw=0.3, zorder=2)
    grid.plot(ax=ax, color=DARK_YELLOW, lw=0.25, alpha=0.8, zorder=3)
    ax.set_xlim(*LON); ax.set_ylim(*LAT)
    ax.set_aspect(1 / np.cos(np.deg2rad(17)))
    ax.axis("off")
    new = s.rename(columns={"longitude": "lon", "latitude": "lat"})
    new = new.assign(tcol=new["color"] if "color" in new else INK)        # label colour = icon colour (2026-11-18)
    old = ex.rename(columns={"name": "label", "longitude": "lon", "latitude": "lat"})
    keep = ["label", "country", "lon", "lat", "tcol"]
    g = pd.concat([new[keep].assign(ex=False), old.assign(tcol=EXIST_GREY)[keep].assign(ex=True)], ignore_index=True)
    g["side"] = np.where((g["lon"] < 102.5) & (g["lat"] > 12.0), "W", "E")
    g.loc[(g["side"] == "E") & (g["lat"] < 9.0) & (g["lon"] < 103.0), "side"] = "S"   # e.g. Dusongyo: beside icon
    g.loc[(g["country"] == "Laos") & ~g["ex"], "side"] = "S"            # v3: Kasy (Laos) labelled beside its marker
    g = marker_positions(g, countries)
    placed, cols, left_over = label_layout(ax, g)
    ax.scatter(g["plot_lon"], g["plot_lat"], s=16, c=np.where(g["ex"], EXIST_GREY, g["tcol"]), edgecolor="white",
               lw=0.4, zorder=7)                              # new PHS (closed + open loop); colour = category
    halo = [pe.withStroke(linewidth=2.0, foreground="white")]
    colour = dict(zip(g["label"], g["tcol"]))
    for r in g[g["side"] == "S"].itertuples():
        ax.text(r.plot_lon + 0.45, r.plot_lat, r.label, fontsize=FS, ha="left", va="center", color=r.tcol, zorder=9,
                path_effects=halo)
    for p in placed:
        col = cols[p.side]
        lon, lat = zip(*(to_deg(x, y) for x, y in p.path))
        ax.plot(lon, lat, color=GREY, lw=0.35, zorder=5.5, solid_capstyle="butt", solid_joinstyle="miter")
        tx, ty = to_deg(col.x - col.direction * LayoutConfig().text_pad, p.y)
        ax.text(tx, ty, p.name, fontsize=FS, ha="right" if col.direction > 0 else "left", va="center",
                color=colour[p.name], zorder=9, path_effects=halo)
    for name, lon, lat in COUNTRY_NAMES:
        ax.text(lon, lat, name, fontsize=FS, fontweight="bold", color="#6B6B6B", ha="left", va="center", zorder=10,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="#EFEFEF")])
    at = {p.name: (p.side, to_deg(0, p.y)[1]) for p in placed}
    table = g.assign(side=[at.get(n, (sd, 0))[0] for n, sd in zip(g["label"], g["side"])],
                     label_lat=[at.get(n, (None, la))[1] for n, la in zip(g["label"], g["plot_lat"])])
    check = pd.DataFrame([(str(a), str(b), str(c)) for a, b, c in left_over], columns=["kind", "label", "other"])
    return table.drop(columns=["tcol", "px", "py"]), check


def inset_energy_both(ax_map, sel: pd.DataFrame, ex: pd.DataFrame, order: list[str], xmax: float) -> pd.DataFrame:
    """New PHS energy capacity in 2050 by country, CONSTRAINED (upper bar) and MITIGATION (lower bar), in the
    scenario colours; title centred over the top axis; legend beside the short bars."""
    ia = ax_map.inset_axes([0.565, 0.765, 0.22, 0.18])         # taller, grown upward: bottom stays above land
    rows = []
    for k, scen in enumerate(("CONSTRAINED", "MITIGATION")):
        new = sel[sel["scenario"] == scen].groupby("country")["energy_used_GWh"].sum().reindex(order, fill_value=0.0)
        y = np.arange(len(order)) + (k - 0.5) * 0.40
        ia.barh(y, new.values, height=0.28, color=PALE_SC[scen], lw=0)     # new PHS only, paler colours
        for yi, v in zip(y, new.values):
            ia.text(v + xmax * 0.02, yi, gwh(v), fontsize=FS, va="center", ha="left", color=SC[scen])
        rows += [dict(country=c, scenario=scen, new_GWh=float(new[c])) for c in order]
    # capacity at MITIGATION-only sites (purple markers): not drawn, kept in the source data and cited in the caption
    ids_c = set(sel.loc[sel["scenario"] == "CONSTRAINED", "id"])
    mit = sel[sel["scenario"] == "MITIGATION"]
    only = mit[~mit["id"].isin(ids_c)].groupby("country")["energy_used_GWh"].sum().reindex(order, fill_value=0.0)
    rows += [dict(country=c, scenario="MITIGATION-only sites", new_GWh=float(only[c])) for c in order]
    ia.set_yticks(np.arange(len(order)), order)
    ia.set_ylim(len(order) - 0.5, -0.5)
    ia.set_xlim(0, xmax)
    ia.xaxis.tick_top()
    ia.spines["top"].set_visible(True); ia.spines["bottom"].set_visible(False); ia.spines["left"].set_visible(False)
    step = 500 if xmax <= 2500 else (1000 if xmax <= 4000 else 2000)
    xt = np.arange(0, xmax * 0.8 + 1e-9, step)
    ia.set_xticks(xt, [f"{v:,.0f}" for v in xt])
    ia.tick_params(axis="x", length=2, pad=1)
    ia.tick_params(axis="y", length=0, pad=2)
    ia.patch.set_alpha(0)
    ia.set_title("New PHS energy capacity [GWh]", fontsize=FS, fontweight="bold", pad=13, loc="center", color=INK)
    hd = [Patch(color=PALE_SC["CONSTRAINED"], label="CONSTRAINED"), Patch(color=PALE_SC["MITIGATION"], label="MITIGATION")]
    ia.legend(handles=hd, loc="lower left", bbox_to_anchor=(0.55, -0.02), borderaxespad=0, ncol=1, fontsize=FS,
              frameon=False, handlelength=1.0, handleheight=0.8, handletextpad=0.3, labelspacing=0.35)
    return pd.DataFrame(rows)


def split_capital(lc: pd.DataFrame) -> pd.DataFrame:
    """Construction and financing cost come from run_lcos.py (PHS plant capital annuitized at the PHS WACC of the
    site's country in its own scenario; construction = capex / L per yr, financing = the rest; Hatton et al. 2026)."""
    missing = {"lcos_construction", "lcos_financing"} - set(lc.columns)
    if missing:
        raise KeyError(f"lcos_sites.csv lacks {missing}: re-run run_lcos.py")
    return lc


# ---------------------------------------------------------------- LCOS insets
def lcos_rows(d: pd.DataFrame) -> pd.DataFrame:
    """Sites (cheapest first) then the country average (discounted-discharge weighted) with component shares."""
    d = d.copy()
    for cols, lab, _ in COMP:
        d[lab] = d[cols].fillna(0).sum(axis=1)
    labs = [lab for _, lab, _ in COMP]
    d = d.sort_values("lcos_USD_per_MWh")
    w = d["disc_discharge_MWh"].values
    avg = {k: float(np.sum(d[k].values * w) / w.sum()) for k in labs + ["lcos_USD_per_MWh"]}
    rows = d.assign(is_avg=False)
    a = dict(label=f"{d['country'].iloc[0]} average", is_avg=True, energy_GWh=d["energy_GWh"].sum(),
             duration_h=np.nan, country=d["country"].iloc[0], scenario=d["scenario"].iloc[0], **avg)
    tot = avg["lcos_USD_per_MWh"]
    a.update({f"share_{lab}": avg[lab] / tot for _, lab, _ in COMP})
    return pd.concat([rows, pd.DataFrame([a])], ignore_index=True)


def frame_outside(ax, y: float, length: float, height: float, lw: float = 0.5) -> None:
    """Outline of a horizontal bar drawn just outside it (offset by half the line width)."""
    ax.figure.canvas.draw()
    bb = ax.get_window_extent()
    pt = ax.figure.dpi / 72.0
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    dx = (lw / 2) * pt * (x1 - x0) / bb.width
    dy = (lw / 2) * pt * abs(y1 - y0) / bb.height
    ax.add_patch(Rectangle((0, y - height / 2 - dy), length + dx, height + 2 * dy, fill=False, edgecolor=INK, lw=lw,
                           zorder=4, clip_on=False, joinstyle="miter"))


def xlabel_sub(ax, text: str):
    """Second, regular-weight line under the bold x-axis title."""
    return ax.annotate(text, xy=(0.5, 0.0), xycoords=ax.xaxis.label, xytext=(0, -0.5), textcoords="offset points",
                       ha="center", va="top", fontsize=FS, fontweight="normal", color=INK, annotation_clip=False)


def xlabel_drop(cv: Canvas, xmax: float, sub: str | None = None) -> float:
    """Distance [mm] from the b x-axis line to the bottom of its title, measured on a temporary axes."""
    t = cv.ax(COL_AX_X, 50.0, COL_AX_W, 10.0)
    t.set_xlim(0, xmax); t.set_xticks(np.arange(0, xmax + 1, 20))
    t.set_xlabel("Levelized cost of storage [USD/MWh]", labelpad=2)
    a = xlabel_sub(t, sub) if sub else None
    cv.fig.canvas.draw()
    bb = (a or t.xaxis.label).get_window_extent(cv.fig.canvas.get_renderer())
    drop = 50.0 - bb.y0 / cv.fig.bbox.height * cv.h
    t.remove()
    return drop


def legends(cv: Canvas, top_a: float, top_b: float, new_items: list[tuple[str, str]] | None = None):
    """Separate legends: map symbols under panel a, cost components under panel b (tops in mm)."""
    new_items = new_items or [("New PHS", PHS)]
    hd = [Line2D([], [], marker="o", ls="", color=c, markeredgecolor="white", markersize=4.5, label=l)
          for l, c in new_items] + [
          
          Line2D([], [], marker="o", ls="", color=EXIST_GREY, markeredgecolor="white", markersize=4.5,
                 label="Existing PHS"),
          Line2D([], [], color=DARK_YELLOW, lw=0.8, label="Existing transmission lines"),
          Line2D([], [], color="#9CC3DE", lw=0.8, label="Rivers")]
    hd = [h for h in hd if not isinstance(h, str)]
    leg = cv.fig.legend(handles=hd, loc="upper center", bbox_to_anchor=((1.0 + MAP_W / 2) / W, top_a / cv.h),
                        ncol=2, fontsize=FS, handletextpad=0.3, columnspacing=1.0, labelspacing=0.4,
                        borderaxespad=0)                                                                  # panel a
    # panel b legend: inside the Thailand section (see block)
    cv.fig.canvas.draw()
    return leg.get_window_extent(cv.fig.canvas.get_renderer()).y0 / cv.fig.bbox.height * cv.h   # bottom [mm]


# ================================================================ map of both scenarios and LCOS summaries
CATEGORY = [("Both", "New PHS (both scenarios)", PHS),
            ("CONSTRAINED", "New PHS (CONSTRAINED scenario only)", SC["CONSTRAINED"]),
            ("MITIGATION", "New PHS (MITIGATION scenario only)", SC["MITIGATION"])]
XMAX_U = 99.5                                     # b: plotted width of the broken axis (0-55 | 70-105; v3)


def union_sites(sel: pd.DataFrame) -> pd.DataFrame:
    """One row per new site with its scenario category (both / CONSTRAINED only / MITIGATION only)."""
    scen = sel.groupby("id")["scenario"].agg(lambda x: set(x))
    u = sel.drop_duplicates("id").set_index("id")
    cat = scen.map(lambda x: "Both" if len(x) == 2 else next(iter(x)))
    col = {k: c for k, _, c in CATEGORY}
    return u.assign(category=cat, color=cat.map(col)).reset_index()


def lcos_summary(lc: pd.DataFrame, country: str, scen: str) -> pd.DataFrame:
    """Cheapest site, most expensive site and the average (with shares) of one country and scenario."""
    d = lcos_rows(lc[(lc["country"] == country) & (lc["scenario"] == scen)])
    return d.loc[[d.index[-1]]].assign(role="average")              # averages only (user 2026-11-18)


XSUB = "(weighted average across new PHS)"     # b: x-title second line
XB_L, XB_R, XGAP = 55.0, (70.0, 110.0), 4.5    # b: broken axis 0-55 | 70-105 USD/MWh (v3 2026-12-23; was 0-25 | 60-80)
U_REF = 47.5                                   # plotted width the text offsets below were tuned for (2026-11-29)
NC = [c for c in COMP if c[1] != "Charging cost"]                  # stacked parts (no charging)
PCT_DY, PCT_CLEAR = 0.72, 1.6        # rows below the bar of the % changes; their clearance from the value labels
NOTE_X, NOTE_DY = 36.0, 1.45         # "relative to CONSTRAINED": plotted x and rows below the first MITIGATION bar
DIAMOND = dict(marker="D", s=26, color="#F0E442", edgecolors="#9A7D00", linewidths=0.6)


def bx(x):
    """Data -> plotted x on the broken axis."""
    x = np.asarray(x, dtype=float)
    return np.where(x <= XB_L, x, XB_L + XGAP + (x - XB_R[0]))


def pct_label(value: float, base: float) -> str:
    """Signed change of `value` relative to `base` in brackets, e.g. (+5.0%)."""
    return f"({100 * (value / base - 1):+.1f}%)".replace("-", "\u2212")


def inset_summary(ax, groups: list[tuple[str, pd.DataFrame]], xmax: float, show_x: bool,
                  note: bool = False, alt: str = "MITIGATION",
                  ticks_x: tuple = (0, 10, 20, 30, 40, 50, 80, 90, 100)) -> float:
    """Per scenario: stacked LCOS without charging (outlined) with its total and component values below, and the LCOS
    with charging as a yellow diamond; broken x axis. Returns the y extent (rows) of the axes. Text offsets are in
    data units tuned for a plotted width of U_REF and scale with the actual width (u)."""
    u = float(bx(XB_R[1])) / U_REF
    ticks = []
    base = dict(groups).get("CONSTRAINED")                          # reference of the % changes under MITIGATION
    for k, (scen, d) in enumerate(groups):
        compare = scen == alt and base is not None
        r = d.iloc[0]
        ya = k * (B_PAD_ROWS + 1.0)
        nc_tot = float(sum(r[lab] for _, lab, _ in NC))
        left = 0.0
        for _, lab, colr in NC:
            ax.barh(ya, r[lab], left=left, height=0.62, color=colr, lw=0, zorder=3)
            left += r[lab]
        frame_outside(ax, ya, nc_tot, 0.62)
        ax.text(nc_tot + 0.5 * u, ya, f"{nc_tot:.1f}", fontsize=FS, va="center", ha="left", color=INK,
                fontweight="bold", zorder=6)
        tot = float(r["lcos_USD_per_MWh"])
        ax.scatter([float(bx(tot))], [ya], zorder=7, clip_on=False, **DIAMOND)
        ax.text(float(bx(tot)) + 2.2 * u, ya, f"{tot:.1f}", fontsize=FS, va="center", ha="left", color=INK,
                fontweight="bold", zorder=6, clip_on=False)
        # value of each component [USD/MWh] (absolute, not shares; user 2026-11-29)
        bounds = np.cumsum([0] + [r[lab] for _, lab, _ in NC])
        mids = (bounds[:-1] + bounds[1:]) / 2
        values = [float(r[lab]) for _, lab, _ in NC]
        ns, gap = len(NC), 6.2 * u
        xt = mids.copy()
        xt[0] = min(mids[0], 1.8 * u)
        for j in range(1, ns):
            xt[j] = max(xt[j], xt[j - 1] + gap)
        if compare:                                                 # keep clear of the % under the total
            right = nc_tot - PCT_CLEAR * u
            step = min(gap, (right - xt[0]) / (ns - 1))
            for j in range(ns - 1, 0, -1):
                xt[j] = min(xt[j], right - (ns - 1 - j) * step)
            b = base.iloc[0]
            for x, ha, value, ref in (                   # left-aligned under the total; centred under the diamond's
                    (nc_tot + 0.5 * u, "left", nc_tot, float(sum(b[lab] for _, lab, _ in NC))),   # value (page edge)
                    (float(bx(tot)) + 4.3 * u, "center", tot, float(b["lcos_USD_per_MWh"]))):
                ax.text(x, ya + PCT_DY, pct_label(value, ref), fontsize=FS, va="center", ha=ha, color=INK,
                        zorder=6, clip_on=False)
            if note:                                                  # said once, in the first country
                ax.text(NOTE_X * u, ya + NOTE_DY, "(%) relative to CONSTRAINED", fontsize=FS, va="center",
                        ha="center", color=INK, zorder=6, clip_on=False)
        mids[0] = xt[0]
        yb, yt = ya + 0.31, ya + 1.45
        share_col = dict(SHARES)
        for j, ((_, lab, _), xm, xx, v) in enumerate(zip(NC, mids, xt, values)):
            colr = share_col[lab]
            yk = yb + 0.20 + 0.18 * (ns - 1 - j)
            ax.plot([xm, xm, xx, xx], [yb, yk, yk, yt - 0.15], color=colr, lw=0.45, zorder=5,
                    solid_capstyle="butt", clip_on=False)
            ax.text(xx, yt, "<0.1" if 0 < v < 0.05 else f"{v:.1f}", fontsize=FS, fontweight="bold",
                    color=colr, ha="center", va="top", zorder=6, clip_on=False)
        ticks.append((ya, scen))
    ax.set_yticks([t for t, _ in ticks], [sc for _, sc in ticks])
    for t, (_, scen) in zip(ax.get_yticklabels(), ticks):
        t.set_fontweight("bold"); t.set_color(SC[scen])
    bottom = ticks[-1][0] + B_PAD_ROWS + 0.6
    ax.set_ylim(bottom, -0.6)
    ax.set_xlim(0, float(bx(XB_R[1])))
    tv = list(ticks_x)                             # no 60 label: it would sit on the break mark
    ax.set_xticks(bx(tv), [str(v) for v in tv])
    ax.grid(axis="x", lw=0.3, color="#DDDDDD"); ax.set_axisbelow(True)
    ax.axvspan(XB_L, XB_L + XGAP, color="white", zorder=1.5, lw=0)       # gap of the broken axis
    ax.tick_params(axis="y", length=0, pad=2)
    ax.spines["left"].set_visible(False)
    if show_x:
        ax.set_xlabel("Levelized cost of storage [USD/MWh]", labelpad=2)
        xlabel_sub(ax, XSUB)
        tr = ax.get_xaxis_transform()
        ax.plot([XB_L + 0.3, XB_L + XGAP - 0.3], [0, 0], transform=tr, color="white", lw=2.0, zorder=10,
                clip_on=False)
        for xb in (XB_L + 0.3, XB_L + XGAP - 0.3):
            ax.plot([xb - 0.45 * u, xb + 0.45 * u], [-0.012 * 6, 0.012 * 6], transform=tr, color=INK, lw=0.6, zorder=11,
                    clip_on=False)
    else:
        ax.tick_params(axis="x", labelbottom=False, length=0)
        ax.spines["bottom"].set_visible(False)
    return bottom + 0.6


def block_union(cv: Canvas, top: float, u: pd.DataFrame, sel_all: pd.DataFrame, lc: pd.DataFrame, layers, order,
                emax: float, xmax: float, xlab_bottom: float) -> dict:
    """Map of the new sites of both scenarios (coloured by category) and per-country LCOS summaries."""
    sheets = {}
    ax = cv.ax(1.0, top - 3.5 - MAP_H, MAP_W, MAP_H)
    sheets["map_labels"], sheets["layout_check"] = panel_map(ax, layers, u)
    cv.fig.canvas.draw()
    rend = cv.fig.canvas.get_renderer()
    xa = min(t.get_window_extent(rend).x0 for t in ax.texts) / cv.fig.bbox.width * W
    cv.title(xa, top, "a", "Optimized pumped hydro storage (PHS) deployment")
    cv.title(COL_NAME_X - 1, top, "b", "Levelized cost of storage")
    sheets["energy_capacity"] = inset_energy_both(ax, sel_all, layers[3], order, emax)
    # b legend: one row block under the title (short component names)
    short = {"Construction cost": "Construction", "Financing cost": "Financing",
             "Operation & maintenance cost": "Operation & maintenance", "Grid & road connection cost": "Grid & road connection",
             "Charging cost": "Charging"}
    hd_b = [Patch(color=c, label=short[l]) for _, l, c in NC] + [
        Line2D([], [], ls="", marker="D", markersize=4.5, color="#F0E442", markeredgecolor="#9A7D00",
               markeredgewidth=0.6, label="Including charging")]
    cv.fig.legend(handles=hd_b, loc="upper left",
                  bbox_to_anchor=((COL_NAME_X + 2.0) / W, (top - 2.5) / cv.h), ncol=3, fontsize=FS, handlelength=1.0,
                  handleheight=0.8, handletextpad=0.3, columnspacing=1.0, labelspacing=0.3, borderaxespad=0,
                  frameon=False)
    y_top = top - 3.5 - 7.5
    y_bot = xlab_bottom + xlabel_drop(cv, xmax, XSUB)
    gap_c = 0.8
    cs = [c for c in LCOS_COUNTRIES if (lc["country"] == c).any()]
    groups = {c: [(sc, lcos_summary(lc, c, sc)) for sc in ("CONSTRAINED", "MITIGATION")
                  if ((lc["country"] == c) & (lc["scenario"] == sc)).any()] for c in cs}
    def last_avg(g):                                   # y of the last average row in inset_summary
        return (len(g) - 1) * (B_PAD_ROWS + 1.0)
    span = {c: last_avg(g) + B_PAD_ROWS + 1.2 for c, g in groups.items()}   # rows (= y range of the inset)
    row = (y_top - y_bot - gap_c * (len(cs) - 1)) / sum(span.values())
    yb, out = y_top, []
    for k, c in enumerate(cs):
        h = span[c] * row
        a2 = cv.ax(COL_AX_X, yb - h, COL_AX_W, h)
        ext = inset_summary(a2, groups[c], xmax, show_x=k == len(cs) - 1, note=k == 0)
        assert abs(ext - span[c]) < 1e-6, (c, ext, span[c])
        # vertical country name and bracket over all its rows
        y_mm = lambda v: (yb - h) + h * (span[c] - 0.6 - v) / span[c]
        y0, y1 = y_mm(-0.45), y_mm(last_avg(groups[c]) + 0.45)
        xb = COL_NAME_X + 4.6
        cv.fig.add_artist(Line2D([(xb + 1.0) / W, xb / W, xb / W, (xb + 1.0) / W],
                                 [y0 / cv.h, y0 / cv.h, y1 / cv.h, y1 / cv.h], color=INK, lw=0.6))
        cv.fig.text((xb - 1.2) / W, (y0 + y1) / 2 / cv.h, c, rotation=90, fontsize=FS_HEAD, fontweight="bold",
                    ha="right", va="center", color=INK)
        yb -= h + gap_c
        out += [d.assign(scenario=sc) for sc, d in groups[c]]
    sheets["lcos_summary"] = pd.concat(out, ignore_index=True)
    sheets["new_sites_category"] = u[["id", "label", "country", "category", "longitude", "latitude", "design_ids",
                                      "energy_CONSTRAINED_GWh", "energy_MITIGATION_GWh"]]
    return sheets


def build_union(sel: pd.DataFrame, lc: pd.DataFrame):
    ids = canonical_ids(sel)                                     # one id per site: same two reservoirs = same site
    sel = sel.assign(design_id=sel["id"], id=sel["id"].map(ids))
    lc = lc.assign(design_id=lc["id"], id=lc["id"].map(ids))
    layers = base_layers()
    ex = layers[3]
    order = [c for c in COUNTRIES if c in set(sel["country"]) | set(ex["country"])]
    e = sel[sel["scenario"] == "CONSTRAINED"].groupby("country")["energy_used_GWh"].sum()
    order = sorted(order, key=lambda c: (-e.get(c, 0.0), COUNTRIES.index(c)))
    emax = 500 * np.ceil((sel.groupby(["scenario", "country"])["energy_used_GWh"].sum().max()
                          + ex["energy_GWh"].sum()) * 1.25 / 500)
    avg_max = max(float(lcos_summary(lc, c, sc)["lcos_USD_per_MWh"].iloc[0])
                  for c in LCOS_COUNTRIES for sc in ("CONSTRAINED", "MITIGATION")
                  if ((lc["country"] == c) & (lc["scenario"] == sc)).any())
    assert XB_R[0] < avg_max < XB_R[1] * 0.97, f"a country average ({avg_max:.0f}) is outside the right segment"
    bottom = 13.5                                                # room for the three-row map legend
    cv = Canvas(MAP_H + 3.5 + 8.0 + bottom - 3.0)
    top = cv.h - 5.0
    u = union_sites(sel)
    lab = dict(zip(u["id"], renumber(u)))
    u["label"] = u["id"].map(lab)
    energy = sel.pivot_table(index="id", columns="scenario", values="energy_used_GWh", aggfunc="sum")
    u["design_ids"] = u["id"].map(sel.groupby("id")["design_id"].agg(lambda x: " ".join(sorted(set(x)))))
    for scen in ("CONSTRAINED", "MITIGATION"):                   # energy of each site by scenario (source data)
        u[f"energy_{scen}_GWh"] = u["id"].map(energy[scen])
    l = lc.assign(label=lc["id"].map(lab))
    leg_bottom = legends(cv, bottom - 1.0, 0.0, new_items=[(t, c) for _, t, c in CATEGORY])
    sheets = block_union(cv, top, u, sel, l, layers, order, emax, XMAX_U,
                         leg_bottom)
    return cv.fig, sheets


def save(fig, sheets, stem: str) -> list[Path]:
    for ext, kw in (("pdf", {"dpi": 600}), ("png", {"dpi": 300})):
        fig.savefig(OUT / f"{stem}.{ext}", facecolor="white", **kw)
    plt.close(fig)
    with pd.ExcelWriter(OUT / f"{stem}_data.xlsx") as xw:
        for k, d in sheets.items():
            d.to_excel(xw, sheet_name=k[:31], index=False)
    return [OUT / f"{stem}.pdf", OUT / f"{stem}.png", OUT / f"{stem}_data.xlsx"]


def main() -> None:
    global DATA, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="case name: read processed/cases/<tag>, do not sync 03_uptodate")
    tag = ap.parse_args().tag
    if tag:
        DATA, OUT = PROC / "cases" / tag, OUT.with_name(OUT.name + f"_case_{tag}")
    OUT.mkdir(parents=True)
    sel = pd.read_csv(DATA / "siting_selected.csv")
    lc = split_capital(pd.read_csv(DATA / "lcos_sites.csv"))
    save(*build_union(sel, lc), "fig6")                            # both scenarios on one map
    prov = OUT / "provenance"; prov.mkdir()
    for f in list(HERE.glob("*.py")) + [FIG / "METHODOLOGY_uptodate.md"] + sorted(FIG.glob("fig6*_caption.md")):
        if f.exists():
            shutil.copy2(f, prov / f.name)
    for f in sorted(FIG.glob("fig6*_caption.md")):
        shutil.copy2(f, OUT / f.name)
    log = [f"run: {OUT.name}"] + [f"processed: {p.name} md5 {hashlib.md5(p.read_bytes()).hexdigest()}"
                                  for p in sorted(DATA.glob("*.csv"))]
    log.append(f"python {sys.version.split()[0]}, matplotlib {mpl.__version__}, pandas {pd.__version__}")
    (prov / "run.log").write_text("\n".join(log) + "\n")
    if tag:
        print(f"wrote {OUT} (case {tag}; 03_uptodate not changed)")
        return
    dst = FIG / "03_uptodate"
    dst.mkdir(exist_ok=True)
    for f in dst.iterdir():
        if f.is_file() and f.name != "UPTODATE.md":
            f.unlink()
    files = sorted(p for p in OUT.iterdir() if p.is_file())
    for f in files:
        shutil.copy2(f, dst / f.name)
    (dst / "UPTODATE.md").write_text(f"# Up-to-date Fig. 6 outputs\n\n- **Run:** `02_runs/{OUT.name}`.\n- **Files:** "
                                     + ", ".join(f"`{f.name}`" for f in files) + ".\n")
    print(f"wrote {OUT}; 03_uptodate synced")


if __name__ == "__main__":
    main()
