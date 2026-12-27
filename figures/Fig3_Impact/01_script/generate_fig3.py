#!/usr/bin/env python3
"""Fig. 3: how the public-capital constraint raises system cost (CONSTRAINED vs UNCONSTRAINED).

Panels:
  a  Change in discounted system cost 2025-2050 (CONSTRAINED minus UNCONSTRAINED) by technology.
  b  Battery storage: energy capacity and equivalent full cycles per year.
  c  Variable renewables: solar and wind capacity, and curtailment rate.
  d  Fossil power: coal and gas capacity, and capacity factor.
  e  Hydropower operation in 2050: mean diurnal output, dry and monsoon seasons.

Run prepare_fig3_data.py first. Usage (from 01_script/): python3 generate_fig3.py
Output: ../02_runs/<YYYYMMDD_HHMMSS>/ (fig3.{pdf,png}, fig3_data.xlsx, fig3_caption.md, provenance/),
then copied to ../03_uptodate/ (always the latest run).
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from datetime import datetime
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
DATA = FIG / "00_data" / "processed"
OUT = FIG / "02_runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
MM = 1 / 25.4
W, H = 183.0, 148.0

PHS, BESS, INK, GREY = "#0072B2", "#DC2626", "#333333", "#777777"        # as Figs 1-2
SC = {"CONSTRAINED": ("#3B3B3B", "#A6A6A6"), "UNCONSTRAINED": ("#D4A017", "#EBD38A")}   # (main, light tint)
# technology colours = panel c palette; non-storage technologies drawn pale (alpha PALE), storage solid
TECH = {"PHS": PHS, "BESS": BESS, "Solar": "#F0E442", "Wind": "#009E73", "Gas": "#8C5A3C", "Coal": "#4D4D4D",
        "Hydro": "#7FB8D8", "Other": "#BBBBBB"}       # 'Other' = bioenergy & geothermal (+ transmission ≈ 0)
PALE = 0.5
DARK = {"Solar": "#9A7D00", "PHS": "#00446E", "BESS": "#9E1A1A"}    # darker shades for labels in a
LEADER = "#333333"                     # b: leaders in the label colour (= INK), distinct from coal (2026-11-19)
STORAGE = ("PHS", "BESS")


ALPHA_A = {"Gas": 0.85}          # panel a: gas drawn less pale (user 2026-11-13)


def alpha(k: str) -> float:
    return 1.0 if k in STORAGE else PALE
YEARS = [2030, 2040, 2050]
FS_LABEL, FS_TICK, FS_SMALL, FS_LETTER = 8, 7, 7, 9          # user 2026-11-17: text 7-8 pt, letters 9 pt

mpl.rcParams.update({                            # as Fig1_Paradox / Fig2_Finance_in_MSEA
    "font.family": "Myriad Pro", "axes.labelweight": "bold",
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": FS_LABEL,
    "axes.labelsize": FS_LABEL, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_TICK, "axes.titlesize": FS_LABEL,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3,
    "ytick.major.size": 3, "legend.frameon": False, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK, "hatch.linewidth": 0.6,
})
GRID = dict(lw=0.3, color="#DDDDDD")
GRID_B = dict(lw=0.7, color="#DDDDDD", zorder=0)   # b: thicker grid, behind all areas (user 2026-11-19)


def axes_mm(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
    return fig.add_axes([x / W, y / H, w / W, h / H])


def title(fig: plt.Figure, x: float, y: float, k: str, text: str) -> None:
    base = (y - 2.8) / H
    fig.text(x / W, base, k, fontsize=FS_LETTER, fontweight="bold", va="baseline", ha="left")
    fig.text((x + 4.5) / W, base, text, fontsize=FS_LABEL, fontweight="bold", va="baseline", ha="left")


# ---------------------------------------------------------------- a: cost change
def panel_cost(ax: plt.Axes) -> pd.DataFrame:
    c = pd.read_csv(DATA / "cost_components.csv")
    c["item"] = c["group"]                     # Hydro separate; Other = bioenergy, geothermal (+ transmission ≈ 0)
    piv = c.pivot_table(index="item", columns="scenario", values="bnUSD", aggfunc="sum")
    d = (piv["CONSTRAINED"] - piv["UNCONSTRAINED"]).rename("delta_bnUSD").to_frame()
    fuel = c[c["component"] == "Fuel"].pivot_table(index="item", columns="scenario", values="bnUSD", aggfunc="sum")
    d["of_which_fuel"] = (fuel["CONSTRAINED"] - fuel["UNCONSTRAINED"]).reindex(d.index).fillna(0)
    order = ["PHS", "BESS", "Solar", "Wind", "Gas", "Coal", "Hydro", "Other"]
    d = d.reindex(order)
    names = {"PHS": "Pumped hydro\nstorage (PHS)", "Solar": "Solar PV", "BESS": "Battery storage",   # first use: full name
             "Wind": "Wind", "Gas": "Gas", "Coal": "Coal", "Hydro": "Hydropower",
             "Other": "Bioenergy\n& geothermal"}
    total = float(d["delta_bnUSD"].sum())
    base_unc = float(piv["UNCONSTRAINED"].sum())
    y = np.arange(len(d))
    left = 0.0
    hf = ht = 0.62 * 0.7                          # all bars, total included, 30% thinner (user 2026-11-17)
    val = lambda v: f"{v:+.0f}" if round(v) != 0 else "0"      # integers (user 2026-11-17)
    for i, (k, r) in enumerate(d.iterrows()):                 # waterfall, top to bottom
        v = r["delta_bnUSD"]
        ax.barh(i, v, left=left, height=hf, color="white", lw=0, zorder=2.5)   # hides x = 0 line
        ax.barh(i, v, left=left, height=hf, color=TECH[k], alpha=alpha(k), edgecolor="none", zorder=3)
        if abs(v) < 0.3:                                       # ~0 (hydropower): a line in its colour (2026-11-19)
            ax.plot([left + v, left + v], [i - hf / 2, i + hf / 2], color=TECH[k], lw=1.6, zorder=3.5,
                    solid_capstyle="butt")
        if abs(v) >= 6:                                        # value inside wide bars
            ax.text(left + v / 2, i, val(v), fontsize=FS_SMALL, ha="center", va="center",
                    color="white" if k in STORAGE else INK,
                    fontweight="bold", zorder=5)
        else:
            ax.text(left + v + 0.6, i, val(v), fontsize=FS_SMALL, ha="left", va="center", color=INK, zorder=5,
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))   # v3: clear of the x = 0 line
        if i < len(d) - 1:
            ax.plot([left + v, left + v], [i + hf / 2, i + 1 - hf / 2], color=GREY, lw=0.4, zorder=2)
        left += v
    i = len(d)
    ax.plot([left, left], [i - 1 + hf / 2, i - ht / 2], color=GREY, lw=0.4, zorder=2)
    with mpl.rc_context({"hatch.linewidth": 1.0}):            # white, medium-width diagonal lines
        ax.barh(i, total, height=ht, facecolor=SC["CONSTRAINED"][0], edgecolor="white", hatch="////", lw=0,
                zorder=3)
    ax.text(total + 0.6, i, f"{total:+.0f}\n({100 * total / base_unc:+.0f}%)", fontsize=FS_SMALL,
            fontweight="bold", ha="left", va="center", color=INK, linespacing=1.05)
    ax.set_yticks(list(y) + [i], [names[k] for k in d.index] + ["Power system cost"])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    for t in ax.get_yticklabels():
        t.set_linespacing(1.5)
    ax.set_ylim(i + 0.6, -0.6)
    ax.axvline(0, color=INK, lw=0.6, zorder=2)
    ax.set_xlim(-38, 30)
    ax.set_xticks([-30, -20, -10, 0, 10, 20, 30])          # no grid lines in a (user 2026-11-19)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Change in power system cost [billion USD]", labelpad=2)
    ax.annotate("(CONSTRAINED − UNCONSTRAINED)", xy=(0.5, 0), xycoords="axes fraction", xytext=(0, -24.5),
                textcoords="offset points", ha="center", va="top", fontsize=FS_LABEL, color=INK)   # regular weight
    d.loc["Total"] = [total, float(d["of_which_fuel"].sum())]
    return d.reset_index().rename(columns={"index": "item"})


# ---------------------------------------------------------------- b: seasonal generation change
SEASON_ORDER = ["PHS", "BESS", "Solar", "Wind", "Gas", "Coal", "Other"]
SEASON_NAMES = {"PHS": "PHS", "BESS": "Battery storage", "Solar": "Solar PV", "Wind": "Wind", "Gas": "Gas",
                "Coal": "Coal", "Other": "Hydropower\n& others"}
SEASONS = [("Dry (Nov–Apr)", "Dry season (Nov–Apr)"), ("Monsoon (May–Oct)", "Monsoon season (May–Oct)")]


def icon(ax: plt.Axes, kind: str, col: str) -> None:
    """Original technology glyphs, drawn from basic shapes (no third-party artwork), on a pale round badge."""
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle, PathPatch
    from matplotlib.path import Path as MPath
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.axis("off")
    r, g, b = to_rgb(col)
    ax.add_patch(Circle((0.5, 0.5), 0.5, facecolor=(r + (1 - r) * 0.82, g + (1 - g) * 0.82, b + (1 - b) * 0.82),
                        edgecolor="none"))                                   # badge = 18% tint
    C3 = MPath.CURVE3

    def blob(pts: list, fc: str) -> None:                                   # closed quadratic-Bezier shape
        codes = [MPath.MOVETO] + [C3] * (len(pts) - 1)
        ax.add_patch(PathPatch(MPath(pts, codes), facecolor=fc, edgecolor="none"))

    if kind == "PHS":            # upper and lower reservoir, up/down arrow = pump / generate
        ax.add_patch(Polygon([[0.12, 0.79], [0.52, 0.79], [0.47, 0.64], [0.17, 0.64]], color=col))
        ax.add_patch(Polygon([[0.12, 0.36], [0.52, 0.36], [0.47, 0.21], [0.17, 0.21]], color=col))
        x = 0.74
        ax.plot([x, x], [0.36, 0.64], color=col, lw=1.0, solid_capstyle="butt")
        for tip, sgn in ((0.78, 1), (0.22, -1)):
            ax.add_patch(Polygon([[x, tip], [x - 0.075, tip - sgn * 0.13], [x + 0.075, tip - sgn * 0.13]],
                                 closed=True, color=col))
    elif kind == "BESS":         # battery with a lightning bolt
        ax.add_patch(FancyBboxPatch((0.20, 0.30), 0.54, 0.40, boxstyle="round,pad=0,rounding_size=0.07",
                                    facecolor=col, edgecolor="none"))
        ax.add_patch(Rectangle((0.74, 0.43), 0.07, 0.14, color=col))
        ax.add_patch(Polygon([[0.50, 0.65], [0.36, 0.48], [0.47, 0.48], [0.42, 0.35], [0.58, 0.53],
                              [0.47, 0.53]], closed=True, color="white"))
    elif kind == "Solar":        # tilted module with cell grid
        pts = np.array([[0.12, 0.26], [0.70, 0.26], [0.88, 0.70], [0.30, 0.70]])
        ax.add_patch(Polygon(pts, closed=True, facecolor="#3D5A80", edgecolor="none"))
        for t in (1 / 3, 2 / 3):
            a_, b_ = pts[0] + t * (pts[1] - pts[0]), pts[3] + t * (pts[2] - pts[3])
            ax.plot([a_[0], b_[0]], [a_[1], b_[1]], color="white", lw=0.5)
        m0, m1 = (pts[0] + pts[3]) / 2, (pts[1] + pts[2]) / 2
        ax.plot([m0[0], m1[0]], [m0[1], m1[1]], color="white", lw=0.5)
    elif kind == "Wind":         # tapered tower and three tapered blades
        ax.add_patch(Polygon([[0.47, 0.12], [0.53, 0.12], [0.51, 0.58], [0.49, 0.58]], color=col))
        hub = np.array([0.50, 0.60])
        for ang in (90, 210, 330):
            d = np.array([np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))]); n = np.array([-d[1], d[0]])
            ax.add_patch(Polygon([hub + 0.035 * n, hub + 0.30 * d + 0.012 * n, hub + 0.32 * d,
                                  hub - 0.035 * n], closed=True, color=col))
        ax.add_patch(Circle(hub, 0.045, color=col))
    elif kind == "Gas":          # two-tone flame
        blob([(0.50, 0.86), (0.78, 0.52), (0.72, 0.24), (0.50, 0.14), (0.28, 0.24), (0.22, 0.52),
              (0.50, 0.86)], col)
        blob([(0.50, 0.56), (0.64, 0.36), (0.58, 0.22), (0.50, 0.19), (0.42, 0.22), (0.36, 0.36),
              (0.50, 0.56)], "white")
    elif kind == "Coal":         # heap of faceted lumps
        for (x, y, rr, rot) in ((0.33, 0.33, 0.15, 0.2), (0.64, 0.32, 0.16, 0.6), (0.49, 0.56, 0.15, 0.0)):
            ang = np.linspace(0, 2 * np.pi, 7)[:-1] + rot
            ax.add_patch(Polygon(np.c_[x + rr * np.cos(ang), y + rr * np.sin(ang)], closed=True, color=col))
    elif kind == "Hydro":        # water drop (hydropower)
        blob([(0.50, 0.86), (0.76, 0.50), (0.74, 0.32), (0.50, 0.14), (0.26, 0.32), (0.24, 0.50),
              (0.50, 0.86)], col)
    elif kind == "Other":        # leaf (bioenergy & geothermal)
        blob([(0.22, 0.20), (0.26, 0.74), (0.82, 0.84), (0.80, 0.30), (0.22, 0.20)], col)
        ax.plot([0.26, 0.70], [0.24, 0.72], color="white", lw=0.6)


def add_icons(fig: plt.Figure, ax: plt.Axes, keys: list[str], x_mm, size: float = 4.2) -> None:
    """One icon per y-row of ax, centred at x_mm (figure mm; scalar or one per row), vertically on the row."""
    pos = ax.get_position()
    y0, y1 = ax.get_ylim()                                         # inverted axis: y0 bottom value, y1 top
    xs = list(x_mm) if np.ndim(x_mm) else [x_mm] * len(keys)
    for i, (k, x_mm) in enumerate(zip(keys, xs)):
        frac = (y0 - i) / (y0 - y1)
        yc = (pos.y0 + frac * pos.height) * H
        ia = fig.add_axes([(x_mm - size / 2) / W, (yc - size / 2) / H, size / W, size / H])
        if k is None:
            ia.remove(); continue
        icon(ia, k, {"Hydro": "#4C9BC9", "Other": "#5BAA4A"}.get(k, TECH.get(k, GREY)))


# fill style per season in b: (dry, monsoon); each = dict(kind, hatch, hlw)
#   kind: "solid" (tech colour, storage solid / others pale), "tint" (light tint), "hatch" (white + pattern),
#         "solidhatch" (tech colour + white pattern), "outline" (white + outline)
STRIPES = "\\" * 10                    # dense back-slash stripes (10 per hatch cell)
FILL_VARIANTS = {
    "F0_current_solid_dots": (dict(kind="solid"), dict(kind="hatch", hatch="....", hlw=0.9)),
    "F1_dark_light": (dict(kind="solid"), dict(kind="tint")),
    "F2_horizontal_vertical": (dict(kind="hatch", hatch="------", hlw=0.7), dict(kind="hatch", hatch="||||||", hlw=0.7)),
    "F3_crosshatch_dots": (dict(kind="hatch", hatch="xxxx", hlw=0.5), dict(kind="hatch", hatch="....", hlw=0.9)),
    "F4_solid_whitestripes": (dict(kind="solid"), dict(kind="solidhatch", hatch="\\\\\\", hlw=0.8)),
    "F5_outline_solid": (dict(kind="outline"), dict(kind="solid")),
    "F6_grid_dots": (dict(kind="hatch", hatch="++++", hlw=0.45), dict(kind="hatch", hatch="oo", hlw=0.5)),
    # adopted 2026-11-12: dry = coloured cross-hatch; monsoon = dense coloured stripes (back-slash, opposite to
    # the storage-charging hatch in a), white fill, coloured frame
    "F7_crosshatch_stripes": (dict(kind="hatch", hatch="xxxx", hlw=0.5),
                              dict(kind="hatch", hatch=STRIPES, hlw=0.5)),
}
FILL = FILL_VARIANTS["F7_crosshatch_stripes"]


def fill_bar(ax: plt.Axes, y: float, v: float, h: float, k: str, st: dict) -> None:
    from matplotlib.colors import to_rgb
    col = TECH[k]
    if st["kind"] == "solid":
        ax.barh(y, v, height=h, color=col, alpha=alpha(k), lw=0, zorder=3)
        return
    if st["kind"] == "tint":
        r, g, b = to_rgb(col)
        ax.barh(y, v, height=h, color=(r + (1 - r) * 0.6, g + (1 - g) * 0.6, b + (1 - b) * 0.6), lw=0, zorder=3)
    elif st["kind"] == "solidhatch":
        with mpl.rc_context({"hatch.linewidth": st["hlw"]}):
            ax.barh(y, v, height=h, facecolor=col, edgecolor="white", hatch=st["hatch"], lw=0, alpha=alpha(k),
                    zorder=3)
        return
    elif st["kind"] == "hatch":
        with mpl.rc_context({"hatch.linewidth": st["hlw"]}):
            ax.barh(y, v, height=h, facecolor="white", edgecolor=col, hatch=st["hatch"], lw=0, zorder=3)
    elif st["kind"] == "outline":
        ax.barh(y, v, height=h, facecolor="white", lw=0, zorder=3)
    ax.barh(y, v, height=h, facecolor="none", edgecolor=col, lw=0.6, zorder=4)


def legend_patch(st: dict, label: str) -> Patch:
    g = "#777777"
    if st["kind"] == "solid":
        return Patch(facecolor="#BBBBBB", lw=0, label=label)
    if st["kind"] == "tint":
        return Patch(facecolor="#D2D2D2", edgecolor=g, lw=0.6, label=label)
    if st["kind"] == "solidhatch":
        return Patch(facecolor="#BBBBBB", edgecolor="white", hatch=st["hatch"], lw=0, label=label)
    if st["kind"] == "outline":
        return Patch(facecolor="white", edgecolor=g, lw=0.6, label=label)
    return Patch(facecolor="white", edgecolor=g, hatch=st["hatch"], lw=0.6, label=label)


PANEL_B = "season_wf"  # 2026-11-13: dry / monsoon waterfalls with charging rows; "annual" = 170604 version
_PREV = "annual"          # main since 2026-11-12 17:3x (b VRE drop, c net demand); others = earlier variants
DEMAND_COL = "#4B2E83"
NETDEM_COL = "#BDBDBD"            # dark purple: demand line in a
SF_ORDER = ["Solar", "Wind", "Other", "PHS", "BESS", "Coal", "Gas"]     # left to right; fossil at the end
SF_NAME = {"Solar": "Solar PV", "Wind": "Wind", "Other": "Hydropower & others", "PHS": "PHS",
           "BESS": "Battery storage", "Coal": "Coal", "Gas": "Gas"}


def panel_season_first(ax: plt.Axes) -> pd.DataFrame:
    """Variant b: seasonal generation mix [TWh] per season (dry, monsoon), then scenario; fossil highlighted."""
    sg = pd.read_csv(DATA / "seasonal_generation_2050.csv")
    sg = sg[sg["flow"] == "generation"].copy()
    sg["item"] = sg["group"].replace({"Hydro": "Other"})
    piv = sg.pivot_table(index=["season", "scenario"], columns="item", values="TWh", aggfunc="sum")
    groups = [("Dry (Nov–Apr)", "Dry season (Nov–Apr)", 0.0), ("Monsoon (May–Oct)", "Monsoon season (May–Oct)", 3.2)]
    ax.axhspan(2.45, 5.05, color="#EAF3FA", lw=0, zorder=0)                # emphasise the monsoon season
    for season, header, y0 in groups:
        ax.text(0, y0 - 0.15, header, fontsize=FS_TICK, fontweight="bold", ha="left", va="bottom", color=INK)
        for dy, scen in ((0.55, "UNCONSTRAINED"), (1.45, "CONSTRAINED")):
            y = y0 + dy
            left = 0.0
            for k in SF_ORDER:
                v = float(piv.loc[(season, scen), k])
                fossil = k in ("Coal", "Gas")
                ax.barh(y, v, left=left, height=0.72, color=TECH[k],
                        alpha=1.0 if fossil or k in STORAGE else PALE, lw=0, zorder=3)
                if fossil:
                    ax.barh(y, v, left=left, height=0.72, facecolor="none", edgecolor=INK, lw=0.6, zorder=4)
                left += v
            fos = float(piv.loc[(season, scen), ["Coal", "Gas"]].sum())
            ax.text(left + 10, y, f"{fos:.0f} TWh ({100 * fos / left:.0f}%)", fontsize=FS_SMALL,
                    fontweight="bold", ha="left", va="center", color=INK)
            ax.text(-10, y, scen, fontsize=FS_SMALL, ha="right", va="center", color=SC[scen][0],
                    fontweight="bold")
    ax.text(1.0, 1.0, "Gas + coal (share)", transform=ax.transAxes, fontsize=FS_SMALL, ha="right", va="bottom",
            color=GREY)
    ax.set_ylim(5.1, -0.45); ax.set_yticks([])
    ax.set_xlim(0, 1000); ax.set_xticks([0, 250, 500, 750])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", **GRID); ax.set_axisbelow(True)
    ax.set_xlabel("Seasonal generation in 2050 [TWh]", labelpad=2)
    d, m = piv.loc[("Dry (Nov–Apr)", "CONSTRAINED")], piv.loc[("Monsoon (May–Oct)", "CONSTRAINED")]
    gd = d["Gas"] - piv.loc[("Dry (Nov–Apr)", "UNCONSTRAINED"), "Gas"]
    gm = m["Gas"] - piv.loc[("Monsoon (May–Oct)", "UNCONSTRAINED"), "Gas"]
    note = (f"Monsoon vs dry season (CONSTRAINED): solar PV {100 * (m['Solar'] / d['Solar'] - 1):+.0f}%, "
            f"wind {100 * (m['Wind'] / d['Wind'] - 1):+.0f}%, hydropower & others "
            f"{100 * (m['Other'] / d['Other'] - 1):+.0f}%.\nThe constraint adds {gd:.0f} TWh of gas in the dry season "
            f"and {gm:.0f} TWh in the monsoon season.").replace("-", "−")
    ax.annotate(note, xy=(0, 0), xycoords="axes fraction", xytext=(-55, -62), textcoords="offset points",
                fontsize=FS_SMALL, ha="left", va="top", color=INK, linespacing=1.3)
    leg = [Patch(color=TECH[k], alpha=1.0 if k in ("Coal", "Gas") or k in STORAGE else PALE, label=SF_NAME[k])
           for k in SF_ORDER]
    ax.legend(handles=leg, loc="upper left", bbox_to_anchor=(-0.30, -0.36), ncol=7, fontsize=FS_SMALL,
              handlelength=1.0, handleheight=0.8, columnspacing=0.7, labelspacing=0.3, borderaxespad=0,
              handletextpad=0.4)
    return piv.reset_index()


# ---- Monsoon − Dry variants of panel b
MD_ORDER = ["Solar", "Wind", "PHS", "BESS", "Other", "Coal", "Gas"]
MD_NAME = {"Solar": "Solar PV", "Wind": "Wind", "PHS": "PHS", "BESS": "Battery storage",
           "Other": "Hydropower\n& others", "Coal": "Coal", "Gas": "Gas"}


def monsoon_minus_dry() -> pd.DataFrame:
    sg = pd.read_csv(DATA / "seasonal_generation_2050.csv")
    sg = sg[sg["flow"] == "generation"].copy()
    sg["item"] = sg["group"].replace({"Hydro": "Other"})
    t = sg.pivot_table(index="item", columns=["scenario", "season"], values="TWh", aggfunc="sum")
    return pd.DataFrame({sc: t[(sc, "Monsoon (May–Oct)")] - t[(sc, "Dry (Nov–Apr)")] for sc in SC}).reindex(MD_ORDER)


def md_axis(ax: plt.Axes, xlim: tuple, ticks: list) -> None:
    ax.axvline(0, color=INK, lw=0.6, zorder=2)
    ax.set_xlim(*xlim); ax.set_xticks(ticks)
    ax.grid(axis="x", **GRID); ax.set_axisbelow(True)
    ax.set_xlabel("Monsoon − dry season generation in 2050 [TWh]", labelpad=2)


def panel_md_grouped(ax: plt.Axes) -> pd.DataFrame:
    """V1: per technology, monsoon − dry for each scenario (paired bars); fossil rows highlighted."""
    md = monsoon_minus_dry()
    ax.axhspan(4.5, 6.5, color="#FBEFE6", lw=0, zorder=0)                    # fossil rows
    h = 0.36
    for i, k in enumerate(MD_ORDER):
        for j, sc in enumerate(["UNCONSTRAINED", "CONSTRAINED"]):
            v = float(md.loc[k, sc]); y = i + (j - 0.5) * h * 1.08
            ax.barh(y, v, height=h, color=SC[sc][0], lw=0, zorder=3)
            ax.text(v + (2 if v >= 0 else -2), y, f"{v:+.0f}", fontsize=FS_SMALL, ha="left" if v >= 0 else "right",
                    va="center", color=INK)
    ax.set_yticks(range(len(MD_ORDER)), [MD_NAME[k] for k in MD_ORDER])
    ax.set_ylim(len(MD_ORDER) - 0.45, -0.55)
    ax.tick_params(axis="y", length=0, pad=19)
    ax.spines["left"].set_visible(False)
    md_axis(ax, (-105, 110), [-100, -50, 0, 50, 100])
    ax.text(0.99, 0.5 / 7 + 0.0, "", transform=ax.transAxes)
    g = md.loc["Gas"]
    ax.text(44, 6.0, f"×{g['CONSTRAINED'] / g['UNCONSTRAINED']:.1f} extra gas\nwith the constraint", fontsize=FS_SMALL,
            fontweight="bold", ha="left", va="center", color=INK, linespacing=1.1)
    ax.text(-100, -0.5, "Less in monsoon", fontsize=FS_SMALL, color=GREY, ha="left", va="top")
    ax.text(105, -0.5, "More in monsoon", fontsize=FS_SMALL, color=GREY, ha="right", va="top")
    ax.legend(handles=[Patch(color=SC["CONSTRAINED"][0], label="CONSTRAINED"),
                       Patch(color=SC["UNCONSTRAINED"][0], label="UNCONSTRAINED")],
              loc="upper right", bbox_to_anchor=(1.0, 0.93), fontsize=FS_SMALL, handlelength=1.0,
              handleheight=0.8, borderaxespad=0.2)
    return md.reset_index()


def waterfall_row(ax: plt.Axes, y: float, md: pd.Series, h: float) -> None:
    left = 0.0
    for k in MD_ORDER:
        v = float(md[k])
        fossil = k in ("Coal", "Gas")
        ax.barh(y, v, left=left, height=h, color=TECH[k], alpha=1.0 if fossil or k in STORAGE else PALE, lw=0,
                zorder=3)
        if fossil:
            ax.barh(y, v, left=left, height=h, facecolor="none", edgecolor=INK, lw=0.6, zorder=4)
        left += v


def panel_md_waterfall(ax: plt.Axes) -> pd.DataFrame:
    """V2: monsoon gap build-up per scenario: losses (solar, wind, storage), then hydropower and fossil fill it."""
    md = monsoon_minus_dry()
    rows = []
    for y0, sc in ((0, "CONSTRAINED"), (1, "UNCONSTRAINED")):
        left, cum = 0.0, []
        for i, k in enumerate(MD_ORDER):
            v = float(md.loc[k, sc]); fossil = k in ("Coal", "Gas")
            y = y0 * (len(MD_ORDER) + 1.2) + i
            ax.barh(y, v, left=left, height=0.62, color=TECH[k],
                    alpha=1.0 if fossil or k in STORAGE else PALE, lw=0, zorder=3)
            if fossil:
                ax.barh(y, v, left=left, height=0.62, facecolor="none", edgecolor=INK, lw=0.6, zorder=4)
            if i < len(MD_ORDER) - 1:
                ax.plot([left + v] * 2, [y + 0.31, y + 0.69], color=GREY, lw=0.4, zorder=2)
            ax.text(left + v + (2 if v >= 0 else -2), y, f"{v:+.0f}", fontsize=FS_SMALL,
                    ha="left" if v >= 0 else "right", va="center", color=INK,
                    fontweight="bold" if k == "Gas" else "normal")
            left += v
        top = y0 * (len(MD_ORDER) + 1.2) - 0.75
        ax.text(-135, top, sc, fontsize=FS_TICK, fontweight="bold", ha="left", va="center", color=SC[sc][0])
        rows.append(md[sc])
    labels = [MD_NAME[k].replace("\n", " ") for k in MD_ORDER]
    ax.set_yticks(list(range(7)) + [i + 8.2 for i in range(7)], labels * 2, fontsize=FS_SMALL)
    ax.set_ylim(14.8, -1.4)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    md_axis(ax, (-135, 60), [-100, -50, 0, 50])
    return md.reset_index()


def panel_md_diverging(ax: plt.Axes) -> pd.DataFrame:
    """V3: one row per scenario; losses stacked left of zero, gains right; gas outlined and labelled."""
    md = monsoon_minus_dry()
    for y, sc in ((0, "UNCONSTRAINED"), (1, "CONSTRAINED")):
        neg, pos = 0.0, 0.0
        for k in MD_ORDER:
            v = float(md.loc[k, sc]); fossil = k in ("Coal", "Gas")
            start = neg if v < 0 else pos
            ax.barh(y, v, left=start, height=0.56, color=TECH[k],
                    alpha=1.0 if fossil or k in STORAGE else PALE, lw=0, zorder=3)
            if fossil:
                ax.barh(y, v, left=start, height=0.56, facecolor="none", edgecolor=INK, lw=0.6, zorder=4)
            if abs(v) >= 14:
                ax.text(start + v / 2, y, f"{v:+.0f}", fontsize=FS_SMALL, ha="center", va="center",
                        color="white" if k in ("PHS", "BESS", "Coal", "Gas") else INK, zorder=5,
                        fontweight="bold" if k == "Gas" else "normal")
            if v < 0:
                neg += v
            else:
                pos += v
        gas = float(md.loc["Gas", sc])
        ax.text(pos + 4, y, f"gas {gas:+.0f}", fontsize=FS_SMALL, fontweight="bold", ha="left", va="center",
                color=TECH["Gas"])
    ax.set_yticks([0, 1], ["UNCONSTRAINED", "CONSTRAINED"])
    for t, sc in zip(ax.get_yticklabels(), ["UNCONSTRAINED", "CONSTRAINED"]):
        t.set_color(SC[sc][0]); t.set_fontweight("bold")
    ax.set_ylim(1.55, -0.95)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    md_axis(ax, (-135, 190), [-100, -50, 0, 50, 100, 150])
    ax.text(-130, -0.62, "Less in monsoon", fontsize=FS_SMALL, color=GREY, ha="left", va="center")
    ax.text(185, -0.62, "More in monsoon", fontsize=FS_SMALL, color=GREY, ha="right", va="center")
    g = md.loc["Gas"]
    ax.text(0.0, -0.45, f"Extra monsoon gas: {g['CONSTRAINED']:.0f} vs {g['UNCONSTRAINED']:.0f} TWh "
            f"(×{g['CONSTRAINED'] / g['UNCONSTRAINED']:.1f} with the constraint)", transform=ax.transAxes,
            fontsize=FS_SMALL, fontweight="bold", ha="left", va="top", color=INK)
    leg = [Patch(color=TECH[k], alpha=1.0 if k in ("Coal", "Gas") or k in STORAGE else PALE,
                 label=MD_NAME[k].replace("\n", " ")) for k in MD_ORDER]
    ax.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.0, -0.62), ncol=4, fontsize=FS_SMALL,
              handlelength=1.0, handleheight=0.8, columnspacing=0.8, labelspacing=0.3, borderaxespad=0)
    return md.reset_index()


SHARE_ROWS = SEASON_ORDER + ["Storage", "Fossil"]
SHARE_NAMES = dict(SEASON_NAMES, Storage="Storage\n(PHS + battery)", Fossil="Fossil\n(gas + coal)")


def panel_share(ax: plt.Axes) -> pd.DataFrame:
    """Variant b: change in generation share (CONSTRAINED − UNCONSTRAINED) [pp], dry vs monsoon season, 2050."""
    sg = pd.read_csv(DATA / "seasonal_generation_2050.csv")
    sg = sg[sg["flow"] == "generation"].copy()
    sg["item"] = sg["group"].replace({"Hydro": "Other"})
    t = sg.pivot_table(index=["scenario", "season"], columns="item", values="TWh", aggfunc="sum")
    share = 100 * t.div(t.sum(axis=1), axis=0)
    share["Storage"] = share["PHS"] + share["BESS"]
    share["Fossil"] = share["Gas"] + share["Coal"]
    h = 0.36
    out = []
    ax.axhline(len(SEASON_ORDER) - 0.5, color=GREY, lw=0.4, ls=(0, (2, 2)), zorder=1)
    for i, k in enumerate(SHARE_ROWS):
        col_k = {"Storage": "PHS", "Fossil": "Gas"}.get(k, k)
        for j, (season, _) in enumerate(SEASONS):
            v = float(share.loc[("CONSTRAINED", season), k] - share.loc[("UNCONSTRAINED", season), k])
            out.append(dict(item=k, season=season, delta_pp=v,
                            BAU_pct=float(share.loc[("CONSTRAINED", season), k]),
                            UNCONSTRAINED_pct=float(share.loc[("UNCONSTRAINED", season), k])))
            y = i + (j - 0.5) * h * 1.08
            fill_bar(ax, y, v, h, col_k, FILL[j])
            ax.text(v + (0.25 if v >= 0 else -0.25), y, f"{v:+.1f}", fontsize=FS_SMALL,
                    ha="left" if v >= 0 else "right", va="center", color=INK,
                    fontweight="bold" if k in ("Storage", "Fossil") else "normal")
    ax.axvline(0, color=INK, lw=0.6, zorder=2)
    ax.set_yticks(range(len(SHARE_ROWS)), [SHARE_NAMES[k] for k in SHARE_ROWS])
    for tl, k in zip(ax.get_yticklabels(), SHARE_ROWS):
        if k in ("Storage", "Fossil"):
            tl.set_fontweight("bold")
    ax.set_ylim(len(SHARE_ROWS) - 0.45, -0.55)
    ax.set_xlim(-14, 10); ax.set_xticks([-10, -5, 0, 5, 10])
    ax.grid(axis="x", **GRID); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=19)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Change in generation share in 2050 [pp]", labelpad=2)
    ax.annotate("(CONSTRAINED − UNCONSTRAINED)", xy=(0.5, 0), xycoords="axes fraction", xytext=(0, -20.5),
                textcoords="offset points", ha="center", va="top", fontsize=FS_LABEL, color=INK)
    with mpl.rc_context({"hatch.linewidth": 0.6}):
        leg = [legend_patch(FILL[0], SEASONS[0][1]), legend_patch(FILL[1], SEASONS[1][1])]
    ax.legend(handles=leg, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=FS_SMALL, handlelength=1.6,
              handleheight=0.9, labelspacing=0.3, borderaxespad=0.3)
    return pd.DataFrame(out)


SEASON_DAYS = {"Dry (Nov–Apr)": 181, "Monsoon (May–Oct)": 184}


def monsoon_minus_dry_daily() -> pd.DataFrame:
    """Mean daily generation, monsoon − dry season, 2050 [GWh/day], by technology group and scenario."""
    sg = pd.read_csv(DATA / "seasonal_generation_2050.csv")
    sg = sg[sg["flow"] == "generation"].copy()
    sg["item"] = sg["group"].replace({"Hydro": "Other"})
    sg["GWh_day"] = sg["TWh"] * 1e3 / sg["season"].map(SEASON_DAYS)
    t = sg.pivot_table(index="item", columns=["scenario", "season"], values="GWh_day", aggfunc="sum")
    return pd.DataFrame({sc: t[(sc, "Monsoon (May–Oct)")] - t[(sc, "Dry (Nov–Apr)")] for sc in SC}).reindex(MD_ORDER)


BAL_COL = {"Solar": TECH["Solar"], "Wind": TECH["Wind"], "Hydro": "#7FB8D8", "Bio": "#BBBBBB",
           "PHS": PHS, "BESS": BESS, "Gas": TECH["Gas"], "Coal": TECH["Coal"], "Demand": "#7A5C99",
           "Losses": "#9E9E9E"}
BAL_PALE = {"Solar", "Wind", "Hydro", "Bio", "Gas", "Coal"}


def balance_steps() -> dict[str, pd.Series]:
    """Monsoon − dry season mean daily balance terms [GWh/day] per scenario (sums to 0 incl. demand and losses)."""
    b = pd.read_csv(DATA / "monsoon_balance_2050.csv")
    p = b.pivot_table(index="item", columns=["scenario", "season"], values="GWh_day")
    d = {sc: p[(sc, "Monsoon (May–Oct)")] - p[(sc, "Dry (Nov–Apr)")] for sc in SC}
    out = {}
    for sc, x in d.items():
        out[sc] = pd.Series({
            "Solar": x["gen_Solar"], "Wind": x["gen_Wind"], "Hydro": x["gen_Hydro"], "Bio": x["gen_Other"],
            "PHS": x["gen_PHS"] - x["charge_PHS"], "BESS": x["gen_BESS"] - x["charge_BESS"],
            "Gas": x["gen_Gas"], "Coal": x["gen_Coal"], "Demand": -x["demand"], "Losses": -x["residual_losses"]})
    return out


def waterfall(ax: plt.Axes, steps: dict, keys: list, labels: dict, start: str | None, end: str,
              bold: set, stagger_labels: bool = False, labels_above: bool = False) -> dict:
    """Two waterfalls (CONSTRAINED, UNCONSTRAINED); optional start bar = renewables total; end bar = running total."""
    x, xt, xl, totals = 0.0, [], [], {}
    for sc in ["CONSTRAINED", "UNCONSTRAINED"]:
        st = steps[sc]
        x0, cum = x, 0.0
        if start:
            cum = float(st[["Solar", "Wind", "Hydro", "Bio"]].sum())
            ax.bar(x, cum, 0.7, facecolor="white", edgecolor=SC[sc][0], lw=1.0, zorder=3)
            ax.text(x, cum - 12, f"{cum:+.0f}", fontsize=FS_SMALL, fontweight="bold", ha="center", va="top",
                    color=INK)
            ax.plot([x + 0.35, x + 0.65], [cum] * 2, color=GREY, lw=0.4, zorder=2)
            xt.append(x); xl.append(start); x += 1
        for k in keys:
            v = float(st[k])
            ax.bar(x, v, 0.7, bottom=cum, color=BAL_COL[k], alpha=PALE if k in BAL_PALE else 1.0, lw=0, zorder=3)
            ax.plot([x + 0.35, x + 0.65], [cum + v] * 2, color=GREY, lw=0.4, zorder=2)
            if k in bold:
                top = max(cum, cum + v)
                ax.text(x, top + 12, f"{v:+.0f}", fontsize=FS_SMALL, fontweight="bold", ha="center",
                        va="bottom", color=INK)
            cum += v; xt.append(x); xl.append(labels[k]); x += 1
        if abs(cum) < 1e-6 or end == "Balance":
            ax.plot([x - 0.35, x + 0.35], [cum, cum], color=SC[sc][0], lw=1.6, zorder=4)
            ax.text(x, cum + 12, f"{cum:+.0f}".replace("+0", "0").replace("-0", "0"), fontsize=FS_SMALL,
                    fontweight="bold", ha="center", va="bottom", color=INK)
        else:
            ax.bar(x, cum, 0.7, facecolor="none", edgecolor=SC[sc][0], lw=1.0, zorder=4)
            ax.text(x, cum - 12, f"{cum:+.0f}", fontsize=FS_SMALL, fontweight="bold", ha="center", va="top",
                    color=INK)
        xt.append(x); xl.append(end)
        yl = 0.92 if stagger_labels and sc == "UNCONSTRAINED" else 1.0
        ax.text((x0 + x) / 2, 1.03 if labels_above else yl, sc, transform=ax.get_xaxis_transform(),
                fontsize=FS_SMALL, fontweight="bold", ha="center", va="bottom" if labels_above else "top",
                color=SC[sc][0])
        totals[sc] = cum
        x += 1.7
    ax.axhline(0, color=INK, lw=0.6, zorder=2)
    ax.set_xticks(xt, xl, fontsize=FS_SMALL, rotation=90)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.7, x - 1.0)
    ax.grid(axis="y", **GRID); ax.set_axisbelow(True)
    ax.spines["bottom"].set_visible(False)
    return totals


def seasonal_balance() -> pd.DataFrame:
    """Mean daily balance per scenario and season [GWh/day] (from monsoon_balance_2050.csv)."""
    b = pd.read_csv(DATA / "monsoon_balance_2050.csv")
    return b.pivot_table(index=["scenario", "season"], columns="item", values="GWh_day")


def panel_flex(fig: plt.Figure) -> pd.DataFrame:
    """Variant b [TWh/day, mean daily value per season, 2050]:
    b1 renewable generation (solar PV, wind, hydropower, bioenergy & geothermal), dry vs monsoon, per scenario;
    b2 flexibility demand (left bar) vs supply (right bar) per season and scenario.
    Flexibility demand = demand + transmission losses − solar PV − wind (residual demand) + storage charging;
    supply = hydropower + bioenergy & geothermal + PHS + battery discharge + gas + coal (closes exactly)."""
    t = seasonal_balance() / 1e3                                   # GWh/day -> TWh/day
    seasons = [("Dry (Nov–Apr)", "Dry season"), ("Monsoon (May–Oct)", "Monsoon season")]
    scen = ["CONSTRAINED", "UNCONSTRAINED"]
    rows = []
    kw = dict(xy=(0, 0.5), xycoords="axes fraction", textcoords="offset points", rotation=90, ha="center",
              va="center", color=INK)
    # ---- b1 renewables
    a1 = axes_mm(fig, 21, 30, 22, 27)
    ren = [("gen_Solar", TECH["Solar"]), ("gen_Wind", TECH["Wind"]), ("gen_Hydro", "#7FB8D8"),
           ("gen_Other", "#BBBBBB")]
    x, xt, xl = 0.0, [], []
    for sc in scen:
        x0, tops = x, []
        for season, sn in seasons:
            bot = 0.0
            for col, c in ren:
                v = float(t.loc[(sc, season), col])
                a1.bar(x, v, 0.72, bottom=bot, color=c, alpha=PALE, lw=0, zorder=3)
                bot += v
            tops.append(bot); xt.append(x); xl.append(sn)
            rows.append(dict(part="b1 renewables", scenario=sc, season=season, TWh_day=bot))
            x += 1
        a1.annotate("", xy=(x0 + 1, tops[1] + 0.08), xytext=(x0, tops[0] + 0.08),
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, mutation_scale=5, shrinkA=0, shrinkB=0))
        a1.text(x0 + 0.5, max(tops) + 0.2, f"{tops[1] - tops[0]:+.2f}", fontsize=FS_SMALL, fontweight="bold",
                ha="center", va="bottom", color=INK)
        a1.text(x0 + 0.5, 1.0 if sc == "CONSTRAINED" else 0.92, sc, transform=a1.get_xaxis_transform(),
                fontsize=FS_SMALL, fontweight="bold", ha="center", va="top", color=SC[sc][0])
        x += 0.7
    a1.set_xticks(xt, xl, fontsize=FS_SMALL, rotation=90)
    a1.tick_params(axis="x", length=0, pad=2)
    a1.set_ylim(0, 4.6); a1.set_yticks([0, 1, 2, 3, 4])
    a1.grid(axis="y", **GRID); a1.set_axisbelow(True)
    a1.annotate("Renewable generation\n[TWh/day]", xytext=(-27, 0), fontsize=FS_LABEL, fontweight="bold",
                linespacing=1.2, **kw)
    a1.annotate("(mean daily value of each season)", xytext=(-12.5, 0), fontsize=FS_SMALL, **kw)
    a1.set_title("Renewable drop", fontsize=FS_TICK, fontweight="bold", pad=9)
    # ---- b2 flexibility demand vs supply
    a2 = axes_mm(fig, 58, 30, 36, 27)
    sup = [("gen_Hydro", "#7FB8D8", PALE), ("gen_Other", "#BBBBBB", PALE), ("gen_PHS", PHS, 1.0),
           ("gen_BESS", BESS, 1.0), ("gen_Gas", TECH["Gas"], 1.0), ("gen_Coal", TECH["Coal"], PALE)]
    x, xt = 0.0, []
    for season, sn in seasons:
        x0 = x
        for sc in scen:
            r = t.loc[(sc, season)]
            resid = r["demand"] + r["residual_losses"] - r["gen_Solar"] - r["gen_Wind"]
            chg = r["charge_PHS"] + r["charge_BESS"]
            a2.bar(x - 0.19, resid, 0.36, color="#BDBDBD", lw=0, zorder=3)
            a2.bar(x - 0.19, chg, 0.36, bottom=resid, facecolor="white", edgecolor=GREY, hatch="//////", lw=0,
                   zorder=3)
            a2.bar(x - 0.19, resid + chg, 0.36, facecolor="none", edgecolor=SC[sc][0], lw=0.8, zorder=4)
            bot = 0.0
            for col, c, al in sup:
                v = float(r[col])
                a2.bar(x + 0.19, v, 0.36, bottom=bot, color=c, alpha=al, lw=0, zorder=3)
                bot += v
            a2.text(x, resid + chg + 0.05, f"{resid + chg:.2f}", fontsize=FS_SMALL, fontweight="bold",
                    ha="center", va="bottom", color=INK)
            xt.append(x)
            rows.append(dict(part="b2 flexibility", scenario=sc, season=season, residual_demand=resid,
                             storage_charging=chg, **{c: float(r[c]) for c, _, _ in sup}))
            x += 1
        a2.text(x0 + 0.5, 1.0, sn, transform=a2.get_xaxis_transform(), fontsize=FS_SMALL, fontweight="bold",
                ha="center", va="top", color=INK)
        x += 0.6
    a2.set_xticks(xt, scen * 2, fontsize=FS_SMALL, rotation=90)
    for tl, sc in zip(a2.get_xticklabels(), scen * 2):
        tl.set_color(SC[sc][0]); tl.set_fontweight("bold")
    a2.tick_params(axis="x", length=0, pad=2)
    a2.set_ylim(0, 2.75); a2.set_yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
    a2.grid(axis="y", **GRID); a2.set_axisbelow(True)
    a2.annotate("Flexibility demand (left bar)\nand supply (right bar) [TWh/day]", xytext=(-27, 0),
                fontsize=FS_LABEL, fontweight="bold", linespacing=1.2, **kw)
    a2.set_title("Flexibility demand and supply", fontsize=FS_TICK, fontweight="bold", pad=9)
    leg = [Patch(color="#BDBDBD", label="Residual demand (after solar PV & wind)"),
           Patch(facecolor="white", edgecolor=GREY, hatch="//////", lw=0.5, label="Storage charging"),
           Patch(color=PHS, label="PHS"), Patch(color=BESS, label="Battery storage"),
           Patch(color=TECH["Gas"], label="Gas"), Patch(color=TECH["Coal"], alpha=PALE, label="Coal"),
           Patch(color="#7FB8D8", alpha=PALE, label="Hydropower"),
           Patch(color="#BBBBBB", alpha=PALE, label="Bioenergy & geothermal"),
           Patch(color=TECH["Solar"], alpha=PALE, label="Solar PV"), Patch(color=TECH["Wind"], alpha=PALE,
                                                                           label="Wind")]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(4 / W, 12.5 / H), ncol=4, fontsize=FS_SMALL,
               handlelength=1.0, handleheight=0.8, columnspacing=0.8, labelspacing=0.3, borderaxespad=0)
    return pd.DataFrame(rows)


def panel_netdemand(fig: plt.Figure) -> pd.DataFrame:
    """Main panel b [GWh/day, mean daily value per season, 2050]:
    b1 monsoon − dry waterfall of solar PV, wind, hydropower, bioenergy & geothermal -> renewables (as 'chain');
    b2 net demand (left bar: demand + losses − solar PV − wind, plus storage charging) vs supply (right bar:
    hydropower, bioenergy & geothermal, PHS, battery storage, gas, coal) per season and scenario."""
    st = balance_steps()
    lab = {"Solar": "Solar PV", "Wind": "Wind", "Hydro": "Hydropower", "Bio": "Bioenergy & geothermal"}
    kw = dict(xy=(0, 0.5), xycoords="axes fraction", textcoords="offset points", rotation=90, ha="center",
              va="center", color=INK)
    pitch = 1.2 * FS_LABEL
    # ---- b1
    a1 = axes_mm(fig, 22, 33, 23, 23)
    waterfall(a1, st, ["Solar", "Wind", "Hydro", "Bio"], lab, None, "Renewables", set())
    a1.set_ylim(-700, 300); a1.set_yticks([-600, -400, -200, 0, 200])
    a1.annotate("Renewable generation drop\nin monsoon season\n[GWh/day]", xytext=(-19 - pitch - pitch, 0),
                fontsize=FS_LABEL, fontweight="bold", linespacing=1.2, **kw)
    a1.annotate("(Monsoon − dry season)", xytext=(-19, 0), fontsize=FS_SMALL, **kw)
    a1.set_title("Renewables", fontsize=FS_TICK, fontweight="bold", pad=9)
    # ---- b2
    t = seasonal_balance()
    seasons = [("Dry (Nov–Apr)", "Dry season"), ("Monsoon (May–Oct)", "Monsoon season")]
    scen = ["CONSTRAINED", "UNCONSTRAINED"]
    a2 = axes_mm(fig, 66, 33, 28, 23)
    sup = [("gen_Hydro", "#7FB8D8", PALE), ("gen_Other", "#BBBBBB", PALE), ("gen_PHS", PHS, 1.0),
           ("gen_BESS", BESS, 1.0), ("gen_Gas", TECH["Gas"], 1.0), ("gen_Coal", TECH["Coal"], PALE)]
    rows, x, xt = [], 0.0, []
    for season, sn in seasons:
        x0 = x
        for sc in scen:
            r = t.loc[(sc, season)]
            net = r["demand"] + r["residual_losses"] - r["gen_Solar"] - r["gen_Wind"]
            chg = r["charge_PHS"] + r["charge_BESS"]
            a2.bar(x - 0.19, net, 0.36, color="#BDBDBD", lw=0, zorder=3)
            a2.bar(x - 0.19, chg, 0.36, bottom=net, facecolor="white", edgecolor=GREY, hatch="//////", lw=0,
                   zorder=3)
            a2.bar(x - 0.19, net + chg, 0.36, facecolor="none", edgecolor=SC[sc][0], lw=0.8, zorder=4)
            bot = 0.0
            for col, c, al in sup:
                v = float(r[col])
                a2.bar(x + 0.19, v, 0.36, bottom=bot, color=c, alpha=al, lw=0, zorder=3)
                bot += v
            a2.text(x, net + chg + 40, f"{net + chg:,.0f}", fontsize=FS_SMALL, fontweight="bold", ha="center",
                    va="bottom", color=INK)
            xt.append(x)
            rows.append(dict(scenario=sc, season=season, net_demand=net, storage_charging=chg,
                             **{c: float(r[c]) for c, _, _ in sup}))
            x += 1
        a2.text(x0 + 0.5, 1.0, sn, transform=a2.get_xaxis_transform(), fontsize=FS_SMALL, fontweight="bold",
                ha="center", va="top", color=INK)
        x += 0.6
    a2.set_xticks(xt, scen * 2, fontsize=FS_SMALL, rotation=90)
    for tl, sc in zip(a2.get_xticklabels(), scen * 2):
        tl.set_color(SC[sc][0]); tl.set_fontweight("bold")
    a2.tick_params(axis="x", length=0, pad=2)
    a2.set_ylim(0, 2750); a2.set_yticks([0, 1000, 2000], ["0", "1,000", "2,000"])
    a2.grid(axis="y", **GRID); a2.set_axisbelow(True)
    a2.annotate("Net demand (left bar) and\nsupply (right bar) [GWh/day]", xytext=(-25, 0), fontsize=FS_LABEL,
                fontweight="bold", linespacing=1.2, **kw)
    a2.set_title("Net demand and supply", fontsize=FS_TICK, fontweight="bold", pad=9)
    leg = [Patch(color="#BDBDBD", label="Net demand (demand − solar PV − wind)"),
           Patch(facecolor="white", edgecolor=GREY, hatch="//////", lw=0.5, label="Storage charging"),
           Patch(color=PHS, label="PHS"), Patch(color=BESS, label="Battery storage"),
           Patch(color=TECH["Gas"], label="Gas"), Patch(color=TECH["Coal"], alpha=PALE, label="Coal"),
           Patch(color="#7FB8D8", alpha=PALE, label="Hydropower"),
           Patch(color="#BBBBBB", alpha=PALE, label="Bioenergy & geothermal"),
           Patch(color=TECH["Solar"], alpha=PALE, label="Solar PV"),
           Patch(color=TECH["Wind"], alpha=PALE, label="Wind")]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(4 / W, 7.5 / H), ncol=4, fontsize=FS_SMALL,
               handlelength=1.0, handleheight=0.8, columnspacing=0.8, labelspacing=0.3, borderaxespad=0)
    b1 = pd.DataFrame(st).loc[["Solar", "Wind", "Hydro", "Bio"]]
    b1.loc["Renewables"] = b1.sum()
    out = pd.DataFrame(rows)
    out.attrs["b1"] = b1
    return pd.concat([b1.reset_index().rename(columns={"index": "item"}).assign(part="b1 monsoon − dry"),
                      out.assign(part="b2 net demand & supply")], ignore_index=True)


PANEL_AX: dict = {}
ANNUAL_LAYOUT = dict(b=(40, 18, 50, 54), c=(130, 18, 40, 54))     # mm: annual waterfall b, cost c
TOP2 = 80                                                          # baseline row for b–d titles
AXW, AXH, AXY = 30, 54, 18                                       # b, c, d share one axes size and baseline
BC_LAYOUT = dict(b=(36, AXY, AXW, AXH), c=(72, AXY, AXW, AXH), d=(138, AXY, AXW, AXH))   # mm: x, y, w, h   # mm: x, y, w, h (b,c,d share top)


ANNUAL_ROWS = [("PHS", "generation"), ("BESS", "generation"), ("Solar", "generation"), ("Wind", "generation"),
               ("Gas", "generation"), ("Coal", "generation"), ("Hydro", "generation"), ("Other", "generation"),
               ("PHS", "charging"), ("BESS", "charging")]


def annual_waterfall(ax: plt.Axes) -> pd.DataFrame:
    """Panel b: change in annual generation and storage charging, CONSTRAINED − UNCONSTRAINED, 2050 [TWh].
    Charging enters as negative generation (as in a), so the waterfall closes at ~0 (same demand)."""
    sg = pd.read_csv(DATA / "seasonal_generation_2050.csv")
    a = sg.groupby(["group", "flow", "scenario"])["TWh"].sum().unstack("scenario")
    d = (a["CONSTRAINED"] - a["UNCONSTRAINED"]).reindex(ANNUAL_ROWS).fillna(0.0)
    names = dict(GEN_NAMES)
    left, rows = 0.0, []
    for i, ((k, flow), v) in enumerate(d.items()):
        if flow == "charging":
            with mpl.rc_context({"hatch.linewidth": 0.6}):
                ax.barh(i, v, left=left, height=0.62, facecolor="white", edgecolor=TECH[k], hatch="//////", lw=0,
                        zorder=3)
            ax.barh(i, v, left=left, height=0.62, facecolor="none", edgecolor=TECH[k], lw=0.6, zorder=4)
        else:
            ax.barh(i, v, left=left, height=0.62, color=TECH[k], alpha=alpha(k), lw=0, zorder=3)
        if abs(v) >= 30 and flow == "generation":
            ax.text(left + v / 2, i, f"{v:+.0f}", fontsize=FS_SMALL, fontweight="bold", ha="center", va="center",
                    color="white" if k in STORAGE else INK, zorder=5)
        else:
            ax.text(max(left, left + v) + 4, i, f"{v:+.0f}" if abs(v) >= 1 else f"{v:+.1f}", fontsize=FS_SMALL,
                    ha="left", va="center", color=INK, fontweight="bold" if flow == "charging" else "normal")
        if i < len(d) - 1:
            ax.plot([left + v] * 2, [i + 0.31, i + 0.69], color=GREY, lw=0.4, zorder=2)
        rows.append(dict(item=k, flow=flow, delta_TWh=v))
        left += v
    labels = [names[k] if f == "generation" else
              {"PHS": "PHS charging", "BESS": "Battery storage\ncharging"}[k] for k, f in d.index]
    ax.set_yticks(range(len(d)), labels)
    for t in ax.get_yticklabels():
        t.set_linespacing(1.0)
    ax.set_ylim(len(d) - 0.4, -0.6)
    ax.axvline(0, color=INK, lw=0.6, zorder=2)
    ax.set_xlim(-190, 260); ax.set_xticks([-150, -100, -50, 0, 50, 100, 150, 200])
    ax.grid(axis="x", **GRID); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=19)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Change in annual generation and storage [TWh]", labelpad=2)
    ax.annotate("(CONSTRAINED − UNCONSTRAINED)", xy=(0.5, 0), xycoords="axes fraction", xytext=(0, -20.5),
                textcoords="offset points", ha="center", va="top", fontsize=FS_LABEL, color=INK)
    return pd.DataFrame(rows)


SEASON_ROWS = [("PHS", "generation"), ("PHS", "charging"), ("BESS", "generation"), ("BESS", "charging"),
               ("Solar", "generation"), ("Wind", "generation"), ("Gas", "generation"), ("Coal", "generation"),
               ("Hydro", "generation"), ("Other", "generation")]
SEASON_LAYOUT = dict(b1=(37, 18, 33, 54), b2=(74, 18, 33, 54), c=(140, 18, 37, 54))   # mm


def season_waterfall(ax: plt.Axes, season: str, show_labels: bool) -> pd.DataFrame:
    """Panel b: change in seasonal generation and storage charging, CONSTRAINED − UNCONSTRAINED, 2050 [TWh].
    Charging = negative generation (as in a); each charging row sits under its storage generation row."""
    sg = pd.read_csv(DATA / "seasonal_generation_2050.csv")
    sg = sg[sg["season"] == season]
    a = sg.groupby(["group", "flow", "scenario"])["TWh"].sum().unstack("scenario")
    d = (a["CONSTRAINED"] - a["UNCONSTRAINED"]).reindex(SEASON_ROWS).fillna(0.0)
    left, rows = 0.0, []
    for i, ((k, flow), v) in enumerate(d.items()):
        ax.barh(i, v, left=left, height=0.62, color="white", lw=0, zorder=2.5)       # hides x = 0 line
        if flow == "charging":
            with mpl.rc_context({"hatch.linewidth": 0.6}):
                ax.barh(i, v, left=left, height=0.62, facecolor="white", edgecolor=TECH[k], hatch="//////", lw=0,
                        zorder=3)
            ax.barh(i, v, left=left, height=0.62, facecolor="none", edgecolor=TECH[k], lw=0.6, zorder=4)
        else:
            ax.barh(i, v, left=left, height=0.62, color=TECH[k], alpha=alpha(k), lw=0, zorder=3)
        if abs(v) >= 25 and flow == "generation":
            ax.text(left + v / 2, i, f"{v:+.0f}", fontsize=FS_SMALL, fontweight="bold", ha="center", va="center",
                    color="white" if k in STORAGE else INK, zorder=5)
        else:
            ax.text(max(left, left + v) + 3, i, f"{v:+.0f}" if abs(v) >= 1 else f"{v:+.1f}", fontsize=FS_SMALL,
                    ha="left", va="center", color=INK, fontweight="bold" if flow == "charging" else "normal",
                    zorder=5, bbox=dict(fc="white", ec="none", pad=0.4))      # masks the x = 0 line
        if i < len(d) - 1:
            ax.plot([left + v] * 2, [i + 0.31, i + 0.69], color=GREY, lw=0.4, zorder=2)
        rows.append(dict(season=season, item=k, flow=flow, delta_TWh=v))
        left += v
    ax.set_yticks(range(len(d)), [GEN_NAMES[k] if f == "generation" else "" for k, f in d.index]
                  if show_labels else [])
    for t in ax.get_yticklabels():
        t.set_linespacing(1.0)
    ax.set_ylim(len(d) - 0.4, -0.6)
    ax.axvline(0, color=INK, lw=0.6, zorder=2)
    ax.set_xlim(-100, 100); ax.set_xticks([-80, -40, 0, 40, 80])
    ax.grid(axis="x", **GRID); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=19)
    ax.spines["left"].set_visible(False)
    ax.text(0.5, 1.02, season.replace("Dry", "Dry season").replace("Monsoon", "Monsoon season"),
            transform=ax.transAxes, fontsize=FS_TICK, fontweight="bold", ha="center", va="bottom", color=INK)
    return pd.DataFrame(rows)


GEN_ORDER = ["PHS", "BESS", "Solar", "Wind", "Gas", "Coal", "Hydro", "Other"]      # same rows as d (minus total)
GEN_NAMES = {"PHS": "PHS", "BESS": "Battery storage", "Solar": "Solar PV", "Wind": "Wind", "Gas": "Gas",
             "Coal": "Coal", "Hydro": "Hydropower", "Other": "Bioenergy\n& geothermal"}


def gen_waterfall(ax: plt.Axes, season: str, show_labels: bool, xname: str) -> pd.DataFrame:
    """Horizontal waterfall of the change in seasonal generation (CONSTRAINED − UNCONSTRAINED) [TWh], 2050."""
    sg = pd.read_csv(DATA / "seasonal_generation_2050.csv")
    sg = sg[(sg["flow"] == "generation") & (sg["season"] == season)]
    piv = sg.pivot_table(index="group", columns="scenario", values="TWh", aggfunc="sum")
    d = (piv["CONSTRAINED"] - piv["UNCONSTRAINED"]).reindex(GEN_ORDER).fillna(0.0)
    left = 0.0
    for i, (k, v) in enumerate(d.items()):
        ax.barh(i, v, left=left, height=0.62, color=TECH[k], alpha=alpha(k), lw=0, zorder=3)
        if abs(v) >= 12:
            ax.text(left + v / 2, i, f"{v:+.1f}", fontsize=FS_SMALL, fontweight="bold", ha="center", va="center",
                    color="white" if k in STORAGE else INK, zorder=5)
        else:
            ax.text(max(left, left + v) + 2, i, f"{v:+.1f}", fontsize=FS_SMALL, ha="left", va="center", color=INK)
        if i < len(d) - 1:
            ax.plot([left + v] * 2, [i + 0.31, i + 0.69], color=GREY, lw=0.4, zorder=2)
        left += v
    ax.set_yticks(range(len(d)), [GEN_NAMES[k] for k in d.index] if show_labels else [])
    for t in ax.get_yticklabels():
        t.set_linespacing(1.0)
    ax.set_ylim(len(d) + 0.6, -0.6)                                     # same row pitch as d (9 rows)
    ax.axvline(0, color=INK, lw=0.6, zorder=2)
    ax.set_xlim(-100, 30); ax.set_xticks([-80, -40, 0])
    ax.grid(axis="x", **GRID); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    if xname:
        ax.set_xlabel(xname, labelpad=2)
        ax.annotate("(CONSTRAINED − UNCONSTRAINED)", xy=(0.5, 0), xycoords="axes fraction", xytext=(0, -20.5),
                    textcoords="offset points", ha="center", va="top", fontsize=FS_LABEL, color=INK)
    return d.rename("delta_TWh").reset_index().assign(season=season)


def panel_vre_netdemand(fig: plt.Figure) -> pd.DataFrame:
    """Panels b and c (main since 2026-11-12), GWh/day, mean daily value per season, 2050.
    b: monsoon − dry waterfall of solar PV and wind -> VRE, per scenario.
    c: generation that meets net demand (incl. storage charging) per season: B (CONSTRAINED), U (UNCONSTRAINED)
       and B − U by technology (diverging stack)."""
    st = balance_steps()
    kw = dict(xy=(0, 0.5), xycoords="axes fraction", textcoords="offset points", rotation=90, ha="center",
              va="center", color=INK)
    pitch = 1.2 * FS_LABEL
    # ---- b
    ab = axes_mm(fig, *BC_LAYOUT["b"])
    waterfall(ab, st, ["Solar", "Wind"], {"Solar": "Solar PV", "Wind": "Wind"}, None, "VRE", set(),
              labels_above=True)
    ab.set_ylim(-700, 0); ab.set_yticks([-600, -400, -200, 0])                # axis starts at 0
    ab.annotate("Variable renewable (VRE)\naverage output [GWh/day]", xytext=(-19 - pitch - pitch / 2, 0),
                fontsize=FS_LABEL, fontweight="bold", linespacing=1.2, **kw)
    ab.annotate("(Monsoon − dry season)", xytext=(-19, 0), fontsize=FS_SMALL, **kw)
    # ---- c
    t = seasonal_balance()
    seasons = [("Dry (Nov–Apr)", "Dry season"), ("Monsoon (May–Oct)", "Monsoon")]
    ac = axes_mm(fig, *BC_LAYOUT["c"])
    PANEL_AX["c"] = ac
    gen_parts = [("gen_Hydro", "#7FB8D8", PALE), ("gen_Other", "#BBBBBB", PALE), ("gen_Coal", TECH["Coal"], PALE),
                 ("gen_PHS", PHS, 1.0), ("gen_BESS", BESS, 1.0), ("gen_Gas", TECH["Gas"], 1.0)]
    rows, x, xt, xl, xc = [], 0.0, [], [], []
    for season, sn in seasons:
        x0 = x
        vals = {sc: {c: float(t.loc[(sc, season), c]) / 1e3 for c, _, _ in gen_parts} for sc in SC}   # TWh/day
        vals["B − U"] = {c: vals["CONSTRAINED"][c] - vals["UNCONSTRAINED"][c] for c, _, _ in gen_parts}
        for key, lab in (("CONSTRAINED", "B"), ("UNCONSTRAINED", "U"), ("B − U", "B − U")):
            pos, neg = 0.0, 0.0
            for col, c, al in gen_parts:
                v = vals[key][col]
                base = pos if v >= 0 else neg
                ac.bar(x, v, 0.7, bottom=base, color=c, alpha=al, lw=0, zorder=3)
                if v >= 0:
                    pos += v
                else:
                    neg += v
            if key == "B − U" and season.startswith("Monsoon"):          # name the main changes, outside the axes
                segs, p_, n_ = {}, 0.0, 0.0
                for col, _, _ in gen_parts:
                    v = vals[key][col]
                    segs[col] = (p_ + v / 2) if v >= 0 else (n_ + v / 2)
                    if v >= 0:
                        p_ += v
                    else:
                        n_ += v
                for col, nm, c, dy in (("gen_Gas", "Gas", TECH["Gas"], 0.10), ("gen_BESS", "Battery\nstorage", BESS,
                                       -0.08), ("gen_PHS", "PHS", PHS, 0.0)):
                    ac.annotate(nm, xy=(x + 0.35, segs[col]), xytext=(x + 0.95, segs[col] + dy), fontsize=FS_SMALL,
                                fontweight="bold", ha="left", va="center", color=c, linespacing=1.0,
                                annotation_clip=False,
                                arrowprops=dict(arrowstyle="-", lw=0.4, color=c, shrinkA=0, shrinkB=1))
            xt.append(x); xl.append(lab); xc.append(SC[key][0] if key in SC else INK)
            rows.append(dict(season=season, bar=key, total_pos=pos, total_neg=neg, **vals[key]))
            x += 1.0 if key == "CONSTRAINED" else 1.25
        ac.text(x0 + 1, 1.0, sn, transform=ac.get_xaxis_transform(), fontsize=FS_SMALL, fontweight="bold",
                ha="center", va="top", color=INK)
        x += 0.8
    ac.axhline(0, color=INK, lw=0.6, zorder=2)
    ac.set_xticks(xt, xl, fontsize=FS_LABEL)
    for tl, c in zip(ac.get_xticklabels(), xc):
        tl.set_color(c); tl.set_fontweight("bold")
    ac.tick_params(axis="x", length=0, pad=2)
    ac.set_xlim(-0.6, x - 1.2)
    ac.set_ylim(-0.65, 2.5); ac.set_yticks([-0.5, 0, 0.5, 1.0, 1.5, 2.0])
    ac.grid(axis="y", **GRID); ac.set_axisbelow(True)
    ac.spines["bottom"].set_visible(False)
    ac.set_ylabel("Average daily generation of\nnon-VRE technologies [TWh/day]", fontsize=FS_LABEL,
                  fontweight="bold", linespacing=1.2, labelpad=3)
    lx = 0.5
    ac.text(lx - 0.02, -0.11, "B = CONSTRAINED", transform=ac.transAxes, fontsize=FS_TICK, fontweight="bold",
            ha="right", va="top", color=SC["CONSTRAINED"][0])
    ac.text(lx + 0.02, -0.11, "U = UNCONSTRAINED", transform=ac.transAxes, fontsize=FS_TICK, fontweight="bold",
            ha="left", va="top", color=SC["UNCONSTRAINED"][0])
    b = pd.DataFrame(st).loc[["Solar", "Wind"]]
    b.loc["VRE"] = b.sum()
    return pd.concat([b.reset_index().rename(columns={"index": "item"}).assign(part="b VRE monsoon − dry"),
                      pd.DataFrame(rows).assign(part="c generation B, U, B − U")], ignore_index=True)


def panel_chain(fig: plt.Figure) -> pd.DataFrame:
    """Panel b: monsoon − dry season mean daily balance in 2050 [GWh/day].
    b1: solar PV, wind, hydropower, bioenergy & geothermal -> renewables, per scenario.
    b2: renewables -> PHS / battery net shift (discharge − charging) -> gas -> coal -> higher demand ->
        transmission losses -> balance (0)."""
    st = balance_steps()
    YL, YT = (-700, 430), [-600, -400, -200, 0, 200, 400]
    lab = {"Solar": "Solar PV", "Wind": "Wind", "Hydro": "Hydropower", "Bio": "Bioenergy & geothermal",
           "PHS": "PHS net shift", "BESS": "Battery storage net shift", "Gas": "Gas", "Coal": "Coal",
           "Demand": "Higher demand", "Losses": "Transmission losses"}
    a2 = axes_mm(fig, 22, 30, 26, 27)
    waterfall(a2, st, ["Solar", "Wind", "Hydro", "Bio"], lab, None, "Renewables", set())
    a2.set_ylim(*YL); a2.set_yticks(YT)
    kw = dict(xy=(0, 0.5), xycoords="axes fraction", textcoords="offset points", rotation=90, ha="center",
              va="center", color=INK)
    pitch = 1.2 * FS_LABEL
    a2.annotate("Renewable generation drop in\nmonsoon season [GWh/day]", xytext=(-19 - pitch - pitch / 2, 0),
                fontsize=FS_LABEL, fontweight="bold", linespacing=1.2, **kw)
    a2.annotate("(Monsoon − dry season)", xytext=(-19, 0), fontsize=FS_SMALL, **kw)
    a2.set_title("Renewables", fontsize=FS_TICK, fontweight="bold", pad=9)
    a3 = axes_mm(fig, 51, 30, 43, 27)
    waterfall(a3, st, ["PHS", "BESS", "Gas", "Coal", "Demand", "Losses"], lab, "Renewables", "Balance",
              {"PHS", "Gas"})
    a3.set_ylim(*YL); a3.set_yticks(YT, [])
    a3.set_title("Closing the monsoon gap", fontsize=FS_TICK, fontweight="bold", pad=9)
    tab = pd.DataFrame(st)
    tab.loc["Renewables"] = tab.loc[["Solar", "Wind", "Hydro", "Bio"]].sum()
    tab.loc["Balance"] = tab.drop(index="Renewables").sum()
    return tab.reset_index().rename(columns={"index": "item"})


def panel_season(ax: plt.Axes) -> pd.DataFrame:
    """Generation change (CONSTRAINED − UNCONSTRAINED) per technology, dry vs monsoon season, 2050 [TWh]."""
    sg = pd.read_csv(DATA / "seasonal_generation_2050.csv")
    sg = sg[sg["flow"] == "generation"].copy()
    sg["item"] = sg["group"].replace({"Hydro": "Other"})
    piv = sg.pivot_table(index=["item", "season"], columns="scenario", values="TWh", aggfunc="sum")
    piv["delta_TWh"] = piv["CONSTRAINED"] - piv["UNCONSTRAINED"]
    h = 0.36
    for i, k in enumerate(SEASON_ORDER):
        for j, (season, _) in enumerate(SEASONS):
            v = float(piv.loc[(k, season), "delta_TWh"])
            y = i + (j - 0.5) * h * 1.08
            fill_bar(ax, y, v, h, k, FILL[j])
            ax.text(v + (1.5 if v >= 0 else -1.5), y, f"{v:+.1f}" if abs(v) < 1 else f"{v:+.0f}", fontsize=FS_SMALL,
                    ha="left" if v >= 0 else "right", va="center", color=INK)
    ax.axvline(0, color=INK, lw=0.6, zorder=2)
    ax.set_yticks(range(len(SEASON_ORDER)), [SEASON_NAMES[k] for k in SEASON_ORDER])
    ax.set_ylim(len(SEASON_ORDER) - 0.45, -0.55)
    ax.set_xlim(-110, 75); ax.set_xticks([-100, -50, 0, 50])
    ax.grid(axis="x", **GRID); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=19)                  # label | gap | icon | bars
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Change in generation in 2050 [TWh]", labelpad=2)
    ax.annotate("(CONSTRAINED − UNCONSTRAINED)", xy=(0.5, 0), xycoords="axes fraction", xytext=(0, -20.5),
                textcoords="offset points", ha="center", va="top", fontsize=FS_LABEL, color=INK)
    with mpl.rc_context({"hatch.linewidth": 0.6}):
        leg = [legend_patch(FILL[0], SEASONS[0][1]), legend_patch(FILL[1], SEASONS[1][1])]
    ax.legend(handles=leg, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=FS_SMALL, handlelength=1.6,
              handleheight=0.9, labelspacing=0.3,
              borderaxespad=0.3)
    return piv.reset_index()


# ---------------------------------------------------------------- c: generation profiles
STACK = ["Coal", "Gas", "Other", "Hydro", "Wind", "Solar", "BESS", "PHS"]      # bottom to top (PHS on top)
STACK_COL = {"Coal": "#4D4D4D", "Gas": "#8C5A3C", "Other": "#BBBBBB", "Hydro": "#7FB8D8", "Wind": "#009E73",
             "Solar": "#F0E442", "PHS": PHS, "BESS": BESS}
STACK_NAME = {"Coal": "Coal", "Gas": "Gas", "Other": "Bioenergy & geothermal", "Hydro": "Hydropower",
              "Wind": "Wind", "Solar": "Solar PV", "PHS": "PHS", "BESS": "Battery storage"}


def panel_profile(ax: plt.Axes, p: pd.DataFrame, scen: str, season: str, show_y: bool,
                  labels: bool = True, header: bool = True) -> None:
    q = p[(p.scenario == scen) & (p.season == season)]
    hrs = np.arange(24)
    gen = q[q.flow == "generation"].pivot(index="hour", columns="group", values="GW").reindex(hrs).fillna(0)
    chg = q[q.flow == "charging"].pivot(index="hour", columns="group", values="GW").reindex(hrs).fillna(0)
    bottom = np.zeros(24)                                           # values at each hour, linear in between
    for k in STACK:
        if k in gen:
            a_ = 1.0 if k in ("PHS", "BESS") else ALPHA_A.get(k, PALE)
            rgb = np.array(mpl.colors.to_rgb(STACK_COL[k]))
            ax.fill_between(hrs, bottom, bottom + gen[k].values, color=a_ * rgb + (1 - a_), lw=0, zorder=2)
            # opaque: the pale tint pre-blended with white, so grid lines do not show through (2026-11-19)
            bottom = bottom + gen[k].values
    neg = np.zeros(24)
    for k in ["PHS", "BESS"]:
        if k in chg:
            charging_area(ax, hrs, neg, chg[k].values, k)
            neg = neg + chg[k].values
    ax.axhline(0, color=INK, lw=0.5, zorder=3)
    # labelled daily totals [GWh/day]: solar PV generation, PHS and battery charging (darker shades, arrows)
    if not labels:
        _profile_axis(ax, show_y, scen if header else "", SC[scen][0])
        return
    bal = pd.read_csv(DATA / "monsoon_balance_2050.csv")
    bal = bal[(bal.scenario == scen) & (bal.season == season)].set_index("item")["GWh_day"]
    sol_lo = gen[[k for k in STACK[:STACK.index("Solar")] if k in gen]].sum(axis=1).values
    sol_mid = sol_lo + gen["Solar"].values / 2 if "Solar" in gen else sol_lo
    phs_c = chg["PHS"].values if "PHS" in chg else np.zeros(24)
    bat_c = chg["BESS"].values if "BESS" in chg else np.zeros(24)
    hs = int(np.argmax(gen["Solar"].values)) if "Solar" in gen else 12
    hp, hb = int(np.argmin(phs_c)), int(np.argmin(bat_c))
    ax.text(12, sol_mid[12], f"{bal['gen_Solar']:,.0f} GWh/day", fontsize=FS_SMALL, fontweight="bold",
            color=INK, ha="center", va="center", zorder=6)                # inside the solar area, no arrow
    for txt, tgt, xy_txt, col in (
            (f"{bal['charge_PHS']:,.0f} GWh/day", (hp, phs_c[hp] / 2), (19.0, -75), DARK["PHS"]),
            (f"{bal['charge_BESS']:,.0f} GWh/day", (hb, phs_c[hb] + bat_c[hb] / 2), (19.0, -140), DARK["BESS"])):
        ax.annotate(txt, xy=tgt, xytext=xy_txt, fontsize=FS_SMALL, fontweight="bold", color=col, ha="center",
                    va="center", zorder=6,
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color=col, mutation_scale=5, shrinkA=1, shrinkB=0))
    dp = pd.read_csv(DATA / "demand_profile_2050.csv")
    dp = dp[dp["season"] == season].sort_values("hour")
    # demand line dropped 2026-11-12 (data kept in demand_profile_2050.csv)
    ax.set_xlim(0, 23); ax.set_ylim(*PROFILE_YLIM)
    ax.set_xticks([0, 6, 12, 18, 23]); ax.set_yticks(PROFILE_YTICKS)
    if not show_y:
        ax.set_yticklabels([])
    ax.grid(axis="y", **GRID); ax.set_axisbelow(True)
    ax.text(0.5, 1.03, scen, transform=ax.transAxes, fontsize=FS_TICK, fontweight="bold", ha="center",
            va="bottom", color=SC[scen][0])


PROFILE_YLIM = (-228, 432)                       # v3 (2026-12-23): data range -198 to +404 GW (was -185, 340)
PROFILE_YTICKS = [-200, -100, 0, 100, 200, 300, 400]
CHG_MIN_GW = 0.5                                 # below this (≈0.04 mm at print size) a charging layer is not drawn


def charging_area(ax: plt.Axes, hrs: np.ndarray, lo: np.ndarray, part: np.ndarray, k: str) -> None:
    """Hatched storage-charging area outlined in the storage colour on its outer edge only (lo + part, plus the
    ends where it closes to its base). The inner edge, shared with the layer it is stacked on (zero line, other
    storage, solar PV in B − U), is not outlined, so no neighbouring area gets a storage-coloured frame.
    Drawn only where the layer exceeds CHG_MIN_GW (plus neighbouring hours, so ramps to zero are kept)."""
    nz = np.abs(part) > CHG_MIN_GW
    show = nz | np.r_[nz[1:], False] | np.r_[False, nz[:-1]]
    ax.fill_between(hrs, lo, lo + part, where=show, facecolor="white", edgecolor=STACK_COL[k], hatch="//////",
                    lw=0, zorder=2.1)
    ax.plot(hrs, np.where(show, lo + part, np.nan), color=STACK_COL[k], lw=0.5, zorder=2.3,
            solid_joinstyle="round")


HEAD_Y = 1.04                                    # column header height (axes fraction); a2row moves it up


def _profile_axis(ax: plt.Axes, show_y: bool, head: str, col: str) -> None:
    ax.set_xlim(0, 23); ax.set_ylim(*PROFILE_YLIM)
    ax.set_xticks([0, 6, 12, 18, 23]); ax.set_yticks(PROFILE_YTICKS)
    if not show_y:
        ax.set_yticklabels([])
    ax.grid(axis="y", **GRID_B); ax.set_axisbelow(True)
    if head:
        ax.text(0.5, HEAD_Y, head, transform=ax.transAxes, fontsize=FS_TICK, fontweight="bold", ha="center",
                va="bottom", color=col)


def panel_profile_diff(ax: plt.Axes, p: pd.DataFrame, season: str, header: bool) -> pd.DataFrame:
    """CONSTRAINED − UNCONSTRAINED hourly profile [GW], same stack order, colours and y scale as the profiles.
    Positive and negative changes are stacked separately (diverging stack); charging changes hatched."""
    q = p[p.season == season]
    hrs = np.arange(24)
    piv = q.pivot_table(index="hour", columns=["group", "flow", "scenario"], values="GW", aggfunc="sum")
    piv = piv.reindex(hrs).fillna(0.0)
    def delta(k: str, flow: str) -> np.ndarray:
        get = lambda sc: piv[(k, flow, sc)].values if (k, flow, sc) in piv.columns else np.zeros(24)
        return get("CONSTRAINED") - get("UNCONSTRAINED")
    layers = [(k, "generation") for k in STACK] + [(k, "charging") for k in ("PHS", "BESS")]
    pos, neg, rows, band = np.zeros(24), np.zeros(24), [], {}
    for k, flow in layers:
        v = delta(k, flow)
        rows += [dict(season=season, group=k, flow=flow, hour=int(h), delta_GW=float(x)) for h, x in zip(hrs, v)]
        for part, base in ((np.clip(v, 0, None), "pos"), (np.clip(v, None, 0), "neg")):
            if not np.any(np.abs(part) > 1e-6):
                continue
            lo = pos if base == "pos" else neg
            band[(k, flow, base)] = (lo.copy(), lo + part)
            if flow == "charging":
                charging_area(ax, hrs, lo, part, k)
            else:
                ax.fill_between(hrs, lo, lo + part, color=STACK_COL[k], lw=0, zorder=2,
                                alpha=1.0 if k in STORAGE else ALPHA_A.get(k, PALE))
            if base == "pos":
                pos = pos + part
            else:
                neg = neg + part
    ax.axhline(0, color=INK, lw=0.5, zorder=3)
    _profile_axis(ax, True, "", INK)
    ax.set_ylim(*DIFF_YLIM); ax.set_yticks(DIFF_YTICKS)    # own scale, shared by dry and monsoon
    if header:                                              # 'CONSTRAINED − UNCONSTRAINED', each in its colour
        kw = dict(fontsize=FS_TICK, fontweight="bold", va="bottom")
        # two lines (the scenario name is long): '− UNCONSTRAINED' centred as a whole on the axes,
        # 'CONSTRAINED' centred above it
        whole = ax.text(0.5, HEAD_Y, "− UNCONSTRAINED", transform=ax.transAxes, ha="center", alpha=0, **kw)
        ax.annotate("− ", xy=(0, 0), xycoords=whole, ha="left", color=INK, **kw)
        ax.annotate("UNCONSTRAINED", xy=(1, 0), xycoords=whole, ha="right", color=SC["UNCONSTRAINED"][0], **kw)
        ax.annotate("CONSTRAINED", xy=(0.5, 1), xycoords=whole, ha="center", color=SC["CONSTRAINED"][0],
                    **kw)
    diff_labels(ax, season, band)
    return pd.DataFrame(rows)


DIFF_LABELS = (  # (group, stack side, hours searched for the anchor, label height [GW]); label sits above /
    ("Gas", "pos", range(19, 20), 125),             # hour 19, under the evening battery layer: short connector
    ("BESS", "pos", range(4, 5), 125),              # hour 4, battery forms the stack top before sunrise
    ("PHS", "neg", range(4, 5), -125))              # hour 4, PHS forms the stack bottom before sunrise
LABEL_X = {"BESS": 3.7, "PHS": 3.7}               # text centre [hour]; keeps the labels clear of the morning hatch
DARK_GAS = "#5C3A24"
DIFF_NAME = {"Gas": "Gas", "BESS": "Battery storage", "PHS": "PHS"}


def diff_labels(ax: plt.Axes, season: str, band: dict) -> None:
    """Daily change in PHS, battery and gas generation, CONSTRAINED − UNCONSTRAINED [GWh/day], and the change as a
    share of daily demand, with a leader line to the corresponding area."""
    bal = with_full_year(pd.read_csv(DATA / "monsoon_balance_2050.csv"), "GWh_day", ["scenario", "item"])
    bal = bal[bal.season == season].pivot_table(index="item", columns="scenario", values="GWh_day")
    for k, side, hrs, _ in DIFF_LABELS:
        d = float(bal.loc[f"gen_{k}", "CONSTRAINED"] - bal.loc[f"gen_{k}", "UNCONSTRAINED"])
        lo, hi = band[(k, "generation", side)]
        h = max(hrs, key=lambda i: abs(hi[i] - lo[i]))
        col = {"PHS": DARK["PHS"], "BESS": DARK["BESS"], "Gas": DARK_GAS}[k]
        sgn = 1 if side == "pos" else -1
        edge = (max if sgn > 0 else min)(b[1][h] for (_, _, sd), b in band.items() if sd == side)   # stack edge
        outer = abs(hi[h] - edge) < 0.5                       # the layer itself forms the stack edge at hour h
        txt = f"{d:+,.0f} GWh/day\n({DIFF_NAME[k]})"
        kw = dict(fontsize=FS_SMALL, fontweight="bold", color=col, ha="center", linespacing=1.1, zorder=6,
                  va="bottom" if sgn > 0 else "top")
        if outer:                                           # right next to its own area: no connector
            ax.text(LABEL_X.get(k, h), edge + sgn * 4, txt, **kw)
        else:                                                 # covered by other layers: short vertical connector
            ax.annotate(txt, xy=(h, (lo[h] + hi[h]) / 2), xytext=(h, edge + sgn * 22), **kw,
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=col, shrinkA=0, shrinkB=0))


DIFF_YLIM, DIFF_YTICKS = (-112, 112), [-100, -50, 0, 50, 100]     # data ±98 GW; labels sit next to the areas


A2_X, A2_W, A2_GAP = 21.0, 27.0, 3.0
A2_DGAP = 6.0                                    # extra gap before the difference column (own y tick labels)              # a: three columns (CONSTRAINED, UNCONSTRAINED, difference)
A2_ROWS = {"Dry (Nov–Apr)": 49.5, "Monsoon (May–Oct)": 17.0}   # axes bottom [mm]; row height A2_H
A2_H, A2_HFIG = 25.0, 102.0
A2_COST = (142.0, 17.0, 34.0, 66.0)


def build_figure_a2row() -> tuple[plt.Figure, dict]:
    """Variant (2026-11-13): b dropped; a = 2 rows (dry, monsoon) x 3 columns (CONSTRAINED, UNCONSTRAINED,
    CONSTRAINED − UNCONSTRAINED); the cost waterfall becomes b, on the same row as a."""
    global H
    H = A2_HFIG
    fig = plt.figure(figsize=(W * MM, H * MM))
    prof = pd.read_csv(DATA / "generation_profile_2050.csv")
    top = 98.5
    global HEAD_Y
    HEAD_Y = 1.20                                   # column headers above the season header of row 1
    title(fig, 2, top, "a", "Daily generation and storage")
    full = dict(STACK_NAME, PHS="Pumped hydro storage (PHS)", Solar="Solar photovoltaic (solar PV)")
    store = [Patch(color=STACK_COL[k], label=full[k]) for k in ("PHS", "BESS")]
    store.append(Patch(facecolor="white", edgecolor=GREY, hatch="//////", lw=0.5, label="Storage charging"))
    rest = [Patch(color=STACK_COL[k], alpha=ALPHA_A.get(k, PALE), label=full[k])
            for k in ("Solar", "Wind", "Hydro", "Gas", "Coal", "Other")]
    a_mid = A2_X + (3 * A2_W + 2 * A2_GAP + A2_DGAP) / 2
    for hd, yy in ((store, 92.5), (rest, 88.0)):
        fig.legend(handles=hd, loc="center", bbox_to_anchor=(a_mid / W, yy / H), ncol=len(hd), fontsize=FS_TICK,
                   handlelength=1.0, handleheight=0.8, columnspacing=0.9, borderaxespad=0)
    diffs = []
    for r, (season, y0) in enumerate(A2_ROWS.items()):
        for j, scen in enumerate(("CONSTRAINED", "UNCONSTRAINED", "diff")):
            ax = axes_mm(fig, A2_X + j * (A2_W + A2_GAP) + (A2_DGAP if j == 2 else 0), y0, A2_W, A2_H)
            if scen == "diff":
                diffs.append(panel_profile_diff(ax, prof, season, header=r == 0))
            else:
                panel_profile(ax, prof, scen, season, show_y=j == 0, labels=False, header=r == 0)
            if r == 0:
                ax.set_xticklabels([])
        fig.text(A2_X / W, (y0 + A2_H + 1.0) / H, season.replace("Dry", "Dry season").replace("Monsoon", "Monsoon season"),
                 fontsize=FS_TICK, fontweight="bold", ha="left", va="bottom", color=INK)   # row header, top-left
    ymid = (A2_ROWS["Monsoon (May–Oct)"] + A2_ROWS["Dry (Nov–Apr)"] + A2_H) / 2
    pitch = 1.2 * FS_LABEL / 72 * 25.4                                 # single line spacing [mm]
    x_note = A2_X - 8.6
    fig.text((x_note - pitch) / W, ymid / H, "Generation (+) and storage (−) [GW]", rotation=90, fontsize=FS_LABEL,
             fontweight="bold", ha="center", va="center", color=INK)
    fig.text(x_note / W, ymid / H, "(average of hourly generation/storage of each season)", rotation=90,
             fontsize=FS_LABEL, ha="center", va="center", color=INK)   # regular weight, same size
    fig.text(a_mid / W, 8.5 / H, "Hour of day (in 2050)", fontsize=FS_LABEL, fontweight="bold", ha="center",
             va="center", color=INK)
    # b: cost of the constraint (former c), same layout as the main figure
    ax_c = axes_mm(fig, *A2_COST)
    cost = panel_cost(ax_c)
    ax_c.set_xlim(-38, 36)
    ax_c.tick_params(axis="y", pad=19)
    add_icons(fig, ax_c, ["PHS", "BESS", "Solar", "Wind", "Gas", "Coal", "Hydro", "Other", None], x_mm=A2_COST[0] - 3.0)
    ax_c.get_yticklabels()[-1].set_visible(False)
    ax_c.annotate("Power system cost", xy=((A2_COST[0] - 0.9) / W, len(ax_c.get_yticks()) - 1),
                  xycoords=("figure fraction", "data"), ha="right", va="center", fontsize=FS_TICK,
                  fontweight="bold", color=INK, annotation_clip=False)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    dl = min(t.get_window_extent(rend).x0 for t in ax_c.get_yticklabels() if t.get_visible() and t.get_text())
    title(fig, dl / fig.dpi * 25.4, top, "b", "Cost of the constraint")
    return fig, {"a_generation_profile": prof, "a_difference_profile": pd.concat(diffs, ignore_index=True),
                 "b_cost_change": cost}


FULL_YEAR = "Full year"
SEASON_DAYS_ = {"Dry (Nov–Apr)": 181, "Monsoon (May–Oct)": 184}


def with_full_year(d: pd.DataFrame, val: str, keys: list[str]) -> pd.DataFrame:
    """Append season 'Full year' = day-weighted mean of the dry (181 d) and monsoon (184 d) seasons; exact for
    hourly means and daily totals because each season value is a mean over its days."""
    w = d["season"].map(SEASON_DAYS_)
    full = (d.assign(_v=d[val] * w, _w=w).groupby(keys, as_index=False)[["_v", "_w"]].sum())
    full[val] = full["_v"] / full["_w"]
    return pd.concat([d, full.drop(columns=["_v", "_w"]).assign(season=FULL_YEAR)], ignore_index=True)


def column_header(ax: plt.Axes, parts: list[tuple[str, str]]) -> None:
    """Multi-colour bold header centred above an axes: parts = [(text, colour), ...]."""
    kw = dict(fontsize=FS_TICK, fontweight="bold", va="bottom")
    whole = ax.text(0.01, 0.97, "".join(t for t, _ in parts), transform=ax.transAxes, ha="left", alpha=0,
                    **kw)                                          # top-left corner inside the subpanel
    t = ax.annotate(parts[0][0], xy=(0, 0), xycoords=whole, ha="left", color=parts[0][1], **kw)
    for txt, col in parts[1:]:
        t = ax.annotate(txt, xy=(1, 0), xycoords=t, ha="left", color=col, **kw)


def gen_change_pct(p: pd.DataFrame, season: str) -> dict[str, float]:
    """Generation change of each technology, CONSTRAINED vs UNCONSTRAINED [%], over the given season."""
    q = p[(p.season == season) & (p.flow == "generation")].pivot_table(index="group", columns="scenario",
                                                                          values="GW", aggfunc="sum")
    return (100 * (q["CONSTRAINED"] / q["UNCONSTRAINED"] - 1)).to_dict()


FS_PCT = FS_SMALL - 1                         # b: '(±x%)' notes 1 pt smaller (user 2026-11-19)


def pct_text(v: float) -> str:
    return f"({'+' if v >= 0 else '−'}{abs(v):.0f}%)"


def label_layers(ax: plt.Axes, p: pd.DataFrame, scen: str, season: str, pct: dict | None = None) -> None:
    """Direct technology labels in the absolute profile (replaces the legend). Thick layers are labelled inside;
    the thin bottom layers below zero before sunrise, and battery storage above its evening band, with leaders.
    pct: generation change [%] printed below the PHS, battery storage and gas labels (CONSTRAINED subpanel)."""
    DY, HALF = 30.0, 15.0                     # GW: name-to-percentage spacing, half a text line
    q = p[(p.scenario == scen) & (p.season == season)]
    hrs = np.arange(24)
    gen = q[q.flow == "generation"].pivot(index="hour", columns="group", values="GW").reindex(hrs).fillna(0)
    lo, bands = np.zeros(24), {}
    for k in STACK:
        v = gen[k].values if k in gen else np.zeros(24)
        bands[k] = (lo.copy(), lo + v)
        lo = lo + v
    mid = lambda k, h: float((bands[k][0][h] + bands[k][1][h]) / 2)
    small = dict(fontsize=FS_SMALL, fontweight="normal", ha="center", va="center", zorder=7)  # non-bold
    lead = dict(color=LEADER, lw=0.5, zorder=6)

    def labelled(k: str, name: str, h: float, y_lab: float, col: str) -> None:
        """Name at y_lab, optional percentage below it, vertical dark-grey leader to the band middle."""
        ym = mid(k, h)
        ax.text(h, y_lab, name, color=col, **small)
        if pct and k in pct:
            ax.text(h, y_lab - DY, pct_text(pct[k]), color=col, fontsize=FS_PCT, ha="center", va="center",
                    zorder=7)
        bottom = y_lab - (DY if pct and k in pct else 0) - HALF
        y0 = bottom if ym < y_lab else y_lab + HALF                  # leave from the side facing the band
        ax.plot([h, h], [y0, ym], **lead)

    ys = 150 if pct and "Solar" in pct else 165                   # two lines: lower, where the area is wider
    ax.text(12, ys, "Solar PV", color=INK, **small)
    if pct and "Solar" in pct:
        ax.text(12, ys - DY, pct_text(pct["Solar"])[:-1] + " vs UNCONSTRAINED)", color=INK, fontsize=FS_PCT,
                ha="center", va="center", zorder=7)
    thick = lambda k, h: bands[k][1][h] - bands[k][0][h]
    hp = max(range(2, 6), key=lambda i: thick("PHS", i))                     # away from the left edge
    if thick("PHS", hp) > 28:
        ax.text(hp, mid("PHS", hp), "PHS", color="white", **small)          # inside the band: white
    else:                                                          # thin band: label above with a leader
        labelled("PHS", "PHS", hp, bands["PHS"][1][hp] + (80 if pct else 45), INK)
    if pct and "Wind" in pct:                                      # one line: "Wind (+x%)" (user 2026-11-19)
        tw = ax.text(0.9, mid("Wind", 3), "Wind", color=INK, **{**small, "ha": "left"})
        ax.annotate(pct_text(pct["Wind"]), xy=(1, 0.5), xycoords=tw, xytext=(2, 0), textcoords="offset points",
                    color=INK, fontsize=FS_PCT, ha="left", va="center", zorder=7)
    else:
        ax.text(2.6, mid("Wind", 3), "Wind", color=INK, **small)
    # storage charging (below zero): PHS charging from 0, battery charging stacked below it
    chg = q[q.flow == "charging"].pivot(index="hour", columns="group", values="GW").reindex(hrs).fillna(0)
    pc = chg["PHS"].values if "PHS" in chg else np.zeros(24)
    bc = chg["BESS"].values if "BESS" in chg else np.zeros(24)
    h1 = int(np.argmin(pc)); h2 = int(np.argmin(bc))
    for name, h, lo_, part, col in (("PHS charging", h1, np.zeros(24), pc, INK),
                                    ("Battery storage charging", h2, pc, bc, INK)):
        y = float(lo_[h] + part[h] / 2)
        if abs(part[h]) > 45:                                      # thick enough: label inside the hatched band
            ax.text(h, y, name, color=col, bbox=dict(fc="white", ec="none", pad=0.6), **small)
        else:                                                      # thin: label to the side with a leader
            xt = 18.2 if (h >= 12 or name.startswith("Battery")) else 5.4   # battery: right of the mountain (inside the narrower b)
            ax.annotate(name, xy=(h, y), xytext=(xt, -150 if name.startswith("Battery") else -120), color=col,
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=LEADER, shrinkA=1, shrinkB=0), **small)
    # thin layers: label off the stack, vertical dark-grey leader (gas: evening, below zero, clear of charging)
    for k, name, h, y_lab in (("Coal", "Coal", 2, -45), ("Hydro", "Hydropower", 4, -100), ("Gas", "Gas", 21, -45),
                              ("BESS", "Battery storage",
                               max(range(18, 22), key=lambda i: bands["BESS"][1][i] - bands["BESS"][0][i]), 230)):
        labelled(k, name, h, y_lab, INK)                                             # bioenergy: unlabelled


COL_X, COL_W, COL_H, COL_GAP, COL_Y0 = 110.0, 70.0, 46.0, 8.0, 16.0   # b: two stacked axes [mm]; thinner (user 2026-11-18)
COL_N = 2                                                              # b1 UNCONSTRAINED, b2 B - U (b3 monsoon dropped)
COL_COST = (24.0, COL_Y0, 66.0, COL_N * COL_H + (COL_N - 1) * COL_GAP)   # a: same height as the b column
COL_HFIG = 126.0


def build_figure_column() -> tuple[plt.Figure, dict]:
    """Main since 2026-11-14 (MAIN_LAYOUT = 'column'): a = cost of the constraint (left, full height);
    b = column of three daily profiles: UNCONSTRAINED (full year), CONSTRAINED − UNCONSTRAINED (full year),
    CONSTRAINED − UNCONSTRAINED (monsoon season)."""
    global H
    H = COL_HFIG
    fig = plt.figure(figsize=(W * MM, H * MM))
    prof = with_full_year(pd.read_csv(DATA / "generation_profile_2050.csv"), "GW",
                          ["scenario", "hour", "group", "flow"])
    top = 124.5                                     # no legend: technologies are labelled in b (top) and by icons in a
    # a: cost of the constraint, stretched to the height of the b column
    ax_c = axes_mm(fig, *COL_COST)
    cost = panel_cost(ax_c)
    ax_c.set_xlim(-38, 36)
    ax_c.tick_params(axis="y", pad=3)
    # icons beside the floating bars, left of each bar's left end (user 2026-11-19)
    dv = cost["delta_bnUSD"].values[:-1]
    ends = np.cumsum(np.r_[0.0, dv])
    x_left = np.minimum(ends[:-1], ends[1:])
    xl, xr = ax_c.get_xlim()
    to_mm = lambda x: COL_COST[0] + (x - xl) / (xr - xl) * COL_COST[2]
    ICON = 4.2
    add_icons(fig, ax_c, ["PHS", "BESS", "Solar", "Wind", "Gas", "Coal", "Hydro", "Other", None],
              x_mm=[to_mm(x) - ICON / 2 - 1.0 for x in x_left] + [0.0], size=ICON)
    for t in ax_c.get_yticklabels():
        t.set_fontweight("bold")                                       # technology names bold
    ax_c.get_yticklabels()[-1].set_visible(False)
    ax_c.annotate("Power system cost", xy=((COL_COST[0] - 0.9) / W, len(ax_c.get_yticks()) - 1),
                  xycoords=("figure fraction", "data"), ha="right", va="center", fontsize=FS_TICK,
                  fontweight="bold", color=INK, annotation_clip=False)
    # b: three stacked daily profiles (top to bottom)
    B, U = "CONSTRAINED", "UNCONSTRAINED"
    heads = [[(U, SC[U][0])], [(B, SC[B][0])]]      # two independent scenarios (user 2026-11-17), no difference
    for i, head in enumerate(heads):
        y0 = COL_Y0 + (COL_N - 1 - i) * (COL_H + COL_GAP)
        ax = axes_mm(fig, COL_X, y0, COL_W, COL_H)
        scen = U if i == 0 else B
        panel_profile(ax, prof, scen, FULL_YEAR, show_y=True, labels=False, header=False)
        pct = ({k: v for k, v in gen_change_pct(prof, FULL_YEAR).items()
                if k in ("Solar", "BESS", "PHS", "Wind", "Gas")} if scen == B else None)   # user 2026-11-19
        label_layers(ax, prof, scen, FULL_YEAR, pct=pct)  # generation change vs UNCONSTRAINED (CONSTRAINED only)
        column_header(ax, head)
        ax.set_xticks([0, 4, 8, 12, 16, 20])
        if i < COL_N - 1:
            ax.set_xticklabels([])
    ymid = COL_Y0 + (COL_N * COL_H + (COL_N - 1) * COL_GAP) / 2
    pitch = 1.2 * FS_LABEL / 72 * 25.4
    x_note = COL_X - 9.0
    fig.text((x_note - pitch) / W, ymid / H, "Generation (+) and storage (−) [GW]", rotation=90, fontsize=FS_LABEL,
             fontweight="bold", ha="center", va="center", color=INK)
    fig.text(x_note / W, ymid / H, "(average of hourly generation/storage over full-year operation)", rotation=90,
             fontsize=FS_LABEL,
             ha="center", va="center", color=INK)
    fig.text((COL_X + COL_W / 2) / W, 8.5 / H, "Hour of day (in 2050)", fontsize=FS_LABEL, fontweight="bold",
             ha="center", va="center", color=INK)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    dl = min(t.get_window_extent(rend).x0 for t in ax_c.get_yticklabels() if t.get_visible() and t.get_text())
    title(fig, dl / fig.dpi * 25.4, top, "a", "Cost change due to public capital constraint")
    title(fig, x_note - pitch - 1.5, top, "b", "Daily generation and storage")
    return fig, {"a_cost_change": cost, "b_generation_profile": prof}


def a2row_variant() -> None:
    """Render the two-row panel-a variant to 02_runs/<ts>_a2row_variant/ (03_uptodate untouched)."""
    global OUT
    OUT = OUT.with_name(OUT.name + "_a2row_variant")
    OUT.mkdir(parents=True)
    fig, sheets = build_figure_a2row()
    save_pub(fig, "fig3_a2row")
    with pd.ExcelWriter(OUT / "fig3_a2row_data.xlsx") as xw:
        for name, d in sheets.items():
            d.to_excel(xw, sheet_name=name[:31], index=False)
    prov = OUT / "provenance"; prov.mkdir()
    shutil.copy2(HERE / "generate_fig3.py", prov / "generate_fig3.py")
    print(f"wrote {OUT}")


# ---------------------------------------------------------------- output
def save_pub(fig: plt.Figure, stem: str) -> None:
    for ext, kw in (("pdf", {"dpi": 600}), ("png", {"dpi": 300})):
        fig.savefig(OUT / f"{stem}.{ext}", transparent=False, facecolor="white", **kw)
    plt.close(fig)


def write_outputs(sheets: dict[str, pd.DataFrame]) -> None:
    with pd.ExcelWriter(OUT / "fig3_data.xlsx") as xw:                    # journal Source Data file
        for name, d in sheets.items():
            d.to_excel(xw, sheet_name=name[:31], index=False)
    prov = OUT / "provenance"
    prov.mkdir()
    for f in (HERE / "prepare_fig3_data.py", HERE / "generate_fig3.py", FIG / "METHODOLOGY_uptodate.md",
              FIG / "fig3_caption.md"):
        if f.exists():
            shutil.copy2(f, prov / f.name)
    if (FIG / "fig3_caption.md").exists():
        shutil.copy2(FIG / "fig3_caption.md", OUT / "fig3_caption.md")
    lines_ = [f"run: {OUT.name}"] + [f"processed: {p.name} md5 {hashlib.md5(p.read_bytes()).hexdigest()}"
                                     for p in sorted(DATA.glob("*.csv"))]
    lines_.append(f"python {sys.version.split()[0]}, matplotlib {mpl.__version__}, pandas {pd.__version__}")
    (prov / "run.log").write_text("\n".join(lines_) + "\n")


def sync_uptodate() -> None:
    """03_uptodate always mirrors the latest run."""
    dst = FIG / "03_uptodate"
    dst.mkdir(exist_ok=True)
    for f in dst.iterdir():
        if f.is_file() and f.name != "UPTODATE.md":
            f.unlink()
    files = sorted(p for p in OUT.iterdir() if p.is_file())
    for f in files:
        shutil.copy2(f, dst / f.name)
    (dst / "UPTODATE.md").write_text(
        f"# Up-to-date Fig. 3 outputs\n\n- **Run:** `02_runs/{OUT.name}` (copied automatically by "
        f"generate_fig3.py).\n- **Files:** " + ", ".join(f"`{f.name}`" for f in files) + ".\n"
        "- Every run replaces these files; earlier versions stay in 02_runs/.\n")


def build_figure() -> tuple[plt.Figure, dict]:
    fig = plt.figure(figsize=(W * MM, H * MM))
    f = pd.read_csv(DATA / "fleet.csv")
    cur = pd.read_csv(DATA / "vre_curtailment.csv")
    prof = pd.read_csv(DATA / "generation_profile_2050.csv")
    # row 1: a  average daily generation profiles
    title(fig, 2, 145, "a", "Daily generation and storage")
    full = dict(STACK_NAME, PHS="Pumped hydro storage (PHS)", Solar="Solar photovoltaic (solar PV)")
    store = [Patch(color=STACK_COL[k], label=full[k]) for k in ("PHS", "BESS")]
    store.append(Patch(facecolor="white", edgecolor=GREY, hatch="//////", lw=0, label="Storage charging"))
    rest = [Patch(color=STACK_COL[k], alpha=ALPHA_A.get(k, PALE), label=full[k])
            for k in ("Solar", "Wind", "Hydro", "Gas", "Coal", "Other")]          # bio & geothermal last
    for hd, yy in ((store, 139.5), (rest, 135.0)):
        fig.legend(handles=hd, loc="center", bbox_to_anchor=(100 / W, yy / H), ncol=len(hd), fontsize=FS_TICK,
                   handlelength=1.0, handleheight=0.8, columnspacing=1.2, borderaxespad=0)
    px = [16, 56, 104, 144]
    cases = [("CONSTRAINED", "Dry (Nov–Apr)"), ("UNCONSTRAINED", "Dry (Nov–Apr)"),
             ("CONSTRAINED", "Monsoon (May–Oct)"), ("UNCONSTRAINED", "Monsoon (May–Oct)")]
    for j, (x, (scen, season)) in enumerate(zip(px, cases)):
        ax = axes_mm(fig, x + (5 if x == 16 else 0), 94, 37 - (5 if x == 16 else 0), 30)
        panel_profile(ax, prof, scen, season, show_y=j in (0, 2))
        if j == 0:
            kw = dict(xy=(0, 0.5), xycoords="axes fraction", textcoords="offset points", rotation=90,
                      ha="center", va="center", color=INK, linespacing=1.1)
            # bold title (2 lines) then the note on the next line, single (1-line) spacing throughout
            pitch = 1.2 * FS_LABEL                                  # one line = 1.2 x font size
            x_note = -19.0
            x_bold = x_note - pitch - pitch / 2
            ax.annotate("Generation (+) and\nstorage (−) [GW]", xytext=(x_bold, 0), fontsize=FS_LABEL,
                        fontweight="bold", **dict(kw, linespacing=1.2))
            ax.annotate("(average of hourly data of each season)", xytext=(x_note, 0), fontsize=FS_SMALL,
                        **kw)                                       # regular weight, one line
        if j in (0, 2):
            fig.text((x + 38.5) / W, 128.5 / H, season.replace("Dry", "Dry season"),
                     fontsize=FS_TICK, fontweight="bold", ha="center", va="bottom", color=INK)
    fig.text(100 / W, 86 / H, "Hour of day (in 2050)", fontsize=FS_LABEL, fontweight="bold", ha="center", va="center")
    # row 2: b seasonal generation change, c cost of the constraint
    WB = 57                                                         # same axis length for b and c
    ax_b = axes_mm(fig, 36, 17, WB, 42)
    if PANEL_B == "season_wf":
        ax_b.remove()
        PANEL_AX["b"] = axes_mm(fig, *SEASON_LAYOUT["b1"])
        PANEL_AX["b2"] = axes_mm(fig, *SEASON_LAYOUT["b2"])
        parts_ = [season_waterfall(PANEL_AX["b"], "Dry (Nov–Apr)", True),
                  season_waterfall(PANEL_AX["b2"], "Monsoon (May–Oct)", False)]
        x_icon = SEASON_LAYOUT["b1"][0] - 3.0
        add_icons(fig, PANEL_AX["b"], ["PHS", None, "BESS", None, "Solar", "Wind", "Gas", "Coal", "Hydro", "Other"],
                  x_mm=x_icon)
        for row, txt in ((1, "PHS charging"), (3, "Battery storage\ncharging")):   # right edge = icons' right edge
            PANEL_AX["b"].annotate(txt, xy=((x_icon + 2.1) / W, row), xycoords=("figure fraction", "data"),
                                   ha="right", va="center", fontsize=FS_TICK, color=INK, linespacing=1.0,
                                   annotation_clip=False)
        mid = (SEASON_LAYOUT["b1"][0] + SEASON_LAYOUT["b2"][0] + SEASON_LAYOUT["b2"][2]) / 2 / W
        for txt, dy, wt in (("Change in seasonal generation and storage [TWh]", -11.5, "bold"),
                            ("(CONSTRAINED − UNCONSTRAINED)", -20.5, "normal")):
            PANEL_AX["b"].annotate(txt, xy=(mid, 0), xycoords=("figure fraction", "axes fraction"),
                                   xytext=(0, dy), textcoords="offset points", ha="center", va="top",
                                   fontsize=FS_LABEL, fontweight=wt, color=INK, annotation_clip=False)
        seasonal = pd.concat(parts_, ignore_index=True)
    elif PANEL_B == "annual":
        ax_b.remove()
        PANEL_AX["b"] = axes_mm(fig, *ANNUAL_LAYOUT["b"])
        seasonal = annual_waterfall(PANEL_AX["b"])
        add_icons(fig, PANEL_AX["b"], GEN_ORDER + [None, None], x_mm=ANNUAL_LAYOUT["b"][0] - 3.0)
    elif PANEL_B == "gen_wf":
        ax_b.remove()
        PANEL_AX["b"] = axes_mm(fig, *BC_LAYOUT["b"])
        PANEL_AX["c"] = axes_mm(fig, *BC_LAYOUT["c"])
        sb = gen_waterfall(PANEL_AX["b"], "Dry (Nov–Apr)", True, "")
        add_icons(fig, PANEL_AX["b"], GEN_ORDER + [None], x_mm=BC_LAYOUT["b"][0] - 3.0)
        PANEL_AX["b"].tick_params(axis="y", pad=19)
        sc_ = gen_waterfall(PANEL_AX["c"], "Monsoon (May–Oct)", False, "")
        mid = (BC_LAYOUT["b"][0] + BC_LAYOUT["c"][0] + BC_LAYOUT["c"][2]) / 2 / W     # one shared x title for b and c
        for txt, dy, wt in (("Change in generation in 2050 [TWh]", -11.5, "bold"),
                            ("(CONSTRAINED − UNCONSTRAINED)", -20.5, "normal")):
            PANEL_AX["b"].annotate(txt, xy=(mid, 0), xycoords=("figure fraction", "axes fraction"),
                                   xytext=(0, dy), textcoords="offset points", ha="center", va="top",
                                   fontsize=FS_LABEL, fontweight=wt, color=INK, annotation_clip=False)
        seasonal = pd.concat([sb, sc_], ignore_index=True)
    elif PANEL_B == "vre_net":
        ax_b.remove()
        seasonal = panel_vre_netdemand(fig)
    elif PANEL_B == "netdemand":
        ax_b.remove()
        seasonal = panel_netdemand(fig)
    elif PANEL_B == "flex":
        ax_b.remove()
        seasonal = panel_flex(fig)
    elif PANEL_B == "chain":
        ax_b.remove()
        seasonal = panel_chain(fig)
    elif PANEL_B == "share":
        seasonal = panel_share(ax_b)
        add_icons(fig, ax_b, SEASON_ORDER + [None, None], x_mm=36 - 3.0)
    elif PANEL_B == "md_grouped":
        seasonal = panel_md_grouped(ax_b)
        add_icons(fig, ax_b, MD_ORDER, x_mm=36 - 3.0)
    elif PANEL_B == "md_waterfall":
        ax_b.set_position([28 / W, 17 / H, 65 / W, 44 / H])
        seasonal = panel_md_waterfall(ax_b)
    elif PANEL_B == "md_diverging":
        ax_b.set_position([24 / W, 36 / H, 69 / W, 20 / H])
        seasonal = panel_md_diverging(ax_b)
    elif PANEL_B == "season_first":
        ax_b.set_position([24 / W, 30 / H, 64 / W, 30 / H])
        seasonal = panel_season_first(ax_b)
    else:
        seasonal = panel_season(ax_b)
        add_icons(fig, ax_b, SEASON_ORDER, x_mm=36 - 3.0)             # icon between label and bars
    CL = {"annual": ANNUAL_LAYOUT["c"], "season_wf": SEASON_LAYOUT["c"]}.get(PANEL_B, BC_LAYOUT["d"])
    if PANEL_B in ("vre_net", "gen_wf", "annual", "season_wf"):
        ax_c = axes_mm(fig, *CL)
        PANEL_AX["d"] = ax_c
        cost = panel_cost(ax_c)
        ax_c.tick_params(axis="y", pad=19)                             # label | icon | bars
        add_icons(fig, ax_c, ["PHS", "BESS", "Solar", "Wind", "Gas", "Coal", "Hydro", "Other", None],
                  x_mm=CL[0] - 3.0)
        tl = ax_c.get_yticklabels()[-1]                               # 'Total system cost': right edge = icons'
        tl.set_visible(False)
        _cx = CL[0]
        ax_c.annotate("Power system cost", xy=((_cx - 3.0 + 2.1) / W, len(ax_c.get_yticks()) - 1),
                      xycoords=("figure fraction", "data"), ha="right", va="center", fontsize=FS_TICK,
                      fontweight="bold", color=INK, annotation_clip=False)
    else:
        ax_c = axes_mm(fig, 119, 17, WB, 42)
        cost = panel_cost(ax_c)
    if PANEL_B in ("annual", "season_wf"):
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        dl = min(t.get_window_extent(rend).x0 for t in PANEL_AX["d"].get_yticklabels()
                 if t.get_visible() and t.get_text())
        title(fig, 2, TOP2, "b", "Annual generation and storage" if PANEL_B == "annual"
              else "Seasonal generation and storage")
        title(fig, dl / fig.dpi * 25.4, TOP2, "c", "Cost of the constraint")
    elif PANEL_B == "gen_wf":
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        ad_ = PANEL_AX["d"]
        dl = min(t.get_window_extent(rend).x0 for t in ad_.get_yticklabels() if t.get_visible() and t.get_text())
        title(fig, 2, TOP2, "b", "Dry season")
        title(fig, BC_LAYOUT["c"][0] - 2, TOP2, "c", "Monsoon")
        title(fig, dl / fig.dpi * 25.4, TOP2, "d", "Cost of the constraint")
    elif PANEL_B == "vre_net":
        # panel letters aligned with the leftmost text of each panel (b with the figure edge, as a)
        fig.canvas.draw()                                             # layout must exist before measuring
        rend = fig.canvas.get_renderer()
        def left_mm(ax: plt.Axes) -> float:
            boxes = [ax.yaxis.label.get_window_extent(rend)] if ax.yaxis.label.get_text() else []
            boxes += [t.get_window_extent(rend) for t in ax.get_yticklabels() if t.get_visible() and t.get_text()]
            boxes += [c.get_window_extent(rend) for c in ax.texts if c.get_visible() and c.get_text()]
            return min(b.x0 for b in boxes) / fig.dpi * 25.4
        ac_, ad_ = PANEL_AX["c"], PANEL_AX["d"]
        title(fig, 2, 66, "b", "VRE in Monsoon")
        title(fig, ac_.yaxis.label.get_window_extent(rend).x0 / fig.dpi * 25.4, 66, "c", "Non-VRE generation")
        title(fig, left_mm(ad_), 66, "d", "Cost of the constraint")
    else:
      title(fig, 2, 66, "b", {"netdemand": "Monsoon season gap", "flex": "Monsoon net demand", "chain": "Monsoon season gap", "share": "Change in generation share", "season_first": "Seasonal generation mix", "md_grouped": "Monsoon minus dry season",
                            "md_waterfall": "Filling the monsoon gap",
                            "md_diverging": "Filling the monsoon gap"}.get(PANEL_B, "Change in generation"))
      title(fig, 97, 66, "c", "Cost of the constraint")
    return fig, {"a_generation_profile": prof, "bc_vre_net_demand": seasonal, "d_cost_change": cost,
                 "fleet_all_years": f, "curtailment": cur,
                 "cost_components": pd.read_csv(DATA / "cost_components.csv")}


MAIN_LAYOUT = "column"  # since 2026-11-14 (cost left, profile column right); before: "a2row" (run 20261114_191003)
_OLD_MAIN = "a2row"      # main since 2026-11-13 19:2x; "classic" = a + b + c (run 20261113_182503)


def main() -> None:
    OUT.mkdir(parents=True)
    fig, sheets = {"column": build_figure_column, "a2row": build_figure_a2row}.get(MAIN_LAYOUT, build_figure)()
    save_pub(fig, "fig3")
    write_outputs(sheets)                                            # b sheet = monsoon − dry [GWh/day]
    sync_uptodate()
    print(f"wrote {OUT}; 03_uptodate synced")


def fill_variants() -> None:
    """Render every panel-b fill style in FILL_VARIANTS to 02_runs/<ts>_fill_variants/ (03_uptodate untouched)."""
    global OUT, FILL
    OUT = OUT.with_name(OUT.name + "_fill_variants")
    OUT.mkdir(parents=True)
    keep = FILL
    for name, style in FILL_VARIANTS.items():
        FILL = style
        fig, _ = build_figure()
        save_pub(fig, name)
    FILL = keep
    prov = OUT / "provenance"; prov.mkdir()
    shutil.copy2(HERE / "generate_fig3.py", prov / "generate_fig3.py")
    print(f"wrote {len(FILL_VARIANTS)} variants to {OUT}")


def flex_variant() -> None:
    """Render the flexibility demand/supply panel-b variant to 02_runs/<ts>_flex_variant/ (03_uptodate untouched)."""
    global OUT, PANEL_B
    OUT = OUT.with_name(OUT.name + "_flex_variant")
    OUT.mkdir(parents=True)
    PANEL_B = "flex"
    fig, sheets = build_figure()
    save_pub(fig, "fig3_b_flexibility")
    with pd.ExcelWriter(OUT / "flexibility_data.xlsx") as xw:
        sheets["bc_vre_net_demand"].to_excel(xw, sheet_name="b_flexibility_GWh_day", index=False)
    PANEL_B = "chain"
    prov = OUT / "provenance"; prov.mkdir()
    shutil.copy2(HERE / "generate_fig3.py", prov / "generate_fig3.py")
    print(f"wrote {OUT}")


def chain_variant() -> None:
    """Render the three-part monsoon panel-b variant to 02_runs/<ts>_chain_variant/ (03_uptodate untouched)."""
    global OUT, PANEL_B
    OUT = OUT.with_name(OUT.name + "_chain_variant")
    OUT.mkdir(parents=True)
    PANEL_B = "chain"
    fig, sheets = build_figure()
    save_pub(fig, "fig3_b_monsoon_chain")
    with pd.ExcelWriter(OUT / "monsoon_chain_data.xlsx") as xw:
        monsoon_minus_dry().reset_index().to_excel(xw, sheet_name="b2_b3_monsoon_minus_dry_TWh", index=False)
        pd.read_csv(DATA / "resource_seasonal_2050.csv").to_excel(xw, sheet_name="b1_resource", index=False)
    PANEL_B = "chain"
    prov = OUT / "provenance"; prov.mkdir()
    shutil.copy2(HERE / "generate_fig3.py", prov / "generate_fig3.py")
    print(f"wrote {OUT}")


def share_variant() -> None:
    """Render the generation-share panel-b variant to 02_runs/<ts>_share_variant/ (03_uptodate untouched)."""
    global OUT, PANEL_B
    OUT = OUT.with_name(OUT.name + "_share_variant")
    OUT.mkdir(parents=True)
    PANEL_B = "share"
    fig, sheets = build_figure()
    save_pub(fig, "fig3_b_generation_share")
    with pd.ExcelWriter(OUT / "generation_share_data.xlsx") as xw:
        sheets["bc_vre_net_demand"].to_excel(xw, sheet_name="b_share_change_pp", index=False)
    PANEL_B = "chain"
    prov = OUT / "provenance"; prov.mkdir()
    shutil.copy2(HERE / "generate_fig3.py", prov / "generate_fig3.py")
    print(f"wrote {OUT}")


def md_variants() -> None:
    """Render the three monsoon − dry panel-b variants to 02_runs/<ts>_md_variants/ (03_uptodate untouched)."""
    global OUT, PANEL_B
    OUT = OUT.with_name(OUT.name + "_md_variants")
    OUT.mkdir(parents=True)
    with pd.ExcelWriter(OUT / "monsoon_minus_dry_data.xlsx") as xw:
        monsoon_minus_dry().reset_index().to_excel(xw, sheet_name="monsoon_minus_dry_TWh", index=False)
    for name in ("md_grouped", "md_waterfall", "md_diverging"):
        PANEL_B = name
        fig, _ = build_figure()
        save_pub(fig, f"fig3_b_{name}")
    PANEL_B = "chain"
    prov = OUT / "provenance"; prov.mkdir()
    shutil.copy2(HERE / "generate_fig3.py", prov / "generate_fig3.py")
    print(f"wrote {OUT}")


def panelb_variant() -> None:
    """Render the season-first panel-b variant to 02_runs/<ts>_panelb_variant/ (03_uptodate untouched)."""
    global OUT, PANEL_B
    OUT = OUT.with_name(OUT.name + "_panelb_variant")
    OUT.mkdir(parents=True)
    PANEL_B = "season_first"
    fig, sheets = build_figure()
    save_pub(fig, "fig3_panelb_season_first")
    with pd.ExcelWriter(OUT / "panelb_season_first_data.xlsx") as xw:
        sheets["bc_vre_net_demand"].to_excel(xw, sheet_name="b_seasonal_mix", index=False)
    prov = OUT / "provenance"; prov.mkdir()
    shutil.copy2(HERE / "generate_fig3.py", prov / "generate_fig3.py")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    if "--fill-variants" in sys.argv:
        fill_variants()
    elif "--flex-variant" in sys.argv:
        flex_variant()
    elif "--chain-variant" in sys.argv:
        chain_variant()
    elif "--share-variant" in sys.argv:
        share_variant()
    elif "--md-variants" in sys.argv:
        md_variants()
    elif "--a2row-variant" in sys.argv:
        a2row_variant()
    elif "--panelb-variant" in sys.argv:
        panelb_variant()
    else:
        main()
