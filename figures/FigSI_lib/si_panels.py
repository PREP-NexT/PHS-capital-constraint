"""Panels shared by the country Supplementary figures (2026-11-30): five-country layout and the Fig. 3 style
technology waterfall with its icons.

Used by FigS7_Country_Generation and FigS9_Country_Cost (waterfall); the five-country grid is also used by
FigS10, FigS11 and FigS12. Icons and technology colours are those of Fig. 3 (Fig3_Impact/01_script/generate_fig3.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import si_common as c

_FIG3 = Path(__file__).resolve().parents[1] / "Fig3_Impact" / "01_script"
sys.path.insert(0, str(_FIG3))
_style = mpl.rcParams.copy()                   # generate_fig3 sets its own rcParams on import
import generate_fig3 as g3  # noqa: E402

mpl.rcParams.update(_style)

FIG3_SCRIPT = _FIG3 / "generate_fig3.py"
LIB_SCRIPT = Path(__file__).resolve()
ROW_NAMES = ["Pumped hydro\nstorage (PHS)", "Battery storage", "Solar PV", "Wind", "Gas", "Coal", "Hydropower",
             "Bioenergy\n& geothermal", "Total"]
BAR = 0.62 * 0.75
ICON_MM, ICON_GAP_MM, SIDE_MM = 3.2, 0.5, 9.5            # icon size, gap to the bar, room beside the bars
ICON_COL = {"Hydro": "#4C9BC9", "Other": "#5BAA4A"}
MASK = dict(boxstyle="square,pad=0.05", fc="white", ec="none")   # v3 (2026-12-23): outside labels hide the lines below


def five_boxes(x0: float, width: float, gap: float, y_rows: tuple[float, float], height: float
               ) -> list[tuple[float, float, float, float]]:
    """Boxes (mm) for the five countries: three in the first row, two in the second."""
    return [(x0 + (i % 3) * (width + gap), y_rows[i // 3], width, height) for i in range(5)]


def add_icon(fig: plt.Figure, ax: plt.Axes, key: str, x_data: float, y_data: float, side: int) -> None:
    """Technology icon just left (side=-1) or right (side=+1) of the data point (x_data, y_data)."""
    x, y = fig.transFigure.inverted().transform(ax.transData.transform((x_data, y_data)))
    w_fig = fig.get_figwidth() / c.MM
    h_fig = fig.get_figheight() / c.MM
    xc = x * w_fig + side * (ICON_GAP_MM + ICON_MM / 2)
    ia = fig.add_axes([(xc - ICON_MM / 2) / w_fig, (y * h_fig - ICON_MM / 2) / h_fig, ICON_MM / w_fig,
                       ICON_MM / h_fig])
    g3.icon(ia, key, ICON_COL.get(key, c.TECH[key]))


def waterfall(fig: plt.Figure, box: tuple[float, float, float, float], values: dict[str, float],
              base_total: float, decimals: int, row_labels: bool,
              extra: float | None = None) -> plt.Axes:
    """Fig. 3 style waterfall of `values` (technology -> change) ending in the hatched total; the percentage under
    the total is relative to `base_total`."""
    ax = c.axes_mm(fig, *box)
    steps = [float(values.get(k, 0.0)) for k in c.TECHS]
    total = sum(steps)
    ends = [sum(steps[:i]) for i in range(len(steps) + 1)]
    more = [] if extra is None else [float(extra)]
    lo, hi = min(0.0, total, *ends, *more), max(0.0, total, *ends, *more)
    span = max(hi - lo, 8 * 10 ** -decimals)             # keeps near-zero bars near zero
    unit = span / (box[2] - 2 * SIDE_MM)                     # data units per mm
    ax.set_xlim(lo - SIDE_MM * unit, hi + SIDE_MM * unit)
    ax.set_ylim(len(c.TECHS) + 0.6 + len(more) * 1.15, -0.6)
    zero = 0.05 * 10 ** -decimals

    def text_of(v: float) -> str:
        if abs(v) < zero:
            return "0"
        digits = decimals + 1 if abs(v) < 0.5 * 10 ** -decimals else decimals   # one more digit, never "0" bars
        return f"{v:+,.{digits}f}"

    for i, (k, v) in enumerate(zip(c.TECHS, steps)):
        left = ends[i]
        ax.barh(i, v, left=left, height=BAR, color="white", lw=0, zorder=2.5)
        ax.barh(i, v, left=left, height=BAR, color=c.TECH[k], alpha=c.alpha(k), lw=0, zorder=3)
        low, high = min(left, left + v), max(left, left + v)
        label = text_of(v)
        inside = abs(v) / unit >= 1.35 * len(label) + 1.0
        if inside:
            centre = left + v / 2
            if low < 0 < high and abs(centre) < 0.7 * len(label) * unit:          # keep the value off the zero line
                centre = (low if -low > high else high) / 2
            ax.text(centre, i, label, ha="center", va="center", fontsize=c.FS - 1, fontweight="bold",
                    color="white" if k in ("PHS", "BESS") else c.INK, zorder=5)
            side = -1
        elif v >= -zero:
            ax.text(high + 0.8 * unit, i, label, ha="left", va="center", fontsize=c.FS - 1, zorder=5, bbox=MASK)
            side = -1
        else:
            ax.text(low - 0.8 * unit, i, label, ha="right", va="center", fontsize=c.FS - 1, zorder=5, bbox=MASK)
            side = 1
        add_icon(fig, ax, k, low if side < 0 else high, i, side)
        if i < len(steps) - 1:
            ax.plot([left + v] * 2, [i + BAR / 2, i + 1 - BAR / 2], color=c.GREY, lw=0.4, zorder=2)
    i = len(c.TECHS)
    ax.plot([ends[-1]] * 2, [i - 1 + BAR / 2, i - BAR / 2], color=c.GREY, lw=0.4, zorder=2)
    with mpl.rc_context({"hatch.linewidth": 1.0}):
        ax.barh(i, total, height=BAR, facecolor=c.SC["CONSTRAINED"], edgecolor="white", hatch="////", lw=0,
                zorder=3)
    share = 100 * total / base_total if base_total else 0.0
    note = f"{text_of(total)}\n({share:+.0f}%)" if abs(share) >= 0.5 else f"{text_of(total)}\n(0%)"
    right = total >= -zero
    ax.text(max(total, 0) + 0.8 * unit if right else total - 0.8 * unit, i, note, ha="left" if right else "right",
            va="center", fontsize=c.FS - 1, fontweight="bold", linespacing=1.0, zorder=5)
    names = list(ROW_NAMES)
    if extra is not None:                                    # separate row, not part of the generation total
        j = len(c.TECHS) + 1.15
        ax.axhline(j - 0.62, color=c.GREY, lw=0.4, ls=":", zorder=2)
        with mpl.rc_context({"hatch.linewidth": 0.6}):
            ax.barh(j, extra, height=BAR, facecolor="#BBBBBB", edgecolor=c.INK, hatch="xxxx", lw=0, zorder=3)
        label = "0" if abs(extra) < 0.05 else f"{extra:+.1f}"
        up = extra >= -zero
        ax.text(max(extra, 0) + 0.8 * unit if up else extra - 0.8 * unit, j, label, ha="left" if up else "right",
                va="center", fontsize=c.FS - 1, zorder=5)
        names.append("Net imports")
    ax.axvline(0, color=c.INK, lw=0.6, zorder=4)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ticks = list(range(len(ROW_NAMES))) + ([] if extra is None else [len(c.TECHS) + 1.15])
    ax.set_yticks(ticks, names if row_labels else [""] * len(names))
    for t in ax.get_yticklabels():
        t.set_fontweight("bold")
        t.set_fontsize(c.FS - 0.5)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    return ax


def country_waterfalls(per_country: dict[str, dict[str, float]], base: dict[str, float], decimals: int,
                       xlabel: str, extra: dict[str, float] | None = None) -> plt.Figure:
    """Five waterfall panels in the order of c.COUNTRIES; row names at the left of each row of panels."""
    width, height = 180.0, 160.0
    fig = plt.figure(figsize=(width * c.MM, height * c.MM))
    for i, (country, box) in enumerate(zip(c.COUNTRIES, five_boxes(27.0, 47.0, 4.5, (91.0, 14.0), 62.0))):
        ax = waterfall(fig, box, per_country[country], base[country], decimals, row_labels=i % 3 == 0,
                       extra=None if extra is None else extra[country])
        ax.set_title(country, fontsize=c.FS_HEAD, fontweight="bold", pad=4)
    fig.text(0.5, 6.2 / height, xlabel, ha="center", va="bottom", fontsize=c.FS_HEAD, fontweight="bold")
    fig.text(0.5, 2.0 / height, "(CONSTRAINED − UNCONSTRAINED)", ha="center",
             va="bottom", fontsize=c.FS)
    return fig
