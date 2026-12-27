"""Shared drawing and output code of FigS5_Storage_Utilization and FigS6_VRE_Gas_Utilization (2026-12-03)."""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MM = 1 / 25.4
W = 183.0

PHS, BESS, INK, GREY = "#0072B2", "#DC2626", "#333333", "#777777"        # as Figs 1-2
SC = {"BASELINE": ("#3B3B3B", "#A6A6A6"), "UNCONSTRAINED": ("#D4A017", "#EBD38A")}   # (main, light tint)
TECH = {"PHS": PHS, "BESS": BESS, "Solar": "#F0E442", "Wind": "#009E73", "Gas": "#8C5A3C", "Coal": "#4D4D4D",
        "Other": "#BBBBBB"}
YEARS = [2030, 2040, 2050]
FS_LABEL, FS_TICK, FS_SMALL, FS_LETTER = 7, 6, 5, 8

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


def axes_mm(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
    height = fig.get_figheight() / MM
    return fig.add_axes([x / W, y / height, w / W, h / height])


def title(fig: plt.Figure, x: float, y: float, k: str, text: str) -> None:
    base = (y - 2.8) / (fig.get_figheight() / MM)
    fig.text(x / W, base, k, fontsize=FS_LETTER, fontweight="bold", va="baseline", ha="left")
    fig.text((x + 4.5) / W, base, text, fontsize=FS_LABEL, fontweight="bold", va="baseline", ha="left")


# ---------------------------------------------------------------- panels (2050)
SCEN = ["BASELINE", "UNCONSTRAINED"]                     # BASELINE is the CONSTRAINED scenario in the data
NAMES = {"BASELINE": "CONSTRAINED", "UNCONSTRAINED": "UNCONSTRAINED"}
TXT = {"BASELINE": "#3B3B3B", "UNCONSTRAINED": "#B8860B"}


def v50(f: pd.DataFrame, grp: str, col: str) -> dict[str, float]:
    return {s: float(f[(f.scenario == s) & (f.group == grp) & (f.year == 2050)][col].iloc[0]) for s in SC}


def curt50(cur: pd.DataFrame, techs: list[str]) -> dict[str, float]:
    c = cur[(cur.year == 2050) & cur.tech.isin(techs)].groupby("scenario")[["available_TWh", "curtailed_TWh"]].sum()
    return {s: float(100 * c.loc[s, "curtailed_TWh"] / c.loc[s, "available_TWh"]) for s in SC}


def diff_arrow(ax: plt.Axes, y_unc: float, y_base: float, text: str, side: str) -> None:
    """Arrow from the UNCONSTRAINED value to the CONSTRAINED value, with the absolute change written beside it."""
    ax.annotate("", xy=(0.5, y_base), xytext=(0.5, y_unc), zorder=6,
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, mutation_scale=5, shrinkA=0, shrinkB=0))
    ax.plot([0.38, 0.62], [y_unc, y_unc], color=INK, lw=0.4, zorder=6)
    if side == "above":                                     # short arrows (v3, 2026-12-23): text above the arrow
        ax.annotate(text, (0.5, max(y_unc, y_base)), xytext=(0, 2), textcoords="offset points", fontsize=FS_SMALL,
                    fontweight="bold", ha="center", va="bottom", color=INK, zorder=7)
        return
    ax.text(0.5 + (0.13 if side == "right" else -0.13), (y_unc + y_base) / 2, text, fontsize=FS_SMALL,
            fontweight="bold", ha="left" if side == "right" else "right", va="center", color=INK, zorder=7,
            linespacing=1.05, multialignment="center")


def number(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 20 else f"{v:.1f}"


def dot_labels(ax: plt.Axes, values: dict[str, float], unit: str = "", decimals: int | None = None) -> None:
    """Value beside each marker, on the outer side so the change arrow in the middle stays clear; `decimals` fixes
    the number of decimals (default: number())."""
    for j, scen in enumerate(SCEN):
        txt = f"{values[scen]:.{decimals}f}" if decimals is not None else (
            f"{values[scen]:.0f}" if unit == " h" and values[scen] >= 10 else number(values[scen]))
        ax.annotate(txt + unit, (j, values[scen]), xytext=(-4 if j == 0 else 4, 0),
                    textcoords="offset points", ha="right" if j == 0 else "left", va="center", fontsize=FS_SMALL,
                    fontweight="bold", color=TXT[scen], zorder=7)
    ax.set_xlim(-1.1, 2.1)


def provider(ax_t: plt.Axes, ax_b: plt.Axes, spec: dict) -> list[dict]:
    """Top: installed capacity (bars). Bottom: operation in the same year (diamonds)."""
    for j, scen in enumerate(SCEN):
        ax_t.bar(j, spec["top"][scen], 0.62, color=SC[scen][0], lw=0, zorder=3)
        ax_b.scatter(j, spec["bottom"][scen], marker="D", s=18, color=SC[scen][0], edgecolors="white",
                     linewidths=0.4, zorder=5)
        ax_t.annotate(number(spec["top"][scen]), (j, spec["top"][scen]), xytext=(0, 1.5), textcoords="offset points",
                      ha="center", va="bottom", fontsize=FS_SMALL, fontweight="bold", color=TXT[scen], zorder=7)
    for ax, ticks, label in ((ax_t, spec["tticks"], spec["tlabel"]), (ax_b, spec["bticks"], spec["blabel"])):
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, ticks[-1])
        ax.set_yticks(ticks, [f"{t:,}" for t in ticks])
        ax.set_ylabel(label, fontsize=FS_SMALL, labelpad=1.5)
        ax.tick_params(axis="y", labelsize=FS_SMALL, length=2)
        ax.grid(axis="y", **GRID)
        ax.set_axisbelow(True)
    dot_labels(ax_b, spec["bottom"], decimals=spec.get("bdecimals"))
    ax_t.set_xticks([])
    scenario_axis(ax_b)
    ax_t.set_title(spec["name"], fontsize=FS_LABEL, fontweight="bold", pad=8, linespacing=1.05)
    if spec.get("top_diff"):
        diff_arrow(ax_t, spec["top"]["UNCONSTRAINED"], spec["top"]["BASELINE"], spec["top_diff"], spec["side"])
    if spec.get("bottom_diff"):
        diff_arrow(ax_b, spec["bottom"]["UNCONSTRAINED"], spec["bottom"]["BASELINE"], spec["bottom_diff"],
                   spec.get("bottom_side", "right"))
    return [dict(provider=spec["name"], metric=spec["tlabel"], **{NAMES[k]: v for k, v in spec["top"].items()}),
            dict(provider=spec["name"], metric=spec["blabel"], **{NAMES[k]: v for k, v in spec["bottom"].items()})]


def combined_storage(f: pd.DataFrame) -> pd.DataFrame:
    """PHS and battery storage as one fleet: sums of power, energy and discharge; duration and cycles from the sums."""
    g = f[f.group.isin(["PHS", "BESS"])].groupby(["scenario", "year"], as_index=False)[
        ["capacity_GW", "energy_GWh", "generation_TWh"]].sum()
    return g.assign(group="Storage", full_cycles_per_year=g.generation_TWh * 1e3 / g.energy_GWh)


def duration_row(ax: plt.Axes, values: dict[str, float], ticks: list[float], name: str) -> dict:
    """Third row of a storage column: duration [h] in 2050, each value written above its marker."""
    for j, scen in enumerate(SCEN):
        ax.scatter(j, values[scen], marker="D", s=18, color=SC[scen][0], edgecolors="white", linewidths=0.4, zorder=5)
    ax.set_ylim(0, ticks[-1]); ax.set_yticks(ticks)
    dot_labels(ax, values, " h")
    ax.set_ylabel("Duration [h]", fontsize=FS_SMALL, labelpad=1.5)
    ax.tick_params(axis="y", labelsize=FS_SMALL, length=2)
    ax.grid(axis="y", **GRID); ax.set_axisbelow(True)
    scenario_axis(ax)
    return dict(provider=name, metric="Duration [h]", **{NAMES[k]: v for k, v in values.items()})


def scenario_axis(ax: plt.Axes) -> None:
    ax.set_xticks([0, 1], [NAMES[x] for x in SCEN], rotation=35, ha="right", rotation_mode="anchor",
                  fontsize=FS_SMALL, fontweight="bold")
    for label, scen in zip(ax.get_xticklabels(), SCEN):
        label.set_color(TXT[scen])
    ax.tick_params(axis="x", length=2, pad=1)


# ---------------------------------------------------------------- output
def save_pub(fig: plt.Figure, out: Path, stem: str) -> None:
    for ext, kw in (("pdf", {"dpi": 600}), ("png", {"dpi": 300})):
        fig.savefig(out / f"{stem}.{ext}", transparent=False, facecolor="white", **kw)
    plt.close(fig)


def write_outputs(fig_dir: Path, out: Path, stem: str, script: Path, sheets: dict[str, pd.DataFrame]) -> None:
    with pd.ExcelWriter(out / f"{stem}_data.xlsx") as xw:                    # journal Source Data file
        for name, d in sheets.items():
            d.to_excel(xw, sheet_name=name[:31], index=False)
    prov = out / "provenance"
    prov.mkdir()
    caption = fig_dir / f"{stem}_caption.md"
    for f in (script, Path(__file__), fig_dir / "METHODOLOGY_uptodate.md", caption):
        if f.exists():
            shutil.copy2(f, prov / f.name)
    if caption.exists():
        shutil.copy2(caption, out / caption.name)
    data = fig_dir / "00_data" / "processed"
    lines_ = [f"run: {out.name}"] + [f"processed: {p.name} md5 {hashlib.md5(p.read_bytes()).hexdigest()}"
                                     for p in sorted(data.glob("*.csv"))]
    lines_.append(f"python {sys.version.split()[0]}, matplotlib {mpl.__version__}, pandas {pd.__version__}")
    (prov / "run.log").write_text("\n".join(lines_) + "\n")


def sync_uptodate(fig_dir: Path, out: Path, script: Path) -> None:
    """03_uptodate always mirrors the latest run."""
    dst = fig_dir / "03_uptodate"
    dst.mkdir(exist_ok=True)
    for f in dst.iterdir():
        if f.is_file() and f.name != "UPTODATE.md":
            f.unlink()
    files = sorted(p for p in out.iterdir() if p.is_file())
    for f in files:
        shutil.copy2(f, dst / f.name)
    (dst / "UPTODATE.md").write_text(
        f"# Up-to-date {fig_dir.name} outputs\n\n- **Run:** `02_runs/{out.name}` (copied automatically by "
        f"{script.name}).\n- **Files:** " + ", ".join(f"`{f.name}`" for f in files) + ".\n"
        "- Every run replaces these files; earlier versions stay in 02_runs/.\n")
