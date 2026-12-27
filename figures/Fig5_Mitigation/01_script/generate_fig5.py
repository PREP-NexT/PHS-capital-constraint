#!/usr/bin/env python3
"""Fig. 4 (was Fig. 5; folder name kept): mitigating the public capital constraint (CONSTRAINED -> MITIGATION),
v3 results (2026-12-23).

One panel, read top to bottom: CONSTRAINED; then public-private partnership (run PPP) -> de-risking (PPP_derisk) ->
regional development finance (MITIGATION) (author's order, 2026-12-23), each split into the cost change of eight
technologies and ended by the power system cost after the step (MITIGATION after the last); then UNCONSTRAINED.
No storage insets (dropped 2026-12-23). Power system cost [billion USD, 2025 present value], axis 590-635.
Reads ../00_data/processed/ (prepare_fig5_data.py); writes ../02_runs/<timestamp>/ and syncs ../03_uptodate/.
Usage (from 01_script/): python3 generate_fig5.py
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
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
DATA = FIG / "00_data" / "processed"
OUT = FIG / "02_runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
MM = 1 / 25.4
W, H = 120.0, 132.0                      # taller for more row spacing (user 2026-11-17)

PHS, BESS, INK, GREY = "#0072B2", "#DC2626", "#333333", "#777777"       # as Figs 1-3
SC = {"CONSTRAINED": "#3B3B3B", "UNCONSTRAINED": "#D4A017", "MITIGATION": "#7B3294"}
SC_TXT = {"CONSTRAINED": "#3B3B3B", "UNCONSTRAINED": "#B8860B", "MITIGATION": "#7B3294"}
TECH = {"PHS": PHS, "BESS": BESS, "Solar": "#F0E442", "Wind": "#009E73", "Gas": "#8C5A3C", "Coal": "#4D4D4D",
        "Hydro": "#7FB8D8", "Other": "#BBBBBB"}
NAMES = {"PHS": "PHS", "BESS": "Battery storage", "Solar": "Solar PV", "Wind": "Wind", "Gas": "Gas", "Coal": "Coal",
         "Hydro": "Hydropower", "Other": "Bioenergy & geothermal"}
TECHS = list(NAMES)
PALE = 0.5
FS_LABEL, FS_TICK, FS_SMALL, FS_LETTER = 8, 8, 7, 9          # user 2026-11-17: text 7-8 pt, letters 9 pt
GRID = dict(lw=0.3, color="#DDDDDD")

mpl.rcParams.update({
    "font.family": "Myriad Pro", "axes.labelweight": "bold", "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": FS_LABEL, "axes.labelsize": FS_LABEL, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_TICK, "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
})

LABEL = {"PPP": "+ Public–private partnership", "DERISK": "+ De-risking",
         "RDF": "+ Regional development finance"}
# v3 runs after step 1, 2, 3 and the strategies in that order (author 2026-12-23: PPP -> de-risking -> RDF)
AFTER = ["PPP", "PPP_derisk", "MITIGATION"]
STEPS = ["PPP", "DERISK", "RDF"]
# v3 running costs lie within 595.6 (UNCONSTRAINED) - 630.1 (after the PPP PHS bar) bn USD; 590-635 keeps every
# bar, value label and icon inside the axis at 1.5 mm per bn USD (was 0.86 mm with 560-640)
X_LO, X_HI, X_STEP, X_MINOR = 590.0, 635.0, 10.0, 5.0
VALUE_MIN = 0.05                            # bn USD: smaller changes not labelled (no "+0.0")
SUB_COL, SUB_TXT = "#9A9A9A", "#555555"     # "Power system cost" bar at the end of steps 1 and 2
CONNECT = dict(color="#808080", lw=0.3, zorder=2)       # waterfall connectors: darker grey (user 2026-11-18)
ICON_MM, ICON_GAP_MM = 2.4, 0.6                         # technology icons just right of each floating bar
ICON_COL = {"Hydro": "#4C9BC9", "Other": "#5BAA4A"}      # icon colours as Fig. 3


def alpha(k: str) -> float:
    return 1.0 if k in ("PHS", "BESS") else PALE


def axes_mm(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
    return fig.add_axes([x / W, y / H, w / W, h / H])


def row_layout() -> list[dict]:
    """kind: 'total' (scenario bar), 'sub' (total system cost after a step), 'head' (strategy name),
    'tech' (one technology within a strategy). Each strategy block ends with its total: 'sub' after steps 1-2,
    the MITIGATION bar after step 3."""
    rows = [dict(kind="total", key="CONSTRAINED", label="CONSTRAINED scenario")]
    for i, st in enumerate(STEPS):
        rows.append(dict(kind="head", step=i, label=LABEL[st]))
        rows += [dict(kind="tech", step=i, key=k,
                      label="Pumped hydro storage (PHS)" if (i, k) == (0, "PHS") else NAMES[k])   # first use
                 for k in TECHS]
        rows.append(dict(kind="sub", step=i, key=AFTER[i], label="Power system cost") if i < 2 else
                    dict(kind="total", key="MITIGATION", label="MITIGATION scenario"))
    rows.append(dict(kind="total", key="UNCONSTRAINED", label="UNCONSTRAINED scenario"))
    y, out = 0.0, []
    for r in rows:                                    # extra space before each strategy and before UNCONSTRAINED
        y += 0.6 if r["kind"] == "head" or r.get("key") == "UNCONSTRAINED" else 0.0
        out.append(dict(r, y=y))
        y += 1.0
    return out


VALUE_KEYS = {"PHS", "BESS", "Solar", "Wind", "Gas"}           # bars labelled with their value (user)


def panel_cost(ax: plt.Axes, rows: list[dict], sc: pd.DataFrame,
               by: pd.DataFrame) -> tuple[pd.DataFrame, dict[float, float]]:
    """Cost waterfall; technology rows = cost change of that technology in the step (scenario after - before);
    each step ends with the total system cost after it."""
    cost = sc["cost_bnUSD"]
    seq = ["CONSTRAINED"] + AFTER
    lo, h = X_LO, 0.62
    run, out, prev, ends = float(cost["CONSTRAINED"]), [], None, {}
    for r in rows:
        y = r["y"]
        if r["kind"] in ("total", "sub"):
            v = float(cost[r["key"]])
            if prev is not None and r["key"] != "UNCONSTRAINED":
                ax.plot([v, v], [prev + h / 2, y - h / 2], **CONNECT)
            prev = y if r["key"] != "UNCONSTRAINED" else prev
            colr, txt = (SC[r["key"]], SC_TXT[r["key"]]) if r["kind"] == "total" else (SUB_COL, SUB_TXT)
            ax.barh(y, v - lo, left=lo, height=h, color=colr, lw=0, zorder=3)
            ax.text(v + 0.8, y, f"{v:.0f}", fontsize=FS_SMALL, fontweight="bold", color=txt, ha="left",
                    va="center")
            out.append(dict(row=r["label"] if r["kind"] == "total" else f"Total after {LABEL[STEPS[r['step']]][2:]}",
                            bnUSD=v))
        elif r["kind"] == "tech":
            a_, b_ = seq[r["step"]], seq[r["step"] + 1]
            d = float(by.loc[b_, r["key"]] - by.loc[a_, r["key"]])
            ax.plot([run, run], [prev + h / 2, y - h / 2], **CONNECT)
            prev = y
            ax.barh(y, d, left=run, height=h, color=TECH[r["key"]], alpha=alpha(r["key"]), lw=0, zorder=3)
            ends[y] = max(run, run + d)                         # icon goes right of this
            if r["key"] in VALUE_KEYS and abs(d) >= VALUE_MIN:  # value at the left end of the bar
                ax.text(min(run, run + d) - 0.7, y, f"{d:+.1f}", fontsize=FS_SMALL, color=INK, ha="right",
                        va="center", zorder=4)
            run += d
            out.append(dict(row=f"{LABEL[STEPS[r['step']]]}: {r['label']}", bnUSD=d))
    ax.set_ylim(rows[-1]["y"] + 0.7, -0.7)
    ax.set_yticks([r["y"] for r in rows], [r["label"] for r in rows])
    for t, r in zip(ax.get_yticklabels(), rows):
        if r["kind"] == "total":
            t.set_fontweight("bold"); t.set_color(SC_TXT[r["key"]]); t.set_fontsize(FS_TICK)
        elif r["kind"] == "head":
            t.set_fontweight("bold"); t.set_fontsize(FS_TICK); t.set_color(INK)
        elif r["kind"] == "sub":
            t.set_fontweight("bold"); t.set_fontsize(FS_SMALL); t.set_color(SUB_TXT)
        else:
            t.set_fontsize(FS_SMALL); t.set_color(INK)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(lo, X_HI)
    ax.set_xticks(np.arange(X_LO, X_HI + 0.1, X_STEP))
    ax.set_xticks(np.arange(X_LO, X_HI + 0.1, X_MINOR), minor=True)
    ax.tick_params(axis="x", which="minor", length=1.8, width=0.5)
    ax.set_xlabel("Power system cost [billion USD]", labelpad=2)
    return pd.DataFrame(out), ends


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


def tech_icons(fig: plt.Figure, ax: plt.Axes, rows: list[dict], ends: dict) -> None:
    """Technology icon on each technology row, just right of its floating bar."""
    pos = ax.get_position()
    y0, y1 = ax.get_ylim()
    x0, x1 = ax.get_xlim()
    for r in rows:
        if r["kind"] != "tech":
            continue
        xr = (pos.x0 + (ends[r["y"]] - x0) / (x1 - x0) * pos.width) * W      # bar's right end [mm]
        xc = xr + ICON_GAP_MM + ICON_MM / 2
        yc = (pos.y0 + (y0 - r["y"]) / (y0 - y1) * pos.height) * H
        ia = fig.add_axes([(xc - ICON_MM / 2) / W, (yc - ICON_MM / 2) / H, ICON_MM / W, ICON_MM / H])
        icon(ia, r["key"], ICON_COL.get(r["key"], TECH[r["key"]]))


def separation_lines(fig: plt.Figure, ax: plt.Axes, rows: list[dict]) -> None:
    """Grey lines before each strategy and after MITIGATION, no longer than the x axis (user 2026-11-17)."""
    x0 = 0.0
    ys = [r["y"] - 0.8 for r in rows if r["kind"] == "head"]
    ys.append(next(r["y"] for r in rows if r.get("key") == "MITIGATION") + 0.8)
    for y in ys:
        ax.plot([x0, 1.0], [y, y], transform=ax.get_yaxis_transform(), color="#999999", lw=0.6, zorder=1,
                ls=(0, (3, 2)), clip_on=False)                    # dashed step separators (user 2026-11-18)


# ---------------------------------------------------------------- output
def save_pub(fig: plt.Figure, stem: str) -> None:
    for ext, kw in (("pdf", {"dpi": 600}), ("png", {"dpi": 300})):
        fig.savefig(OUT / f"{stem}.{ext}", facecolor="white", **kw)
    plt.close(fig)


def write_outputs(sheets: dict[str, pd.DataFrame]) -> None:
    with pd.ExcelWriter(OUT / "fig5_data.xlsx") as xw:                    # journal Source Data file
        for name, d in sheets.items():
            d.to_excel(xw, sheet_name=name[:31], index=False)
    prov = OUT / "provenance"
    prov.mkdir()
    for f in (HERE / "prepare_fig5_data.py", HERE / "generate_fig5.py", FIG / "METHODOLOGY_uptodate.md",
              FIG / "fig5_caption.md", FIG.parent / "data_v3_20261223" / "v3_results.py"):
        if f.exists():
            shutil.copy2(f, prov / f.name)
    if (FIG / "fig5_caption.md").exists():
        shutil.copy2(FIG / "fig5_caption.md", OUT / "fig5_caption.md")
    lines_ = [f"run: {OUT.name}"] + [f"processed: {p.name} md5 {hashlib.md5(p.read_bytes()).hexdigest()}"
                                     for p in sorted(DATA.glob("*.csv"))]
    lines_.append(f"python {sys.version.split()[0]}, matplotlib {mpl.__version__}, pandas {pd.__version__}")
    (prov / "run.log").write_text("\n".join(lines_) + "\n")


def sync_uptodate() -> None:
    dst = FIG / "03_uptodate"
    dst.mkdir(exist_ok=True)
    for f in dst.iterdir():
        if f.is_file() and f.name != "UPTODATE.md":
            f.unlink()
    files = sorted(p for p in OUT.iterdir() if p.is_file())
    for f in files:
        shutil.copy2(f, dst / f.name)
    (dst / "UPTODATE.md").write_text(
        f"# Up-to-date Fig. 4 outputs (folder Fig5_Mitigation)\n\n- **Run:** `02_runs/{OUT.name}` (copied automatically by generate_fig5.py)."
        "\n- **Files:** " + ", ".join(f"`{f.name}`" for f in files) + ".\n"
        "- Every run replaces these files; earlier versions stay in 02_runs/.\n")


AX_POS = (47.0, 11.0, 69.0, 118.0)                    # mm: x, y, w, h


def build_figure() -> tuple[plt.Figure, pd.DataFrame]:
    fig = plt.figure(figsize=(W * MM, H * MM))
    sc = pd.read_csv(DATA / "scenarios.csv", index_col="scenario")
    cc = pd.read_csv(DATA / "cost_components.csv")
    by = cc.pivot_table(index="scenario", columns="group", values="bnUSD", aggfunc="sum").reindex(columns=TECHS)
    rows = row_layout()
    ax = axes_mm(fig, *AX_POS)
    df, ends = panel_cost(ax, rows, sc, by.fillna(0.0))
    seq = ["CONSTRAINED"] + AFTER
    ins = []                                      # storage change per step: Source Data only (insets dropped)
    for i in range(3):
        d = {k: float(sc.loc[seq[i + 1], k] - sc.loc[seq[i], k]) for k in ("phs_GW", "phs_GWh", "bess_GWh")}
        ins.append(dict(row=f"{LABEL[STEPS[i]]}: 2050 storage change (not plotted)", **d))
    tech_icons(fig, ax, rows, ends)
    separation_lines(fig, ax, rows)
    return fig, pd.concat([df, pd.DataFrame(ins)], ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True)
    fig, df = build_figure()
    save_pub(fig, "fig5")
    write_outputs({"fig5_waterfall": df, "scenarios": pd.read_csv(DATA / "scenarios.csv"),
                   "order_check": pd.read_csv(DATA / "order_check.csv")})
    sync_uptodate()
    print(f"wrote {OUT}; 03_uptodate synced")


if __name__ == "__main__":
    main()
