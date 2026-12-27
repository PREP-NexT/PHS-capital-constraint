#!/usr/bin/env python3
"""Former Fig. 1 (PHS cost vs deployment), since 2026-12-23 two stand-alone Supplementary Figures (no panel letters,
180 mm SI page width), after the user moved old Fig. 1 out of the main text:
  figSI_deployment   Supplementary Figure 1 (old panel b), 180 x 92 mm: butterfly waterfall (rows = steps; PHS left,
                     battery storage right, one GW scale): 2023 stock (PHS: IHA 2024; BESS: IEA 2024) + 2024-2025
                     additions (PHS: IHA 2025/2026; BESS: IEA 2026) -> 2025 stock -> 2026-2030 additions required by
                     the IEA NZE scenario -> 2030 stock (sheet b_waterfall_plotted); bar-type legend top right.
  figSI_lcos         Supplementary Figure 2 (old panel a), 180 x 100 mm: LCOS floating bars (2025 USD/MWh), one per
                     technology x source x year, grouped in period boxes (2021-2025, 2030-2035, 2050); colour =
                     technology, fill pattern = data source (sheet a_LCOS_merged_2025USD); source legend top right.
Data: ../00_data/processed/fig1_source_data.xlsx (built by prepare_fig1_data.py). Observed data and reports only.
Output: ../02_runs/<YYYYMMDD_HHMMSS>/ (figures, captions, source data, provenance/); ../03_uptodate/ is refreshed.
The main-text version (panels a/b and fig1_combined) is ../99_legacy/generate_fig1_20261223_main_text.py.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
SRC = FIG / "00_data" / "processed" / "fig1_source_data.xlsx"
OUT = FIG / "02_runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
MM = 1 / 25.4

PHS = "#0072B2"          # Okabe–Ito blue (colour-blind safe)
BESS = "#DC2626"         # manuscript BESS red (matches Figs 2–4; CVD-checked against PHS blue)
INK = "#333333"
FS_LABEL, FS_TICK, FS_NOTE, FS_SMALL, FS_LETTER = 8, 7, 7, 7, 9   # pt; user 2026-11-17: text 7-8 pt, panel letters 9 pt

mpl.rcParams.update({
    "font.family": "Myriad Pro", "axes.labelweight": "bold",
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": FS_LABEL,
    "axes.labelsize": FS_LABEL, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_TICK, "axes.titlesize": FS_LABEL,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3,
    "ytick.major.size": 3, "legend.frameon": False, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK, "hatch.linewidth": 0.6,
})

mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Myriad Pro",
                     "mathtext.bf": "Myriad Pro:bold"})
A_DATA = None          # optional override of panel-a bar data (used by variant scripts)
LEGEND_A_TITLE = r"$\mathbf{Reference}$" + "\n(data source)"   # bold word / regular note on the next line
LEG_A_X = 303          # panel-a legend left edge (USD/MWh): just right of the 300 gridline
LEG_SPACING = dict(handleheight=1.0, labelspacing=0.5)   # entry pitch = 1.5 x font size (1.5 line spacing)

HATCH = {"PNNL 2022": "------", "PNNL 2023": "//////", "Lazard 2026": "xxxx", "NREL ATB 2025": "....",
         "ETC 2025": "\\\\\\"}                                  # fill pattern = data source
PERIODS = [("2021–2025", range(2021, 2027), 0.32), ("2030–2035", range(2030, 2036), 0.20),
           ("2050", range(2050, 2051), 0.10)]               # box opacity falls with distance in time
TECH = {"PHS": ("Pumped hydro storage", PHS), "BESS": ("Battery storage", BESS)}
PAD_Y, BAR_H, GAP_PERIOD, GAP_TECH = 0.3, 0.8, 0.7, 1.4    # box margin along y, bar height (rows; gap = 1 - BAR_H)


def panel_a(ax: plt.Axes) -> None:
    """Period boxes of floating bars (small gaps), PHS block above BESS block. Boxes span exactly the bar
    range along LCOS; group label centred over the Current box."""
    d = A_DATA.copy() if A_DATA is not None else pd.read_excel(SRC, "a_LCOS_merged_2025USD")
    d["year"] = d.year.astype(int)
    y, ticks, labels = 0.0, [], []
    for gi, grp in enumerate(("PHS", "BESS")):
        name, col = TECH[grp]
        sub = d[d.tech_group == grp]
        y -= GAP_TECH if gi else 0.0
        cur = sub[sub.year.isin(PERIODS[0][1])]
        ax.text((cur.lcos_low.min() + cur.lcos_high.max()) / 2, y, name, color=col, fontweight="bold",
                fontsize=FS_LABEL, ha="center", va="center")
        y -= 0.6
        for period, years, alpha in PERIODS:
            per = sub[sub.year.isin(years)].sort_values("lcos_low", ascending=False)   # highest low end at top
            if per.empty:
                continue
            top = y
            for _, r in per.iterrows():
                y -= 1.0
                ax.barh(y + 0.5 - PAD_Y, r.lcos_high - r.lcos_low, left=r.lcos_low, height=BAR_H,
                        hatch=HATCH[r.source], facecolor="white", edgecolor=col, lw=0.7, zorder=3)
            lo, hi = per.lcos_low.min(), per.lcos_high.max()
            box_top, box_bot = top, y - 2 * PAD_Y + (1 - BAR_H) / 2
            box_top -= (1 - BAR_H) / 2
            ax.add_patch(Rectangle((lo, box_bot), hi - lo, box_top - box_bot,
                                   facecolor=mpl.colors.to_rgba(col, alpha), edgecolor="none", zorder=1))
            mid = (box_top + box_bot) / 2
            ax.text(lo - 4, mid, f"{lo:.0f}", color=col, fontsize=FS_NOTE, ha="right", va="center")
            ax.text(hi + 4, mid, f"{hi:.0f}", color=col, fontsize=FS_NOTE, ha="left", va="center")
            ticks.append(mid); labels.append(period)
            y = box_bot - GAP_PERIOD
    ax.set_yticks(ticks, [""] * len(ticks)); ax.tick_params(axis="y", length=0)
    base = ax.get_yaxis_transform()
    for yt, lab in zip(ticks, labels):                     # bold period label; 5-pt "(projection)" for future periods
        proj = lab != PERIODS[0][0]
        h_main, h_note = FS_TICK, (FS_SMALL * 1.2 if proj else 0.0)
        top = (h_main + h_note) / 2
        ax.text(0, yt, lab, ha="right", va="top", fontsize=FS_TICK, fontweight="bold",
                transform=mtransforms.offset_copy(base, fig=ax.figure, x=-8, y=top, units="points"))
        if proj:
            ax.text(0, yt, "(projection)", ha="right", va="top", fontsize=FS_SMALL,
                    transform=mtransforms.offset_copy(base, fig=ax.figure, x=-8, y=top - h_main - 0.5,
                                                      units="points"))
    ax.spines["left"].set_visible(False); ax.set_ylim(y + GAP_PERIOD - 0.3, 0.7)
    ax.set_xlim(0, 450); ax.set_xticks(range(0, 451, 100))
    ax.grid(axis="x", lw=0.3, color="#DDDDDD"); ax.set_axisbelow(True)
    ax.set_xlabel("Levelized cost of storage [USD/MWh]")


def waterfall_data() -> dict[str, pd.DataFrame]:
    """Fig. 1b values, read from the source-data sheet b_waterfall_plotted (built by prepare_fig1_data.py):
    PHS = IHA stock and additions, BESS = IEA; 2030 = IEA Net Zero Emissions scenario. Retirements ignored."""
    d = pd.read_excel(SRC, "b_waterfall_plotted")
    return {t: g.rename(columns={"base_GW": "base", "value_GW": "value"})[["kind", "base", "value"]]
              .reset_index(drop=True) for t, g in d.groupby("tech", sort=False)}


def axes_mm(fig: plt.Figure, x: float, y: float, w: float, h: float, **kw) -> plt.Axes:
    """Add axes at a position given in mm from the canvas's lower-left corner."""
    W, H = fig.get_size_inches() / MM
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def text_mm(fig: plt.Figure, x: float, y: float, s: str, **kw) -> None:
    W, H = fig.get_size_inches() / MM
    fig.text(x / W, y / H, s, **kw)


# ---------------------------------------------------------------- Supplementary Figures 1 and 2 (2026-12-23)
# The paper was renumbered on 2026-12-23 (user): old Fig. 1 left the main text and became two stand-alone SI figures
# without panel letters, full SI page width. The main-text script (panels a/b, combined figure) is in
# ../99_legacy/generate_fig1_20261223_main_text.py.
SI_W = 180.0                                   # SI page width [mm]
SI_LCOS = dict(size=(SI_W, 100.0), axes=(24.0, 11.0, 150.0, 86.0))       # Supplementary Figure 2
SI_DEPLOY = dict(size=(SI_W, 92.0), axes=(24.0, 11.0, 152.0, 78.0))      # Supplementary Figure 1
LCOS_LEGEND_X = 330                            # LCOS legend left edge [USD/MWh], in the empty space above the BESS bars
PROJ_NOTE = "(projection)"                     # note under the projected rows of the deployment figure
WF_ROWS = [("2023", False), ("2024\naddition", False), ("2025\naddition", False), ("2025", False),
           ("2026–2030\naddition", True), ("2030", True)]       # (label, IEA projection?)
ADD_HATCH = "//////"   # fill pattern of capacity-addition bars (diagonal; user choice 2026-11-09)
ADD_FACE_ALPHA = 0.0   # tint behind the addition-bar pattern (0 = white background)
ADD_LW = 0.4           # frame width [pt] of addition bars; installed-capacity bars have no frame
B_BAR_SCALE = 1.5      # deployment bar thickness relative to the LCOS floating bars


def legend_a() -> list[Patch]:
    label = {"NREL ATB 2025": "NLR 2025"}      # NREL is now the National Laboratory of the Rockies (NLR)
    return [Patch(facecolor="white", edgecolor="#444444", hatch=h, lw=0.7, label=label.get(s, s))
            for s, h in HATCH.items()]


def legend_waterfall() -> list[Patch]:
    return [Patch(color="#555555", alpha=0.5, label="Installed capacity"),
            Patch(facecolor="white", edgecolor="#444444", lw=ADD_LW, hatch=ADD_HATCH, label="Capacity addition")]


def draw_lcos(fig: plt.Figure) -> plt.Axes:
    """Supplementary Figure 2: LCOS floating bars with the data-source legend inside the axes (top right)."""
    ax = axes_mm(fig, *SI_LCOS["axes"])
    panel_a(ax)
    leg = ax.legend(handles=legend_a(), loc="upper left", bbox_to_anchor=(LCOS_LEGEND_X, 0.97),
                    bbox_transform=mtransforms.blended_transform_factory(ax.transData, ax.transAxes),
                    title=LEGEND_A_TITLE, title_fontsize=FS_TICK, fontsize=FS_TICK, handlelength=1.8,
                    alignment="left", borderpad=0.2, borderaxespad=0.0, handletextpad=0.5, **LEG_SPACING)
    leg.get_title().set_linespacing(1.5)
    return ax


def lcos_bar_mm() -> float:
    """Physical thickness [mm] of an LCOS floating bar in Supplementary Figure 2."""
    fig = plt.figure(figsize=tuple(v * MM for v in SI_LCOS["size"]))
    ax = draw_lcos(fig)
    y0, y1 = ax.get_ylim()
    mm = BAR_H * SI_LCOS["axes"][3] / (y1 - y0)
    plt.close(fig)
    return mm


def draw_deployment(fig: plt.Figure) -> plt.Axes:
    """Supplementary Figure 1: butterfly waterfall (rows = steps, top to bottom); PHS extends left, battery storage
    right, on one GW scale. Installed capacity = tinted bars; additions = hatched floating bars; legend top right."""
    w = waterfall_data()
    x_mm, y_mm, w_mm, h_mm = SI_DEPLOY["axes"]
    ax = axes_mm(fig, x_mm, y_mm, w_mm, h_mm)
    y = -np.arange(len(WF_ROWS), dtype=float)
    mm_per_row = h_mm / (len(WF_ROWS) - 1 + 0.6 + 0.95)     # matches the ylim set below
    bh = bh_add = B_BAR_SCALE * lcos_bar_mm() / mm_per_row
    link = dict(color="#888888", lw=0.6)
    for tech, sign in (("PHS", -1), ("BESS", 1)):
        df, col = w[tech], TECH[tech][1]
        half = [bh / 2 if k.endswith("stock") else bh_add / 2 for k in df.kind]
        for yi, r in zip(y, df.itertuples()):
            end = sign * (r.base + r.value)
            if r.kind.endswith("stock"):
                ax.barh(yi, sign * r.value, bh, facecolor=mpl.colors.to_rgba(col, 0.5), lw=0)
                txt = f"{r.value:,.0f}"
            else:
                ax.barh(yi, sign * r.value, bh_add, left=sign * r.base,
                        facecolor=mpl.colors.to_rgba(col, ADD_FACE_ALPHA) if ADD_FACE_ALPHA else "white",
                        edgecolor=col, lw=ADD_LW, hatch=ADD_HATCH)
                txt = f"+{r.value:,.0f}"
            ax.text(end + sign * 18, yi, txt, ha="left" if sign > 0 else "right", va="center",
                    fontsize=FS_LABEL, color=col)
        tops = sign * (df.base + df.value).values
        for i in (0, 1, 2, 4):
            ax.plot([tops[i]] * 2, [y[i] - half[i], y[i + 1] + half[i + 1]], ls="--", **link)
        ax.plot([tops[3]] * 2, [y[3] - half[3], y[4] + half[4]], ls=":", **link)
    ax.axvline(0, color=mpl.rcParams["axes.edgecolor"], lw=mpl.rcParams["axes.linewidth"])
    ax.set_yticks(y, [""] * len(y)); ax.tick_params(axis="y", length=0)
    base = ax.get_yaxis_transform()
    for yi, (lab, proj) in zip(y, WF_ROWS):                # bold row label (1.5 line spacing); note below
        n = lab.count("\n") + 1
        h_main = FS_TICK * (1 + 1.5 * (n - 1))
        h_note = FS_SMALL * 1.2 if proj else 0.0
        top = (h_main + h_note) / 2
        ax.text(-0.02, yi, lab, ha="right", va="top", fontsize=FS_TICK, fontweight="bold", linespacing=1.5,
                transform=mtransforms.offset_copy(base, fig=fig, y=top, units="points"))
        if proj:
            ax.text(-0.02, yi, PROJ_NOTE, ha="right", va="top", fontsize=FS_SMALL, linespacing=1.2,
                    transform=mtransforms.offset_copy(base, fig=fig, y=top - h_main - 0.5, units="points"))
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y[-1] - 0.6, 0.95); ax.set_xlim(-450, 1400)
    ticks = [-400, -200, 0, 200, 400, 600, 800, 1000, 1200]
    ax.set_xticks(ticks, [f"{abs(t):,}" for t in ticks])
    ax.grid(axis="x", lw=0.3, color="#DDDDDD"); ax.set_axisbelow(True)
    ax.set_xlabel("Global installed capacity [GW]")
    x0, x1 = ax.get_xlim()
    ax.xaxis.label.set_x((0 - x0) / (x1 - x0))              # axis label centred on the zero line
    ax.text(-20, 0.78, TECH["PHS"][0], color=PHS, fontweight="bold", ha="right", va="center")
    ax.text(20, 0.78, TECH["BESS"][0], color=BESS, fontweight="bold", ha="left", va="center")
    ax.legend(handles=legend_waterfall(), loc="upper right", bbox_to_anchor=(1.0, 0.86), fontsize=FS_TICK,
              handlelength=2.4, alignment="left", borderaxespad=0.0, **LEG_SPACING)
    return ax


def si_figure(stem: str, spec: dict, draw) -> None:
    fig = plt.figure(figsize=tuple(v * MM for v in spec["size"]))
    draw(fig)
    save_pub(fig, stem)


def save_pub(fig: plt.Figure, stem: str) -> None:
    """Exact canvas size (fixed margins), PDF + 300 dpi PNG."""
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(OUT / f"{stem}.{ext}", transparent=False, facecolor="white", **kw)
    plt.close(fig)


CAPTIONS = ("figSI_deployment_caption.md", "figSI_lcos_caption.md")


def write_provenance() -> None:
    """Copy source data, captions, scripts and methodology into the run; log input checksum and versions."""
    import hashlib, shutil, sys
    prov = OUT / "provenance"
    prov.mkdir()
    shutil.copy2(SRC, OUT / SRC.name)
    for script in ("prepare_fig1_data.py", "generate_fig1.py", "process_atb_storage_capex.py",
                   "process_atb_storage_lcos.py"):
        if (HERE / script).exists():
            shutil.copy2(HERE / script, prov / script)
    if (FIG / "METHODOLOGY_uptodate.md").exists():
        shutil.copy2(FIG / "METHODOLOGY_uptodate.md", prov / "METHODOLOGY_uptodate.md")
    for cap in CAPTIONS:
        if (FIG / cap).exists():
            shutil.copy2(FIG / cap, OUT / cap)
    md5 = hashlib.md5(SRC.read_bytes()).hexdigest()
    (prov / "run.log").write_text(
        f"run: {OUT.name}\nsource data: {SRC.relative_to(FIG)} (md5 {md5})\n"
        f"python {sys.version.split()[0]}, matplotlib {mpl.__version__}, pandas {pd.__version__}\n")


def sync_uptodate() -> None:
    """03_uptodate always mirrors the latest run: replace its figure/data files with this run's outputs."""
    import shutil
    dst = FIG / "03_uptodate"
    dst.mkdir(exist_ok=True)
    for f in dst.iterdir():
        if f.is_file() and f.name != "UPTODATE.md":
            f.unlink()
    files = sorted(p for p in OUT.iterdir() if p.is_file())
    for f in files:
        shutil.copy2(f, dst / f.name)
    (dst / "UPTODATE.md").write_text(
        "# Up-to-date outputs: Supplementary Figures 1 and 2 (former Fig. 1)\n\n"
        f"- **Run:** `02_runs/{OUT.name}` (copied automatically by generate_fig1.py).\n"
        "- `figSI_deployment` = Supplementary Figure 1 (installed capacity), `figSI_lcos` = Supplementary Figure 2 "
        "(LCOS).\n"
        "- **Files:** " + ", ".join(f"`{f.name}`" for f in files) + ".\n"
        "- Every run of generate_fig1.py replaces these files; earlier versions stay in 02_runs/. The last "
        "main-text Fig. 1 outputs are in 99_legacy/fig1_main_text_20261204/.\n")


def main() -> None:
    OUT.mkdir(parents=True)
    si_figure("figSI_deployment", SI_DEPLOY, draw_deployment)
    si_figure("figSI_lcos", SI_LCOS, draw_lcos)
    write_provenance()
    sync_uptodate()
    print(f"saved {OUT}; 03_uptodate synced")


if __name__ == "__main__":
    main()
