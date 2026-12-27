#!/usr/bin/env python3
"""Supplementary Fig.: change in discounted system cost by technology and cost component
(CONSTRAINED minus UNCONSTRAINED, mainland Southeast Asia, planning horizon 2025-2050, moderate battery cost).

Rows follow Fig. 3b. Stacked horizontal bars: capital, fixed O&M, variable O&M and fuel; diamond = net change.
Input : ../00_data/raw/cost_components.csv (hard link, see SOURCES.md)
Output: ../02_runs/<ts>/figSI_cost_breakdown.{pdf,png}, _data.xlsx, provenance/; 03_uptodate mirrors the run.
Usage : python generate_figSI_cost_breakdown.py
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

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
RAW = FIG / "00_data" / "raw" / "cost_components.csv"
OUT = FIG / "02_runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
MM = 1 / 25.4
W, H = 120.0, 78.0
INK = "#333333"
ROWS = [("PHS", "Pumped hydro\nstorage (PHS)"), ("BESS", "Battery storage"), ("Solar", "Solar PV"),
        ("Wind", "Wind"), ("Gas", "Gas"), ("Coal", "Coal"), ("Hydro", "Hydropower"),
        ("Other", "Bioenergy\n& geothermal"), ("Total", "Total")]
COMP = {"Capital": "#0072B2", "Fixed O&M": "#56B4E9", "Variable O&M": "#CC79A7", "Fuel": "#E69F00"}  # Okabe-Ito
LABEL_MIN = 4.0                                    # bn USD: segments at least this large carry their value
mpl.rcParams.update({"font.family": "Myriad Pro", "font.size": 7, "axes.labelsize": 8, "axes.labelweight": "bold",
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.right": False,
                     "axes.spines.top": False, "axes.spines.left": False, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "svg.fonttype": "none", "axes.edgecolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.labelcolor": INK})


def table(c: pd.DataFrame) -> pd.DataFrame:
    """Rows x components [bn USD], CONSTRAINED minus UNCONSTRAINED, plus the Total row."""
    p = c.pivot_table(index=["group", "component"], columns="scenario", values="bnUSD", aggfunc="sum")
    d = (p["CONSTRAINED"] - p["UNCONSTRAINED"]).unstack("component").reindex(columns=list(COMP)).fillna(0.0)
    d.loc["Total"] = d.sum()
    return d.reindex([k for k, _ in ROWS])


def draw(d: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([24 / W, 15 / H, 88 / W, 53 / H])
    bh = 0.62
    for i, (k, _) in enumerate(ROWS):
        pos = neg = 0.0
        net = float(d.loc[k].sum())
        for comp, col in COMP.items():
            v = float(d.loc[k, comp])
            left = pos if v >= 0 else neg + v
            ax.barh(i, v if v >= 0 else -v, left=left, height=bh, color=col, lw=0, zorder=3)
            if abs(v) >= LABEL_MIN:
                xm = left + abs(v) / 2
                if abs(xm - net) < 3.0:                       # keep the value clear of the net diamond
                    xm = (left + net) / 2 if net - left > left + abs(v) - net else (net + left + abs(v)) / 2
                ax.text(xm, i, f"{v:+.0f}", ha="center", va="center", fontsize=6,
                        color="white" if comp in ("Capital", "Variable O&M") else INK, zorder=4)
            pos, neg = (pos + v, neg) if v >= 0 else (pos, neg + v)
        ax.plot(net, i, marker="D", ms=3.4, mfc="white", mec=INK, mew=0.7, zorder=5)
        left_side = net < -0.5                      # the net value sits right next to its diamond (user)
        ax.annotate(f"{net:+.0f}" if round(net) else "0", (net, i), xytext=(-4.2 if left_side else 4.2, 0),
                    textcoords="offset points", ha="right" if left_side else "left", va="center", fontsize=7,
                    fontweight="bold", color=INK, zorder=6,
                    bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))
    ax.axhline(len(ROWS) - 1.5, color="#BBBBBB", lw=0.5, ls=(0, (3, 2)))
    ax.axvline(0, color=INK, lw=0.6, zorder=2)
    ax.set_yticks(range(len(ROWS)), [t for _, t in ROWS])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(ROWS) - 0.4, -0.6)
    ax.set_xlim(-51, 54); ax.set_xticks(range(-40, 51, 10))          # v3 (2026-12-23): data -42 to +47
    ax.grid(axis="x", lw=0.5, color="#E3E3E3", zorder=0)
    ax.set_xlabel("Change in power system cost [billion USD]", labelpad=2)
    fig.text((24 + 44) / W, 3.0 / H, "(CONSTRAINED − UNCONSTRAINED)", ha="center", va="bottom", fontsize=7,
             color=INK)
    hs = [mpl.patches.Patch(color=c, lw=0) for c in COMP.values()]
    hs.append(mpl.lines.Line2D([], [], marker="D", ms=3.4, mfc="white", mec=INK, mew=0.7, ls="none"))
    fig.legend(hs, list(COMP) + ["Net change"], loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5,
               fontsize=7, frameon=False, handlelength=1.2, columnspacing=1.0, handletextpad=0.4)
    return fig


def main() -> None:
    OUT.mkdir(parents=True)
    c = pd.read_csv(RAW)
    d = table(c)
    tot = c.groupby("scenario")["bnUSD"].sum()
    assert abs(float(d.loc["Total"].sum()) - (tot["CONSTRAINED"] - tot["UNCONSTRAINED"])) < 1e-6
    fig = draw(d)
    for ext, kw in (("pdf", {"dpi": 600}), ("png", {"dpi": 300})):
        fig.savefig(OUT / f"figSI_cost_breakdown.{ext}", facecolor="white", **kw)
    plt.close(fig)
    out = d.assign(net=d.sum(axis=1)).round(3)
    with pd.ExcelWriter(OUT / "figSI_cost_breakdown_data.xlsx") as xw:
        out.reset_index(names="group").to_excel(xw, sheet_name="cost_change_bnUSD", index=False)
    cap = FIG / "figSI_cost_breakdown_caption.md"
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
        if f.is_file():
            f.unlink()
    files = sorted(p for p in OUT.iterdir() if p.is_file())
    for f in files:
        shutil.copy2(f, dst / f.name)
    (dst / "UPTODATE.md").write_text(f"# Up-to-date Supplementary Fig. (cost breakdown)\n\n- Run: `02_runs/{OUT.name}`"
                                     "\n- Files: " + ", ".join(f"`{f.name}`" for f in files) + "\n")
    print(out.to_string()); print(f"wrote {OUT}; 03_uptodate synced")


if __name__ == "__main__":
    main()
