#!/usr/bin/env python3
"""NREL ATB 2025 (v1): capital cost of PSH vs utility-scale Li-ion battery, in 2025 USD/kWh.

Input : ../00_data/raw/2025_v1_Workbook_08-27-2026_NREL_ATB.xlsx  (sheets Summary_CAPEX, Summary_OCC; 2023 USD/kW)
Steps : 1. keep PSH (two new reservoirs, 15 national classes), PSH one new reservoir (5 classes),
           utility-scale battery 2/4/6/8/10 h; cost cases Advanced/Moderate/Conservative; no tax credits.
        2. USD/kW -> USD/kWh: divide by duration (PSH: 10 h for all classes, per ATB PSH sheet row 17;
           battery: 2–10 h from TechDetail).
        3. 2023 USD -> 2025 USD with US CPI-U annual averages (BLS series CUUR0000SA0, M13):
           2023 = 304.702, 2025 = 321.943 -> factor 1.056583.
Outputs: ../00_data/processed/nrel_atb2025_storage_capex/ (atb2025_storage_capex.xlsx, figures fig_*.{png,pdf,svg}).
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG = Path(__file__).resolve().parents[1]
ATB = FIG / "00_data" / "raw" / "2025_v1_Workbook_08-27-2026_NREL_ATB.xlsx"
HERE = FIG / "00_data" / "processed" / "nrel_atb2025_storage_capex"   # output folder
CPI_2023, CPI_2025 = 304.702, 321.943            # BLS CPI-U, U.S. city average, annual averages
INFL = CPI_2025 / CPI_2023
PSH_HOURS = 10.0
COST_YEAR = 2025
CASES = ["Advanced", "Moderate", "Conservative"]
GROUPS = {"Pumped Storage Hydropower": "PSH, two new reservoirs",
          "Pumped Storage Hydropower One New Res": "PSH, one new reservoir",
          "Utility-Scale Battery Storage": "Li-ion battery"}
PHS, PHS_LIGHT, BESS = "#2166AC", "#7FB2DC", "#DC2626"
CASE_COLOR = {"Advanced": "#4D4D4D", "Moderate": "#8C8C8C", "Conservative": "#C7C7C7"}

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "font.size": 7, "svg.fonttype": "none", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "legend.frameon": False})


def load(sheet: str, metric: str) -> pd.DataFrame:
    d = pd.read_excel(ATB, sheet_name=sheet)
    d = d[d.Technology.isin(GROUPS) & (d.FinancialCase == "Without Tax Credits")]
    years = [c for c in d.columns if isinstance(c, int)]
    long = d.melt(id_vars=["Technology", "TechDetail", "CostCase"], value_vars=years,
                  var_name="cost_year", value_name="usd2023_per_kW").dropna()
    long["group"] = long.Technology.map(GROUPS)
    hrs = long.TechDetail.str.extract(r"(\d+)Hr", expand=False).astype(float)
    long["duration_h"] = np.where(long.Technology.str.startswith("Pumped"), PSH_HOURS, hrs)
    long["usd2023_per_kWh"] = long.usd2023_per_kW / long.duration_h
    long["usd2025_per_kW"] = long.usd2023_per_kW * INFL
    long["usd2025_per_kWh"] = long.usd2023_per_kWh * INFL
    long["metric"] = metric
    return long


def summary(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df.cost_year == COST_YEAR]
    return (d.groupby(["metric", "group", "CostCase"]).usd2025_per_kWh
             .describe(percentiles=[.25, .5, .75])[["count", "min", "25%", "50%", "75%", "max"]]
             .round(1).reset_index())


def save(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf", "svg"):
        fig.savefig(HERE / f"{stem}.{ext}", dpi=300, bbox_inches="tight",
                    transparent=False, facecolor="white")   # override global savefig.transparent
    plt.close(fig)


def fig_box(capex: pd.DataFrame) -> None:
    """Box per technology group and cost case, cost year 2025, CAPEX 2025 USD/kWh, points overlaid."""
    d = capex[capex.cost_year == COST_YEAR]
    fig, ax = plt.subplots(figsize=(120 / 25.4, 62 / 25.4))
    rng = np.random.default_rng(0)
    xt, xl = [], []
    for gi, (grp, col) in enumerate(zip(GROUPS.values(), [PHS, PHS_LIGHT, BESS])):
        for ci, case in enumerate(CASES):
            x = gi * 4 + ci
            v = d[(d.group == grp) & (d.CostCase == case)].usd2025_per_kWh.values
            ax.boxplot(v, positions=[x], widths=0.6, patch_artist=True, showfliers=False,
                       boxprops=dict(facecolor=mpl.colors.to_rgba(col, 0.3), edgecolor=col, lw=0.8),
                       medianprops=dict(color=col, lw=1.2), whiskerprops=dict(color=col, lw=0.8),
                       capprops=dict(color=col, lw=0.8))
            ax.scatter(x + rng.uniform(-0.15, 0.15, len(v)), v, s=6, color=col, zorder=3, lw=0)
            xt.append(x); xl.append(case[:3] + ".")
        n = d[(d.group == grp)].TechDetail.nunique()
        unit = "durations 2–10 h" if "battery" in grp else f"{n} classes, 10 h"
        ax.text(gi * 4 + 1, -0.13, f"{grp}\n({unit})", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7)
    ax.set_xticks(xt, xl, fontsize=6)
    ax.set_ylabel(f"Capital cost, {COST_YEAR} online (2025 USD/kWh)")
    ax.set_ylim(0, None); ax.grid(axis="y", lw=0.3, color="#DDDDDD"); ax.set_axisbelow(True)
    save(fig, "fig_box_capex_2025USD_per_kWh")


def fig_duration(capex: pd.DataFrame) -> None:
    """USD/kWh vs duration: battery curve per case; PSH range of classes at 10 h."""
    d = capex[capex.cost_year == COST_YEAR]
    fig, ax = plt.subplots(figsize=(89 / 25.4, 62 / 25.4))
    for case, ls in zip(CASES, ["-", "--", ":"]):
        b = d[(d.group == "Li-ion battery") & (d.CostCase == case)].sort_values("duration_h")
        ax.plot(b.duration_h, b.usd2025_per_kWh, ls=ls, color=BESS, marker="o", ms=2.5, lw=1, label=f"Li-ion, {case}")
    for grp, col, dx in (("PSH, two new reservoirs", PHS, -0.25), ("PSH, one new reservoir", PHS_LIGHT, 0.25)):
        v = d[(d.group == grp) & (d.CostCase == "Moderate")].usd2025_per_kWh
        ax.errorbar(PSH_HOURS + dx, v.median(), yerr=[[v.median() - v.min()], [v.max() - v.median()]],
                    fmt="s", color=col, ms=3.5, capsize=2, lw=1, label=f"{grp} (Moderate; median, class range)")
    ax.set_xlabel("Storage duration (h)"); ax.set_ylabel("Capital cost (2025 USD/kWh)")
    ax.set_xticks([2, 4, 6, 8, 10]); ax.set_ylim(0, None)
    ax.grid(axis="y", lw=0.3, color="#DDDDDD"); ax.set_axisbelow(True)
    ax.legend(fontsize=5.5, loc="lower left")
    save(fig, "fig_duration_capex_2025USD_per_kWh")


def fig_trajectory(capex: pd.DataFrame) -> None:
    """Moderate case, cost year 2023–2050: battery 4 h and 10 h vs PSH class range (median line + band)."""
    d = capex[(capex.CostCase == "Moderate") & capex.cost_year.between(2023, 2050)]
    fig, ax = plt.subplots(figsize=(89 / 25.4, 62 / 25.4))
    for grp, col in (("PSH, two new reservoirs", PHS), ("PSH, one new reservoir", PHS_LIGHT)):
        g = d[d.group == grp].groupby("cost_year").usd2025_per_kWh
        ax.fill_between(g.min().index, g.min(), g.max(), facecolor=mpl.colors.to_rgba(col, 0.18), edgecolor="none")
        ax.plot(g.median().index, g.median(), color=col, lw=1.2, label=f"{grp} (median; band = class range)")
    for h, ls in ((4, "-"), (10, "--")):
        b = d[(d.group == "Li-ion battery") & (d.duration_h == h)].sort_values("cost_year")
        ax.plot(b.cost_year, b.usd2025_per_kWh, color=BESS, ls=ls, lw=1.2, label=f"Li-ion, {h} h")
    ax.set_xlabel("Year online"); ax.set_ylabel("Capital cost (2025 USD/kWh)"); ax.set_ylim(0, None)
    ax.grid(axis="y", lw=0.3, color="#DDDDDD"); ax.set_axisbelow(True)
    ax.legend(fontsize=5.5, loc="lower left")
    save(fig, "fig_trajectory_capex_moderate_2025USD_per_kWh")


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    capex, occ = load("Summary_CAPEX", "CAPEX"), load("Summary_OCC", "OCC")
    cols = ["metric", "group", "Technology", "TechDetail", "CostCase", "cost_year", "duration_h",
            "usd2023_per_kW", "usd2023_per_kWh", "usd2025_per_kW", "usd2025_per_kWh"]
    allm = pd.concat([capex, occ])[cols]
    summ = summary(allm)
    notes = pd.DataFrame({"item": ["source", "dollar year in ATB", "inflation", "PSH duration",
                                   "battery duration", "CAPEX vs OCC", "cost year"],
                          "value": [ATB.name + " (NREL ATB 2025 v1, sheets Summary_CAPEX / Summary_OCC)",
                                    "2023 USD (ATB technology sheets: 'All values are given in 2023 U.S. dollars')",
                                    f"BLS CPI-U U.S. city average, annual avg: 2023 = {CPI_2023}, 2025 = {CPI_2025}; factor {INFL:.6f}",
                                    "10 h for all PSH classes (ATB PSH sheet: 'All resource is defined as having a 10-hour storage duration')",
                                    "2, 4, 6, 8, 10 h (utility-scale Li-ion; total cost = energy cost x h + power cost)",
                                    "CAPEX = ConFinFactor x (OCC x CapRegMult + GCC); OCC excludes construction financing",
                                    "column year = year the system comes online; figures use 2025 unless stated"]})
    with pd.ExcelWriter(HERE / "atb2025_storage_capex.xlsx") as w:
        notes.to_excel(w, sheet_name="README", index=False)
        summ.to_excel(w, sheet_name=f"summary_{COST_YEAR}", index=False)
        allm[allm.cost_year == COST_YEAR].sort_values(["metric", "group", "CostCase", "duration_h", "TechDetail"]) \
            .round(2).to_excel(w, sheet_name=f"detail_{COST_YEAR}", index=False)
        allm.round(2).to_excel(w, sheet_name="all_years_long", index=False)
    fig_box(capex); fig_duration(capex); fig_trajectory(capex)
    print(summ[summ.metric == "CAPEX"].to_string(index=False))


if __name__ == "__main__":
    main()
