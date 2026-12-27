#!/usr/bin/env python3
"""LCOS of PSH vs utility-scale Li-ion from NREL ATB 2025 inputs, in 2025 USD/MWh discharged.

Input : ../00_data/raw/2025_v1_Workbook_08-27-2026_NREL_ATB.xlsx
        (Summary_CAPEX, Summary_FOM, Summary_VOM; WACC, efficiency and capacity factor from the technology sheets)
Output: ../00_data/processed/nrel_atb2025_storage_lcos/ (xlsx, figures, CAPTION.md)

LCOS = (CRF(r, n) * CAPEX + FOM) / E + VOM + P_charge / RTE
  CAPEX [USD/kW], FOM [USD/kW-yr], VOM [USD/MWh]: ATB "Without Tax Credits", 2023 USD -> 2025 USD (CPI-U 1.056583)
  E [MWh/kW-yr] = duration_h * 365 / 1000: one full cycle per day (ATB battery capacity factor = duration/24)
  r : ATB real WACC (PSH sheet, 3.255%), applied to both technologies (battery nominal debt/equity rates are identical)
  n : PSH 30 yr (ATB capital recovery period); Li-ion 15 yr (ATB technical life); no degradation or replacement
  RTE: ATB (PSH 0.80, Li-ion 0.85); P_charge = 0 USD/MWh, so RTE does not change LCOS
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import openpyxl
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import process_atb_storage_capex as cap  # noqa: E402  (shared loader, CPI factor, colours)

FIG = Path(__file__).resolve().parents[1]
OUT = FIG / "00_data" / "processed" / "nrel_atb2025_storage_lcos"
YEARS = (2025, 2035, 2050)
CYCLES_PER_DAY = 1.0
P_CHARGE = 0.0                      # USD/MWh
LIFE = {"PSH, two new reservoirs": 30, "PSH, one new reservoir": 30, "Li-ion battery": 15}
SHEET = {"PSH, two new reservoirs": "Pumped Storage Hydropower", "PSH, one new reservoir": "PSH One New Res",
         "Li-ion battery": "Utility-Scale Battery - Expand"}
GROUP_COLORS = {"PSH, two new reservoirs": cap.PHS, "PSH, one new reservoir": cap.PHS_LIGHT, "Li-ion battery": cap.BESS}
YEAR_ALPHA = {2025: 1.0, 2035: 0.6, 2050: 0.3}


def crf(r: float, n: int) -> float:
    return r * (1 + r) ** n / ((1 + r) ** n - 1)


def _first_value(ws, label: str, must: str = "Moderate") -> float:
    """First numeric value on the first row whose first cell is `label` and that contains `must`."""
    for row in ws.iter_rows(values_only=True):
        cells = [c for c in row if c is not None]
        if cells and cells[0] == label and (must in cells or must == ""):
            return float(next(c for c in cells[1:] if isinstance(c, (int, float))))
    raise KeyError(f"{label} not found in {ws.title}")


def atb_parameters() -> dict[str, dict[str, float]]:
    """Read ATB's own WACC, CRF, round-trip efficiency and battery capacity factor; check consistency."""
    wb = openpyxl.load_workbook(cap.ATB, read_only=True, data_only=True)
    psh = wb[SHEET["PSH, two new reservoirs"]]
    r = _first_value(psh, "WACC Real")
    crf_atb = _first_value(psh, "Capital Recovery Factor (CRF) Real")
    assert abs(crf(r, 30) - crf_atb) < 1e-9, "CRF does not reproduce ATB's PSH value"
    rte = {g: _first_value(wb[s], "Round-Trip Efficiency", must="Advanced") for g, s in SHEET.items()}
    cf_2h = _first_value(wb[SHEET["Li-ion battery"]], "Capacity Factor (%)", must="Advanced")
    assert abs(cf_2h * 24 / 2 - CYCLES_PER_DAY) < 1e-9, "ATB battery CF does not imply one cycle per day"
    wb.close()
    return {"wacc_real": {"all": r}, "crf_psh_atb": {"all": crf_atb}, "rte": rte, "cf_battery_2h": {"all": cf_2h}}


def inputs() -> pd.DataFrame:
    keys = ["group", "Technology", "TechDetail", "CostCase", "cost_year", "duration_h"]
    parts = [cap.load(s, m)[keys + ["usd2025_per_kW"]].rename(columns={"usd2025_per_kW": c})
             for s, m, c in (("Summary_CAPEX", "CAPEX", "capex"), ("Summary_FOM", "FOM", "fom"),
                             ("Summary_VOM", "VOM", "vom"))]
    return parts[0].merge(parts[1], on=keys).merge(parts[2], on=keys)   # load() applies the CPI factor


def lcos(df: pd.DataFrame, r: float, rte: dict[str, float]) -> pd.DataFrame:
    d = df.copy()
    d["crf"] = [crf(r, LIFE[g]) for g in d.group]
    d["mwh_per_kw_yr"] = d.duration_h * 365 * CYCLES_PER_DAY / 1000
    d["lcos_capital"] = d.crf * d.capex / d.mwh_per_kw_yr
    d["lcos_fom"] = d.fom / d.mwh_per_kw_yr
    d["lcos_vom"] = d.vom
    d["lcos_charging"] = P_CHARGE / d.group.map(rte)
    d["lcos"] = d[["lcos_capital", "lcos_fom", "lcos_vom", "lcos_charging"]].sum(axis=1)
    d["discount_rate"] = r
    return d


def save(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300, bbox_inches="tight", transparent=False, facecolor="white")
    plt.close(fig)


def style(ax: plt.Axes) -> None:
    ax.set_ylabel("LCOS (2025 USD/MWh discharged)"); ax.set_ylim(0, None)
    ax.grid(axis="y", lw=0.3, color="#DDDDDD"); ax.set_axisbelow(True)


def fig_box(d: pd.DataFrame) -> None:
    """Moderate case: one box per technology group and year; points = PSH classes or Li-ion durations."""
    d = d[d.CostCase == "Moderate"]
    fig, ax = plt.subplots(figsize=(120 / 25.4, 62 / 25.4))
    xt, xl = [], []
    for gi, (grp, col) in enumerate(GROUP_COLORS.items()):
        for yi, yr in enumerate(YEARS):
            x = gi * 4 + yi
            v = d[(d.group == grp) & (d.cost_year == yr)].lcos.values
            c = mpl.colors.to_rgba(col, YEAR_ALPHA[yr])
            ax.boxplot(v, positions=[x], widths=0.6, patch_artist=True, showfliers=False,
                       boxprops=dict(facecolor=mpl.colors.to_rgba(col, 0.25 * YEAR_ALPHA[yr]), edgecolor=c, lw=0.8),
                       medianprops=dict(color=c, lw=1.2), whiskerprops=dict(color=c, lw=0.8), capprops=dict(color=c, lw=0.8))
            ax.scatter([x] * len(v), v, s=5, color=c, zorder=3, lw=0)
            xt.append(x); xl.append(str(yr))
        unit = "2–10 h" if "battery" in grp else f"{d[d.group == grp].TechDetail.nunique()} classes, 10 h"
        ax.text(gi * 4 + 1, -0.13, f"{grp}\n({unit})", transform=ax.get_xaxis_transform(), ha="center", va="top")
    ax.set_xticks(xt, xl, fontsize=6); style(ax)
    save(fig, "fig_box_lcos_moderate_2025_2035_2050")


def fig_duration(d: pd.DataFrame) -> None:
    """Li-ion LCOS vs duration (Moderate line, Advanced–Conservative band) with PSH at 10 h, three years."""
    fig, ax = plt.subplots(figsize=(89 / 25.4, 62 / 25.4))
    for yr in YEARS:
        a = YEAR_ALPHA[yr]
        b = d[(d.group == "Li-ion battery") & (d.cost_year == yr)].pivot_table(index="duration_h", columns="CostCase", values="lcos")
        ax.fill_between(b.index, b.Advanced, b.Conservative, color=cap.BESS, alpha=0.12 * a, lw=0)
        ax.plot(b.index, b.Moderate, color=cap.BESS, alpha=a, marker="o", ms=2.5, lw=1, label=f"Li-ion {yr}")
    for grp, x in (("PSH, two new reservoirs", 10.45), ("PSH, one new reservoir", 10.85)):   # PSH flat over time
        v = d[(d.group == grp) & (d.CostCase == "Moderate") & (d.cost_year == YEARS[0])].lcos
        ax.errorbar(x, v.median(), yerr=[[v.median() - v.min()], [v.max() - v.median()]], fmt="s",
                    color=GROUP_COLORS[grp], ms=3, capsize=1.5, lw=0.8, label=f"{grp} (all years)")
    ax.set_xlabel("Storage duration (h)"); ax.set_xticks([2, 4, 6, 8, 10]); ax.set_xlim(1.5, 11.3); style(ax)
    ax.legend(fontsize=5.5, loc="upper right")
    save(fig, "fig_duration_lcos_2025_2035_2050")


def fig_trajectory(d: pd.DataFrame) -> None:
    d = d[(d.CostCase == "Moderate") & d.cost_year.between(2023, 2050)]
    fig, ax = plt.subplots(figsize=(89 / 25.4, 62 / 25.4))
    for grp in ("PSH, two new reservoirs", "PSH, one new reservoir"):
        g = d[d.group == grp].groupby("cost_year").lcos; col = GROUP_COLORS[grp]
        ax.fill_between(g.min().index, g.min(), g.max(), facecolor=mpl.colors.to_rgba(col, 0.18), edgecolor="none")
        ax.plot(g.median().index, g.median(), color=col, lw=1.2, label=f"{grp} (median; band = class range)")
    for h, ls in ((4, "-"), (10, "--")):
        b = d[(d.group == "Li-ion battery") & (d.duration_h == h)].sort_values("cost_year")
        ax.plot(b.cost_year, b.lcos, color=cap.BESS, ls=ls, lw=1.2, label=f"Li-ion, {h} h")
    for yr in YEARS:
        ax.axvline(yr, color="#999999", lw=0.4, ls=":")
    ax.set_xlabel("Year online"); style(ax); ax.set_ylim(0, 200)
    ax.legend(fontsize=5.5, loc="upper right")
    save(fig, "fig_trajectory_lcos_moderate_2025USD_per_MWh")


def fig_components(d: pd.DataFrame) -> None:
    """Stacked LCOS components, Moderate: Li-ion 4 h / 10 h vs PSH (class closest to the median), three years."""
    d = d[d.CostCase == "Moderate"]
    comps = [("lcos_capital", "Capital", "#4D4D4D"), ("lcos_fom", "Fixed O&M", "#9A9A9A"), ("lcos_vom", "Variable O&M", "#D0D0D0")]
    techs = [("Li-ion 4 h", lambda x: x[(x.group == "Li-ion battery") & (x.duration_h == 4)]),
             ("Li-ion 10 h", lambda x: x[(x.group == "Li-ion battery") & (x.duration_h == 10)]),
             ("PSH 10 h, two res.", lambda x: x[x.group == "PSH, two new reservoirs"]),
             ("PSH 10 h, one res.", lambda x: x[x.group == "PSH, one new reservoir"])]
    fig, ax = plt.subplots(figsize=(120 / 25.4, 62 / 25.4))
    xt, xl = [], []
    for ti, (lab, sel) in enumerate(techs):
        for yi, yr in enumerate(YEARS):
            g = sel(d[d.cost_year == yr]); r = g.iloc[[(g.lcos - g.lcos.median()).abs().argmin()]]
            x = ti * 4 + yi; bottom = 0.0
            for c, name, col in comps:
                v = float(r[c].iloc[0]); ax.bar(x, v, 0.75, bottom=bottom, color=col, label=name if x == 0 else None)
                bottom += v
            ax.text(x, bottom + 2, f"{bottom:.0f}", ha="center", va="bottom", fontsize=5.5)
            xt.append(x); xl.append(str(yr))
        ax.text(ti * 4 + 1, -0.12, lab, transform=ax.get_xaxis_transform(), ha="center", va="top")
    ax.set_xticks(xt, xl, fontsize=5.5); style(ax); ax.legend(fontsize=5.5, loc="upper right")
    save(fig, "fig_components_lcos_moderate_2025_2035_2050")


def summary(d: pd.DataFrame) -> pd.DataFrame:
    return (d[d.cost_year.isin(YEARS)].groupby(["cost_year", "group", "CostCase"]).lcos
            .describe(percentiles=[.5])[["count", "min", "50%", "max"]].round(0).reset_index())


def readme(p: dict) -> pd.DataFrame:
    r = p["wacc_real"]["all"]
    rows = [("formula", "LCOS = (CRF*CAPEX + FOM)/E + VOM + P_charge/RTE; E = duration*365*cycles_per_day/1000 (MWh/kW-yr)"),
            ("inputs", "NREL ATB 2025 v1: Summary_CAPEX, Summary_FOM, Summary_VOM (Without Tax Credits)"),
            ("dollar year", f"2023 USD -> 2025 USD with CPI-U factor {cap.INFL:.6f}"),
            ("discount rate", f"real {r:.5f} = ATB real WACC (PSH sheet); applied to Li-ion too (ATB battery nominal debt 6.5%/equity 8.5% are identical to PSH)"),
            ("CRF check", f"CRF({r:.5f}, 30 yr) = {crf(r, 30):.6f} = ATB PSH CRF real {p['crf_psh_atb']['all']:.6f}"),
            ("cycles", f"{CYCLES_PER_DAY:g} full cycle per day, 365 d/yr (ATB battery CF {p['cf_battery_2h']['all']:.4f} for 2 h = 2/24)"),
            ("life", "PSH 30 yr (ATB capital recovery period); Li-ion 15 yr (ATB technical life); no degradation, augmentation or replacement"),
            ("round-trip efficiency", ", ".join(f"{g} {v:.2f}" for g, v in p["rte"].items()) + " (ATB); no effect because P_charge = 0"),
            ("charging price", f"{P_CHARGE:g} USD/MWh"),
            ("years", ", ".join(map(str, YEARS)) + " (year online)")]
    return pd.DataFrame(rows, columns=["item", "value"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("fig_*"):          # figure set changed (new years, no charging): drop superseded files
        old.unlink()
    p = atb_parameters()
    d = lcos(inputs(), p["wacc_real"]["all"], p["rte"])
    cols = ["group", "TechDetail", "CostCase", "cost_year", "duration_h", "capex", "fom", "vom", "crf",
            "lcos_capital", "lcos_fom", "lcos_vom", "lcos_charging", "lcos", "discount_rate"]
    rnd = {c: 2 for c in cols if c not in ("discount_rate", "crf")}
    with pd.ExcelWriter(OUT / "atb2025_storage_lcos.xlsx") as w:
        readme(p).to_excel(w, sheet_name="README", index=False)
        summary(d).to_excel(w, sheet_name="summary_2025_2035_2050", index=False)
        d[d.cost_year.isin(YEARS)][cols].round(rnd).to_excel(w, sheet_name="detail_2025_2035_2050", index=False)
        d[cols].round(rnd).to_excel(w, sheet_name="all_years_long", index=False)
    fig_box(d); fig_duration(d); fig_trajectory(d); fig_components(d)
    print(readme(p).to_string(index=False))
    print(summary(d).to_string(index=False))


if __name__ == "__main__":
    main()
