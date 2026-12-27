#!/usr/bin/env python3
"""Supplementary Fig. 3 (v3 results, 2026-12-23): sensitivity of power system cost and 2050 storage energy capacity
to the public capital constraint and to battery and VRE (solar PV and wind) costs.

Row 1 (a-c), public capital constraint: CONSTRAINED with the national constraints set to 10, 50, 100 (= CONSTRAINED),
    150 and 200 % of the 2015-2024 mean public energy investment (runs CONSTRAINED_avg2015-2024_share<s>; moderate
    battery and VRE costs); UNCONSTRAINED as a reference line.
Row 2 (d-f), technology costs: battery cost {advanced, moderate, conservative} x VRE cost {advanced, moderate,
    conservative}, each run for CONSTRAINED and UNCONSTRAINED (runs <SCEN>_battery-<b>_VRE-<v>; moderate/moderate =
    the CONSTRAINED / UNCONSTRAINED base runs). Panel d labels the cost of the constraint (CONSTRAINED - UNCONSTRAINED).
There is no cross of constraint level x technology cost in v3.

Quantities: power system cost = PREP-SHOT objective `cost` in 2025 present value (reported / 1.25: the v3 configs
discount to 2030, see data_v3_20261223/README.md) [billion USD]; energy capacity in 2050 = install [MW] x duration
[h] / 1e3 [GWh] (PHS and battery storage groups of Figs 3-5).
Constraint in one-year amounts: finance_public_debt_max_zone.csv / 5, 10, 10 (years represented by 2030, 2040,
2050), regional sum; printed and kept in the data file, not on the axes (the x axis is the share).
Input : ../00_data/raw/results_v3/MSEA_*_v3.nc, ../00_data/raw/model_inputs_v3/*_finance_public_debt_max_zone.csv
        (hard links of 3_result/data_v3_20261223 and 1_data/input_v3_20261223). No model runs.
Output: ../02_runs/<ts>/figSI_uncertainty.{pdf,png}, _data.xlsx, provenance/; 03_uptodate mirrors the latest run.
Usage : python3 generate_figSI_uncertainty.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "FigSI_lib"))
import si_common as c  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

v3 = c.v3()
FIG = Path(__file__).resolve().parents[1]
RES = FIG / "00_data" / "raw" / "results_v3"
LIM = FIG / "00_data" / "raw" / "model_inputs_v3"
SHARES = (10, 50, 100, 150, 200)
LEVELS = ("advanced", "moderate", "conservative")
SPAN = pd.Series({2030: 5, 2040: 10, 2050: 10})        # years represented by each modeled year
W, H = 180.0, 140.0
METRICS = (("cost_bnUSD", "Power system cost\n[billion USD]", "{:,.1f}"),
           ("PHS_GWh", "PHS energy capacity\nin 2050 [GWh]", "{:,.0f}"),
           ("BESS_GWh", "Battery storage energy\ncapacity in 2050 [GWh]", "{:,.0f}"))
COL_X = (24.0, 82.0, 140.0)                            # panel left edges [mm]
PW = 38.0                                              # panel width [mm]
COL_X2 = (38.0, 88.0, 137.0)                           # row 2 panel left edges [mm] (no y labels in e, f)
PW2 = 39.0
SENS_DOT, BASE_DOT = "#9A9A9A", c.SC["CONSTRAINED"]
UNC, UNC_TXT = c.SC["UNCONSTRAINED"], c.SC_TXT["UNCONSTRAINED"]
REF = {"CONSTRAINED": (613.4, 1224, 921), "UNCONSTRAINED": (595.6, 4915, 463),
       "CONSTRAINED_avg2015-2024_share10": (620.7, 148, 1060), "CONSTRAINED_avg2015-2024_share200": (607.3, 2412, 805)}


def run_name(scen: str, share: int | None = None, battery: str = "moderate", vre: str = "moderate") -> str:
    if share not in (None, 100):
        return f"{scen}_avg2015-2024_share{share}"
    if (battery, vre) != ("moderate", "moderate"):
        return f"{scen}_battery-{battery}_VRE-{vre}"
    return scen


def metrics(name: str) -> dict[str, float]:
    """Cost (2025 PV, bn USD) and 2050 PHS / battery power [GW] and energy [GWh] capacity of one run."""
    with xr.open_dataset(RES / f"MSEA_{name}_v3.nc") as ds:
        e = c.energy_capacity(ds).sum()
        inst = ds.install.sel(year=2050).sum("zone").to_pandas()
        gw = {g: inst[[t for t in inst.index if c.group(t) == g]].sum() / 1e3 for g in ("PHS", "BESS")}
        cost = float(ds.cost) / v3.BASE_YEAR_FACTOR / 1e9
    return dict(run=name, cost_bnUSD=cost, PHS_GW=gw["PHS"], PHS_GWh=e["PHS"], BESS_GW=gw["BESS"],
                BESS_GWh=e["BESS"])


def constraint_per_year(name: str) -> pd.Series:
    """Regional public capital constraint, one-year amount per modeled year [billion USD per year]."""
    d = pd.read_csv(LIM / f"{name}_finance_public_debt_max_zone.csv")
    return d.groupby("year")["value"].sum().div(SPAN) / 1e9


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    share = []
    for s in SHARES:
        name = run_name("CONSTRAINED", s)
        lim = constraint_per_year(name)
        share.append(dict(share_pct=s, **metrics(name), **{f"constraint_{y}_bnUSD_per_yr": lim[y] for y in c.YEARS}))
    share.append(dict(share_pct=None, **metrics("UNCONSTRAINED")))
    cases = [dict(battery_cost=b, VRE_cost=v, scenario=sc, **metrics(run_name(sc, None, b, v)))
             for b in LEVELS for v in LEVELS for sc in ("CONSTRAINED", "UNCONSTRAINED")]
    return pd.DataFrame(share), pd.DataFrame(cases)


def check(share: pd.DataFrame) -> None:
    """Totals as reported for the v3 runs (2026-12-23) and constraint shares as named."""
    by = share.set_index("run")
    for run, vals in REF.items():
        got = by.loc[run, ["cost_bnUSD", "PHS_GWh", "BESS_GWh"]].to_numpy(float)
        assert abs(got[0] - vals[0]) < 0.06 and abs(got[1] - vals[1]) < 1 and abs(got[2] - vals[2]) < 1, (run, got)
    base = share[share.share_pct == 100].iloc[0]
    for r in share.dropna(subset=["share_pct"]).itertuples():
        assert abs(r.constraint_2050_bnUSD_per_yr / base.constraint_2050_bnUSD_per_yr - r.share_pct / 100) < 1e-6


# ---------------------------------------------------------------- drawing
def row_share(fig: plt.Figure, d: pd.DataFrame, y_mm: float) -> None:
    s = d.dropna(subset=["share_pct"])
    u = d[d.share_pct.isna()].iloc[0]
    for k, (key, label, fmt) in enumerate(METRICS):
        ax = c.axes_mm(fig, COL_X[k], y_mm, PW, 38)
        ax.plot(s.share_pct, s[key], color=SENS_DOT, lw=0.8, zorder=2)
        oth = s[s.share_pct != 100]
        ax.scatter(oth.share_pct, oth[key], s=14, color=SENS_DOT, edgecolors="white", linewidths=0.4, zorder=3)
        b = s[s.share_pct == 100].iloc[0]
        ax.scatter([100], [b[key]], s=30, color=BASE_DOT, edgecolors="none", zorder=4)
        ax.axhline(u[key], color=UNC, lw=0.9, ls=(0, (3, 2)), zorder=1)
        lo, hi = min(s[key].min(), u[key]), max(s[key].max(), u[key])
        pad = 0.12 * (hi - lo)
        ax.set_ylim(lo - pad, hi + 1.6 * pad)
        above = u[key] >= s[key].max()
        ax.annotate(f"UNCONSTRAINED {fmt.format(u[key])}", (215, u[key]), textcoords="offset points",
                    xytext=(0, 2.5 if above else -2.5), ha="right", va="bottom" if above else "top",
                    fontsize=c.FS - 1, color=UNC_TXT, fontweight="bold")
        for r in s.itertuples():
            v = getattr(r, key)
            ax.annotate(fmt.format(v), (r.share_pct, v), textcoords="offset points",
                        xytext=(0, -4.5 if above else 4),
                        ha="center", va="bottom" if not above else "top", fontsize=c.FS - 1.5,
                        color=BASE_DOT if r.share_pct == 100 else c.GREY,
                        fontweight="bold" if r.share_pct == 100 else "normal")
        ax.set_xlim(-5, 215)
        ax.set_xticks(SHARES, [f"{v}%" for v in SHARES])
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_ylabel(label)
        c.letter(fig, COL_X[k] - 22, y_mm + 38 + 3.5, H, "abc"[k])
    fig.text((COL_X[1] + PW / 2) / W, (y_mm - 9.5) / H,
             "Public capital constraint [% of the 2015–2024 mean public energy investment]", ha="center",
             fontsize=c.FS, fontweight="bold")


CASE_Y = {(b, v): i + 0.6 * j for j, b in enumerate(LEVELS) for i, v in
          zip(range(3 * j, 3 * j + 3), LEVELS)}           # three groups of three rows, 0.6 row gap between groups
CASE_FMT = ("{:+,.1f}", "{:+,.0f}", "{:+,.0f}")


def row_cases(fig: plt.Figure, d: pd.DataFrame, y_mm: float, h_mm: float) -> None:
    p = d.pivot_table(index=["battery_cost", "VRE_cost"], columns="scenario",
                      values=[m[0] for m in METRICS])
    for k, (key, label, fmt) in enumerate(METRICS):
        ax = c.axes_mm(fig, COL_X2[k], y_mm, PW2, h_mm)
        for (b, v), y in CASE_Y.items():
            con, unc = p.loc[(b, v), (key, "CONSTRAINED")], p.loc[(b, v), (key, "UNCONSTRAINED")]
            if (b, v) == ("moderate", "moderate"):
                ax.axhspan(y - 0.5, y + 0.5, color="#F1F1F1", lw=0, zorder=0)
            ax.plot([con, unc], [y, y], color="#C8C8C8", lw=1.0, zorder=1)
            ax.scatter([con], [y], s=22, color=BASE_DOT, edgecolors="none", zorder=3)
            ax.scatter([unc], [y], s=17, marker="D", color=UNC, edgecolors="none", zorder=3)
        lo = min(p[(key, "CONSTRAINED")].min(), p[(key, "UNCONSTRAINED")].min())
        hi = max(p[(key, "CONSTRAINED")].max(), p[(key, "UNCONSTRAINED")].max())
        span = hi - lo
        ax.set_xlim(lo - 0.06 * span, hi + 0.30 * span)
        tx = hi + 0.29 * span
        for (b, v), y in CASE_Y.items():
            diff = p.loc[(b, v), (key, "CONSTRAINED")] - p.loc[(b, v), (key, "UNCONSTRAINED")]
            ax.text(tx, y, CASE_FMT[k].format(diff).replace("-", "\u2212"), ha="right", va="center", fontsize=c.FS - 1.5, color=c.INK)
        ax.text(tx, -1.05, "CONSTRAINED\n− UNCONSTRAINED", ha="right", va="bottom", fontsize=c.FS - 2,
                color=c.INK, linespacing=1.0)
        ax.set_ylim(max(CASE_Y.values()) + 0.6, -0.6)
        ax.set_yticks(list(CASE_Y.values()), [v.capitalize() for (_, v) in CASE_Y] if k == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_xlabel(label if k == 2 else label.replace("\n", " "))
        ax.grid(axis="x", **c.GRID)
        ax.set_axisbelow(True)
        c.letter(fig, 2 if k == 0 else COL_X2[k] - 6, y_mm + h_mm + 3.5, H, "def"[k])
        if k == 0:
            for j, b in enumerate(LEVELS):
                yc = CASE_Y[(b, "moderate")]
                ax.annotate(f"{b.capitalize()}\nbattery cost", (0, yc), xycoords=("axes fraction", "data"),
                            xytext=(-46, 0), textcoords="offset points", ha="center", va="center",
                            fontsize=c.FS - 1, fontweight="bold", rotation=90, linespacing=1.0)
            ax.annotate("VRE cost", (0, -1.05), xycoords=("axes fraction", "data"), xytext=(-3, 0),
                        textcoords="offset points", ha="right", va="bottom", fontsize=c.FS - 1, fontweight="bold")



def legend(fig: plt.Figure, y_mm: float) -> None:
    ax = c.axes_mm(fig, 24, y_mm, 154, 5)
    ax.axis("off")
    ax.set_xlim(0, 154)
    ax.set_ylim(0, 1)
    items = ((6, "o", BASE_DOT, 30, "CONSTRAINED (100% of the 2015–2024 mean)"),
             (66, "o", SENS_DOT, 14, "CONSTRAINED, other constraint levels"),
             (119, "D", UNC, 17, "UNCONSTRAINED"))
    for x, m, col, s, txt in items:
        ax.scatter([x], [0.5], marker=m, s=s, color=col, edgecolors="none", clip_on=False)
        ax.text(x + 2.5, 0.5, txt, va="center", fontsize=c.FS - 0.5)


def draw(share: pd.DataFrame, cases: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(W * c.MM, H * c.MM))
    legend(fig, H - 7)
    row_share(fig, share, 84)
    row_cases(fig, cases, 12, 50)
    return fig


def main() -> None:
    run = c.Run(__file__, "figSI_uncertainty")
    share, cases = load()
    check(share)
    m = cases[(cases.battery_cost == "moderate") & (cases.VRE_cost == "moderate")].set_index("scenario")
    for sc in ("CONSTRAINED", "UNCONSTRAINED"):
        assert abs(m.loc[sc, "cost_bnUSD"] - share.set_index("run").loc[sc, "cost_bnUSD"]) < 1e-9
    run.save(draw(share, cases))
    p = cases.pivot_table(index=["battery_cost", "VRE_cost"], columns="scenario",
                          values=["cost_bnUSD", "PHS_GWh", "BESS_GWh"])
    diff = pd.DataFrame({f"{k}_CON_minus_UNC": p[(k, "CONSTRAINED")] - p[(k, "UNCONSTRAINED")]
                         for k in ("cost_bnUSD", "PHS_GWh", "BESS_GWh")}).reset_index()
    run.finish({"a-c_constraint_share": share.round(3), "d-f_cost_cases": cases.round(3),
                "d-f_constraint_effect": diff.round(3)},
               sorted(RES.glob("*.nc")) + sorted(LIM.glob("*.csv")))
    print(share.round(1).to_string())
    print(diff.round(1).to_string())


if __name__ == "__main__":
    main()
