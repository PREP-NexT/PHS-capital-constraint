#!/usr/bin/env python3
"""Supplementary Fig. 4 (v3 results, 2026-12-23): 2050 PHS energy capacity by country against the public capital
constraint, moderate battery and VRE costs.

Runs: CONSTRAINED with the national constraints at 10, 50, 100 (= CONSTRAINED), 150 and 200 % of the 2015-2024 mean
public energy investment (CONSTRAINED_avg2015-2024_share<s>), and UNCONSTRAINED (drawn past an axis break).
x: one-year public capital constraint for PHS in 2050 of each country [billion USD per year] (MSEA: sum of the
countries) = finance_public_debt_max_zone.csv (2050 row, summed over 2041-2050) / 10. The share scales the
constraint of every modeled year (2030, 2040, 2050) by the same factor, so the 2050 value stands for the level of the
whole path; an absolute one-year amount per country is shown (author rule: one-year amounts only) because it tells
how small the national constraints are; each dot is labelled with its share.
y: install [MW] x duration [h] / 1e3 of the PHS technologies in 2050 [GWh].
Input : ../00_data/raw/results_v3/MSEA_*_v3.nc, ../00_data/raw/model_inputs_v3/*_finance_public_debt_max_zone.csv
        (hard links of 3_result/data_v3_20261223 and 1_data/input_v3_20261223). No model runs.
Output: ../02_runs/<ts>/figSI_country_capacity.{pdf,png}, _data.xlsx, provenance/; 03_uptodate mirrors it.
Usage : python3 generate_figSI_country_capacity.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "FigSI_lib"))
import si_common as c  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import xarray as xr  # noqa: E402

FIG = Path(__file__).resolve().parents[1]
RES = FIG / "00_data" / "raw" / "results_v3"
LIM = FIG / "00_data" / "raw" / "model_inputs_v3"
SHARES = (10, 50, 100, 150, 200)
SPAN_2050 = 10                          # the 2050 modeled year represents 2041-2050
MSEA = "Mainland Southeast Asia"
ROWS = [MSEA] + c.COUNTRIES
W, H = 183.0, 96.0
UNC_GAP, UNC_POS = 0.10, 0.40          # break and UNCONSTRAINED position, as fractions of the 200 % constraint
UNC_COL, UNC_TXT = c.SC["UNCONSTRAINED"], c.SC_TXT["UNCONSTRAINED"]
SENS_DOT, BASE_DOT, SENS_TXT = "#C8C8C8", c.SC["CONSTRAINED"], "#8C8C8C"
FS_L = c.FS - 1.5
REF_MSEA = {10: 148, 50: 632, 100: 1224, 150: 1824, 200: 2412, "UNCONSTRAINED": 4915}


def run_name(share: int) -> str:
    return "CONSTRAINED" if share == 100 else f"CONSTRAINED_avg2015-2024_share{share}"


def phs_gwh(name: str) -> pd.Series:
    """2050 PHS energy capacity [GWh] by country and the MSEA sum."""
    with xr.open_dataset(RES / f"MSEA_{name}_v3.nc") as ds:
        e = c.energy_capacity(ds)["PHS"].reindex(c.COUNTRIES, fill_value=0.0)
    e[MSEA] = e.sum()
    return e


def constraint_2050(name: str) -> pd.Series:
    """One-year public capital constraint in 2050 [billion USD per year] by country and the MSEA sum."""
    d = pd.read_csv(LIM / f"{name}_finance_public_debt_max_zone.csv")
    s = d[d.year == 2050].set_index("zone")["value"].reindex(c.COUNTRIES) / SPAN_2050 / 1e9
    s[MSEA] = s.sum()
    return s


def load() -> pd.DataFrame:
    rows = []
    for sh in SHARES:
        e, cap = phs_gwh(run_name(sh)), constraint_2050(run_name(sh))
        rows += [dict(scenario=run_name(sh), share_pct=sh, zone=z, constraint_2050_bnUSD_per_yr=cap[z],
                      PHS_GWh=e[z]) for z in ROWS]
    e = phs_gwh("UNCONSTRAINED")
    rows += [dict(scenario="UNCONSTRAINED", share_pct=None, zone=z, constraint_2050_bnUSD_per_yr=None,
                  PHS_GWh=e[z]) for z in ROWS]
    return pd.DataFrame(rows)


def check(d: pd.DataFrame) -> None:
    m = d[d.zone == MSEA]
    for k, v in REF_MSEA.items():
        got = m[m.scenario == "UNCONSTRAINED"] if k == "UNCONSTRAINED" else m[m.share_pct == k]
        assert abs(float(got.PHS_GWh.iloc[0]) - v) < 1, (k, got)
    base = d[d.share_pct == 100].set_index("zone").constraint_2050_bnUSD_per_yr
    for sh in SHARES:
        ratio = d[d.share_pct == sh].set_index("zone").constraint_2050_bnUSD_per_yr / base
        assert (ratio - sh / 100).abs().max() < 1e-6, sh


# ---------------------------------------------------------------- drawing
def label_dots(ax: plt.Axes, s: pd.DataFrame, xu: float, p_u: float, flat: bool) -> None:
    """Share beside each grey dot; scenario name and GWh above the CONSTRAINED dot (below it where PHS falls as the
    constraint rises, Laos) and around the UNCONSTRAINED diamond (above where it sits on the axis)."""
    off = lambda dx, dy: dict(textcoords="offset points", xytext=(dx, dy))
    ytop = ax.get_ylim()[1]
    b = s[s.share_pct == 100].iloc[0]
    unc_low = p_u < 0.08 * ytop
    dips = bool((s[s.share_pct < 100].PHS_GWh > b.PHS_GWh).any())   # Laos: PHS falls as the constraint rises
    for r in s[s.share_pct != 100].itertuples():
        xy, txt = (r.constraint_2050_bnUSD_per_yr, r.PHS_GWh), f"{r.share_pct:.0f}%"
        kw = dict(fontsize=FS_L, color=SENS_TXT)
        if flat:                                         # no PHS: stagger 10 % and 50 % above the axis
            dx, ha = {10: (2, "left"), 50: (2, "right")}.get(r.share_pct, (0, "center"))
            ax.annotate(txt, xy, **off(dx, 4 + (FS_L * 1.2 if r.share_pct == 50 else 0)), ha=ha, va="bottom", **kw)
        elif r.share_pct == 10 or (dips and r.share_pct == 50) or (unc_low and r.share_pct == 200):
            ax.annotate(txt, xy, **off(1 if r.share_pct == 10 else 0, 4), ha="left" if r.share_pct == 10 else
                        "center", va="bottom", **kw)
        else:
            ax.annotate(txt, xy, **off(3, -1), ha="left", va="top", **kw)
    for x, y, name, col in ((b.constraint_2050_bnUSD_per_yr, b.PHS_GWh, "CONSTRAINED", BASE_DOT),
                            (xu, p_u, "UNCONSTRAINED", UNC_TXT)):
        below = name == "CONSTRAINED" and dips and not flat
        if below:                                        # name and value below the dot
            ax.annotate(name, (x, y), **off(0, -5), ha="center", va="top", fontsize=FS_L, fontweight="bold",
                        color=col)
            ax.annotate(f"{y:,.0f} GWh", (x, y), **off(0, -5 - FS_L * 1.2), ha="center", va="top", fontsize=FS_L,
                        color=col)
        elif name == "CONSTRAINED" or flat or y < 0.08 * ytop:   # name and value above the marker
            ax.annotate(f"{y:,.0f} GWh", (x, y), **off(0, 5), ha="center", va="bottom", fontsize=FS_L, color=col)
            ax.annotate(name, (x, y), **off(0, 5 + FS_L * 1.2), ha="center", va="bottom", fontsize=FS_L,
                        fontweight="bold", color=col)
        else:
            ax.annotate(name, (x, y), **off(0, 5), ha="center", va="bottom", fontsize=FS_L, fontweight="bold",
                        color=col)
            ax.annotate(f"{y:,.0f} GWh", (x, y), **off(0, -5), ha="center", va="top", fontsize=FS_L, color=col)


def break_marks(ax: plt.Axes, xb0: float, xb1: float) -> None:
    x0, x1 = ax.get_xlim()
    u = lambda v: (v - x0) / (x1 - x0)
    ax.plot([u(xb0), u(xb1)], [0, 0], transform=ax.transAxes, color="white", lw=2.2, clip_on=False, zorder=10)
    for xb in (u(xb0), u(xb1)):
        ax.plot([xb - 0.012, xb + 0.012], [-0.03, 0.03], transform=ax.transAxes, color=c.INK, lw=0.7,
                clip_on=False, zorder=11)


def panel(ax: plt.Axes, d: pd.DataFrame, z: str) -> None:
    s = d[(d.zone == z) & d.share_pct.notna()]
    xmax = float(s.constraint_2050_bnUSD_per_yr.max())
    xu = xmax * (1 + UNC_POS)
    oth = s[s.share_pct != 100]
    ax.scatter(oth.constraint_2050_bnUSD_per_yr, oth.PHS_GWh, s=12, color=SENS_DOT, edgecolors="white",
               linewidths=0.4, zorder=4)
    b = s[s.share_pct == 100]
    ax.scatter(b.constraint_2050_bnUSD_per_yr, b.PHS_GWh, s=31, color=BASE_DOT, edgecolors="none", zorder=5)
    p_u = float(d[(d.zone == z) & (d.scenario == "UNCONSTRAINED")].PHS_GWh.iloc[0])
    ax.scatter(xu, p_u, marker="D", s=22, color=UNC_COL, edgecolors="none", zorder=4)
    top = max(s.PHS_GWh.max(), p_u)
    flat = top < 1
    ax.set_ylim(0, top * 1.5 if not flat else 100)
    ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
    ax.set_xlim(0, xu + xmax * 0.14)
    label_dots(ax, s, xu, p_u, flat)
    reach = xmax * (1 + UNC_GAP / 2)
    step = next(v for v in (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2) if reach / v <= 4.5)
    ticks = [t * step for t in range(int(reach / step) + 1)]
    ax.set_xticks(ticks + [xu], [f"{t:g}" for t in ticks] + ["Unconstrained"])
    ax.get_xticklabels()[-1].set_fontsize(c.FS - 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("Mainland Southeast Asia (MSEA)" if z == MSEA else z, fontsize=c.FS_HEAD, fontweight="bold", pad=3)
    break_marks(ax, xmax * (1 + UNC_GAP * 0.6), xmax * (1 + UNC_GAP * 1.3))


def draw(d: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(W * c.MM, H * c.MM))
    for j, z in enumerate(ROWS):
        col, row = j % 3, j // 3
        ax = c.axes_mm(fig, 17 + col * 58, 58 - row * 44, 44, 30)
        panel(ax, d, z)
        if col == 0:
            ax.set_ylabel("PHS energy capacity\nin 2050 [GWh]")
    fig.text(0.5, 3.0 / H, "Public capital constraint for PHS in 2050 [billion USD per year]", ha="center",
             fontsize=c.FS, fontweight="bold")
    return fig


def main() -> None:
    run = c.Run(__file__, "figSI_country_capacity")
    d = load()
    check(d)
    run.save(draw(d))
    run.finish({"PHS_GWh_2050": d.round(4)}, sorted(RES.glob("*.nc")) + sorted(LIM.glob("*.csv")))
    print(d.pivot_table(index="zone", columns="scenario", values="PHS_GWh").reindex(ROWS).round(0).to_string())
    print(d.pivot_table(index="zone", columns="share_pct", values="constraint_2050_bnUSD_per_yr").reindex(ROWS)
          .round(3).to_string())


if __name__ == "__main__":
    main()
