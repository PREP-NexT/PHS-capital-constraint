#!/usr/bin/env python3
"""Supplementary Figure (weather years, since 2026-12-24 numbered after the Fig. 3a citation): the seasonal solar PV
and wind pattern of Fig. 3a in every weather year 2004-2024.

User 2026-12-24: the figure supports that the low VRE output of the wet season is normal in MSEA, so it shows the
Fig. 3a pattern only (the former sensitivity panels are in 99_legacy/generate_figSI_weather_years_20261224_before_
fig3a_pattern.py; their numbers stay in Supplementary Note 3).

Method = Fig. 3a (Fig3_Impact/01_script/prepare_fig3_data.weighted_cf and variant_fig3_split.norm): hourly 2050
availability (tech_max_gen_profile) of solar PV and of wind (onshore, fixed-bottom and floating offshore), weighted by
the 2050 installed capacity of each zone and technology in UNCONSTRAINED; monthly mean; divided by the day-weighted
annual mean. The weather year changes only the availability (input_v3 scenarios CONSTRAINED_weather<YYYY>; 2024 = the
base input), and the weights are the same for every year, so the 2024 curves are those of Fig. 3a (checked).

  a  Solar PV, b  Wind: one thin line per weather year 2004-2023, 2024 bold as in Fig. 3a, gray band = range of the
     21 years; dotted box and note as in Fig. 3a; x axis coloured by season (Fig. 3a style).
Output: ../02_runs/<ts>/figSI_weather_years.{pdf,png}, _data.xlsx, provenance/; 03_uptodate mirrors the latest run.
Usage : python3 generate_figSI_weather_years.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "FigSI_lib"))
sys.path.insert(0, str(ROOT / "data_v3_20261223"))
sys.path.insert(0, str(ROOT / "Fig3_Impact" / "01_script"))
import si_common as c  # noqa: E402  (Run helper, axes_mm, letter)
import v3_results as v3  # noqa: E402
import generate_fig3 as g3  # noqa: E402  (Fig. 3 style: colours, font sizes)
import variant_fig3_annual as va  # noqa: E402  (Fig. 3a data: monthly_resource_storage, MON)
import variant_fig3_split as vs  # noqa: E402  (norm, season_bands)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

YEARS = list(v3.WEATHER_YEARS)
BASE = v3.BASE_WEATHER
SOLAR = ["SolarPV"]
WIND = ["OnshoreWind", "OffshoreWind_Fixed", "OffshoreWind_Floating"]
GROUPS = {"Solar PV": SOLAR, "Wind": WIND}
COL = {"Solar PV": g3.DARK["Solar"], "Wind": g3.STACK_COL["Wind"]}
LS = {"Solar PV": "-", "Wind": (0, (3, 1.5))}
WET = slice(4, 10)                                  # May-Oct (0-based months 4..9)
MONTH = pd.date_range("2050-01-01", periods=8760, freq="h").month.values
W, H = 180.0, 64.0


def run_name(year: int) -> str:
    return "CONSTRAINED" if year == BASE else f"CONSTRAINED_weather{year}"


def weights() -> pd.DataFrame:
    """2050 installed capacity [MW] of UNCONSTRAINED by zone and VRE technology (the weights of Fig. 3a)."""
    ins = v3.open_run("UNCONSTRAINED")["install"].sel(year=2050).to_dataframe(name="MW").reset_index()
    return ins[ins.tech.isin(SOLAR + WIND) & (ins.MW > 0)][["zone", "tech", "MW"]]


def profiles(w: pd.DataFrame) -> pd.DataFrame:
    """Normalized monthly profile of solar PV and wind for every weather year (long table)."""
    rows = []
    for y in YEARS:
        d = v3.read_input(run_name(y), "tech_max_gen_profile")
        d = d[(d.year == 2050) & d.tech.isin(SOLAR + WIND)].sort_values(["tech", "zone", "month", "hour"])
        for name, techs in GROUPS.items():
            av, cap = np.zeros(8760), 0.0
            for r in w[w.tech.isin(techs)].itertuples():
                v = d[(d.tech == r.tech) & (d.zone == r.zone)]["value"].to_numpy(float)
                assert len(v) == 8760, (y, r.tech, r.zone, len(v))
                av += v * r.MW
                cap += r.MW
            monthly = pd.Series(100 * av / cap).groupby(MONTH).mean().to_numpy()
            ratio = vs.norm(monthly)
            rows += [dict(weather_year=y, resource=name, month=m + 1, capacity_factor_pct=monthly[m],
                          normalized=ratio[m]) for m in range(12)]
    return pd.DataFrame(rows)


def check_fig3a(p: pd.DataFrame) -> None:
    """The 2024 curves must equal those of Fig. 3a."""
    res = va.monthly_resource_storage()
    for name in GROUPS:
        ref = vs.norm(res[res.metric == f"UNCONSTRAINED {name} capacity factor [%]"].sort_values("month")["value"])
        got = p[(p.weather_year == BASE) & (p.resource == name)].sort_values("month")["normalized"].to_numpy()
        assert np.allclose(ref, got, atol=1e-6), (name, ref, got)


def stats(p: pd.DataFrame) -> pd.DataFrame:
    """Per year and resource: wet-season (May-Oct) mean of the normalized profile, and its lowest month."""
    out = []
    for (y, name), g in p.groupby(["weather_year", "resource"]):
        v = g.sort_values("month")["normalized"].to_numpy()
        days = vs.DAYS.to_numpy() if hasattr(vs.DAYS, "to_numpy") else np.asarray(vs.DAYS)
        wet = (v[WET] * days[WET]).sum() / days[WET].sum()
        dry = (np.r_[v[:4], v[10:]] * np.r_[days[:4], days[10:]]).sum() / np.r_[days[:4], days[10:]].sum()
        out.append(dict(weather_year=y, resource=name, wet_mean=wet, dry_mean=dry, wet_to_dry=wet / dry,
                        lowest_month=int(np.argmin(v)) + 1))
    return pd.DataFrame(out)


def panel(fig: plt.Figure, ax: plt.Axes, p: pd.DataFrame, s: pd.DataFrame, name: str, ylabel: bool) -> None:
    x = np.arange(12)
    q = p[p.resource == name].pivot(index="month", columns="weather_year", values="normalized")
    ax.fill_between(x, q.min(axis=1), q.max(axis=1), color="#E6E6E6", lw=0, zorder=1)
    ax.axhline(1.0, color=g3.INK, lw=0.5, ls=(0, (3, 2)), zorder=2)
    for y in YEARS:
        if y != BASE:
            ax.plot(x, q[y], color=COL[name], lw=0.4, alpha=0.45, zorder=2)
    ax.plot(x, q[BASE], color=COL[name], lw=1.1, ls=LS[name], marker="o", ms=2.0, zorder=4)
    ax.set_ylim(0, 2.0)
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0], ["0", "0.5", "1.0", "1.5", "2.0"] if ylabel else [""] * 5)
    ax.set_xlim(-0.4, 11.4)
    ax.set_xticks(x, va.MON)
    ax.set_xlabel("Month", labelpad=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    vs.season_bands(ax, labels=False)
    # dotted wet-season box and note, as in Fig. 3a
    ax.plot([3.55, 3.55, 9.45, 9.45], [0.03, 1.92, 1.92, 0.03], color=g3.INK, lw=0.6, ls=(0, (1, 1.2)), zorder=5)
    t = s[s.resource == name].set_index("weather_year")
    lo, hi = t.wet_mean.min(), t.wet_mean.max()
    ax.text(6.5, 1.86, f"Wet-season mean: {lo:.2f}–{hi:.2f}", fontsize=g3.FS_SMALL, color=g3.INK, ha="center",
            va="top", zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85))


def legend(fig: plt.Figure, x_mm: float, y_mm: float) -> None:
    ax = c.axes_mm(fig, x_mm, y_mm, 60, 5)
    ax.axis("off")
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 1)
    ax.plot([0, 5], [0.5, 0.5], color=g3.INK, lw=1.1, marker="o", ms=2.0, markevery=[1])
    ax.text(6.2, 0.5, "2024 (weather year of all other results; Fig. 3a)", fontsize=g3.FS_SMALL, va="center")
    fig.text(0, 0, "")
    ax2 = c.axes_mm(fig, x_mm + 72, y_mm, 60, 5)
    ax2.axis("off")
    ax2.set_xlim(0, 60)
    ax2.set_ylim(0, 1)
    ax2.plot([0, 5], [0.5, 0.5], color=g3.INK, lw=0.4, alpha=0.6)
    ax2.text(6.2, 0.5, "Each weather year 2004–2023", fontsize=g3.FS_SMALL, va="center")
    ax2.add_patch(plt.Rectangle((38, 0.15), 5, 0.7, color="#E6E6E6", lw=0))
    ax2.text(44.2, 0.5, "Range of 2004–2024", fontsize=g3.FS_SMALL, va="center")


def draw(p: pd.DataFrame, s: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(W * c.MM, H * c.MM))
    x0, wa, gap, y0, ha = 19.0, 75.0, 12.0, 12.0, 38.0
    for k, (letter, name) in enumerate((("a", "Solar PV"), ("b", "Wind"))):
        xa = x0 + k * (wa + gap)
        ax = c.axes_mm(fig, xa, y0, wa, ha)
        panel(fig, ax, p, s, name, ylabel=True)
        c.letter(fig, xa - 14 if k == 0 else xa - 8, y0 + ha + 4.0, H, letter, name)
    for k_, line in enumerate(("Seasonal profile", "(normalized)")):
        fig.text((x0 - 12.0 + 3.6 * k_) / W, (y0 + ha / 2) / H, line, rotation=90, fontsize=g3.FS_LABEL,
                 fontweight="bold", ha="center", va="center", color=g3.INK)
    legend(fig, x0, y0 + ha + 8.5)
    return fig


def main() -> None:
    w = weights()
    p = profiles(w)
    check_fig3a(p)
    s = stats(p)
    run = c.Run(__file__, "figSI_weather_years")
    run.save(draw(p, s))
    wide = p.pivot_table(index=["resource", "month"], columns="weather_year", values="normalized").reset_index()
    summ = s.groupby("resource")[["wet_mean", "dry_mean", "wet_to_dry"]].agg(["min", "max"]).round(3)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.join(s[s.weather_year == BASE].set_index("resource")[["wet_mean", "wet_to_dry"]]
                     .add_suffix("_2024").round(3)).reset_index()
    run.finish({"normalized_profile": wide.round(4), "profiles_long": p.round(4), "season_stats": s.round(4),
                "summary": summ, "weights_UNCONSTRAINED_2050_MW": w.round(1)},
               [Path(v3.__file__)])
    print(summ.to_string())
    print(s.pivot(index="weather_year", columns="resource", values="lowest_month").value_counts())


if __name__ == "__main__":
    main()
