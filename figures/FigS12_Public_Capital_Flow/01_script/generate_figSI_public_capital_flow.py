#!/usr/bin/env python3
"""Supplementary Fig. 12: public capital for PHS, used against the constraint, and the capital that crosses borders
in MITIGATION (v3 results, 2026-12-23).

Quantity: `public_debt_newtech[year, zone, tech]` of the PREP-SHOT results (USD; not rescaled): public share x
investment cost x new capacity of each modeled year (upfront, neither annualized nor discounted), the left side of the public-capital
constraint (input_v3 README, section 3). Only PHS uses public capital (asserted).
Constraint: CONSTRAINED, one per country and modeled year (`finance_public_debt_max_zone.csv`, 100 % of the 2015-2024
mean IRENA/OECD international public energy investment, grown with GDP, summed over 2026-2030, 2031-2040, 2041-2050);
MITIGATION, one regional constraint per modeled year equal to the sum of the five (`finance_public_debt_max_system`).
UNCONSTRAINED has no constraint; its use shows the demand for public capital.

Units: one-year amounts [billion USD per year]: the model counts public capital and the constraint per modeled
       year summed over the years it represents (5, 10, 10), so both are divided by that span (author rule: one-year
       2030/2040/2050 amounts only, 2026-12-23).
Panels: a regional use vs constraint by modeled year (one-year amounts, no sum over years);
        b use by country and year as % of the national constraint;
        c, d, e maps of MITIGATION in 2030, 2040 and 2050: a bar at each country shows its use minus its national
        constraint (up = uses more, down = uses less; user 2026-12-24: bars, no arrows). The capital crossing borders
        is the sum of the increases (equal to the attributed unused constraint of the others, pro rata; the model
        pools the capital, so pairs are not tracked; the pro-rata pairs stay in the data file). In 2050 the regional
        constraint does not bind and every country stays within its national constraint, so nothing crosses borders.
Input : ../00_data/raw/results_v3/*.nc, ../00_data/raw/model_inputs_v3/*.csv (hard links),
        ../../data_map/msea_basemap_GS2024-0650.gpkg. No model runs.
Output: ../02_runs/<ts>/figSI_public_capital_flow.{pdf,png}, _data.xlsx, provenance/; 03_uptodate mirrors it.
Usage : python3 generate_figSI_public_capital_flow.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "FigSI_lib"))
sys.path.insert(0, str(ROOT / "data_v3_20261223"))
import si_common as c  # noqa: E402  (style, Run helper)
import v3_results as v3  # noqa: E402
import geopandas as gpd  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

FIG = Path(__file__).resolve().parents[1]
RAW = FIG / "00_data" / "raw"
RES = RAW / "results_v3"
CON_LIMIT = RAW / "model_inputs_v3" / "CONSTRAINED_finance_public_debt_max_zone.csv"
MIT_LIMIT = RAW / "model_inputs_v3" / "MITIGATION_finance_public_debt_max_system.csv"
BASEMAP = ROOT / "data_map" / "msea_basemap_GS2024-0650.gpkg"
SCEN = ("CONSTRAINED", "MITIGATION", "UNCONSTRAINED")
BN = 1e9
SPAN = pd.Series({2030: 5, 2040: 10, 2050: 10})   # years each modeled year represents (2026-30, 2031-40, 2041-50)
YEARS = list(c.YEARS)
MAP_YEARS = (2030, 2040, 2050)           # flows exist in 2030 and 2040 (regional constraint binds)
FLOW_YEARS = (2030, 2040)
CRS = "+proj=aea +lat_1=10 +lat_2=22 +lat_0=15 +lon_0=101 +datum=WGS84 +units=m"
W, H = 180.0, 176.0
MM_PER_BN = 11.0                         # bar length per billion USD per year
BAR_MM = 2.6                             # bar width
UP, DOWN = "#2B7BBA", "#D9822B"          # uses more / less than its national constraint (blue / orange)
ANCHOR = {"Thailand": (101.2, 15.6), "Vietnam": (107.9, 14.2), "Laos": (102.7, 20.3), "Cambodia": (104.9, 12.7),
          "Myanmar": (96.4, 20.6)}
RAD = {("Laos", "Thailand"): 0.2, ("Cambodia", "Thailand"): 0.25, ("Myanmar", "Thailand"): 0.25,
       ("Vietnam", "Thailand"): -0.12, ("Laos", "Vietnam"): 0.25, ("Laos", "Myanmar"): 0.12,
       ("Cambodia", "Vietnam"): -0.3, ("Cambodia", "Myanmar"): 0.30}
LABEL_AT = {"Thailand": (99.2, 9.3), "Vietnam": (107.9, 21.7), "Myanmar": (94.9, 24.3), "Cambodia": (105.6, 10.0),
            "Laos": (102.0, 21.6)}
FILL = {"provides": "#FBE3BE", "receives": "#CFE3F2", "neutral": "#EBEBEB"}   # less / more / equal
LOW, HIGH = "#E8E8E8", c.SC["MITIGATION"]


# ---------------------------------------------------------------- data
def public_capital(ds: xr.Dataset) -> pd.DataFrame:
    """Public capital counted against the constraint, year x country [bn USD]; asserts that PHS is the only user."""
    d = ds.public_debt_newtech.to_series()
    users = {v3.group(str(t)) for t in d[d.abs() > 1].index.get_level_values("tech")}
    assert users <= {"PHS"}, users
    return d.groupby(["year", "zone"]).sum().unstack("zone").reindex(index=YEARS, columns=c.COUNTRIES).div(SPAN, axis=0) / BN


def tables() -> dict[str, pd.DataFrame]:
    for s in SCEN:
        assert (RES / v3.path(s).name).samefile(v3.path(s)), s
    use = {s: public_capital(v3.open_run(s)) for s in SCEN}
    nat = pd.read_csv(CON_LIMIT).pivot(index="year", columns="zone", values="value").reindex(
        index=YEARS, columns=c.COUNTRIES).div(SPAN, axis=0) / BN
    reg = pd.read_csv(MIT_LIMIT).set_index("year").value.reindex(YEARS) / SPAN.reindex(YEARS) / BN
    assert np.allclose(nat.sum(1), reg, rtol=1e-6), "regional constraint is not the sum of the national ones"
    assert (use["CONSTRAINED"] <= nat + 1e-6).all().all(), "CONSTRAINED exceeds a national constraint"
    assert (use["MITIGATION"].sum(1) <= reg + 1e-6).all(), "MITIGATION exceeds the regional constraint"
    regional = pd.DataFrame({"constraint": reg, **{s: use[s].sum(1) for s in SCEN}})
    long = pd.concat({s: use[s].stack() for s in SCEN}, axis=1)
    long["national_constraint"] = nat.stack()
    for s in SCEN:
        long[f"{s}_pct"] = 100 * long[s] / long.national_constraint
    change = use["MITIGATION"] - nat                       # + receives, - leaves unused for the others
    rows = []
    for y in FLOW_YEARS:
        rec, don = change.loc[y].clip(lower=0), (-change.loc[y]).clip(lower=0)
        assert abs(rec.sum() - don.sum()) < 1e-6, f"{y}: regional constraint does not bind"
        rows += [dict(year=y, donor=d, recipient=r, bnUSD=don[d] * rec[r] / rec.sum())
                 for d in don.index[don > 0] for r in rec.index[rec > 0]]
    assert (change.loc[2050] <= 1e-6).all(), "2050: a country exceeds its national constraint"
    return {"regional": regional, "by_country": long, "change": change, "flows": pd.DataFrame(rows), "nat": nat}


# ---------------------------------------------------------------- panels
def panel_regional(ax: plt.Axes, r: pd.DataFrame) -> None:
    w = 0.26
    cols = {"CONSTRAINED": c.SC["CONSTRAINED"], "MITIGATION": c.SC["MITIGATION"], "UNCONSTRAINED": c.SC["UNCONSTRAINED"]}
    for i, y in enumerate(YEARS):
        for j, s in enumerate(SCEN):
            x = i + (j - 1) * w
            v = r.loc[y, s]
            ax.bar(x, v, width=w * 0.92, color=cols[s], lw=0, zorder=3)
            ax.text(x, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=c.FS - 1.5, color=c.SC_TXT[s],
                    zorder=6, path_effects=[pe.withStroke(linewidth=3.0, foreground="white")])
        ax.plot([i - 1.6 * w, i + 1.6 * w], [r.loc[y, "constraint"]] * 2, color=c.INK, lw=0.9, ls=(0, (3, 1.5)),
                zorder=4)
    ax.set_xticks(range(3), [str(y) for y in YEARS])
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 13)
    ax.set_ylabel("Public capital for PHS [billion USD per year]")
    ax.set_xlabel("Modeled year")
    ax.grid(axis="y", **c.GRID)
    ax.set_axisbelow(True)
    handles = [Patch(color=cols[s], label=s) for s in SCEN] + [
        plt.Line2D([], [], color=c.INK, lw=0.9, ls=(0, (3, 1.5)), label="Sum of country-level constraints")]
    ax.legend(handles=handles, loc="upper right", fontsize=c.FS - 0.5, handlelength=1.0, labelspacing=0.3,
              borderaxespad=0.1)


def panel_grid(ax: plt.Axes, t: pd.DataFrame) -> None:
    """Countries x (year, scenario): use as % of the national constraint; text = billion USD and %."""
    cmap = LinearSegmentedColormap.from_list("use", ["#FFFFFF", "#9BC7E4", c.PHS])
    norm = Normalize(0, 100)
    cols = [(y, s) for y in YEARS for s in SCEN]
    for j, (y, s) in enumerate(cols):
        for i, k in enumerate(c.COUNTRIES):
            v, pct = t.loc[(y, k), s], t.loc[(y, k), f"{s}_pct"]
            face = cmap(norm(min(pct, 100)))
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=face, edgecolor="white", lw=0.8))
            over = pct > 100.5
            if over:
                ax.add_patch(plt.Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, facecolor="none",
                                           edgecolor=c.SC["MITIGATION"] if s == "MITIGATION" else c.SC_TXT[s],
                                           lw=0.9, zorder=4))
            txt = "0" if v < 0.0005 else (f"{v:.2f}" if v < 10 else f"{v:.1f}")
            p = "–" if v < 0.0005 else f"{pct:,.0f}%"
            dark = pct >= 70
            ax.text(j + 0.5, i + 0.36, txt, ha="center", va="center", fontsize=c.FS - 1, fontweight="bold",
                    color="white" if dark else c.INK, zorder=5)
            ax.text(j + 0.5, i + 0.70, p, ha="center", va="center", fontsize=c.FS - 1.5,
                    color="white" if dark else c.GREY, zorder=5)
    for j in (3, 6):
        ax.plot([j, j], [0, 5], color=c.INK, lw=0.8, zorder=6)
    ax.set_xlim(0, 9)
    ax.set_ylim(5, -0.05)
    ax.set_yticks(np.arange(5) + 0.5, c.COUNTRIES)
    for lab in ax.get_yticklabels():
        lab.set_fontweight("bold")
    ax.set_xticks(np.arange(9) + 0.5, [s for _, s in cols], fontsize=c.FS - 1.5, rotation=90)
    for lab, (_, s) in zip(ax.get_xticklabels(), cols):
        lab.set_color(c.SC_TXT[s])
        lab.set_fontweight("bold")
    ax.tick_params(length=0, pad=2)
    for i, y in enumerate(YEARS):
        ax.text(3 * i + 1.5, -0.22, str(y), ha="center", va="bottom", fontsize=c.FS_HEAD, fontweight="bold")
    for sp in ax.spines.values():
        sp.set_visible(False)


def bar(ax: plt.Axes, at: np.ndarray, value: float, m_per_mm: float) -> None:
    """Vertical bar from `at` (metres): up for an increase, down for a decrease; baseline tick and value label."""
    h = value * MM_PER_BN * m_per_mm
    w = BAR_MM * m_per_mm
    halo = [pe.withStroke(linewidth=2.0, foreground="white")]
    if abs(value) >= 0.005:
        ax.add_patch(plt.Rectangle((at[0] - w / 2, at[1] + min(h, 0)), w, abs(h), facecolor=UP if h > 0 else DOWN,
                                   edgecolor="white", linewidth=0.3, zorder=6))
    ax.plot([at[0] - 0.9 * w, at[0] + 0.9 * w], [at[1], at[1]], color=c.INK, lw=0.7, zorder=7,
            solid_capstyle="butt")
    off = 1.2 * m_per_mm * (1 if value >= 0 else -1)
    ax.text(at[0], at[1] + h + off, f"{value:+.2f}", ha="center", va="bottom" if value >= 0 else "top",
            fontsize=c.FS - 1.5, fontweight="bold", color=UP if value > 0 else DOWN if value < 0 else c.INK,
            zorder=8, path_effects=halo)


def panel_map(ax: plt.Axes, t: dict[str, pd.DataFrame], year: int, countries: gpd.GeoDataFrame) -> None:
    proj = lambda p: np.array(gpd.GeoSeries.from_xy([p[0]], [p[1]], crs=4326).to_crs(CRS).iloc[0].coords[0])
    ch, nat = t["change"].loc[year], t["nat"].loc[year]
    status = {k: "receives" if ch[k] > 1e-6 else "provides" if ch[k] < -1e-6 else "neutral" for k in c.COUNTRIES}
    countries = countries.assign(fill=countries.name.map(lambda n: FILL[status[n]]))
    countries.plot(ax=ax, color=countries.fill, edgecolor="#8A8A8A", linewidth=0.5, zorder=1)
    ax.set_aspect("equal")
    x0, y0, x1, y1 = countries.total_bounds
    ax.set_xlim(x0 - 30e3, x1 + 30e3)
    ax.set_ylim(y0 - 30e3, y1 + 30e3)
    ax.axis("off")
    ax.figure.canvas.draw()
    px = ax.transData.transform([(0, 0), (1000, 0)])
    m_per_mm = 1000.0 / ((px[1, 0] - px[0, 0]) * 25.4 / ax.figure.dpi)
    halo = [pe.withStroke(linewidth=2.0, foreground="white")]
    for k in c.COUNTRIES:
        bar(ax, proj(ANCHOR[k]), float(ch[k]), m_per_mm)
    for k, pos in LABEL_AT.items():
        x, y = proj(pos)
        pct = 100 * ch[k] / nat[k] if nat[k] > 0 else 0.0
        ax.text(x, y, k, ha="center", va="bottom", fontsize=c.FS - 1, fontweight="bold", zorder=9, path_effects=halo)
        ax.text(x, y, f"({pct:+.0f}%)", ha="center", va="top", fontsize=c.FS - 1.5, zorder=9, path_effects=halo)
    mit = t["regional"].loc[year]
    cross = float(ch.clip(lower=0).sum())
    note = (f"Crossing borders:\nUS${cross:.2f} billion per year\n({100 * cross / mit.constraint:.0f}% of the regional\n"
            f"constraint of US${mit.constraint:.2f} billion)" if cross > 1e-6 else
            f"Nothing crosses borders:\nUS${mit.MITIGATION:.2f} of the regional\nconstraint of US${mit.constraint:.2f}\n"
            "billion per year is used")
    ax.text(0.99, 0.01, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=c.FS - 1.5, fontweight="bold",
            color=c.SC["MITIGATION"], linespacing=1.1)


def draw(t: dict[str, pd.DataFrame]) -> plt.Figure:
    fig = plt.figure(figsize=(W * c.MM, H * c.MM))
    ax_a = c.axes_mm(fig, 15, 100, 58, 64)
    ax_b = c.axes_mm(fig, 103, 110, 75, 50)
    c.letter(fig, 2, 171, H, "a", "Public capital used and the constraint, region")
    c.letter(fig, 84, 171, H, "b", "Public capital used by country [bn USD/yr; % of country-level constraint]")
    panel_regional(ax_a, t["regional"])
    panel_grid(ax_b, t["by_country"])
    countries = gpd.read_file(BASEMAP, layer="countries").to_crs(CRS)
    for k, (y, x) in enumerate(zip(MAP_YEARS, (1, 61, 121))):
        ax = c.axes_mm(fig, x, 12, 58, 64)
        c.letter(fig, x + 1, 80, H, "cde"[k], f"MITIGATION, {y}")
        panel_map(ax, t, y, countries)
    fig.text(2 / W, 87.0 / H, "c–e, MITIGATION: public capital used minus the country-level constraint [billion USD per "
             "year]; in brackets as % of the country-level constraint", fontsize=c.FS - 0.5, color=c.INK, va="baseline")
    handles = [Patch(facecolor=FILL["receives"], edgecolor="#8A8A8A", lw=0.5, label="Uses more than its country-level constraint"),
               Patch(facecolor=FILL["provides"], edgecolor="#8A8A8A", lw=0.5, label="Uses less than its country-level constraint"),
               Patch(facecolor=UP, lw=0, label="Increase"), Patch(facecolor=DOWN, lw=0, label="Decrease")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(2 / W, 1.0 / H), ncol=4, handlelength=1.2,
               fontsize=c.FS - 0.5, columnspacing=1.5)
    return fig


def main() -> None:
    t = tables()
    run = c.Run(__file__, "figSI_public_capital_flow")
    run.save(draw(t))
    by = t["by_country"].reset_index()
    by.columns = ["year", "country"] + list(by.columns[2:])
    run.finish({"regional_bnUSD": t["regional"].reset_index().round(4), "by_country_bnUSD": by.round(4),
                "MITIGATION_minus_national": t["change"].reset_index().round(4),
                "flows_pro_rata_not_drawn": t["flows"].round(4)},
               [CON_LIMIT, MIT_LIMIT, BASEMAP, Path(v3.__file__)])
    shutil.copy2(v3.__file__, run.out / "provenance" / "v3_results.py")
    (run.out / "provenance" / "results_v3.txt").write_text(
        "\n".join(f"{f.name}  {f.stat().st_size} bytes" for f in sorted(RES.iterdir()))
        + "\n(hard links of 3_result/data_v3_20261223; md5 not computed for nc files)\n")
    print(t["regional"].round(2).to_string())
    print(t["change"].round(3).to_string())
    print(t["flows"].round(3).to_string())


if __name__ == "__main__":
    main()
