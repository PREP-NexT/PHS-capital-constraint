#!/usr/bin/env python3
"""Fig. 3 variants (2026-11-25, user): a = cost change (as main); b = CONSTRAINED daily generation and storage
with '(x% vs UNCONSTRAINED)' for key technologies; c = CONSTRAINED generation and storage over 2050 at daily
(variant 1, stacked areas) or monthly (variant 2, stacked bars) resolution, with the same change labels.

Writes ../02_runs/<ts>_annual_variants/fig3_v1_daily.{pdf,png}, fig3_v2_monthly.{pdf,png}, the source data and
provenance. 03_uptodate is not touched.
Daily data: 00_data/processed/daily_profile_2050.csv (daily mean GW by group and flow, both scenarios), built
here from the two PREP-SHOT result files in 00_data/raw/results if missing.
Usage: python variant_fig3_annual.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generate_fig3 as g3          # noqa: E402  (drawing helpers, styles and layout constants)
import prepare_fig3_data as P       # noqa: E402

DAILY = P.OUT / "daily_profile_2050.csv"
B, U = "CONSTRAINED", "UNCONSTRAINED"
KEY = ("Solar", "Wind", "PHS", "BESS", "Gas")
MONTH_START = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])          # day index of each month start
MONTH_OF_DAY = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MON = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]


def daily_profile() -> pd.DataFrame:
    """Daily mean generation (+) and charging (-) [GW] in 2050 by technology group, both scenarios. Built by
    prepare_fig3_data.py (v3, 2026-12-23); rebuilt here if missing."""
    if not DAILY.exists():
        P.main()
    return pd.read_csv(DAILY)


def series(d: pd.DataFrame, scen: str, flow: str, monthly: bool) -> pd.DataFrame:
    """days (or months) x group [GW]."""
    q = d[(d.scenario == scen) & (d.flow == flow)].pivot(index="day", columns="group", values="GW")
    q = q.reindex(range(365)).fillna(0)
    return q.groupby(MONTH_OF_DAY).mean() if monthly else q


def panel_annual(ax: plt.Axes, d: pd.DataFrame, monthly: bool) -> pd.DataFrame:
    gen, chg = series(d, B, "generation", monthly), series(d, B, "charging", monthly)
    x = np.arange(len(gen))
    bottom = np.zeros(len(gen))
    for k in g3.STACK:
        if k not in gen:
            continue
        a_ = 1.0 if k in ("PHS", "BESS") else g3.ALPHA_A.get(k, g3.PALE)
        col = a_ * np.array(mpl.colors.to_rgb(g3.STACK_COL[k])) + (1 - a_)
        if monthly:
            ax.bar(x, gen[k].values, bottom=bottom, width=0.78, color=col, lw=0, zorder=2)
        else:
            ax.fill_between(x, bottom, bottom + gen[k].values, color=col, lw=0, zorder=2)
        bottom = bottom + gen[k].values
    neg = np.zeros(len(gen))
    for k in ("PHS", "BESS"):
        if k not in chg:
            continue
        if monthly:
            with mpl.rc_context({"hatch.linewidth": 0.5}):
                ax.bar(x, chg[k].values, bottom=neg, width=0.78, facecolor="white", edgecolor=g3.STACK_COL[k],
                       hatch="//////", lw=0.5, zorder=2)
        else:
            g3.charging_area(ax, x, neg, chg[k].values, k)
        neg = neg + chg[k].values
    ax.axhline(0, color=g3.INK, lw=0.5, zorder=3)
    if monthly:
        ax.set_xlim(-0.6, 11.6 + XEXT[True]); ax.set_xticks(x, MON)
        ax.spines["bottom"].set_bounds(-0.6, 11.6)
    else:
        ax.set_xlim(0, 364 + XEXT[False]); ax.set_xticks(MONTH_START + 14, MON); ax.tick_params(axis="x", length=0)
        ax.spines["bottom"].set_bounds(0, 364)
        for m in MONTH_START[1:]:
            ax.axvline(m, color="#DDDDDD", lw=0.4, zorder=0)
    ax.set_ylim(-75, 225); ax.set_yticks([0, 100, 200])
    ax.grid(axis="y", **g3.GRID_B); ax.set_axisbelow(True)
    out = pd.concat([gen.assign(flow="generation"), chg.assign(flow="charging")])
    out.index.name = "month" if monthly else "day"
    return out.reset_index()


def build(monthly: bool):
    fig = plt.figure(figsize=(g3.W * g3.MM, g3.COL_HFIG * g3.MM))
    g3.H = g3.COL_HFIG
    H = g3.COL_HFIG
    prof = g3.with_full_year(pd.read_csv(g3.DATA / "generation_profile_2050.csv"), "GW",
                             ["scenario", "hour", "group", "flow"])
    d = daily_profile()
    ax_c = g3.axes_mm(fig, *g3.COL_COST)
    cost = g3.panel_cost(ax_c)                      # a: identical to the main figure
    ax_c.set_xlim(-38, 36)
    ax_c.tick_params(axis="y", pad=3)
    dv = cost["delta_bnUSD"].values[:-1]
    ends = np.cumsum(np.r_[0.0, dv])
    xl, xr = ax_c.get_xlim()
    to_mm = lambda v: g3.COL_COST[0] + (v - xl) / (xr - xl) * g3.COL_COST[2]
    g3.add_icons(fig, ax_c, ["PHS", "BESS", "Solar", "Wind", "Gas", "Coal", "Hydro", "Other", None],
                 x_mm=[to_mm(v) - 2.1 - 1.0 for v in np.minimum(ends[:-1], ends[1:])] + [0.0], size=4.2)
    for t in ax_c.get_yticklabels():
        t.set_fontweight("bold")
    ax_c.get_yticklabels()[-1].set_visible(False)
    ax_c.annotate("Power system cost", xy=((g3.COL_COST[0] - 0.9) / g3.W, len(ax_c.get_yticks()) - 1),
                  xycoords=("figure fraction", "data"), ha="right", va="center", fontsize=g3.FS_TICK,
                  fontweight="bold", color=g3.INK, annotation_clip=False)
    pct = {k: v for k, v in g3.gen_change_pct(prof, g3.FULL_YEAR).items() if k in KEY}
    # b: CONSTRAINED daily profile with change labels
    total = 2 * g3.COL_H + g3.COL_GAP
    hb, gap, hc = 40.0, 18.0, total - 58.0
    ax_b = g3.axes_mm(fig, g3.COL_X, g3.COL_Y0 + hc + gap, g3.COL_W, hb)
    g3.panel_profile(ax_b, prof, B, g3.FULL_YEAR, show_y=True, labels=False, header=False)
    g3.label_layers(ax_b, prof, B, g3.FULL_YEAR, pct=pct)
    g3.column_header(ax_b, [(B, g3.SC[B][0])])
    ax_b.set_xticks([0, 4, 8, 12, 16, 20])
    ax_b.set_xlabel("Hour of day", labelpad=1)
    # c: CONSTRAINED over the year
    ax_a = g3.axes_mm(fig, g3.COL_X, g3.COL_Y0, g3.COL_W, hc)
    annual = panel_annual(ax_a, d, monthly)
    g3.column_header(ax_a, [(B, g3.SC[B][0])])
    ax_a.set_xlabel("Month of 2050", labelpad=1)
    pitch = 1.2 * g3.FS_LABEL / 72 * 25.4
    x_note = g3.COL_X - 9.0
    for ax_, lab, note in ((ax_b, "Generation (+) and storage (−) [GW]", "(hourly mean over all days of 2050)"),
                           (ax_a, "Generation (+) and storage (−) [GW]",
                            "(monthly mean)" if monthly else "(daily mean)")):
        pos = ax_.get_position()
        ym = (pos.y0 + pos.height / 2) * H
        fig.text((x_note - pitch) / g3.W, ym / H, lab, rotation=90, fontsize=g3.FS_TICK, fontweight="bold",
                 ha="center", va="center", color=g3.INK)
        fig.text(x_note / g3.W, ym / H, note, rotation=90, fontsize=g3.FS_TICK, ha="center", va="center",
                 color=g3.INK)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    dl = min(t.get_window_extent(rend).x0 for t in ax_c.get_yticklabels() if t.get_visible() and t.get_text())
    top = 124.5
    g3.title(fig, dl / fig.dpi * 25.4, top, "a", "Cost change due to public capital constraint")
    g3.title(fig, x_note - pitch - 1.5, top, "b", "Daily generation and storage")
    yc = (ax_a.get_position().y1 * H) + 6.5
    g3.title(fig, x_note - pitch - 1.5, yc, "c", "Generation and storage over the year")
    return fig, ax_a, {"a_cost_change": cost, "c_annual_profile": annual}, pct


def main() -> None:
    out = g3.OUT.with_name(g3.OUT.name + "_annual_variants")
    out.mkdir(parents=True)
    g3.OUT = out
    sheets_all = {}
    for monthly, stem in ((False, "fig3_v1_daily"), (True, "fig3_v2_monthly")):
        fig, ax_a, sheets, pct = build(monthly)
        label_annual(ax_a, daily_profile(), monthly, pct)
        g3.save_pub(fig, stem)
        sheets_all.update({f"{k}_{'month' if monthly else 'day'}": v for k, v in sheets.items()})
    with pd.ExcelWriter(out / "fig3_variants_data.xlsx") as xw:
        for name, d in sheets_all.items():
            d.to_excel(xw, sheet_name=name[:31], index=False)
    prov = out / "provenance"; prov.mkdir()
    for f in (Path(__file__), HERE / "generate_fig3.py", HERE / "prepare_fig3_data.py"):
        shutil.copy2(f, prov / f.name)
    print(f"wrote {out}")


XEXT = {False: 135.0, True: 4.5}          # x room right of the data for the label column (days / months)
NAMES = {"PHS": "PHS", "BESS": "Battery storage", "Solar": "Solar PV", "Wind": "Wind", "Gas": "Gas"}


def label_annual(ax: plt.Axes, d: pd.DataFrame, monthly: bool, pct: dict) -> None:
    """Label column right of the data for the key technologies: name, and below it the change in full-year
    generation vs UNCONSTRAINED; a light leader joins each label to its band at the end of the year.
    Coal, hydropower and storage charging keep the colours and hatching of b and are not labelled here."""
    gen = series(d, B, "generation", monthly)
    tail = slice(len(gen) - 1, None) if monthly else slice(len(gen) - 15, None)
    x_end = (len(gen) - 1 + 0.39) if monthly else len(gen) - 1
    x_lab = x_end + (0.45 if monthly else 14.0)
    lo, items = 0.0, []
    for k in g3.STACK:
        if k not in gen:
            continue
        v = float(gen[k].iloc[tail].mean())
        if k in NAMES:
            items.append((k, lo + v / 2))
        lo += v
    items.sort(key=lambda it: -it[1])
    ys, gap_y, floor = [it[1] for it in items], 44.0, -55.0
    for j in range(1, len(ys)):
        ys[j] = min(ys[j], ys[j - 1] - gap_y)
    shift = max(0.0, floor - ys[-1])
    ys = [y + shift for y in ys]
    for (k, ym), y in zip(items, ys):
        ax.plot([x_end, x_lab - (0.1 if monthly else 2.5)], [ym, y + 9], color=g3.LEADER, lw=0.45, zorder=6,
                clip_on=False)
        ax.text(x_lab, y + 9, NAMES[k], fontsize=g3.FS_SMALL, color=g3.INK, ha="left", va="center", zorder=7,
                clip_on=False)
        ax.text(x_lab, y - 10, g3.pct_text(pct[k]), fontsize=g3.FS_PCT, color=g3.INK, ha="left", va="center",
                zorder=7, clip_on=False)

if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- variant 3 (2026-11-25): monthly areas + d, e
MONTHLY_RES = P.OUT / "monthly_resource_storage_2050.csv"


def monthly_resource_storage() -> pd.DataFrame:
    """Monthly capacity-weighted solar / wind capacity factor and PHS / battery operation, 2050 (built by
    prepare_fig3_data.py, v3 2026-12-23; rebuilt here if missing)."""
    if not MONTHLY_RES.exists():
        P.main()
    return pd.read_csv(MONTHLY_RES)


def panel_monthly_area(ax: plt.Axes, d: pd.DataFrame) -> pd.DataFrame:
    gen, chg = series(d, B, "generation", True), series(d, B, "charging", True)
    x = np.arange(12)
    bottom = np.zeros(12)
    for k in g3.STACK:
        if k not in gen:
            continue
        a_ = 1.0 if k in ("PHS", "BESS") else g3.ALPHA_A.get(k, g3.PALE)
        col = a_ * np.array(mpl.colors.to_rgb(g3.STACK_COL[k])) + (1 - a_)
        ax.fill_between(x, bottom, bottom + gen[k].values, color=col, lw=0, zorder=2)
        bottom = bottom + gen[k].values
    neg = np.zeros(12)
    for k in ("PHS", "BESS"):
        g3.charging_area(ax, x, neg, chg[k].values, k)
        neg = neg + chg[k].values
    ax.axhline(0, color=g3.INK, lw=0.5, zorder=3)
    ax.set_xlim(0, 11 + XEXT3); ax.set_xticks(x, MON)
    ax.spines["bottom"].set_bounds(0, 11)
    ax.set_ylim(-75, 225); ax.set_yticks([0, 100, 200])
    ax.grid(axis="y", **g3.GRID_B); ax.set_axisbelow(True)
    out = pd.concat([gen.assign(flow="generation"), chg.assign(flow="charging")])
    out.index.name = "month"
    return out.reset_index()


XEXT3 = 4.6


def label_monthly_area(ax: plt.Axes, d: pd.DataFrame, pct: dict) -> None:
    gen = series(d, B, "generation", True)
    x_end, x_lab = 11.0, 11.45
    lo, items = 0.0, []
    for k in g3.STACK:
        if k not in gen:
            continue
        v = float(gen[k].iloc[-1])
        if k in NAMES:
            items.append((k, lo + v / 2))
        lo += v
    items.sort(key=lambda it: -it[1])
    ys, gap_y, floor = [it[1] for it in items], 44.0, -55.0
    for j in range(1, len(ys)):
        ys[j] = min(ys[j], ys[j - 1] - gap_y)
    shift = max(0.0, floor - ys[-1])
    ys = [y + shift for y in ys]
    for (k, ym), y in zip(items, ys):
        ax.plot([x_end, x_lab - 0.1], [ym, y + 9], color=g3.LEADER, lw=0.45, zorder=6, clip_on=False)
        ax.text(x_lab, y + 9, NAMES[k], fontsize=g3.FS_SMALL, color=g3.INK, ha="left", va="center", zorder=7,
                clip_on=False)
        ax.text(x_lab, y - 10, g3.pct_text(pct[k]), fontsize=g3.FS_PCT, color=g3.INK, ha="left", va="center",
                zorder=7, clip_on=False)


def panel_norm(ax: plt.Axes, series_: list[tuple[str, np.ndarray, str, str]], ylim: tuple[float, float]) -> None:
    """Monthly values divided by their annual (month-length weighted) mean; 1 = annual average."""
    x = np.arange(12)
    ax.axhline(1.0, color=g3.INK, lw=0.5, ls=(0, (3, 2)), zorder=2)
    for name, v, col, ls in series_:
        ax.plot(x, v, color=col, lw=1.1, ls=ls, zorder=3, marker="o", ms=2.0)
    ax.set_xlim(-0.4, 11.4); ax.set_xticks(x, MON)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", **g3.GRID_B); ax.set_axisbelow(True)


def build_v3():
    W, H = g3.W, 160.0
    g3.H = H
    fig = plt.figure(figsize=(W * g3.MM, H * g3.MM))
    prof = g3.with_full_year(pd.read_csv(g3.DATA / "generation_profile_2050.csv"), "GW",
                             ["scenario", "hour", "group", "flow"])
    d = daily_profile()
    res = monthly_resource_storage()
    days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], float)
    norm = lambda v: np.asarray(v, float) / (np.asarray(v, float) * days).sum() * days.sum()
    get = lambda m: res[res.metric == m].sort_values("month")["value"].values
    # a (full height)
    X, CW = g3.COL_X, g3.COL_W
    hb, hc, hd = 38.0, 34.0, 26.0
    y0 = 16.0
    yd = y0
    yc = yd + hd + 16.0
    yb = yc + hc + 17.0
    cost_box = (24.0, y0, 66.0, yb + hb - y0)
    ax_c = g3.axes_mm(fig, *cost_box)
    cost = g3.panel_cost(ax_c)
    ax_c.set_xlim(-38, 36)
    ax_c.tick_params(axis="y", pad=3)
    dv = cost["delta_bnUSD"].values[:-1]
    ends = np.cumsum(np.r_[0.0, dv])
    xl, xr = ax_c.get_xlim()
    to_mm = lambda v: cost_box[0] + (v - xl) / (xr - xl) * cost_box[2]
    g3.add_icons(fig, ax_c, ["PHS", "BESS", "Solar", "Wind", "Gas", "Coal", "Hydro", "Other", None],
                 x_mm=[to_mm(v) - 3.1 for v in np.minimum(ends[:-1], ends[1:])] + [0.0], size=4.2)
    for t in ax_c.get_yticklabels():
        t.set_fontweight("bold")
    ax_c.get_yticklabels()[-1].set_visible(False)
    ax_c.annotate("Power system cost", xy=((cost_box[0] - 0.9) / W, len(ax_c.get_yticks()) - 1),
                  xycoords=("figure fraction", "data"), ha="right", va="center", fontsize=g3.FS_TICK,
                  fontweight="bold", color=g3.INK, annotation_clip=False)
    pct = {k: v for k, v in g3.gen_change_pct(prof, g3.FULL_YEAR).items() if k in KEY}
    # b
    ax_b = g3.axes_mm(fig, X, yb, CW, hb)
    g3.panel_profile(ax_b, prof, B, g3.FULL_YEAR, show_y=True, labels=False, header=False)
    g3.label_layers(ax_b, prof, B, g3.FULL_YEAR, pct=pct)
    g3.column_header(ax_b, [(B, g3.SC[B][0])])
    ax_b.set_xticks([0, 4, 8, 12, 16, 20])
    ax_b.set_xlabel("Hour of day", labelpad=1)
    # c
    ax_m = g3.axes_mm(fig, X, yc, CW, hc)
    annual = panel_monthly_area(ax_m, d)
    label_monthly_area(ax_m, d, pct)
    g3.column_header(ax_m, [(B, g3.SC[B][0])])
    # d, e
    egap = 17.0
    dw = (CW - egap) / 2
    ax_d = g3.axes_mm(fig, X, yd, dw, hd)
    ax_e = g3.axes_mm(fig, X + dw + egap, yd, dw, hd)
    sol, wnd = norm(get("Solar PV capacity factor [%]")), norm(get("Wind capacity factor [%]"))
    panel_norm(ax_d, [("Solar PV", sol, g3.DARK["Solar"], "-"), ("Wind", wnd, g3.STACK_COL["Wind"], "-")],
               (0.0, 2.0))
    ax_d.text(0.2, sol[0] + 0.12, "Solar PV", fontsize=g3.FS_SMALL, color=g3.DARK["Solar"], ha="left", va="bottom")
    ax_d.text(10.6, wnd[11] + 0.08, "Wind", fontsize=g3.FS_SMALL, color=g3.STACK_COL["Wind"], ha="right",
              va="bottom")
    st = [("PHS discharge", norm(get("PHS discharge [GW]")), g3.STACK_COL["PHS"], "-"),
          ("PHS charging", norm(get("PHS charging [GW]")), g3.STACK_COL["PHS"], (0, (2, 1.2))),
          ("Battery discharge", norm(get("Battery storage discharge [GW]")), g3.STACK_COL["BESS"], "-"),
          ("Battery charging", norm(get("Battery storage charging [GW]")), g3.STACK_COL["BESS"], (0, (2, 1.2)))]
    panel_norm(ax_e, st, (0.0, 2.0))
    bat, phs_ = st[2][1], st[0][1]
    ax_e.text(0.0, max(bat[:4]) + 0.12, "Battery storage", fontsize=g3.FS_SMALL, color=g3.STACK_COL["BESS"],
              ha="left", va="bottom")
    ax_e.text(8.0, min(phs_[5:10]) - 0.17, "PHS", fontsize=g3.FS_SMALL, color=g3.STACK_COL["PHS"], ha="center",
              va="top")
    ax_e.text(11.3, 1.95, "Solid: discharge\nDashed: charging", fontsize=g3.FS_PCT, color=g3.INK, ha="right",
              va="top", linespacing=1.1)
    # axis notes
    pitch = 1.2 * g3.FS_LABEL / 72 * 25.4
    x_note = X - 9.0
    for ax_, lab, note in ((ax_b, "Generation (+) and storage (−) [GW]", "(hourly mean over 2050)"),
                           (ax_m, "Generation (+) and storage (−) [GW]", "(monthly mean)")):
        pos = ax_.get_position()
        ym = (pos.y0 + pos.height / 2) * H
        fig.text((x_note - pitch) / W, ym / H, lab, rotation=90, fontsize=g3.FS_TICK, fontweight="bold",
                 ha="center", va="center", color=g3.INK)
        fig.text(x_note / W, ym / H, note, rotation=90, fontsize=g3.FS_TICK, ha="center", va="center",
                 color=g3.INK)
    for ax_ in (ax_d, ax_e):
        ax_.set_ylabel("Ratio to annual mean", labelpad=2)
        ax_.set_yticks([0, 0.5, 1.0, 1.5, 2.0], ["0", "0.5", "1.0", "1.5", "2.0"])
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    dl = min(t.get_window_extent(rend).x0 for t in ax_c.get_yticklabels() if t.get_visible() and t.get_text())
    xt = x_note - pitch - 1.5
    g3.title(fig, dl / fig.dpi * 25.4, H - 6.0, "a", "Cost change due to public capital constraint")
    g3.title(fig, xt, H - 6.0, "b", "Daily generation and storage")
    g3.title(fig, xt, yc + hc + 7.0, "c", "Monthly generation and storage")
    g3.title(fig, xt, yd + hd + 6.5, "d", "Solar and wind resource")
    g3.title(fig, X + dw + egap - 10.5, yd + hd + 6.5, "e", "Storage operation")
    sheets = {"a_cost_change": cost, "c_monthly_profile": annual,
              "d_e_monthly_normalized": res.assign(note="d, e plot value / month-length-weighted annual mean")}
    return fig, sheets


def main_v3() -> None:
    out = g3.OUT.with_name(g3.OUT.name + "_v3_monthly_area")
    out.mkdir(parents=True)
    g3.OUT = out
    fig, sheets = build_v3()
    g3.save_pub(fig, "fig3_v3_monthly_area")
    with pd.ExcelWriter(out / "fig3_v3_data.xlsx") as xw:
        for name, d in sheets.items():
            d.to_excel(xw, sheet_name=name[:31], index=False)
    prov = out / "provenance"; prov.mkdir()
    for f in (Path(__file__), HERE / "generate_fig3.py", HERE / "prepare_fig3_data.py"):
        shutil.copy2(f, prov / f.name)
    print(f"wrote {out}")


# ---------------------------------------------------------------- variant 4 (2026-11-25): + f, split storage
def panel_storage_split(ax: plt.Axes, get, norm, prefix: str, show_ylabel: bool) -> None:
    """Discharge (above zero) and charging (below zero) of the PHS and battery fleets by month, each divided by
    its own month-length-weighted annual mean (dashed lines at +1 and -1 = annual average)."""
    x = np.arange(12)
    for y in (1.0, -1.0):
        ax.axhline(y, color=g3.INK, lw=0.5, ls=(0, (3, 2)), zorder=2)
    ax.axhline(0, color=g3.INK, lw=0.6, zorder=2)
    for k, name in (("PHS", "PHS"), ("BESS", "Battery storage")):
        col = g3.STACK_COL[k]
        ax.plot(x, norm(get(f"{prefix}{name} discharge [GW]")), color=col, lw=1.1, marker="o", ms=2.0, zorder=3)
        ax.plot(x, -norm(get(f"{prefix}{name} charging [GW]")), color=col, lw=1.1, marker="o", ms=2.0,
                ls=(0, (2, 1.2)), zorder=3)
    ax.set_xlim(-0.4, 11.4); ax.set_xticks(x, MON)
    ax.set_ylim(-1.75, 1.75)
    ax.set_yticks([-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5], ["1.5", "1.0", "0.5", "0", "0.5", "1.0", "1.5"])
    ax.grid(axis="y", **g3.GRID_B); ax.set_axisbelow(True)
    ax.text(11.3, 0.12, "Discharge", fontsize=g3.FS_PCT, color=g3.INK, ha="right", va="bottom")
    ax.text(11.3, -0.12, "Charging", fontsize=g3.FS_PCT, color=g3.INK, ha="right", va="top")
    ax.text(0.0, 0.55, "PHS", fontsize=g3.FS_SMALL, color=g3.STACK_COL["PHS"], ha="left", va="center")
    ax.text(1.6, 0.55, "Battery storage", fontsize=g3.FS_SMALL, color=g3.STACK_COL["BESS"], ha="left",
            va="center")
    if show_ylabel:
        ax.set_ylabel("Ratio to annual mean", labelpad=2)


def build_v4():
    W, H = g3.W, 152.0
    g3.H = H
    fig = plt.figure(figsize=(W * g3.MM, H * g3.MM))
    prof = g3.with_full_year(pd.read_csv(g3.DATA / "generation_profile_2050.csv"), "GW",
                             ["scenario", "hour", "group", "flow"])
    d = daily_profile()
    res = monthly_resource_storage()
    days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], float)
    norm = lambda v: np.asarray(v, float) / (np.asarray(v, float) * days).sum() * days.sum()
    get = lambda m: res[res.metric == m].sort_values("month")["value"].values
    X, CW = g3.COL_X, g3.COL_W
    yrow, hrow = 12.0, 30.0                       # bottom row d, e, f across the full width
    yc, hc = 61.0, 30.0
    yb, hb = yc + hc + 17.0, 34.0
    top = yb + hb
    # a
    cost_box = (24.0, 73.0, 66.0, top - 73.0)
    ax_c = g3.axes_mm(fig, *cost_box)
    cost = g3.panel_cost(ax_c)
    ax_c.set_xlim(-38, 36)
    ax_c.tick_params(axis="y", pad=3)
    dv = cost["delta_bnUSD"].values[:-1]
    ends = np.cumsum(np.r_[0.0, dv])
    xl, xr = ax_c.get_xlim()
    to_mm = lambda v: cost_box[0] + (v - xl) / (xr - xl) * cost_box[2]
    g3.add_icons(fig, ax_c, ["PHS", "BESS", "Solar", "Wind", "Gas", "Coal", "Hydro", "Other", None],
                 x_mm=[to_mm(v) - 3.1 for v in np.minimum(ends[:-1], ends[1:])] + [0.0], size=4.2)
    for t in ax_c.get_yticklabels():
        t.set_fontweight("bold")
    ax_c.get_yticklabels()[-1].set_visible(False)
    ax_c.annotate("Power system cost", xy=((cost_box[0] - 0.9) / W, len(ax_c.get_yticks()) - 1),
                  xycoords=("figure fraction", "data"), ha="right", va="center", fontsize=g3.FS_TICK,
                  fontweight="bold", color=g3.INK, annotation_clip=False)
    pct = {k: v for k, v in g3.gen_change_pct(prof, g3.FULL_YEAR).items() if k in KEY}
    # b, c
    ax_b = g3.axes_mm(fig, X, yb, CW, hb)
    g3.panel_profile(ax_b, prof, B, g3.FULL_YEAR, show_y=True, labels=False, header=False)
    g3.label_layers(ax_b, prof, B, g3.FULL_YEAR, pct=pct)
    g3.column_header(ax_b, [(B, g3.SC[B][0])])
    ax_b.set_xticks([0, 4, 8, 12, 16, 20])
    ax_b.set_xlabel("Hour of day", labelpad=1)
    ax_m = g3.axes_mm(fig, X, yc, CW, hc)
    annual = panel_monthly_area(ax_m, d)
    label_monthly_area(ax_m, d, pct)
    g3.column_header(ax_m, [(B, g3.SC[B][0])])
    # d, e, f
    pw, x_d, x_e, x_f = 44.0, 24.0, 86.0, 136.0
    ax_d = g3.axes_mm(fig, x_d, yrow, pw, hrow)
    ax_d._panel = "d"
    ax_e = g3.axes_mm(fig, x_e, yrow, pw, hrow)
    ax_f = g3.axes_mm(fig, x_f, yrow, pw, hrow)
    sol, wnd = norm(get("Solar PV capacity factor [%]")), norm(get("Wind capacity factor [%]"))
    panel_norm(ax_d, [("Solar PV", sol, g3.DARK["Solar"], "-"), ("Wind", wnd, g3.STACK_COL["Wind"], "-")],
               (0.0, 2.0))
    ax_d.set_yticks([0, 0.5, 1.0, 1.5, 2.0], ["0", "0.5", "1.0", "1.5", "2.0"])
    ax_d.set_ylabel("Ratio to annual mean", labelpad=2)
    ax_d.text(0.2, sol[0] + 0.12, "Solar PV", fontsize=g3.FS_SMALL, color=g3.DARK["Solar"], ha="left",
              va="bottom")
    ax_d.text(10.6, wnd[11] + 0.08, "Wind", fontsize=g3.FS_SMALL, color=g3.STACK_COL["Wind"], ha="right",
              va="bottom")
    g3.column_header(ax_d, [(B, g3.SC[B][0])])
    panel_storage_split(ax_e, get, norm, "", True)
    panel_storage_split(ax_f, get, norm, f"{U} ", False)
    g3.column_header(ax_e, [(B, g3.SC[B][0])])
    g3.column_header(ax_f, [(U, g3.SC[U][0])])
    # axis notes for b and c
    pitch = 1.2 * g3.FS_LABEL / 72 * 25.4
    x_note = X - 9.0
    for ax_, note in ((ax_b, "(hourly mean over 2050)"), (ax_m, "(monthly mean)")):
        pos = ax_.get_position()
        ym = (pos.y0 + pos.height / 2) * H
        fig.text((x_note - pitch) / W, ym / H, "Generation (+) and storage (−) [GW]", rotation=90,
                 fontsize=g3.FS_TICK, fontweight="bold", ha="center", va="center", color=g3.INK)
        fig.text(x_note / W, ym / H, note, rotation=90, fontsize=g3.FS_TICK, ha="center", va="center",
                 color=g3.INK)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    dl = min(t.get_window_extent(rend).x0 for t in ax_c.get_yticklabels() if t.get_visible() and t.get_text())
    xt = x_note - pitch - 1.5
    yt = top + 8.0
    g3.title(fig, dl / fig.dpi * 25.4, yt, "a", "Cost change due to public capital constraint")
    g3.title(fig, xt, yt, "b", "Daily generation and storage")
    g3.title(fig, xt, yc + hc + 9.5, "c", "Monthly generation and storage")
    yt2 = yrow + hrow + 8.0
    g3.title(fig, x_d - 12.0, yt2, "d", "Solar and wind resource")
    g3.title(fig, x_e - 12.0, yt2, "e", "Storage operation")
    g3.title(fig, x_f - 6.0, yt2, "f", "Storage operation")
    sheets = {"a_cost_change": cost, "c_monthly_profile": annual,
              "d_e_f_monthly": res.assign(note="d, e, f plot value / month-length-weighted annual mean; "
                                               "e, f charging drawn below zero")}
    return fig, sheets


def main_v4() -> None:
    out = g3.OUT.with_name(g3.OUT.name + "_v4_storage_split")
    out.mkdir(parents=True)
    g3.OUT = out
    fig, sheets = build_v4()
    g3.save_pub(fig, "fig3_v4_storage_split")
    with pd.ExcelWriter(out / "fig3_v4_data.xlsx") as xw:
        for name, d in sheets.items():
            d.to_excel(xw, sheet_name=name[:31], index=False)
    prov = out / "provenance"; prov.mkdir()
    for f in (Path(__file__), HERE / "generate_fig3.py", HERE / "prepare_fig3_data.py"):
        shutil.copy2(f, prov / f.name)
    print(f"wrote {out}")


# ---------------------------------------------------------------- variant 5 (2026-11-25): fleet, d by scenario
FLEET_DIS, FLEET_CHG = "#333333", "#8C8C8C"


def panel_fleet(ax: plt.Axes, get, norm, prefix: str, show_ylabel: bool) -> None:
    """Storage fleet (PHS + battery storage): monthly discharge and charging, each divided by its own
    month-length-weighted annual mean, on one axis (1 = annual average)."""
    x = np.arange(12)
    dis = get(f"{prefix}PHS discharge [GW]") + get(f"{prefix}Battery storage discharge [GW]")
    chg = get(f"{prefix}PHS charging [GW]") + get(f"{prefix}Battery storage charging [GW]")
    ax.axhline(1.0, color=g3.INK, lw=0.5, ls=(0, (3, 2)), zorder=2)
    ax.plot(x, norm(dis), color=FLEET_DIS, lw=1.1, marker="o", ms=2.0, zorder=4, label="Discharge")
    ax.plot(x, norm(chg), color=FLEET_CHG, lw=1.1, marker="o", ms=2.0, ls=(0, (2, 1.2)), zorder=3,
            label="Charging")
    ax.set_xlim(-0.4, 11.4); ax.set_xticks(x, MON)
    ax.set_ylim(0.6, 1.4); ax.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4], ["0.6", "0.8", "1.0", "1.2", "1.4"])
    ax.grid(axis="y", **g3.GRID_B); ax.set_axisbelow(True)
    ax.legend(loc="lower left", fontsize=g3.FS_PCT, frameon=False, handlelength=1.8, ncol=2, columnspacing=0.8,
              borderaxespad=0.2)
    if show_ylabel:
        ax.set_ylabel("Ratio to annual mean", labelpad=2)
    return pd.DataFrame({"month": x + 1, "discharge_GW": dis, "charging_GW": chg,
                         "discharge_ratio": norm(dis), "charging_ratio": norm(chg)})


def panel_cf_both(ax: plt.Axes, get, norm) -> None:
    x = np.arange(12)
    ax.axhline(1.0, color=g3.INK, lw=0.5, ls=(0, (3, 2)), zorder=2)
    for name, col in (("Solar PV", g3.DARK["Solar"]), ("Wind", g3.STACK_COL["Wind"])):
        for prefix, ls in (("", "-"), (f"{U} ", (0, (2, 1.2)))):
            ax.plot(x, norm(get(f"{prefix}{name} capacity factor [%]")), color=col, lw=1.1, ls=ls, marker="o",
                    ms=2.0, zorder=3)
    ax.set_xlim(-0.4, 11.4); ax.set_xticks(x, MON)
    ax.set_ylim(0, 2.0); ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0], ["0", "0.5", "1.0", "1.5", "2.0"])
    ax.grid(axis="y", **g3.GRID_B); ax.set_axisbelow(True)
    ax.set_ylabel("Ratio to annual mean", labelpad=2)
    sol = norm(get("Solar PV capacity factor [%]")); wnd = norm(get("Wind capacity factor [%]"))
    ax.text(0.2, sol[1] + 0.14, "Solar PV", fontsize=g3.FS_SMALL, color=g3.DARK["Solar"], ha="left", va="bottom")
    ax.text(10.6, wnd[11] + 0.08, "Wind", fontsize=g3.FS_SMALL, color=g3.STACK_COL["Wind"], ha="right",
            va="bottom")
    hd = [mpl.lines.Line2D([], [], color=g3.INK, lw=1.1, label="CONSTRAINED"),
          mpl.lines.Line2D([], [], color=g3.INK, lw=1.1, ls=(0, (2, 1.2)), label="UNCONSTRAINED")]
    ax.legend(handles=hd, loc="lower left", fontsize=g3.FS_PCT, frameon=False, handlelength=1.8, ncol=2,
              columnspacing=0.8, borderaxespad=0.2)


def main_v5() -> None:
    """v4 layout; d = capacity factors weighted by each scenario's 2050 capacity, e/f = storage fleet."""
    global panel_storage_split
    keep_split = panel_storage_split
    fleet_rows = {}

    def fleet(ax, get, norm, prefix, show_ylabel):
        fleet_rows[prefix or B] = panel_fleet(ax, get, norm, prefix, show_ylabel)
    panel_storage_split = fleet
    out = g3.OUT.with_name(g3.OUT.name + "_v5_fleet")
    out.mkdir(parents=True)
    g3.OUT = out
    fig, sheets = build_v4()
    panel_storage_split = keep_split
    # redraw panel d with both scenarios' weights
    res = monthly_resource_storage()
    days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], float)
    norm = lambda v: np.asarray(v, float) / (np.asarray(v, float) * days).sum() * days.sum()
    get = lambda m: res[res.metric == m].sort_values("month")["value"].values
    ax_d = next(a for a in fig.axes if getattr(a, "_panel", None) == "d")
    for art in list(ax_d.lines) + list(ax_d.texts):
        art.remove()
    panel_cf_both(ax_d, get, norm)
    g3.save_pub(fig, "fig3_v5_fleet")
    sheets["e_f_storage_fleet"] = pd.concat([d.assign(scenario=k.strip()) for k, d in fleet_rows.items()])
    with pd.ExcelWriter(out / "fig3_v5_data.xlsx") as xw:
        for name, d in sheets.items():
            d.to_excel(xw, sheet_name=name[:31], index=False)
    prov = out / "provenance"; prov.mkdir()
    for f in (Path(__file__), HERE / "generate_fig3.py", HERE / "prepare_fig3_data.py"):
        shutil.copy2(f, prov / f.name)
    print(f"wrote {out}")
