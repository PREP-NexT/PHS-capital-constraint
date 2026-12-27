#!/usr/bin/env python3
"""Fig. 3 split into two figures (variant, 2026-11-25, user).

Impact     a = cost change (as the main Fig. 3a); b = change in 2050 annual generation by technology
           (CONSTRAINED - UNCONSTRAINED, TWh), rows aligned with a; storage rows = discharge; total row =
           generation excluding storage discharge.
Mechanism  a = solar PV and wind capacity factor by month relative to the annual mean (weights: each scenario's
           2050 installed capacity by country); b = storage fleet (PHS + battery storage) discharge and charging
           by month relative to the annual mean, both scenarios; a and b left-aligned. c = monthly generation
           and storage (mean GW) as stacked bars, CONSTRAINED (top, with change vs UNCONSTRAINED) and
           UNCONSTRAINED (bottom).
Writes ../02_runs/<ts>_split_variant/ (03_uptodate untouched). Data: daily_profile_2050.csv and
monthly_resource_storage_2050.csv (built by variant_fig3_annual.py).
Usage: python variant_fig3_split.py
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
import generate_fig3 as g3            # noqa: E402
import variant_fig3_annual as va      # noqa: E402

B, U = va.B, va.U
DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], float)
ROWS = ["PHS", "BESS", "Solar", "Wind", "Gas", "Coal", "Hydro", "Other"]
STORAGE = ("PHS", "BESS")
SC_LS = {B: "-", U: (0, (2, 1.2))}


def norm(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / ((v * DAYS).sum() / DAYS.sum())


def tech_col(k: str):
    a_ = g3.alpha(k)                                   # same tints as panel a's bars
    return a_ * np.array(mpl.colors.to_rgb(g3.TECH[k])) + (1 - a_)


def cost_panel(fig, box) -> tuple[plt.Axes, pd.DataFrame]:
    ax = g3.axes_mm(fig, *box)
    cost = g3.panel_cost(ax)
    ax.set_xlim(-38, 36)
    ax.tick_params(axis="y", pad=3)
    ends = np.cumsum(np.r_[0.0, cost["delta_bnUSD"].values[:-1]])
    xl, xr = ax.get_xlim()
    to_mm = lambda v: box[0] + (v - xl) / (xr - xl) * box[2]
    g3.add_icons(fig, ax, ROWS + [None], x_mm=[to_mm(v) - 3.1 for v in np.minimum(ends[:-1], ends[1:])] + [0.0],
                 size=4.2)
    for t in ax.get_yticklabels():
        t.set_fontweight("bold")
    ax.get_yticklabels()[-1].set_visible(False)
    ax.annotate("Power system cost", xy=((box[0] - 0.9) / g3.W, len(ax.get_yticks()) - 1),
                xycoords=("figure fraction", "data"), ha="right", va="center", fontsize=g3.FS_TICK,
                fontweight="bold", color=g3.INK, annotation_clip=False)
    return ax, cost


def generation_change(d: pd.DataFrame) -> pd.DataFrame:
    g = d[d.flow == "generation"].groupby(["scenario", "group"])["GW"].sum().unstack("scenario") * 24 / 1e3
    g = g.reindex(ROWS).fillna(0)                                     # TWh in 2050
    g["delta_TWh"] = g[B] - g[U]
    tot = g.drop(index=list(STORAGE)).sum()
    g.loc["Total"] = tot
    return g


def panel_generation(ax: plt.Axes, ax_ref: plt.Axes, g: pd.DataFrame) -> None:
    h = 0.62 * 0.7
    for i, k in enumerate(ROWS):
        v = g.loc[k, "delta_TWh"]
        ax.barh(i, v, height=h, color=tech_col(k), lw=0, zorder=3)
        if abs(v) >= 40:
            ax.text(v / 2, i, f"{v:+,.0f}", fontsize=g3.FS_SMALL, ha="center", va="center", fontweight="bold",
                    color="white" if k in STORAGE else g3.INK, zorder=5)
        else:
            ax.text(v + (4 if v >= 0 else -4), i, f"{v:+,.0f}" if round(v) else "0", fontsize=g3.FS_SMALL,
                    ha="left" if v >= 0 else "right", va="center", color=g3.INK)
    i = len(ROWS)
    v = g.loc["Total", "delta_TWh"]
    with mpl.rc_context({"hatch.linewidth": 1.0}):
        ax.barh(i, v, height=h, facecolor=g3.SC[B][0], edgecolor="white", hatch="////", lw=0, zorder=3)
    ax.text(v - 4, i, f"{v:+,.0f}\n({100 * v / g.loc['Total', U]:+.0f}%)", fontsize=g3.FS_SMALL, ha="right",
            va="center", fontweight="bold", color=g3.INK, linespacing=1.05)
    ax.set_ylim(*ax_ref.get_ylim())
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=g3.INK, lw=0.6, zorder=4)
    ax.set_xlim(-200, 140)
    ax.set_xticks([-200, -100, 0, 100])
    ax.set_xticklabels([f"{t:,}" for t in (-200, -100, 0, 100)])
    ax.set_xlabel("Change in 2050 generation [TWh]", labelpad=2)
    ax.annotate("(CONSTRAINED − UNCONSTRAINED)", xy=(0.5, 0), xycoords="axes fraction", xytext=(0, -24.5),
                textcoords="offset points", ha="center", va="top", fontsize=g3.FS_LABEL, color=g3.INK)
    ax.text(4, i, "Generation excluding\nstorage discharge", fontsize=g3.FS_PCT, color=g3.INK, ha="left",
            va="center", linespacing=1.05)


def build_impact():
    W, H = g3.W, 96.0
    g3.H = H
    fig = plt.figure(figsize=(W * g3.MM, H * g3.MM))
    d = va.daily_profile()
    box = (24.0, 22.0, 66.0, 62.0)
    ax_a, cost = cost_panel(fig, box)
    g = generation_change(d)
    ax_b = g3.axes_mm(fig, 112.0, box[1], 66.0, box[3])
    panel_generation(ax_b, ax_a, g)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    dl = min(t.get_window_extent(rend).x0 for t in ax_a.get_yticklabels() if t.get_visible() and t.get_text())
    g3.title(fig, dl / fig.dpi * 25.4, H - 5.0, "a", "Cost change due to public capital constraint")
    g3.title(fig, 104.0, H - 5.0, "b", "Generation change in 2050")
    return fig, {"a_cost_change": cost, "b_generation_change_TWh": g.reset_index().rename(columns={"index": "group"})}


def label_column(ax: plt.Axes, gen: pd.DataFrame, pct: dict | None) -> None:
    x_end, x_lab = 11.39, 11.85
    lo, items = 0.0, []
    for k in g3.STACK:
        if k not in gen:
            continue
        v = float(gen[k].iloc[-1])
        if k in va.NAMES:
            items.append((k, lo + v / 2))
        lo += v
    items.sort(key=lambda it: -it[1])
    gap_y = 40.0 if pct else 26.0
    ys = [it[1] for it in items]
    for j in range(1, len(ys)):
        ys[j] = min(ys[j], ys[j - 1] - gap_y)
    shift = max(0.0, -55.0 - ys[-1])
    ys = [y + shift for y in ys]
    for (k, ym), y in zip(items, ys):
        yl = y + (8 if pct else 0)
        ax.plot([x_end, x_lab - 0.1], [ym, yl], color=g3.LEADER, lw=0.45, zorder=6, clip_on=False)
        ax.text(x_lab, yl, va.NAMES[k], fontsize=g3.FS_SMALL, color=g3.INK, ha="left", va="center", zorder=7,
                clip_on=False)
        if pct:
            ax.text(x_lab, y - 10, g3.pct_text(pct[k]), fontsize=g3.FS_PCT, color=g3.INK, ha="left",
                    va="center", zorder=7, clip_on=False)


def panel_bars(ax: plt.Axes, d: pd.DataFrame, scen: str, pct: dict | None, show_x: bool) -> pd.DataFrame:
    gen, chg = va.series(d, scen, "generation", True), va.series(d, scen, "charging", True)
    x = np.arange(12)
    bottom = np.zeros(12)
    for k in g3.STACK:
        if k in gen:
            ax.bar(x, gen[k].values, bottom=bottom, width=0.78, color=tech_col(k) if k in g3.TECH else
                   g3.STACK_COL[k], lw=0, zorder=2)
            bottom = bottom + gen[k].values
    neg = np.zeros(12)
    for k in STORAGE:
        if k in chg:
            with mpl.rc_context({"hatch.linewidth": 0.5}):
                ax.bar(x, chg[k].values, bottom=neg, width=0.78, facecolor="white", edgecolor=g3.STACK_COL[k],
                       hatch="//////", lw=0.5, zorder=2)
            neg = neg + chg[k].values
    ax.axhline(0, color=g3.INK, lw=0.5, zorder=3)
    ax.set_xlim(-0.6, 11.6 + 4.6)
    ax.spines["bottom"].set_bounds(-0.6, 11.6)
    ax.set_xticks(x, va.MON if show_x else [""] * 12)
    ax.set_ylim(-80, 230); ax.set_yticks([-50, 0, 100, 200], ["-50", "0", "100", "200"])
    ax.grid(axis="y", **g3.GRID_B); ax.set_axisbelow(True)
    g3.column_header(ax, [(scen, g3.SC[scen][0])])
    label_column(ax, gen, pct)
    out = pd.concat([gen.assign(flow="generation"), chg.assign(flow="charging")]).assign(scenario=scen)
    out.index.name = "month"
    return out.reset_index()


def build_mechanism():
    W, H = g3.W, 118.0
    g3.H = H
    fig = plt.figure(figsize=(W * g3.MM, H * g3.MM))
    d = va.daily_profile()
    res = va.monthly_resource_storage()
    get = lambda m: res[res.metric == m].sort_values("month")["value"].values
    prof = g3.with_full_year(pd.read_csv(g3.DATA / "generation_profile_2050.csv"), "GW",
                             ["scenario", "hour", "group", "flow"])
    pct = {k: v for k, v in g3.gen_change_pct(prof, g3.FULL_YEAR).items() if k in va.KEY}
    x0, lw_, lh = 17.0, 66.0, 36.0
    ya, yb = 66.0, 13.0
    # a: resource
    ax_a = g3.axes_mm(fig, x0, ya, lw_, lh)
    x = np.arange(12)
    ax_a.axhline(1.0, color=g3.INK, lw=0.5, ls=(0, (3, 2)), zorder=2)
    for name, col in (("Solar PV", g3.DARK["Solar"]), ("Wind", g3.STACK_COL["Wind"])):
        for scen in (B, U):
            pre = "" if scen == B else f"{U} "
            ax_a.plot(x, norm(get(f"{pre}{name} capacity factor [%]")), color=col, lw=1.1, ls=SC_LS[scen],
                      marker="o", ms=2.0, zorder=3)
    sol, wnd = norm(get("Solar PV capacity factor [%]")), norm(get("Wind capacity factor [%]"))
    ax_a.text(1.2, sol[1] + 0.12, "Solar PV", fontsize=g3.FS_SMALL, color=g3.DARK["Solar"], ha="left",
              va="bottom")
    ax_a.text(10.6, wnd[11] + 0.08, "Wind", fontsize=g3.FS_SMALL, color=g3.STACK_COL["Wind"], ha="right",
              va="bottom")
    ax_a.set_ylim(0, 2.0); ax_a.set_yticks([0, 0.5, 1.0, 1.5, 2.0], ["0", "0.5", "1.0", "1.5", "2.0"])
    ax_a.set_ylabel("Capacity factor\n(ratio to annual mean)", labelpad=2, linespacing=1.1)
    # b: storage fleet, both scenarios
    ax_b = g3.axes_mm(fig, x0, yb, lw_, lh)
    ax_b.axhline(1.0, color=g3.INK, lw=0.5, ls=(0, (3, 2)), zorder=2)
    fleet = []
    for scen in (B, U):
        pre = "" if scen == B else f"{U} "
        dis = get(f"{pre}PHS discharge [GW]") + get(f"{pre}Battery storage discharge [GW]")
        chg = get(f"{pre}PHS charging [GW]") + get(f"{pre}Battery storage charging [GW]")
        ax_b.plot(x, norm(dis), color=g3.SC[scen][0], lw=1.1, marker="o", ms=2.0, zorder=3)
        ax_b.plot(x, norm(chg), color=g3.SC[scen][0], lw=1.1, ls=(0, (2, 1.2)), marker="o", ms=2.0, zorder=3)
        fleet.append(pd.DataFrame({"scenario": scen, "month": x + 1, "discharge_GW": dis, "charging_GW": chg,
                                   "discharge_ratio": norm(dis), "charging_ratio": norm(chg)}))
    ax_b.set_ylim(0.4, 1.4); ax_b.set_yticks([0.4, 0.6, 0.8, 1.0, 1.2, 1.4],
                                             ["0.4", "0.6", "0.8", "1.0", "1.2", "1.4"])
    ax_b.set_ylabel("Storage fleet energy\n(ratio to annual mean)", labelpad=2, linespacing=1.1)
    for ax_ in (ax_a, ax_b):
        ax_.set_xlim(-0.4, 11.4); ax_.set_xticks(x, va.MON)
        ax_.grid(axis="y", **g3.GRID_B); ax_.set_axisbelow(True)
    hd_a = [mpl.lines.Line2D([], [], color=g3.INK, lw=1.1, ls=SC_LS[s], label=f"{s} weights") for s in (B, U)]
    ax_a.legend(handles=hd_a, loc="lower left", fontsize=g3.FS_PCT, frameon=False, handlelength=1.8, ncol=2,
                columnspacing=0.8, borderaxespad=0.2)
    hd_b = [mpl.lines.Line2D([], [], color=g3.SC[B][0], lw=1.1, label=B),
            mpl.lines.Line2D([], [], color=g3.SC[U][0], lw=1.1, label=U),
            mpl.lines.Line2D([], [], color=g3.INK, lw=1.1, label="Discharge"),
            mpl.lines.Line2D([], [], color=g3.INK, lw=1.1, ls=(0, (2, 1.2)), label="Charging")]
    ax_b.legend(handles=hd_b, loc="lower left", fontsize=g3.FS_PCT, frameon=False, handlelength=1.8, ncol=2,
                columnspacing=0.8, labelspacing=0.2, borderaxespad=0.2)
    # c: monthly stacked bars, two scenarios
    xc, cw, ch = 110.0, 52.0, 40.0
    ax_c1 = g3.axes_mm(fig, xc, ya - 4.0, cw, ch)
    ax_c2 = g3.axes_mm(fig, xc, yb, cw, ch)
    s1 = panel_bars(ax_c1, d, B, pct, show_x=False)
    s2 = panel_bars(ax_c2, d, U, None, show_x=True)
    ymid = (yb + ya - 4.0 + ch) / 2
    fig.text((xc - 11.0) / W, ymid / H, "Generation (+) and storage (−) [GW]", rotation=90, fontsize=g3.FS_TICK,
             fontweight="bold", ha="center", va="center", color=g3.INK)
    fig.text((xc - 7.6) / W, ymid / H, "(monthly mean in 2050)", rotation=90, fontsize=g3.FS_TICK,
             ha="center", va="center", color=g3.INK)
    top = H - 5.0
    g3.title(fig, 2.0, top, "a", "Solar and wind resource")
    g3.title(fig, 2.0, yb + lh + 6.5, "b", "Storage operation")
    g3.title(fig, xc - 14.0, top, "c", "Monthly generation and storage")
    sheets = {"a_capacity_factor": res[res.metric.str.contains("capacity factor")],
              "b_storage_fleet": pd.concat(fleet), "c_monthly_profile": pd.concat([s1, s2])}
    return fig, sheets


def main() -> None:
    out = g3.OUT.with_name(g3.OUT.name + "_split_variant")
    out.mkdir(parents=True)
    g3.OUT = out
    for stem, builder in (("fig3_impact", build_impact), ("fig3_mechanism", build_mechanism)):
        fig, sheets = builder()
        g3.save_pub(fig, stem)
        with pd.ExcelWriter(out / f"{stem}_data.xlsx") as xw:
            for name, d in sheets.items():
                d.to_excel(xw, sheet_name=name[:31], index=False)
    prov = out / "provenance"; prov.mkdir()
    for f in (Path(__file__), HERE / "variant_fig3_annual.py", HERE / "generate_fig3.py"):
        shutil.copy2(f, prov / f.name)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- Mechanism v2 (2026-11-25, user)
CHG_COL, DIS_COL = "#000000", "#9A9A9A"          # b: charging black, discharge gray
SEASONS = [("Dry (Nov–Apr)", "Dry season (Nov–Apr)"), ("Monsoon (May–Oct)", "Monsoon season (May–Oct)")]


def fleet_panel(ax: plt.Axes, get, scen: str, show_x: bool, legend: bool) -> pd.DataFrame:
    x = np.arange(12)
    pre = "" if scen == B else f"{U} "
    dis = get(f"{pre}PHS discharge [GW]") + get(f"{pre}Battery storage discharge [GW]")
    chg = get(f"{pre}PHS charging [GW]") + get(f"{pre}Battery storage charging [GW]")
    ax.axhline(1.0, color=g3.INK, lw=0.5, ls=(0, (3, 2)), zorder=2)
    ax.plot(x, norm(chg), color=CHG_COL, lw=1.1, marker="o", ms=2.0, zorder=4, label="Charging")
    ax.plot(x, norm(dis), color=DIS_COL, lw=1.1, marker="o", ms=2.0, zorder=3, label="Discharge")
    ax.set_xlim(-0.4, 11.4); ax.set_xticks(x, va.MON if show_x else [""] * 12)
    ax.set_ylim(0.7, 1.35); ax.set_yticks([0.8, 1.0, 1.2], ["0.8", "1.0", "1.2"])
    ax.grid(axis="y", **g3.GRID_B); ax.set_axisbelow(True)
    g3.column_header(ax, [(scen, g3.SC[scen][0])])
    if legend:
        ax.legend(loc="upper right", fontsize=g3.FS_PCT, frameon=False, handlelength=1.6, ncol=2,
                  columnspacing=0.8, borderaxespad=0.1)
    return pd.DataFrame({"scenario": scen, "month": x + 1, "discharge_GW": dis, "charging_GW": chg,
                         "discharge_ratio": norm(dis), "charging_ratio": norm(chg)})


def build_mechanism2():
    W, H = g3.W, 138.0
    g3.H = H
    fig = plt.figure(figsize=(W * g3.MM, H * g3.MM))
    res = va.monthly_resource_storage()
    get = lambda m: res[res.metric == m].sort_values("month")["value"].values
    prof = pd.read_csv(g3.DATA / "generation_profile_2050.csv")
    x0, lw_ = 17.0, 66.0
    ya, ha = 94.0, 32.0
    yb2, yb1, hb = 23.0, 54.0, 24.0
    # a: resource (as before)
    ax_a = g3.axes_mm(fig, x0, ya, lw_, ha)
    x = np.arange(12)
    ax_a.axhline(1.0, color=g3.INK, lw=0.5, ls=(0, (3, 2)), zorder=2)
    for name, col in (("Solar PV", g3.DARK["Solar"]), ("Wind", g3.STACK_COL["Wind"])):
        for scen in (B, U):
            pre = "" if scen == B else f"{U} "
            ax_a.plot(x, norm(get(f"{pre}{name} capacity factor [%]")), color=col, lw=1.1, ls=SC_LS[scen],
                      marker="o", ms=2.0, zorder=3)
    sol, wnd = norm(get("Solar PV capacity factor [%]")), norm(get("Wind capacity factor [%]"))
    ax_a.text(1.2, sol[1] + 0.12, "Solar PV", fontsize=g3.FS_SMALL, color=g3.DARK["Solar"], ha="left",
              va="bottom")
    ax_a.text(10.6, wnd[11] + 0.08, "Wind", fontsize=g3.FS_SMALL, color=g3.STACK_COL["Wind"], ha="right",
              va="bottom")
    ax_a.set_xlim(-0.4, 11.4); ax_a.set_xticks(x, va.MON)
    ax_a.set_ylim(0, 2.0); ax_a.set_yticks([0, 0.5, 1.0, 1.5, 2.0], ["0", "0.5", "1.0", "1.5", "2.0"])
    ax_a.grid(axis="y", **g3.GRID_B); ax_a.set_axisbelow(True)
    ax_a.set_ylabel("Capacity factor\n(ratio to annual mean)", labelpad=2, linespacing=1.1)
    hd_a = [mpl.lines.Line2D([], [], color=g3.INK, lw=1.1, ls=SC_LS[s], label=f"{s} weights") for s in (B, U)]
    ax_a.legend(handles=hd_a, loc="lower left", fontsize=g3.FS_PCT, frameon=False, handlelength=1.8, ncol=2,
                columnspacing=0.8, borderaxespad=0.2)
    # b: storage fleet, UNCONSTRAINED then CONSTRAINED
    ax_b1 = g3.axes_mm(fig, x0, yb1, lw_, hb)
    ax_b2 = g3.axes_mm(fig, x0, yb2, lw_, hb)
    f1 = fleet_panel(ax_b1, get, U, show_x=False, legend=True)
    f2 = fleet_panel(ax_b2, get, B, show_x=True, legend=False)
    fig.text((x0 - 11.0) / W, (yb2 + yb1 + hb) / 2 / H, "Storage fleet energy\n(ratio to annual mean)",
             rotation=90, fontsize=g3.FS_TICK, fontweight="bold", ha="center", va="center", color=g3.INK,
             linespacing=1.1)
    # c: daily profiles, seasons (columns) x scenarios (rows)
    xc, cw, gapx = 112.0, 32.5, 3.5
    ch, yc2, yc1 = 44.0, 23.0, 23.0 + 44.0 + 8.0
    axes_c, out_c = {}, []
    for j, (season, head) in enumerate(SEASONS):
        for scen, yy in ((U, yc1), (B, yc2)):
            ax = g3.axes_mm(fig, xc + j * (cw + gapx), yy, cw, ch)
            g3.panel_profile(ax, prof, scen, season, show_y=j == 0, labels=False, header=False)
            ax.set_xticks([0, 6, 12, 18], ["0", "6", "12", "18"] if scen == B else [""] * 4)
            if j == 0:
                g3.column_header(ax, [(scen, g3.SC[scen][0])])
            axes_c[(scen, j)] = ax
        fig.text((xc + j * (cw + gapx) + cw / 2) / W, (yc1 + ch + 5.0) / H, head, fontsize=g3.FS_TICK,
                 fontweight="bold", ha="center", va="bottom", color=g3.INK)
    names = [("PHS", "PHS"), ("BESS", "Battery storage"), ("Solar", "Solar PV"), ("Wind", "Wind"),
             ("Hydro", "Hydropower"), ("Other", "Bioenergy & geothermal"), ("Gas", "Gas"), ("Coal", "Coal")]
    hd = []
    for k, n in names:
        a_ = 1.0 if k in STORAGE else g3.ALPHA_A.get(k, g3.PALE)
        hd.append(mpl.patches.Patch(facecolor=a_ * np.array(mpl.colors.to_rgb(g3.STACK_COL[k])) + (1 - a_),
                                    edgecolor="none", label=n))
    hd += [mpl.patches.Patch(facecolor="white", edgecolor=g3.STACK_COL[k], hatch="//////", lw=0.6,
                             label=f"{n} charging") for k, n in (("PHS", "PHS"), ("BESS", "Battery storage"))]
    fig.legend(handles=hd, loc="lower left", bbox_to_anchor=(17.0 / W, 1.0 / H), ncol=5, fontsize=g3.FS_PCT,
               frameon=False, handlelength=1.2, handleheight=0.8, columnspacing=1.0, labelspacing=0.3,
               borderaxespad=0)
    out_c = prof[prof.season.isin([s for s, _ in SEASONS])]
    fig.text((xc - 11.0) / W, (yc2 + yc1 + ch) / 2 / H, "Generation (+) and storage (−) [GW]", rotation=90,
             fontsize=g3.FS_TICK, fontweight="bold", ha="center", va="center", color=g3.INK)
    fig.text((xc - 7.6) / W, (yc2 + yc1 + ch) / 2 / H, "(hourly mean over the season, 2050)", rotation=90,
             fontsize=g3.FS_TICK, ha="center", va="center", color=g3.INK)
    fig.text((xc + cw + gapx / 2) / W, 13.5 / H, "Hour of day", fontsize=g3.FS_TICK, fontweight="bold",
             ha="center", va="bottom", color=g3.INK)
    top = H - 5.0
    g3.title(fig, 2.0, top, "a", "Solar and wind resource")
    g3.title(fig, 2.0, yb1 + hb + 6.5, "b", "Storage operation")
    g3.title(fig, xc - 14.0, top, "c", "Daily generation and storage by season")
    return fig, {"a_capacity_factor": res[res.metric.str.contains("capacity factor")],
                 "b_storage_fleet": pd.concat([f1, f2]), "c_seasonal_daily_profile": out_c}


def seasonal_labels(ax: plt.Axes, prof: pd.DataFrame, scen: str, season: str) -> None:
    """Compact technology key inside one subpanel (the other three share colours and order)."""
    q = prof[(prof.scenario == scen) & (prof.season == season) & (prof.flow == "generation")]
    gen = q.pivot(index="hour", columns="group", values="GW").reindex(range(24)).fillna(0)
    lo = 0.0
    for k in g3.STACK:
        if k not in gen:
            continue
        v = float(gen[k].iloc[2])
        if k in ("Wind", "PHS") and v > 25:
            ax.text(2.0, lo + v / 2, "Wind" if k == "Wind" else "PHS", fontsize=g3.FS_PCT,
                    color="white" if k == "PHS" else g3.INK, ha="left", va="center", zorder=7)
        lo += v
    ax.text(12, 140, "Solar PV", fontsize=g3.FS_PCT, color=g3.INK, ha="center", va="center", zorder=7)
    ax.text(12, -60, "Storage\ncharging", fontsize=g3.FS_PCT, color=g3.INK, ha="center", va="center", zorder=7,
            linespacing=1.0, bbox=dict(fc="white", ec="none", pad=0.4))


def main2() -> None:
    out = g3.OUT.with_name(g3.OUT.name + "_split_variant2")
    out.mkdir(parents=True)
    g3.OUT = out
    for stem, builder in (("fig3_impact", build_impact), ("fig3_mechanism", build_mechanism2)):
        fig, sheets = builder()
        g3.save_pub(fig, stem)
        with pd.ExcelWriter(out / f"{stem}_data.xlsx") as xw:
            for name, d in sheets.items():
                d.to_excel(xw, sheet_name=name[:31], index=False)
    prov = out / "provenance"; prov.mkdir()
    for f in (Path(__file__), HERE / "variant_fig3_annual.py", HERE / "generate_fig3.py"):
        shutil.copy2(f, prov / f.name)
    print(f"wrote {out}")


# ---------------------------------------------------------------- Impact v2 / Mechanism v3 (2026-11-25, user)
IMPACT_W, IMPACT_H = 150.0, 120.0


def panel_generation_waterfall(fig, ax: plt.Axes, ax_ref: plt.Axes, g: pd.DataFrame, box) -> None:
    """Waterfall of the 2050 generation change by technology (TWh/year), total = sum of all rows (storage rows =
    discharge); value labels outside small bars; icons left of the bar, or left of the label for small negative bars
    (Solar PV, Coal; user 2026-12-23)."""
    h = 0.62 * 0.7
    vals = [float(g.loc[k, "delta_TWh"]) for k in ROWS]
    total = float(sum(vals))
    left, icon_x = 0.0, []
    xl, xr = -210.0, 50.0                                       # v3 (2026-12-23): data -161 to 0 TWh
    to_mm = lambda v: box[0] + (v - xl) / (xr - xl) * box[2]
    ax.set_xlim(xl, xr); ax.set_ylim(*ax_ref.get_ylim())      # final limits first: label extents are measured
    for i, (k, v) in enumerate(zip(ROWS, vals)):
        ax.barh(i, v, left=left, height=h, color="white", lw=0, zorder=2.5)
        ax.barh(i, v, left=left, height=h, color=tech_col(k), lw=0, zorder=3)
        lo, hi = min(left, left + v), max(left, left + v)
        if abs(v) >= 40:                                       # label inside, icon left of the bar
            ax.text(left + v / 2, i, f"{v:+,.0f}", fontsize=g3.FS_SMALL, ha="center", va="center",
                    fontweight="bold", color="white" if k in STORAGE else g3.INK, zorder=5)
            icon_x.append(to_mm(lo) - 3.1)
        elif v >= 0:                                           # label right, icon left
            ax.text(hi + 3, i, f"{v:+,.0f}" if round(v) else "0", fontsize=g3.FS_SMALL, ha="left", va="center",
                    color=g3.INK, fontweight="bold" if abs(v) >= 10 else "normal")   # wind bold (user)
            icon_x.append(to_mm(lo) - 3.1)
        else:                                                  # label left, icon left of the label (user 2026-12-23)
            t = ax.text(lo - 3, i, f"{v:+,.0f}" if round(v) else "0", fontsize=g3.FS_SMALL, ha="right",
                        va="center", color=g3.INK, fontweight="bold" if abs(v) >= 10 else "normal")
            fig.canvas.draw()
            x0_mm = t.get_window_extent(fig.canvas.get_renderer()).x0 / fig.dpi * 25.4
            icon_x.append(x0_mm - 2.9)
        if i < len(ROWS) - 1:
            ax.plot([left + v] * 2, [i + h / 2, i + 1 - h / 2], color=g3.GREY, lw=0.4, zorder=2)
        left += v
    i = len(ROWS)
    ax.plot([left] * 2, [i - 1 + h / 2, i - h / 2], color=g3.GREY, lw=0.4, zorder=2)
    with mpl.rc_context({"hatch.linewidth": 1.0}):
        ax.barh(i, total, height=h, facecolor=g3.SC[B][0], edgecolor="white", hatch="////", lw=0, zorder=3)
    base = float(g[U].sum() - g.loc["Total", U])               # UNCONSTRAINED generation incl. storage discharge
    ax.text(total - 3, i, f"{total:+,.0f}\n({100 * total / base:+.0f}%)", fontsize=g3.FS_SMALL, ha="right",
            va="center", fontweight="bold", color=g3.INK, linespacing=1.05)
    ax.set_ylim(*ax_ref.get_ylim())
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=g3.INK, lw=0.6, zorder=4)
    ax.set_xlim(xl, xr)
    ax.set_xticks([-200, -100, 0])
    ax.set_xticklabels(["-200", "-100", "0"])
    ax.set_xlabel("Change in generation in 2050 [TWh/year]", labelpad=2)
    ax.annotate("(CONSTRAINED − UNCONSTRAINED)", xy=(0.5, 0), xycoords="axes fraction", xytext=(0, -24.5),
                textcoords="offset points", ha="center", va="top", fontsize=g3.FS_LABEL, color=g3.INK)
    g3.add_icons(fig, ax, ROWS + [None], x_mm=icon_x + [0.0], size=4.2)


def build_impact2():
    W0 = g3.W
    W, H = IMPACT_W, IMPACT_H
    g3.W, g3.H = W, H
    fig = plt.figure(figsize=(W * g3.MM, H * g3.MM))
    d = va.daily_profile()
    box = (24.0, 22.0, 52.0, H - 32.0)
    ax_a, cost = cost_panel(fig, box)
    g = generation_change(d)
    box_b = (86.0, box[1], 60.0, box[3])
    ax_b = g3.axes_mm(fig, *box_b)
    panel_generation_waterfall(fig, ax_b, ax_a, g, box_b)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    dl = min(t.get_window_extent(rend).x0 for t in ax_a.get_yticklabels() if t.get_visible() and t.get_text())
    g3.title(fig, dl / fig.dpi * 25.4, H - 5.0, "a", "Cost change due to public capital constraint")
    g3.title(fig, 84.0, H - 5.0, "b", "Generation change")
    g3.W = W0
    sheet = g.reset_index().rename(columns={"index": "group"})
    return fig, {"a_cost_change": cost, "b_generation_change_TWh": sheet}


C_LABELS = {  # (scenario, season index) -> [(text, x_hour, y_GW, band key or None, leader hour)]
}


def c_labels(ax: plt.Axes, prof: pd.DataFrame, scen: str, season: str, which: list[str]) -> None:
    """Direct technology labels inside one c subpanel (user 2026-11-25: battery storage and its charging in
    CONSTRAINED dry, gas in CONSTRAINED monsoon, all others in UNCONSTRAINED dry)."""
    q = prof[(prof.scenario == scen) & (prof.season == season)]
    gen = q[q.flow == "generation"].pivot(index="hour", columns="group", values="GW").reindex(range(24)).fillna(0)
    chg = q[q.flow == "charging"].pivot(index="hour", columns="group", values="GW").reindex(range(24)).fillna(0)
    lo, band = np.zeros(24), {}
    for k in g3.STACK:
        v = gen[k].values if k in gen else np.zeros(24)
        band[k] = (lo.copy(), lo + v)
        lo = lo + v
    mid = lambda k, h: float((band[k][0][int(round(h))] + band[k][1][int(round(h))]) / 2)
    fs = dict(fontsize=g3.FS_PCT, zorder=7)
    lead = dict(color=g3.LEADER, lw=0.45, zorder=6)

    def leader(text, xt, yt, k, h, ha="left"):
        ax.text(xt, yt, text, ha=ha, va="center", color=g3.INK, **fs)
        ax.plot([h, h], [yt + (8 if yt < mid(k, h) else -8), mid(k, h)], **lead)

    for w in which:
        if w == "PHS":
            ax.text(2.5, mid("PHS", 2), "PHS", ha="center", va="center", color="white", **fs)
        elif w == "Solar":
            ax.text(12, 160, "Solar PV", ha="center", va="center", color=g3.INK, **fs)
        elif w == "Wind":
            ax.text(2.5, mid("Wind", 2), "Wind", ha="center", va="center", color=g3.INK, **fs)
        elif w == "Hydro":
            leader("Hydropower", 0.4, -138, "Hydro", 1.0)
        elif w == "Coal":
            leader("Coal", 0.4, -170, "Coal", 3.0)
        elif w == "Other":
            ax.text(23.4, -120, "Bioenergy &\ngeothermal", ha="right", va="center", color=g3.INK,
                    linespacing=1.0, **fs)
            ax.plot([21, 21], [-100, mid("Other", 21)], **lead)
        elif w == "PHS charging":
            ax.text(12, -60, "PHS\ncharging", ha="center", va="center", color=g3.INK, linespacing=1.0,
                    bbox=dict(fc="white", ec="none", pad=0.3), **fs)
        elif w == "BESS":
            hb = max(range(18, 23), key=lambda i: band["BESS"][1][i] - band["BESS"][0][i])
            ax.text(23.4, 215, "Battery\nstorage", ha="right", va="center", color=g3.INK, linespacing=1.0, **fs)
            ax.plot([hb, hb], [195, mid("BESS", hb)], **lead)
        elif w == "BESS charging":
            hc = int(np.argmin(chg["BESS"].values)) if "BESS" in chg else 12
            yb = float(chg["PHS"].values[hc] + chg["BESS"].values[hc] / 2) if "PHS" in chg else -100
            ax.text(23.4, -150, "Battery storage\ncharging", ha="right", va="center", color=g3.INK,
                    linespacing=1.0, **fs)
            ax.plot([16.5, hc + 1.5], [-140, yb], **lead)
        elif w == "Gas":
            ax.text(23.4, -45, "Gas", ha="right", va="center", color=g3.INK, **fs)
            ax.plot([21, 21], [-35, mid("Gas", 21)], **lead)


def build_mechanism3():
    W, H = g3.W, 132.0
    g3.H = H
    fig = plt.figure(figsize=(W * g3.MM, H * g3.MM))
    res = va.monthly_resource_storage()
    get = lambda m: res[res.metric == m].sort_values("month")["value"].values
    prof = pd.read_csv(g3.DATA / "generation_profile_2050.csv")
    x0, lw_ = 19.0, 64.0
    ya, ha = 86.0, 32.0
    yb2, yb1, hb = 14.0, 46.0, 25.0
    x = np.arange(12)
    # a: resource, UNCONSTRAINED capacity weights only
    ax_a = g3.axes_mm(fig, x0, ya, lw_, ha)
    ax_a.axhline(1.0, color=g3.INK, lw=0.5, ls=(0, (3, 2)), zorder=2)
    for name, col in (("Solar PV", g3.DARK["Solar"]), ("Wind", g3.STACK_COL["Wind"])):
        ax_a.plot(x, norm(get(f"{U} {name} capacity factor [%]")), color=col, lw=1.1, marker="o", ms=2.0,
                  zorder=3)
    sol, wnd = norm(get(f"{U} Solar PV capacity factor [%]")), norm(get(f"{U} Wind capacity factor [%]"))
    ax_a.text(1.2, sol[1] + 0.12, "Solar PV", fontsize=g3.FS_SMALL, color=g3.DARK["Solar"], ha="left",
              va="bottom")
    ax_a.text(10.6, wnd[11] + 0.08, "Wind", fontsize=g3.FS_SMALL, color=g3.STACK_COL["Wind"], ha="right",
              va="bottom")
    ax_a.set_ylim(0, 2.0); ax_a.set_yticks([0, 0.5, 1.0, 1.5, 2.0], ["0", "0.5", "1.0", "1.5", "2.0"])
    ax_a.set_ylabel("Seasonal profile\n(normalized)", labelpad=2, linespacing=1.1)
    ax_a.set_xlabel("Month", labelpad=1)
    # b: storage fleet, UNCONSTRAINED then CONSTRAINED; charging black solid, discharge gray dashed
    fleet = []
    for scen, yy, last in ((U, yb1, False), (B, yb2, True)):
        ax = g3.axes_mm(fig, x0, yy, lw_, hb)
        pre = "" if scen == B else f"{U} "
        dis = get(f"{pre}PHS discharge [GW]") + get(f"{pre}Battery storage discharge [GW]")
        chg = get(f"{pre}PHS charging [GW]") + get(f"{pre}Battery storage charging [GW]")
        ax.axhline(1.0, color=g3.INK, lw=0.5, ls=(0, (3, 2)), zorder=2)
        ax.plot(x, norm(chg), color=CHG_COL, lw=1.1, marker="o", ms=2.0, zorder=4, label="Charging")
        ax.plot(x, norm(dis), color=DIS_COL, lw=1.1, ls=(0, (2.5, 1.2)), marker="o", ms=2.0, zorder=3,
                label="Discharge")
        ax.set_ylim(*B_YLIM); ax.set_yticks([0.8, 1.0, 1.2, 1.4], ["0.8", "1.0", "1.2", "1.4"])
        ax.grid(axis="y", **g3.GRID_B); ax.set_axisbelow(True)
        ax.set_xlim(-0.4, 11.4); ax.set_xticks(x, va.MON if last else [""] * 12)
        g3.column_header(ax, [(scen, g3.SC[scen][0])])
        if not last:
            ax.legend(loc="upper right", fontsize=g3.FS_PCT, frameon=False, handlelength=2.0, ncol=2,
                      columnspacing=0.8, borderaxespad=0.1)
        else:
            ax.set_xlabel("Month", labelpad=1)
        fleet.append(pd.DataFrame({"scenario": scen, "month": x + 1, "discharge_GW": dis, "charging_GW": chg,
                                   "discharge_ratio": norm(dis), "charging_ratio": norm(chg)}))
    fig.text((x0 - 12.5) / W, (yb2 + yb1 + hb) / 2 / H, "Generation/charging profile of storage fleet",
             rotation=90, fontsize=g3.FS_TICK, fontweight="bold", ha="center", va="center", color=g3.INK)
    fig.text((x0 - 9.0) / W, (yb2 + yb1 + hb) / 2 / H, "(normalized)", rotation=90, fontsize=g3.FS_TICK,
             fontweight="bold", ha="center", va="center", color=g3.INK)
    ax_a.grid(axis="y", **g3.GRID_B); ax_a.set_axisbelow(True)
    ax_a.set_xlim(-0.4, 11.4); ax_a.set_xticks(x, va.MON)
    # c: daily profiles, seasons x scenarios, in-panel labels, rotated scenario names at the y axis
    xc, cw, gapx = 116.0, 31.0, 3.5
    ch, yc2 = 46.0, 14.0
    yc1 = yc2 + ch + 6.0
    which = {(U, 0): ["PHS", "Solar", "Wind", "Hydro", "Coal", "Other", "PHS charging"],
             (B, 0): ["BESS", "BESS charging"], (B, 1): ["Gas"]}
    for j, (season, head) in enumerate(SEASONS):
        for scen, yy in ((U, yc1), (B, yc2)):
            ax = g3.axes_mm(fig, xc + j * (cw + gapx), yy, cw, ch)
            g3.panel_profile(ax, prof, scen, season, show_y=j == 0, labels=False, header=False)
            ax.set_xticks([0, 6, 12, 18], ["0", "6", "12", "18"] if scen == B else [""] * 4)
            c_labels(ax, prof, scen, season, which.get((scen, j), []))
        fig.text((xc + j * (cw + gapx) + cw / 2) / W, (yc1 + ch + 2.0) / H, head, fontsize=g3.FS_TICK,
                 fontweight="bold", ha="center", va="bottom", color=g3.INK)
    for scen, yy in ((U, yc1), (B, yc2)):
        fig.text((xc - 9.5) / W, (yy + ch / 2) / H, scen, rotation=90, fontsize=g3.FS_TICK, fontweight="bold",
                 ha="center", va="center", color=g3.SC[scen][0])
    fig.text((xc - 17.0) / W, (yc2 + yc1 + ch) / 2 / H, "Generation (+) and storage (−) [GW]", rotation=90,
             fontsize=g3.FS_TICK, fontweight="bold", ha="center", va="center", color=g3.INK)
    fig.text((xc - 13.6) / W, (yc2 + yc1 + ch) / 2 / H, "(hourly mean over the season, 2050)", rotation=90,
             fontsize=g3.FS_TICK, ha="center", va="center", color=g3.INK)
    fig.text((xc + cw + gapx / 2) / W, 4.5 / H, "Hour of day", fontsize=g3.FS_TICK, fontweight="bold",
             ha="center", va="bottom", color=g3.INK)
    top = H - 5.0
    g3.title(fig, 2.0, top, "a", "Solar and wind resource")
    g3.title(fig, 2.0, yb1 + hb + 7.0, "b", "Storage operation")
    g3.title(fig, xc - 20.0, top, "c", "Daily generation and storage by season")
    out_c = prof[prof.season.isin([s for s, _ in SEASONS])]
    return fig, {"a_capacity_factor": res[res.metric.str.startswith(f"{U} ") &
                                          res.metric.str.contains("capacity factor")],
                 "b_storage_fleet": pd.concat(fleet), "c_seasonal_daily_profile": out_c}


def main3() -> None:
    out = g3.OUT.with_name(g3.OUT.name + "_split_variant3")
    out.mkdir(parents=True)
    g3.OUT = out
    for stem, builder in (("fig3_impact", build_impact2), ("fig4_mechanism", build_mechanism3)):
        fig, sheets = builder()
        g3.save_pub(fig, stem)
        with pd.ExcelWriter(out / f"{stem}_data.xlsx") as xw:
            for name, d in sheets.items():
                d.to_excel(xw, sheet_name=name[:31], index=False)
    prov = out / "provenance"; prov.mkdir()
    for f in (Path(__file__), HERE / "variant_fig3_annual.py", HERE / "generate_fig3.py"):
        shutil.copy2(f, prov / f.name)
    print(f"wrote {out}")


# ---------------------------------------------------------------- Fig. 3 v3 / Fig. 4 v4 (2026-11-25, user)
def build_impact3():
    """Fig. 3: a = generation change (waterfall, row labels + icons), b = cost change (waterfall, icons)."""
    W0 = g3.W
    W, H = IMPACT_W, IMPACT_H
    g3.W, g3.H = W, H
    fig = plt.figure(figsize=(W * g3.MM, H * g3.MM))
    d = va.daily_profile()
    g = generation_change(d)
    box_a = (24.0, 22.0, 58.0, H - 32.0)
    box_b = (92.0, box_a[1], 54.0, box_a[3])
    # b first (cost) so its y-limits define the shared rows
    ax_b = g3.axes_mm(fig, *box_b)
    cost = g3.panel_cost(ax_b)
    ax_b.set_xlim(-54, 30)                                       # v3 (2026-12-23): data -42 to +18 bn USD
    ax_b.set_xticks([-40, -20, 0, 20])
    ax_b.set_yticklabels([])
    ax_b.tick_params(axis="y", length=0)
    ends = np.cumsum(np.r_[0.0, cost["delta_bnUSD"].values[:-1]])
    xl, xr = ax_b.get_xlim()
    to_mm = lambda v: box_b[0] + (v - xl) / (xr - xl) * box_b[2]
    g3.add_icons(fig, ax_b, ROWS + [None], x_mm=[to_mm(v) - 3.1 for v in np.minimum(ends[:-1], ends[1:])] + [0.0],
                 size=4.2)
    ax_a = g3.axes_mm(fig, *box_a)
    panel_generation_waterfall(fig, ax_a, ax_b, g, box_a)
    names = ["Pumped hydro\nstorage (PHS)", "Battery storage", "Solar PV", "Wind", "Gas", "Coal", "Hydropower",
             "Bioenergy\n& geothermal", "Total"]
    ax_a.set_yticks(range(len(names)), names)
    ax_a.tick_params(axis="y", length=0, pad=3)
    for t in ax_a.get_yticklabels():
        t.set_fontweight("bold"); t.set_linespacing(1.5)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    dl = min(t.get_window_extent(rend).x0 for t in ax_a.get_yticklabels() if t.get_text())
    g3.title(fig, dl / fig.dpi * 25.4, H - 5.0, "a", "Generation change due to public capital constraint")
    g3.title(fig, box_b[0] - 4.0, H - 5.0, "b", "Cost change")
    g3.W = W0
    return fig, {"a_generation_change_TWh": generation_sheet(g), "b_cost_change": cost}


def generation_sheet(g: pd.DataFrame) -> pd.DataFrame:
    """Source data of panel a: technology rows and two totals.

    The plotted total includes storage discharge (sum of all rows); ``generation_change`` keeps the total
    without storage discharge in its "Total" row, which is reported separately here (Codex review, 2026-12-23).
    """
    rows = g.drop(index="Total")
    totals = pd.DataFrame([rows.sum(), g.loc["Total"]],
                          index=["Total including storage discharge (plotted)", "Total excluding storage discharge"])
    return pd.concat([rows, totals]).reset_index().rename(columns={"index": "group"})


LAB_FS = g3.FS_PCT - 1                          # c: technology labels 5 pt (user: -1 pt)
LAB_NAME = {"PHS": "PHS", "BESS": "Battery storage", "Solar": "Solar PV", "Wind": "Wind", "Hydro": "Hydropower",
            "Coal": "Coal", "Gas": "Gas", "PHS_chg": "PHS charging", "BESS_chg": "Battery storage charging"}


def bands_of(prof: pd.DataFrame, scen: str, season: str) -> dict:
    q = prof[(prof.scenario == scen) & (prof.season == season)]
    gen = q[q.flow == "generation"].pivot(index="hour", columns="group", values="GW").reindex(range(24)).fillna(0)
    chg = q[q.flow == "charging"].pivot(index="hour", columns="group", values="GW").reindex(range(24)).fillna(0)
    lo, out = np.zeros(24), {}
    for k in g3.STACK:
        v = gen[k].values if k in gen else np.zeros(24)
        out[k] = (lo.copy(), lo + v)
        lo = lo + v
    pc = chg["PHS"].values if "PHS" in chg else np.zeros(24)
    bc = chg["BESS"].values if "BESS" in chg else np.zeros(24)
    out["PHS_chg"] = (pc, np.zeros(24))                 # (lower, upper): charging is negative
    out["BESS_chg"] = (pc + bc, pc)
    out["_top"] = lo
    return out


def fit_inside(ax: plt.Axes, band, text: str, fig) -> tuple[float, float, float] | None:
    """Best (x, y, slack) to centre `text` inside a band, or None. Uses the text box size in data units."""
    lo, hi = band
    t = ax.text(0, 0, text, fontsize=LAB_FS, linespacing=1.0)
    fig.canvas.draw()
    bb = t.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
    t.remove()
    w, h = bb.width * 1.06, bb.height * 1.05
    xs = np.arange(0, 23.01, 0.25)
    lo_i, hi_i = np.interp(xs, range(24), lo), np.interp(xs, range(24), hi)
    best = None
    for x0 in np.arange(0.2, 23.0 - w, 0.25):
        m = (xs >= x0) & (xs <= x0 + w)
        top, bot = hi_i[m].min(), lo_i[m].max()
        slack = (top - bot) - h
        if slack >= 0 and (best is None or slack > best[2]):
            best = (x0 + w / 2, (top + bot) / 2, slack)
    return best


def c_labels2(fig, ax, b: dict, must: list[str], optional: list[str]) -> list[str]:
    """Labels inside their bands where they fit; must-have labels that do not fit go above the stack (or below
    the charging area) with a vertical connector. Returns the optional labels placed."""
    placed = []
    fallback = getattr(ax, "_fallback", [])
    for k in must + optional:
        txt = LAB_NAME[k]
        pos = fit_inside(ax, b[k], txt, fig)
        if pos is None and " " in txt:                       # second try: two lines
            txt = txt.replace(" ", "\n", 1)
            pos = fit_inside(ax, b[k], txt, fig)
        col = "white" if k in ("PHS", "BESS") else g3.INK
        if pos is not None:
            ax.text(pos[0], pos[1], txt, fontsize=LAB_FS, color=col, ha="center", va="center", zorder=7,
                    linespacing=1.0)
            placed.append(k)
            continue
        txt = LAB_NAME[k]
        if k not in must:
            continue
        lo, hi = b[k]
        th = np.abs(hi - lo)
        order = [int(i) for i in np.argsort(-th) if th[i] > 0.5 * th.max() and 1 <= i <= 22] or [int(np.argmax(th))]
        free = [i for i in order if all(abs(i - fx) >= 5 for fx, _ in fallback)]
        h = free[0] if free else order[0]                    # prefer an hour away from other fallback labels
        mid = float((lo[h] + hi[h]) / 2)
        down = k.endswith("_chg")
        y = float(lo.min()) - 22 if down else float(b["_top"][h]) + 26
        while any(abs(h - fx) < 6 and abs(y - fy) < 20 for fx, fy in fallback):   # no overlapping labels
            y += -20 if down else 20
        fallback.append((h, y))
        ax.plot([h, h], [y + (9 if down else -9), mid], color=g3.LEADER, lw=0.45, zorder=6)
        hw = 0.21 * len(txt)                                 # approx. half text width [h] at 5 pt
        xt, ha = (h, "center") if hw <= h <= 23 - hw else ((23.3, "right") if h > 23 - hw else (-0.3, "left"))
        ax.text(xt, y, txt, fontsize=LAB_FS, color=g3.INK, ha=ha, va="center", zorder=7)
    ax._fallback = fallback
    return placed


def rotated_two_part(fig, x_mm: float, y_mid_mm: float, bold: str, regular: str, W: float, H: float) -> None:
    """One rotated line: bold title followed by a regular explanation, centred at y_mid."""
    t1 = fig.text(x_mm / W, 0, bold, rotation=90, fontsize=g3.FS_LABEL, fontweight="bold", ha="center",
                  va="bottom", color=g3.INK)
    t2 = fig.text(x_mm / W, 0, " " + regular, rotation=90, fontsize=g3.FS_LABEL, ha="center", va="bottom",
                  color=g3.INK, fontweight="bold")                     # all bold (user 2026-11-25)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    h1 = t1.get_window_extent(r).height / fig.bbox.height * H
    h2 = t2.get_window_extent(r).height / fig.bbox.height * H
    y0 = y_mid_mm - (h1 + h2) / 2
    t1.set_y(y0 / H)
    t2.set_y((y0 + h1) / H)


def fleet_duration(cap: pd.DataFrame, scen: str) -> float:
    """Duration [h] of the combined PHS and battery fleet in 2050: total energy capacity over total power capacity,
    i.e. the power-weighted average of the two fleet durations."""
    g = cap[(cap.scenario == scen) & cap.group.isin(["PHS", "BESS"])]
    return float(g.energy_GWh.sum() / g.capacity_GW.sum())


B_YLIM = (0.6, 1.55)                              # v3 (2026-12-23): data 0.70-1.34 (was 0.7-1.35)


def build_mechanism4():
    W, H = g3.W, 132.0
    g3.H = H
    fig = plt.figure(figsize=(W * g3.MM, H * g3.MM))
    res = va.monthly_resource_storage()
    get = lambda m: res[res.metric == m].sort_values("month")["value"].values
    prof = pd.read_csv(g3.DATA / "generation_profile_2050.csv")
    x0, lw_ = 19.0, 50.0
    ya, ha = 93.0, 29.5                             # a: same plot height as each b subpanel
    yb2, yb1, hb = 14.0, 48.5, 29.5
    x = np.arange(12)
    ax_a = g3.axes_mm(fig, x0, ya, lw_, ha)
    ax_a.axhline(1.0, color=g3.INK, lw=0.5, ls=(0, (3, 2)), zorder=2)
    for name, col, ls, z in (("Solar PV", g3.DARK["Solar"], "-", 4), ("Wind", g3.STACK_COL["Wind"], (0, (3, 1.5)), 3)):
        ax_a.plot(x, norm(get(f"{U} {name} capacity factor [%]")), color=col, lw=1.1, ls=ls, marker="o",
                  ms=2.0, zorder=z)                     # solar PV drawn above wind (user)
    sol, wnd = norm(get(f"{U} Solar PV capacity factor [%]")), norm(get(f"{U} Wind capacity factor [%]"))
    ax_a.text(2.5, max(sol[2], sol[3]) + 0.1, "Solar PV", fontsize=g3.FS_SMALL, color=g3.DARK["Solar"],
              ha="center", va="bottom")                     # v3 (2026-12-23): above the Mar-Apr solar peak
    ax_a.text(0.35, wnd[0] + 0.06, "Wind", fontsize=g3.FS_SMALL, color=g3.STACK_COL["Wind"], ha="left",
              va="bottom")                                  # v3: above the January wind peak
    ax_a.set_ylim(0, 2.0); ax_a.set_yticks([0, 0.5, 1.0, 1.5, 2.0], ["0", "0.5", "1.0", "1.5", "2.0"])
    for k_, line in enumerate(("Seasonal profile", "(normalized)")):      # two lines (one is too long)
        fig.text((x0 - 12.0 + 3.6 * k_) / W, (ya + ha / 2) / H, line, rotation=90, fontsize=g3.FS_LABEL,
                 fontweight="bold", ha="center", va="center", color=g3.INK)
    ax_a.set_xlim(-0.4, 11.4); ax_a.set_xticks(x, va.MON)
    fleet = []
    cap = pd.read_csv(g3.DATA / "fleet.csv")
    cap = cap[cap.year == 2050].assign(duration_h=lambda d: d.energy_GWh / d.capacity_GW)
    for scen, yy, last in ((U, yb1, False), (B, yb2, True)):
        ax = g3.axes_mm(fig, x0, yy, lw_, hb)
        pre = "" if scen == B else f"{U} "
        dis = get(f"{pre}PHS discharge [GW]") + get(f"{pre}Battery storage discharge [GW]")
        chg = get(f"{pre}PHS charging [GW]") + get(f"{pre}Battery storage charging [GW]")
        ax.axhline(1.0, color=g3.INK, lw=0.5, ls=(0, (3, 2)), zorder=2)
        ax.plot(x, norm(dis), color=CHG_COL, lw=1.1, marker="o", ms=2.0, zorder=4)     # generation: black,
        ax.plot(x, norm(chg), color=DIS_COL, lw=1.1, ls=(0, (2.5, 1.2)), marker="o", ms=2.0,  # solid, on top
                zorder=3)                                                          # charging: gray, dashed
        ax.set_ylim(*B_YLIM); ax.set_yticks([0.8, 1.0, 1.2, 1.4], ["0.8", "1.0", "1.2", "1.4"])
        dur = fleet_duration(cap, scen)                                                        # user 2026-12-02
        ax.text(0.03, 0.965, f"Storage duration: {dur:.0f} h", transform=ax.transAxes, fontsize=g3.FS_SMALL, fontweight="bold",
                color=g3.INK, ha="left", va="top", zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
        ax.set_xlim(-0.4, 11.4); ax.set_xticks(x, va.MON if last else [""] * 12)
        fig.text((x0 - 8.0) / W, (yy + hb / 2) / H, scen, rotation=90, fontsize=g3.FS_TICK, fontweight="bold",
                 ha="center", va="center", color=g3.SC[scen][0])          # scenario name left, vertical
        if not last:
            stacked_legend(ax, [(CHG_COL, "-", "Generation"), (DIS_COL, (0, (2.5, 1.2)), "Charging")])
            ax_b_first = ax
        else:
            ax.set_xlabel("Month", labelpad=1)
            ax_b_last = ax
        fleet.append(pd.DataFrame({"scenario": scen, "month": x + 1, "discharge_GW": dis, "charging_GW": chg,
                                   "discharge_ratio": norm(dis), "charging_ratio": norm(chg)}))
    for ax_, note in ((ax_b_first, "Substantial monthly\nflexibility services"), (ax_b_last, "Limited monthly\nflexibility services")):
        ax_.text(6.5, 1.045 if ax_ is ax_b_first else 1.015, note, fontsize=g3.FS_SMALL, color=g3.INK, ha="center", va="bottom",
                 linespacing=1.05, zorder=6)            # just above the y = 1.0 line (user)
    fig.text((x0 - 12.0) / W, (yb2 + yb1 + hb) / 2 / H, "Operation profile of storage fleet (normalized)",
             rotation=90, fontsize=g3.FS_LABEL, fontweight="bold", ha="center", va="center", color=g3.INK)
    # c
    xc, gapx = 87.0, 3.0
    cw = (W - 1.5 - xc - gapx) / 2
    ch, yc2 = 46.0, 14.0
    yc1 = yc2 + ch + 6.0
    axes = {}
    for j, (season, head) in enumerate(SEASONS3):
        for scen, yy in ((U, yc1), (B, yc2)):
            ax = g3.axes_mm(fig, xc + j * (cw + gapx), yy, cw, ch)
            g3.panel_profile(ax, prof, scen, season, show_y=j == 0, labels=False, header=False)
            ax.set_xticks([0, 6, 12, 18], ["0", "6", "12", "18"] if scen == B else [""] * 4)
            axes[(scen, j)] = ax
        fig.text((xc + j * (cw + gapx) + cw / 2) / W, (yc1 + ch + 2.0) / H, head, fontsize=g3.FS_TICK,
                 fontweight="bold", ha="center", va="bottom", color=g3.INK, linespacing=1.1)
    bands = {key: bands_of(prof, key[0], SEASONS2[key[1]][0]) for key in axes}
    daily = prof[prof.flow == "generation"].groupby(["scenario", "season", "group"]).GW.sum()  # GWh per day
    for key, ax in axes.items():
        dv = lambda g: f"({daily[(key[0], SEASONS2[key[1]][0], g)]:,.0f} GWh)"
        must = (["BESS", "BESS_chg"] if key[0] == B else []) + ["Solar", "Wind", "PHS", "PHS_chg", "Hydro",
                                                                 "Coal", "Gas"]   # battery first (evening slot)
        texts = {"Solar": f"Solar PV\n{dv('Solar')}", "Hydro": f"Hydropower\n{dv('Hydro')}",
                 "Gas": f"Gas\n{dv('Gas')}",
                 "Wind": (f"Wind {dv('Wind')}", f"Wind\n{dv('Wind')}")}  # value beside inside, below outside
        ax.grid(False)                                  # no horizontal grid lines in c (user)
        for k in c_labels4(fig, ax, bands[key], must, texts):
            print(f"label not placed: {key} {k}")
    for scen, yy in ((U, yc1), (B, yc2)):
        fig.text((xc - 8.5) / W, (yy + ch / 2) / H, scen, rotation=90, fontsize=g3.FS_TICK, fontweight="bold",
                 ha="center", va="center", color=g3.SC[scen][0])
    rotated_two_part(fig, xc - 12.8, (yc2 + yc1 + ch) / 2, "Generation (+) and charging (−) [GW]",
                     "(seasonal hourly mean, 2050)", W, H)
    fig.canvas.draw()                                       # "Hour of day" on the baseline of b's "Month"
    yl = ax_b_last.xaxis.label.get_window_extent(fig.canvas.get_renderer()).y0 / fig.bbox.height
    fig.text((xc + cw + gapx / 2) / W, yl, "Hour of day", fontsize=g3.FS_LABEL, fontweight="bold",
             ha="center", va="bottom", color=g3.INK)
    top = H - 5.0
    g3.title(fig, 2.0, top, "a", "Solar and wind resource")
    g3.title(fig, 2.0, yb1 + hb + 7.5, "b", "Storage operation")
    monsoon_box(fig, ax_a, ax_b_first, ax_b_last, W, H)
    g3.title(fig, xc - 16.0, top, "c", "Daily generation and charging by season")
    out_c = prof[prof.season.isin([s for s, _ in SEASONS2])]
    return fig, {"a_capacity_factor": res[res.metric.str.startswith(f"{U} ") &
                                          res.metric.str.contains("capacity factor")],
                 "b_storage_fleet": pd.concat(fleet), "c_seasonal_daily_profile": out_c,
                 "b_fleet_capacity_2050": cap[cap.group.isin(["PHS", "BESS"])][["scenario", "group", "capacity_GW", "energy_GWh", "duration_h"]],
                 "b_storage_duration_2050": pd.DataFrame({"scenario": [U, B], "duration_h": [fleet_duration(cap, U), fleet_duration(cap, B)]})}



# ---------------------------------------------------------------- Fig. 4 labels v3 (2026-11-25, user)
SEASONS2 = [("Dry (Nov–Apr)", "Dry season (Nov–Apr)"), ("Monsoon (May–Oct)", "Wet season (May–Oct)")]   # data key, label
LOW = ("Coal", "Hydro", "Gas")                     # bottom bands: fallback labels go below zero at night


def text_box(ax, fig, text: str) -> tuple[float, float]:
    t = ax.text(0, 0, text, fontsize=LAB_FS, linespacing=1.0)
    fig.canvas.draw()
    bb = t.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
    t.remove()
    return bb.width, bb.height


def c_labels3(fig, ax, b: dict, must: list[str], texts: dict | None = None) -> list[str]:
    """Pass 1: every label that fits inside its band (one or two lines; charging labels on a white fill).
    Pass 2: the rest with a vertical connector. A label never overlaps a filled area or another label and its
    connector never crosses a label. Upper bands: label above the stack; bottom bands (coal, hydropower, gas):
    below zero at night; charging: below the charging area."""
    boxes, later = [], []
    texts = texts or {}                       # k -> text, or (text inside the band, text outside it)
    inside_txt = {k: (v[0] if isinstance(v, tuple) else v) for k, v in texts.items()}
    outside_txt = {k: (v[1] if isinstance(v, tuple) else v) for k, v in texts.items()}
    for k in must:
        txt = inside_txt.get(k, LAB_NAME[k])
        pos = fit_inside(ax, b[k], txt, fig)
        if pos is None and " " in txt and "\n" not in txt:
            txt = txt.replace(" ", "\n", 1)
            pos = fit_inside(ax, b[k], txt, fig)
        if pos is None:
            later.append(k)
            continue
        col = "white" if k in ("PHS", "BESS") else g3.INK
        kw = dict(bbox=dict(fc="white", ec="none", pad=0.25)) if k.endswith("_chg") else {}
        ax.text(pos[0], pos[1], txt, fontsize=LAB_FS, color=col, ha="center", va="center", zorder=7,
                linespacing=1.0, **kw)
        w, h = text_box(ax, fig, txt)
        boxes.append((pos[0] - w / 2, pos[0] + w / 2, pos[1] - h / 2, pos[1] + h / 2))
    top = b["_top"]
    xs = np.arange(24)
    chg_any = (np.abs(b["PHS_chg"][0]) + np.abs(b["BESS_chg"][0] - b["BESS_chg"][1])) > 0.5
    unplaced, leads = [], []                  # leads: (x, y_lo, y_hi) of connectors already drawn
    for k in later:
        txt = outside_txt.get(k, LAB_NAME[k])
        w, hgt = text_box(ax, fig, txt)
        lo, hi = b[k]
        th = np.abs(hi - lo)
        cands = [int(i) for i in np.argsort(-th) if th[i] > 0.35 * th.max() and 1 <= i <= 22]
        best = None
        for h in cands:
            x0 = min(max(h - w / 2, 0.3), 23.2 - w)
            x1 = x0 + w
            span = (xs >= np.floor(x0)) & (xs <= np.ceil(x1))
            if k in LOW and chg_any[span].any():                  # bottom bands: night hours only, so the
                continue                                          # label sits just under zero
            mid = float((lo[h] + hi[h]) / 2)
            below = k.endswith("_chg") or k in LOW
            if below:                                             # under zero / under the charging area
                y = float(min(0.0, np.min(b["BESS_chg"][0][span]))) - 10 - hgt / 2
            else:                                                 # above the stack over the label's width
                y = float(np.max(top[span])) + 10 + hgt / 2
            hit = True
            for _ in range(8):                                    # step away from other labels
                hit = any(bx0 < x1 and x0 < bx1 and by0 < y + hgt / 2 and y - hgt / 2 < by1
                          for bx0, bx1, by0, by1 in boxes)
                if not hit:
                    break
                y += -hgt * 1.2 if below else hgt * 1.2
            ylo, yhi = sorted((mid, y))
            crosses = any(bx0 <= h <= bx1 and by0 < yhi and ylo < by1 for bx0, bx1, by0, by1 in boxes)
            crosses |= any(x0 - 0.2 <= lx <= x1 + 0.2 and ly0 < y + hgt / 2 and y - hgt / 2 < ly1
                           for lx, ly0, ly1 in leads)          # the new label must not sit on a connector
            if not crosses and not hit:
                best = (h, x0, y, mid, below)
                break
        if best is None:
            unplaced.append(k)
            continue
        h, x0, y, mid, below = best
        ax.plot([h, h], [y + (hgt / 2 if below else -hgt / 2), mid], color=g3.LEADER, lw=0.45, zorder=6)
        ax.text(x0 + w / 2, y, txt, fontsize=LAB_FS, color=g3.INK, ha="center", va="center", zorder=7,
                linespacing=1.0)
        boxes.append((x0, x0 + w, y - hgt / 2, y + hgt / 2))
        leads.append((h, *sorted((y + (hgt / 2 if below else -hgt / 2), mid))))
    return unplaced



# ---------------------------------------------------------------- season shading (2026-11-25, user)
SEASONS3 = [("Dry (Nov–Apr)", "Dry season\n(Nov–Apr)"), ("Monsoon (May–Oct)", "Wet season\n(May–Oct)")]   # data key, label
DRY_FILL, WET_FILL = "#FCF8D2", "#E3EFF7"          # pale solar PV yellow / pale hydropower blue
DRY_TXT, WET_TXT = "#9A7D00", "#3D84B8"


def season_bands(ax: plt.Axes, labels: bool) -> None:
    """Season colours on the x axis (no background fill, user 2026-11-25): axis line, tick marks and month labels
    in dark solar yellow for the dry season (Nov-Apr) and hydropower blue for the monsoon (May-Oct); optional
    regular-weight season names just above the axis."""
    ax.spines["bottom"].set_visible(False)
    tr = ax.get_xaxis_transform()
    lim = ax.get_xlim()
    for x0, x1, col in ((lim[0], 3.5, DRY_TXT), (3.5, 9.5, WET_TXT), (9.5, lim[1], DRY_TXT)):
        ax.plot([x0, x1], [0, 0], transform=tr, color=col, lw=0.9, solid_capstyle="butt", clip_on=False,
                zorder=5)
    cols = [WET_TXT if 4 <= m <= 9 else DRY_TXT for m in range(12)]
    for tk, col in zip(ax.xaxis.get_major_ticks(), cols):
        tk.label1.set_color(col)
    # tick marks: matplotlib rebuilds tick lines at draw time, so draw coloured ones (same length) and keep the
    # built-in ticks transparent so the label spacing is unchanged
    ax.tick_params(axis="x", color=(0, 0, 0, 0))
    fig_h_pt = ax.figure.get_figheight() * 72
    frac = mpl.rcParams["xtick.major.size"] / (ax.get_position().height * fig_h_pt)
    for m, col in zip(range(12), cols):
        ax.plot([m, m], [0, -frac], transform=tr, color=col, lw=mpl.rcParams["xtick.major.width"],
                solid_capstyle="butt", clip_on=False, zorder=5)
    if labels:
        for xc_, txt, col in ((1.5, "Dry", DRY_TXT), (6.5, "Wet", WET_TXT), (10.5, "Dry", DRY_TXT)):
            ax.text(xc_, 0.03, txt, transform=tr, fontsize=g3.FS_SMALL, color=col, ha="center", va="bottom",
                    zorder=4)



def monsoon_box(fig, ax_top: plt.Axes, ax_mid: plt.Axes, ax_bottom: plt.Axes, W: float, H: float) -> None:
    """Thin dotted, unfilled box around May-Oct from y = 1.7 in panel a to y = 0.8 in the CONSTRAINED storage
    subpanel (user 2026-11-25); edges break where they would cross a label. Two regular-weight notes."""
    # v3: wind −41%, solar PV −9%; "Low VRE output during wet season" (user 2026-12-23); fontsize restored (a
    # stray comment had swallowed it in run 20261223_210409, drawing the note at the default size)
    ax_top.text(6.5, 1.62, "Low VRE output\nduring wet season", fontsize=g3.FS_SMALL, color=g3.INK,
                ha="center", va="top", linespacing=1.05, zorder=6)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    xl = to_fig.transform(ax_top.transData.transform((3.55, 0)))[0]
    xr = to_fig.transform(ax_top.transData.transform((9.45, 0)))[0]
    yt = to_fig.transform(ax_top.transData.transform((0, 1.7)))[1]
    yb = to_fig.transform(ax_bottom.transData.transform((0, B_YLIM[0] + 0.03)))[1]   # v3: data down to 0.70
    boxes = [t.get_window_extent(r).transformed(to_fig) for a in fig.axes for t in a.texts if t.get_text()]
    boxes += [t.get_window_extent(r).transformed(to_fig) for t in fig.texts if t.get_text()]
    boxes += [a.get_legend().get_window_extent(r).transformed(to_fig) for a in fig.axes if a.get_legend()]
    pad = 0.6 / H
    style = dict(color=g3.INK, lw=0.6, ls=(0, (1, 1.2)), transform=fig.transFigure, clip_on=False, zorder=10)
    for xv in (xl, xr):
        cuts = sorted((b.y0 - pad, b.y1 + pad) for b in boxes if b.x0 - 0.002 <= xv <= b.x1 + 0.002
                      and b.y1 > yb and b.y0 < yt)
        y = yb
        for c0, c1 in cuts:
            if c0 > y:
                fig.add_artist(mpl.lines.Line2D([xv, xv], [y, c0], **style))
            y = max(y, c1)
        if y < yt:
            fig.add_artist(mpl.lines.Line2D([xv, xv], [y, yt], **style))
    for y in (yb, yt):
        fig.add_artist(mpl.lines.Line2D([xl, xr], [y, y], **style))



def stacked_legend(ax: plt.Axes, items: list, x0: float = 0.03, y0: float = 0.07, step: float = 0.085) -> None:
    """Legend with each line sample above its label ('line / label / line / label', user 2026-11-25),
    bottom-left of the axes; built from axes-fraction artists."""
    y = y0 + step * (2 * len(items) - 1)
    for col, ls, label in items:
        ax.plot([x0, x0 + 0.10], [y, y], transform=ax.transAxes, color=col, ls=ls, lw=1.1, clip_on=False,
                zorder=6)
        ax.plot([x0 + 0.05], [y], transform=ax.transAxes, color=col, marker="o", ms=2.0, clip_on=False, zorder=6)
        ax.text(x0, y - step, label, transform=ax.transAxes, fontsize=g3.FS_SMALL, color=g3.INK, ha="left",
                va="center", zorder=6)
        y -= 2 * step


# ---------------------------------------------------------------- Fig. 4c label rules v4 (2026-11-25, user)
# key -> (side, outside direction, base gap [GW]); inside the band is always preferred
LEFT, RIGHT, ANY = (0.0, 9.0), (15.0, 23.4), (0.0, 23.4)
GAP_SMALL, GAP_DECENT = 4.0, 9.0
RULES4 = {"PHS": (LEFT, "above", GAP_DECENT), "BESS": (LEFT, "above", GAP_DECENT),
          "Coal": (LEFT, "below", GAP_SMALL), "Gas": (LEFT, "below", GAP_SMALL),
          "Hydro": (RIGHT, "below", GAP_DECENT), "Wind": (RIGHT, "above", GAP_DECENT),
          "Solar": (ANY, "above", GAP_DECENT), "PHS_chg": (ANY, "below", GAP_SMALL),
          "BESS_chg": (ANY, "below", GAP_SMALL)}
ORDER4 = ["Solar", "PHS_chg", "BESS_chg", "Coal", "Gas", "Hydro", "BESS", "PHS", "Wind"]


def fit_inside_range(ax, band, text: str, fig, xr: tuple[float, float]):
    """fit_inside restricted to label centres whose whole box lies within hours xr."""
    lo, hi = band
    w, h = text_box(ax, fig, text)
    w, h = w * 1.06, h * 1.05
    xs = np.arange(0, 23.01, 0.25)
    lo_i, hi_i = np.interp(xs, range(24), lo), np.interp(xs, range(24), hi)
    best = None
    for x0 in np.arange(max(0.2, xr[0]), min(23.0, xr[1]) - w + 1e-9, 0.25):
        m = (xs >= x0) & (xs <= x0 + w)
        top, bot = hi_i[m].min(), lo_i[m].max()
        slack = (top - bot) - h
        if slack >= 0 and (best is None or slack > best[2]):
            best = (x0 + w / 2, (top + bot) / 2, slack)
    return best


def c_labels4(fig, ax, b: dict, must: list[str], texts: dict | None = None) -> list[str]:
    """Rule-based labels (user 2026-11-25): each technology prefers to sit inside its band on its side of the day
    (PHS, battery storage, coal, gas, hydropower: left; wind: right); otherwise outside on that side, above the
    stack (PHS, battery storage, wind) or below zero / the charging area (coal, gas, hydropower), with the smallest
    gap that avoids overlaps. Connectors are vertical and centred on their label; labels never overlap areas,
    labels or connectors. Returns keys that could not be placed."""
    texts = texts or {}
    ins = {k: (v[0] if isinstance(v, tuple) else v) for k, v in texts.items()}
    outs = {k: (v[1] if isinstance(v, tuple) else v) for k, v in texts.items()}
    boxes, leads, later = [], [], []
    deferred = None
    keys = [k for k in ORDER4 if k in must]
    for k in keys:                                                   # pass 1: inside, on the preferred side
        side = RULES4[k][0]
        txt = ins.get(k, LAB_NAME[k])
        if k in ("BESS", "BESS_chg"):
            txt = txt.replace(" ", "\n", 1)                            # always two lines (user)
        if k == "BESS_chg":                                          # placed last (see end)
            deferred = txt
            continue
        pos = fit_inside_range(ax, b[k], txt, fig, side)
        if pos is None and " " in txt and "\n" not in txt:
            txt = txt.replace(" ", "\n", 1)
            pos = fit_inside_range(ax, b[k], txt, fig, side)
        if pos is None:
            later.append(k)
            continue
        col = "white" if k in ("PHS", "BESS") else g3.INK
        kw = dict(bbox=dict(fc="white", ec="none", pad=0.25)) if k.endswith("_chg") else {}
        ax.text(pos[0], pos[1], txt, fontsize=LAB_FS, color=col, ha="center", va="center", zorder=7,
                linespacing=1.0, **kw)
        w, h = text_box(ax, fig, txt)
        boxes.append((pos[0] - w / 2, pos[0] + w / 2, pos[1] - h / 2, pos[1] + h / 2))
    top = b["_top"]
    floor = np.minimum(0.0, b["BESS_chg"][0])                       # lower envelope of the charging areas
    xs = np.arange(0, 23.01, 0.25)
    top_i, floor_i = np.interp(xs, range(24), top), np.interp(xs, range(24), floor)
    ylo_ax, yhi_ax = ax.get_ylim()
    unplaced = []
    for k in later:                                                  # pass 2: outside, smallest gap first
        side, direction, gap0 = RULES4[k]
        txt = outs.get(k, LAB_NAME[k])
        if k in ("BESS", "BESS_chg"):
            txt = txt.replace(" ", "\n", 1)                            # always two lines (user)
        w, hgt = text_box(ax, fig, txt)
        lo, hi = b[k]
        lo_i, hi_i = np.interp(xs, range(24), lo), np.interp(xs, range(24), hi)
        th = hi_i - lo_i
        best = None
        for sides in (side, ANY):
            in_side = (xs >= sides[0]) & (xs <= sides[1])
            th_ref = np.abs(th[in_side]).max()
            for xc in np.arange(max(0.3, sides[0]) + w / 2, min(23.2, sides[1]) - w / 2 + 1e-9, 0.25):
                j = int(round(xc / 0.25))
                if k not in ("Gas", "Coal") and (abs(th[j]) < 0.3 * th_ref or abs(th[j]) < 0.2):
                    continue
                if abs(th[j]) <= 0.01:
                    continue                                         # connector must land on a visible band
                m = (xs >= xc - w / 2) & (xs <= xc + w / 2)
                mid = float(lo_i[j] + hi_i[j]) / 2
                for step in range(12):
                    gap = gap0 + step * hgt * 0.35
                    if direction == "above":
                        y = float(top_i[m].max()) + gap + hgt / 2
                    else:
                        y = float(floor_i[m].min()) - gap - hgt / 2
                    if not (ylo_ax < y - hgt / 2 and y + hgt / 2 < yhi_ax):
                        break
                    bx = (xc - w / 2, xc + w / 2, y - hgt / 2, y + hgt / 2)
                    hit = any(b0 < bx[1] and bx[0] < b1 and c0 < bx[3] and bx[2] < c1 for b0, b1, c0, c1 in boxes)
                    end = bx[2] if direction == "above" else bx[3]
                    l0, l1 = sorted((end, mid))
                    hit |= any(b0 <= xc <= b1 and c0 < l1 and l0 < c1 for b0, b1, c0, c1 in boxes)
                    hit |= any(bx[0] - 0.2 <= lx <= bx[1] + 0.2 and m0 < bx[3] and bx[2] < m1 for lx, m0, m1 in leads)
                    if not hit:
                        score = (round(gap, 3), abs(end - mid))           # smallest gap, then shortest connector
                        if best is None or score < best[0]:
                            best = (score, xc, y, mid, end)
                        break
            if best is not None:
                break
        if best is None:
            unplaced.append(k)
            continue
        _, xc, y, mid, end = best
        ax.plot([xc, xc], [end, mid], color=g3.LEADER, lw=0.45, zorder=6)
        ax.plot([xc], [mid], ls="none", marker="o", ms=1.8, mew=0, color=g3.LEADER, zorder=6.5)   # dot on the area
        ax.text(xc, y, txt, fontsize=LAB_FS, color=g3.INK, ha="center", va="center", zorder=7, linespacing=1.0)
        boxes.append((xc - w / 2, xc + w / 2, y - hgt / 2, y + hgt / 2))
        leads.append((xc, *sorted((end, mid))))
    if deferred is not None:                 # battery charging: right of its area, no fill, no connector, below
        txt = deferred                       # the PHS charging label, as high as other labels allow (user)
        w, h = text_box(ax, fig, txt)
        xs_ = np.arange(0, 23.01, 0.05)
        fl = np.interp(xs_, range(24), b["BESS_chg"][0])
        phs_box = [bx for bx in boxes if bx[2] < 0 and bx[0] < 14 and bx[1] > 8]
        y_top = min([bx[2] for bx in phs_box] + [0.0]) - 3.0
        placed = None
        for _ in range(60):
            inside = xs_[fl <= y_top]
            if len(inside):
                x0 = float(inside.max()) + 0.4
                bx = (x0, x0 + w, y_top - h, y_top)
                clash = any(b0 < bx[1] and bx[0] < b1 and c0 < bx[3] and bx[2] < c1 for b0, b1, c0, c1 in boxes)
                clash |= any(bx[0] <= lx <= bx[1] and m0 < bx[3] and bx[2] < m1 for lx, m0, m1 in leads)
                if x0 + w <= 23.6 and not clash:
                    placed = bx
                    break
            y_top -= 3.0
        if placed is None:
            unplaced.append("BESS_chg")
        else:
            ax.text(placed[0], (placed[2] + placed[3]) / 2, txt, fontsize=LAB_FS, color=g3.INK, ha="left",
                    va="center", zorder=7, linespacing=1.0)
            boxes.append(placed)
    return unplaced
