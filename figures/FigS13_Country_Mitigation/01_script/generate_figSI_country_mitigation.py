#!/usr/bin/env python3
"""Supplementary Figure 15 (was 13; folder name kept; country breakdown of Fig. 4, was Fig. 5): CONSTRAINED ->
MITIGATION in each country, one Fig. 4 style waterfall of discounted power system cost per country; v3 results
(2026-12-23), 2025 present value.

Read top to bottom: CONSTRAINED; public-private partnership -> de-risking -> regional development finance (author's
order, 2026-12-23), each split into the cost change of eight technologies and ended by the country's power system
cost after the step (MITIGATION after the last); then UNCONSTRAINED. v3 runs: CONSTRAINED -> PPP -> PPP_derisk ->
MITIGATION. No storage insets (dropped 2026-12-23); storage changes per step are in the Source Data. Country cost = assets inside its
border (FigSI_lib.cost_by_zone; existing-line fixed O&M split by the zone's share of existing line capacity, the
same in every scenario); country costs sum to Fig. 5.
Input : ../00_data/raw/results_v3/*.nc (hard links of 3_result/data_v3_20261223, opened with v3_results.open_run).
Output: ../02_runs/<ts>/figSI_country_mitigation.{pdf,png}, _data.xlsx, provenance/; 03_uptodate mirrors it.
Usage : python3 generate_figSI_country_mitigation.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "FigSI_lib"))
import si_common as c  # noqa: E402
import si_panels as p  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

FIG = Path(__file__).resolve().parents[1]
RAW = FIG / "00_data" / "raw" / "results_v3"
RUNS = ["CONSTRAINED", "PPP", "PPP_derisk", "MITIGATION", "UNCONSTRAINED"]    # v3 run names
SEQ = ["CONSTRAINED", "PPP", "PPP_derisk", "MITIGATION"]
REGION_COST = {"CONSTRAINED": 613.4, "PPP": 605.7, "PPP_derisk": 604.0, "MITIGATION": 600.6,
               "UNCONSTRAINED": 595.6}                  # bn USD, 2025 PV (Fig. 4), checked to 0.05
STEPS = ["+ Public–private partnership", "+ De-risking", "+ Regional development finance"]
VALUE_KEYS = ("PHS", "BESS", "Solar", "Wind", "Gas")
SUB_COL, SUB_TXT = "#9A9A9A", "#555555"                    # total after steps 1 and 2, as Fig. 5
CONNECT = dict(color="#808080", lw=0.3, zorder=2)
W, H = 180.0, 219.0
PANEL_W, PANEL_H, X0 = 44.0, 95.0, 39.0
BAR, ICON_MM = 0.64, 2.1
PAD_LO, PAD_HI = 0.40, 0.30        # x margins as a fraction of the running-cost span (value labels left, icons right)
FS_ROW = c.FS - 1.5


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cost [bn USD] by zone x scenario and technology group (+ Transmission); 2050 storage energy [GWh]."""
    cost, cap = [], []
    for s in RUNS:
        assert (RAW / c.v3().path(s).name).samefile(c.v3().path(s)), f"{s}: raw link is not the v3 file"
        ds = c.open_v3(s)
        assert float(ds.cost_newline) == 0.0, "new lines: add a transmission row"
        cost.append(c.cost_by_zone(ds, None).assign(scenario=s))
        cap.append(c.energy_capacity(ds).reset_index(names="zone").assign(scenario=s))
        ds.close()
    cost = pd.concat(cost)
    k = cost.pivot_table(index=["zone", "scenario"], columns="group", values="bnUSD", aggfunc="sum").fillna(0)
    k = k.reindex(columns=c.TECHS + ["Transmission"], fill_value=0)
    line = k["Transmission"].unstack("scenario")              # existing-line O&M: equal in every scenario
    assert (line.sub(line["CONSTRAINED"], axis=0).abs().max().max()) < 1e-6
    return k, pd.concat(cap).set_index(["zone", "scenario"])[["PHS", "BESS"]]


def layout() -> list[dict]:
    rows = [dict(kind="total", key="CONSTRAINED", label="CONSTRAINED")]
    for i, step in enumerate(STEPS):
        rows.append(dict(kind="head", step=i, label=step))
        rows += [dict(kind="tech", step=i, key=k, label=c.NAMES[k]) for k in c.TECHS]
        rows.append(dict(kind="sub", step=i, key=SEQ[i + 1], label="Power system cost") if i < 2 else
                    dict(kind="total", key="MITIGATION", label="MITIGATION"))
    rows.append(dict(kind="total", key="UNCONSTRAINED", label="UNCONSTRAINED"))
    y = 0.0
    for r in rows:
        y += 0.6 if r["kind"] == "head" or r.get("key") == "UNCONSTRAINED" else 0.0
        r["y"] = y
        y += 1.0
    return rows


def limits(k: pd.DataFrame, country: str) -> tuple[float, float]:
    """x range of a country: total bars start at the axis; margins for value labels (left) and icons/totals (right).
    Insets dropped 2026-12-23, so the left 60 % of the axis formerly kept free for them is no longer reserved."""
    total = k.loc[country].sum(axis=1)
    running = list(total)
    for i in range(3):
        step = k.loc[(country, SEQ[i + 1])] - k.loc[(country, SEQ[i])]
        running += list(total[SEQ[i]] + step.cumsum())
    span = max(max(running) - min(running), 0.02 * max(running))
    return min(running) - PAD_LO * span, max(running) + PAD_HI * span


def waterfall(fig, ax: plt.Axes, k: pd.DataFrame, country: str, rows: list[dict]) -> list[dict]:
    lo, hi = ax.get_xlim()
    unit = (hi - lo) / PANEL_W                                   # data units per mm
    total = k.loc[country].sum(axis=1)
    run, prev, out, icons = float(total["CONSTRAINED"]), None, [], []
    for r in rows:
        y = r["y"]
        if r["kind"] in ("total", "sub"):
            v = float(total[r["key"]])
            if prev is not None and r["key"] != "UNCONSTRAINED":
                ax.plot([v, v], [prev + BAR / 2, y - BAR / 2], **CONNECT)
            prev = y
            colour = c.SC[r["key"]] if r["kind"] == "total" else SUB_COL
            text = c.SC_TXT[r["key"]] if r["kind"] == "total" else SUB_TXT
            ax.barh(y, v - lo, left=lo, height=BAR, color=colour, lw=0, zorder=3)
            ax.text(v + 0.5 * unit, y, f"{v:.1f}", fontsize=FS_ROW, fontweight="bold", color=text, ha="left",
                    va="center")
            out.append(dict(country=country, row=r["label"], key=r["key"], bnUSD=v))
        elif r["kind"] == "tech":
            a, b = SEQ[r["step"]], SEQ[r["step"] + 1]
            d = float(k.loc[(country, b), r["key"]] - k.loc[(country, a), r["key"]])
            ax.plot([run, run], [prev + BAR / 2, y - BAR / 2], **CONNECT)
            prev = y
            ax.barh(y, d, left=run, height=BAR, color=c.TECH[r["key"]], alpha=c.alpha(r["key"]), lw=0, zorder=3)
            if r["key"] in VALUE_KEYS and abs(d) >= 0.05:
                ax.text(min(run, run + d) - 0.4 * unit, y, f"{d:+.1f}", fontsize=FS_ROW - 0.3, color=c.INK,
                        ha="right", va="center", zorder=4)
            icons.append((r["key"], max(run, run + d), y))
            run += d
            out.append(dict(country=country, row=f"{STEPS[r['step']]}: {r['label']}", key=r["key"], bnUSD=d))
    for key, x, y in icons:
        xf, yf = fig.transFigure.inverted().transform(ax.transData.transform((x, y)))
        xc = xf * W + 0.35 + ICON_MM / 2
        ia = fig.add_axes([(xc - ICON_MM / 2) / W, (yf * H - ICON_MM / 2) / H, ICON_MM / W, ICON_MM / H])
        p.g3.icon(ia, key, p.ICON_COL.get(key, c.TECH[key]))
    return out


def draw(k: pd.DataFrame, e: pd.DataFrame) -> tuple[plt.Figure, pd.DataFrame]:
    fig = plt.figure(figsize=(W * c.MM, H * c.MM))
    rows, out = layout(), []
    for i, country in enumerate(c.COUNTRIES):
        col, line = i % 3, i // 3
        x, y = X0 + col * (PANEL_W + 3.0), H - 6.0 - PANEL_H - line * (PANEL_H + 12.5)
        ax = c.axes_mm(fig, x, y, PANEL_W, PANEL_H)
        ax.set_ylim(rows[-1]["y"] + 0.7, -0.7)
        ax.set_xlim(*limits(k, country))
        ax.set_title(country, fontsize=c.FS_HEAD, fontweight="bold", pad=3)
        out += waterfall(fig, ax, k, country, rows)
        for r in rows:
            if r["kind"] == "head" or r.get("key") == "UNCONSTRAINED":
                ax.plot([0, 1], [r["y"] - 0.8] * 2, transform=ax.get_yaxis_transform(), color="#999999", lw=0.5,
                        ls=(0, (3, 2)), zorder=1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
        ax.tick_params(axis="x", labelsize=FS_ROW)
        ax.set_yticks([r["y"] for r in rows], [r["label"] for r in rows] if col == 0 else [""] * len(rows))
        for t, r in zip(ax.get_yticklabels(), rows):
            t.set_fontsize(FS_ROW)
            if r["kind"] == "total":
                t.set_fontweight("bold")
                t.set_color(c.SC_TXT[r["key"]])
            elif r["kind"] in ("head", "sub"):
                t.set_fontweight("bold")
                t.set_color(c.INK if r["kind"] == "head" else SUB_TXT)
        ax.tick_params(axis="y", length=0, pad=2)
        ax.spines["left"].set_visible(False)
    fig.text(0.5, 2.0 / H, "Power system cost [billion USD] (axes do not start at zero; scales differ between "
             "countries)", ha="center", va="bottom", fontsize=c.FS, fontweight="bold")
    return fig, pd.DataFrame(out)


def main() -> None:
    run = c.Run(__file__, "figSI_country_mitigation")
    k, e = load()
    region = k.groupby(level="scenario").sum().sum(axis=1)
    for s, ref in REGION_COST.items():
        assert abs(region[s] - ref) < 0.05, (s, region[s], ref)
    fig, table = draw(k, e)
    step_gwh = pd.concat([(e.xs(SEQ[s + 1], level="scenario") - e.xs(SEQ[s], level="scenario"))
                          .assign(step=STEPS[s][2:]) for s in range(3)]).reset_index()   # not plotted
    run.save(fig)
    run.finish({"cost_waterfall_bnUSD": table.round(4), "energy_capacity_GWh": e.reset_index().round(3),
                "storage_change_per_step_GWh": step_gwh.round(3)},
               [p.LIB_SCRIPT, p.FIG3_SCRIPT, Path(c.v3().__file__)])
    shutil.copy2(c.v3().__file__, run.out / "provenance" / "v3_results.py")
    (run.out / "provenance" / "results_v3.txt").write_text(
        "\n".join(f"{s}: {c.v3().path(s)}" for s in RUNS)
        + "\n(hard links in 00_data/raw/results_v3; md5 not computed for nc files)\n")


if __name__ == "__main__":
    main()
