#!/usr/bin/env python3
"""Target (PREP-SHOT PHS by country x duration x cost bin) vs siting buildout, for the paper siting (50-h and 200-h
sites may be partly built) and the case without partly built sites (run_siting.py --whole --tag whole_sites).

Writes ../00_data/processed/cases/whole_sites/compare_{country,group}.csv and prints the tables.
Usage (from 01_script/): python3 compare_whole_sites.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

PROC = Path(__file__).resolve().parents[1] / "00_data" / "processed"
RUNS = {"partial": PROC, "whole": PROC / "cases" / "whole_sites"}
YEARS = (2030, 2040, 2050)


def country(group: str) -> str:
    return group.split("|")[0].replace("_North", "").replace("_South", "")


def built(sel: pd.DataFrame) -> pd.DataFrame:
    """Cumulative energy [GWh] and power [MW] built per scenario, target group and year."""
    rows = []
    for r in sel.itertuples():
        g = f"{r.region}|{r.site_type}|{int(r.duration_h)}|{r.site_class}"
        for y in YEARS:
            f = getattr(r, f"fraction_{y}")
            rows.append(dict(scenario=r.scenario, group=g, year=y, E=f * r.energy_GWh, P=f * r.power_MW,
                             sites=int(f > 1e-6), partial=int(1e-6 < f < 0.999)))
    return pd.DataFrame(rows).groupby(["scenario", "group", "year"], as_index=False).sum()


def compare(run: str) -> pd.DataFrame:
    tg = pd.read_csv(RUNS[run] / "siting_targets.csv")
    tg = tg.groupby(["scenario", "group", "year"], as_index=False)[["E", "P"]].sum()
    b = built(pd.read_csv(RUNS[run] / "siting_selected.csv"))
    m = tg.merge(b, on=["scenario", "group", "year"], how="outer", suffixes=("_target", "_built")).fillna(0.0)
    m["run"] = run
    return m


def main() -> None:
    m = pd.concat([compare(r) for r in RUNS], ignore_index=True)
    m["country"] = m["group"].map(country)
    out = RUNS["whole"]
    g = m[m.year == 2050].copy()
    g["E_ratio"] = g.E_built / g.E_target.where(g.E_target > 0)
    g.round(3).to_csv(out / "compare_group.csv", index=False)
    c = (m.groupby(["run", "scenario", "country", "year"], as_index=False)
         [["E_target", "E_built", "P_target", "P_built", "sites", "partial"]].sum())
    c["E_built/target"] = (c.E_built / c.E_target.where(c.E_target > 0)).round(2)
    c["P_built/target"] = (c.P_built / c.P_target.where(c.P_target > 0)).round(2)
    c.round(1).to_csv(out / "compare_country.csv", index=False)
    tot = (c.groupby(["run", "scenario", "year"], as_index=False)
           [["E_target", "E_built", "P_target", "P_built", "sites", "partial"]].sum())
    tot["E_built/target"] = (tot.E_built / tot.E_target).round(2)
    tot["P_built/target"] = (tot.P_built / tot.P_target).round(2)
    pd.set_option("display.width", 200)
    print("REGION\n" + tot.round(0).to_string(index=False))
    print("\nCOUNTRY, 2050\n" + c[c.year == 2050].round(0).to_string(index=False))
    print("\nGROUPS, 2050, whole sites\n" + g[g.run == "whole"][["scenario", "group", "E_target", "E_built",
          "P_target", "P_built", "sites"]].round(0).to_string(index=False))


if __name__ == "__main__":
    main()
