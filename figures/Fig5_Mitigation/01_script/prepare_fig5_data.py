#!/usr/bin/env python3
"""Fig. 4 (was Fig. 5; mitigating the public capital constraint): data preparation from the v3 PREP-SHOT results.

v3 strategy runs (input_v3_20261223, 2026-12-23):
  PPP           public-private partnership for PHS (30 % public capital, 49 % private debt, 21 % private equity)
  PPP_derisk    PPP + de-risking (lower cost of private capital, PHS only)
  PPP_RDF       PPP + regional development finance (one regional public capital constraint)
  MITIGATION    all three
Fig. 4 route (author's order, 2026-12-23; folder name Fig5_Mitigation kept): CONSTRAINED -> PPP -> PPP_derisk ->
MITIGATION, i.e. public-private partnership -> de-risking -> regional development finance. PPP_RDF gives the other
order of the last two steps (order_check.csv). UNCONSTRAINED (no public capital constraint) is the reference.

Reads ../00_data/raw/results_v3/ (hard links of 3_result/data_v3_20261223, opened through v3_results.open_run,
which rescales costs to 2025 present value) and writes ../00_data/processed/:
  scenarios.csv        per scenario: power system cost (bn USD, 2025 PV), 2050 PHS / battery power (GW) and
                       energy (GWh), cost of the constraint recovered (%)
  cost_components.csv  cost by technology, group and component (capital, fixed O&M, variable O&M, fuel;
                       transmission = existing-line fixed O&M, no new lines in v3) [bn USD]
  steps.csv            change in cost per step of the route, by technology group [bn USD]
  order_check.csv      regional development finance and de-risking added second or third (after PPP)
Usage (from 01_script/): python3 prepare_fig5_data.py   (about 1 min)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import xarray as xr

FIG = Path(__file__).resolve().parents[1]
ROOT = FIG.parent
RAW = FIG / "00_data" / "raw" / "results_v3"
OUT = FIG / "00_data" / "processed"
sys.path.insert(0, str(ROOT / "data_v3_20261223"))
import v3_results as v3  # noqa: E402

# key: (public-private partnership, de-risking, regional development finance); None = no constraint
SCEN: dict[str, tuple[int, int, int] | None] = {
    "CONSTRAINED": (0, 0, 0), "PPP": (1, 0, 0), "PPP_derisk": (1, 1, 0), "PPP_RDF": (1, 0, 1),
    "MITIGATION": (1, 1, 1), "UNCONSTRAINED": None}
ROUTE = ["CONSTRAINED", "PPP", "PPP_derisk", "MITIGATION"]
STEP_NAME = {("CONSTRAINED", "PPP"): "Public-private partnership",
             ("PPP", "PPP_derisk"): "De-risking",
             ("PPP_derisk", "MITIGATION"): "Regional development finance"}
REFERENCE_COST = {"CONSTRAINED": 613.4, "PPP": 605.7, "PPP_derisk": 604.0, "PPP_RDF": 602.4,
                  "MITIGATION": 600.6, "UNCONSTRAINED": 595.6}      # bn USD, 2025 PV (check, 0.05 tolerance)


def open_scenario(name: str) -> xr.Dataset:
    """v3 result through the access layer, after checking that the hard link in raw/ is the same file."""
    link = RAW / v3.path(name).name
    assert link.samefile(v3.path(name)), f"{link} is not a hard link of {v3.path(name)}"
    return v3.open_run(name)


def cost_frame(ds: xr.Dataset, scen: str) -> pd.DataFrame:
    """Cost by technology and component [bn USD]; variable O&M = cost_var_breakdown - cost_fuel_breakdown."""
    fuel = ds.cost_fuel_breakdown.sum(["year", "zone"]).to_pandas()
    parts = {"Capital": ds.cost_newtech_breakdown.sum(["year", "zone"]).to_pandas(),
             "Fixed O&M": ds.cost_fix_breakdown.sum(["year", "zone"]).to_pandas(),
             "Variable O&M": ds.cost_var_breakdown.sum(["year", "zone"]).to_pandas() - fuel, "Fuel": fuel}
    rows = [dict(scenario=scen, tech=t, group=v3.group(t), component=k, bnUSD=float(v[t]) / 1e9)
            for k, v in parts.items() for t in v.index]
    assert float(ds.cost_newline) == 0.0, "new transmission lines: add them to the Transmission row"
    rest = float(ds.cost) / 1e9 - sum(r["bnUSD"] for r in rows)              # existing-line fixed O&M
    rows.append(dict(scenario=scen, tech="Transmission", group="Transmission", component="Fixed O&M", bnUSD=rest))
    return pd.DataFrame(rows)


def fleet(ds: xr.Dataset, scen: str) -> dict[str, float | str]:
    """Power system cost and 2050 storage fleet."""
    inst = ds.install.sel(year=2050).sum("zone").to_pandas()               # MW by tech
    out: dict[str, float | str] = dict(scenario=scen, cost_bnUSD=float(ds.cost) / 1e9)
    for key, test in (("phs", v3.is_phs), ("bess", v3.is_battery)):
        sel = [t for t in inst.index if test(t)]
        out[f"{key}_GW"] = float(inst[sel].sum()) / 1e3
        out[f"{key}_GWh"] = float(sum(inst[t] * v3.duration(t) for t in sel)) / 1e3
    return out


def steps(cost: pd.DataFrame) -> pd.DataFrame:
    by = cost.groupby(["scenario", "group"])["bnUSD"].sum().unstack(fill_value=0.0)
    rows = []
    for i, (a, b) in enumerate(zip(ROUTE[:-1], ROUTE[1:]), start=1):
        rows += [dict(step=i, strategy=STEP_NAME[(a, b)], from_scenario=a, to_scenario=b, group=g,
                      delta_bnUSD=float(v)) for g, v in (by.loc[b] - by.loc[a]).items()]
    return pd.DataFrame(rows)


def order_check(sc: pd.DataFrame) -> pd.DataFrame:
    """Effect of regional development finance and de-risking added second (directly after PPP) or third."""
    rows = []
    for metric in ("cost_bnUSD", "phs_GW", "phs_GWh", "bess_GWh"):
        v = sc[metric]
        for name, second, third in (("Regional development finance", v["PPP_RDF"] - v["PPP"],
                                     v["MITIGATION"] - v["PPP_derisk"]),
                                    ("De-risking", v["PPP_derisk"] - v["PPP"], v["MITIGATION"] - v["PPP_RDF"])):
            rows.append(dict(metric=metric, strategy=name, added_second=second, added_third=third,
                             mean=(second + third) / 2))
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    fl, cost = [], []
    for scen in SCEN:
        ds = open_scenario(scen)
        fl.append(fleet(ds, scen))
        cost.append(cost_frame(ds, scen))
        ds.close()
    sc = pd.DataFrame(fl).set_index("scenario")
    for i, col in enumerate(("ppp", "de_risking", "regional_development_finance")):
        sc[col] = [None if SCEN[k] is None else SCEN[k][i] for k in sc.index]
    gap = sc.loc["CONSTRAINED", "cost_bnUSD"] - sc.loc["UNCONSTRAINED", "cost_bnUSD"]
    sc["constraint_cost_recovered_pct"] = (sc.loc["CONSTRAINED", "cost_bnUSD"] - sc["cost_bnUSD"]) / gap * 100
    for k, ref in REFERENCE_COST.items():
        assert abs(sc.loc[k, "cost_bnUSD"] - ref) < 0.05, (k, sc.loc[k, "cost_bnUSD"], ref)
    sc.to_csv(OUT / "scenarios.csv")
    cost = pd.concat(cost, ignore_index=True)
    cost.to_csv(OUT / "cost_components.csv", index=False)
    steps(cost).to_csv(OUT / "steps.csv", index=False)
    order_check(sc).to_csv(OUT / "order_check.csv", index=False)
    print(sc.round(2).to_string())
    print(order_check(sc).round(2).to_string())


if __name__ == "__main__":
    main()
