#!/usr/bin/env python3
"""Supplementary Fig. 9 (country breakdown of Fig. 3b): change in discounted system cost by technology in each
country, CONSTRAINED minus UNCONSTRAINED, one Fig. 3b style waterfall per country. v3 results (2026-12-23).

Input : ../00_data/raw/results_v3/MSEA_{CONSTRAINED,UNCONSTRAINED,MITIGATION}_v3.nc (hard links of
        3_result/data_v3_20261223), opened with v3_results.open_run (costs in 2025 present value).
Cost of a country = capital, fixed O&M, variable O&M and fuel of the assets inside its border, plus half of each new
cross-border line it connects (none in these runs); country costs sum exactly to the model cost.
MITIGATION minus UNCONSTRAINED is written to the source data only (the country breakdown of MITIGATION is
Supplementary Fig. 13).
Output: ../02_runs/<ts>/figSI_country_cost.{pdf,png}, _data.xlsx, provenance/; 03_uptodate mirrors the latest run.
Usage : python3 generate_figSI_country_cost.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "FigSI_lib"))
sys.path.insert(0, str(ROOT / "data_v3_20261223"))
import si_common as c  # noqa: E402  (style, Run helper)
import si_panels as p  # noqa: E402
import v3_results as v3  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

FIG = Path(__file__).resolve().parents[1]
RAW = FIG / "00_data" / "raw" / "results_v3"
SCEN = ("CONSTRAINED", "UNCONSTRAINED", "MITIGATION")
TOL_BN = 1e-3


def cost_by_zone(ds: xr.Dataset) -> pd.DataFrame:
    """Discounted system cost [bn USD, 2025 present value] by zone, technology group and component (v3 names)."""
    fuel_all = ds.cost_fuel_breakdown.sum("year").to_pandas()            # zone x tech
    parts = {"Capital": ds.cost_newtech_breakdown.sum("year").to_pandas(),
             "Fixed O&M": ds.cost_fix_breakdown.sum("year").to_pandas(),
             "Variable O&M": ds.cost_var_breakdown.sum("year").to_pandas() - fuel_all,   # var includes fuel
             "Fuel": fuel_all}
    rows = [dict(zone=str(z), tech=str(t), group=v3.group(str(t)), component=k, bnUSD=float(val) / 1e9)
            for k, tab in parts.items() for z, r in tab.iterrows() for t, val in r.items()]
    line = ds.cost_newline_breakdown.sum("year")
    rows += [dict(zone=str(z), tech="Transmission", group="Transmission", component="Transmission",
                  bnUSD=0.5 * float(line.sel(zone1=z).sum() + line.sel(zone2=z).sum()) / 1e9) for z in ds.zone.values]
    d = pd.DataFrame(rows)
    gap = float(ds.cost) / 1e9 - d.bnUSD.sum()
    assert abs(gap - unallocated_fix(ds)) < TOL_BN, f"country costs do not sum to the model cost (gap {gap:.4f} bn USD)"
    return d


def unallocated_fix(ds: xr.Dataset) -> float:
    """cost_fix minus its technology breakdown [bn USD]: fixed O&M of the existing cross-border lines, which the
    results do not split by zone. It is the same in every scenario (asserted in main), so it cancels in the changes."""
    return (float(ds.cost_fix) - float(ds.cost_fix_breakdown.sum())) / 1e9


def main() -> None:
    for s in SCEN:                                     # the hard links are the v3 files
        assert (RAW / v3.path(s).name).samefile(v3.path(s)), s
    run = c.Run(__file__, "figSI_country_cost")
    cost, resid = {}, {}
    for s in SCEN:
        ds = v3.open_run(s)
        resid[s] = unallocated_fix(ds)
        d = cost_by_zone(ds)
        cost[s] = d.pivot_table(index="zone", columns="group", values="bnUSD", aggfunc="sum").reindex(c.COUNTRIES)
    assert max(resid.values()) - min(resid.values()) < 1e-6, resid
    base = cost["UNCONSTRAINED"].sum(axis=1)
    tables = {}
    for s in ("CONSTRAINED", "MITIGATION"):
        delta = (cost[s] - cost["UNCONSTRAINED"]).fillna(0)
        assert delta["Transmission"].abs().max() < 1e-6, "new lines: add a transmission row"
        delta = delta[c.TECHS]
        tables[s] = delta.assign(Total=delta.sum(axis=1), UNCONSTRAINED_total=base)
    delta = tables["CONSTRAINED"][c.TECHS]
    fig = p.country_waterfalls({k: delta.loc[k].to_dict() for k in c.COUNTRIES}, base.to_dict(), 1,
                               "Change in power system cost [billion USD]")
    run.save(fig)
    regional = pd.DataFrame({s: [cost[s].values.sum(), resid[s], cost[s].values.sum() + resid[s]] for s in SCEN},
                            index=["sum_of_countries_bnUSD", "existing_line_fixed_OM_bnUSD", "model_cost_bnUSD"])
    run.finish({"CONSTRAINED_minus_UNCONSTR": tables["CONSTRAINED"].reset_index(names="country").round(4),
                "MITIGATION_minus_UNCONSTR": tables["MITIGATION"].reset_index(names="country").round(4),
                "system_cost_by_country": pd.DataFrame({s: cost[s].sum(axis=1) for s in SCEN})
                .reset_index(names="country").round(4),
                "regional_total": regional.reset_index(names="item").round(4)},
               [Path(v3.__file__), p.LIB_SCRIPT, p.FIG3_SCRIPT])
    shutil.copy2(v3.__file__, run.out / "provenance" / "v3_results.py")
    (run.out / "provenance" / "results_v3.txt").write_text(
        "\n".join(f"{f.name}  {f.stat().st_size} bytes  mtime {f.stat().st_mtime:.0f}" for f in sorted(RAW.iterdir()))
        + "\n(hard links of 3_result/data_v3_20261223; md5 not computed for nc files)\n")
    for s, t in tables.items():
        print(s, "minus UNCONSTRAINED [bn USD, 2025 PV]")
        print(t.round(2).to_string())
    print(regional.round(2).to_string())


if __name__ == "__main__":
    main()
