#!/usr/bin/env python3
"""Figs. 3-4 and Supplementary Figs. 5, 6, 8 (impacts and mechanism of the public-capital constraint): data
preparation from the v3 PREP-SHOT runs (2026-12-23).

Compares CONSTRAINED and UNCONSTRAINED (v3 input `1_data/input_v3_20261223`, moderate battery and VRE costs,
weather year 2024). Results are opened with `data_v3_20261223/v3_results.open_run`, which rescales every cost to
the 2025 present value (the raw files discount to 2030 and are 1.25 times too high). Model inputs (demand, hourly
availability, reservoir inflow) are read from the v3 input folder with `v3_results.read_input`; the files are the
same inode in both scenarios and are hard-linked in ../00_data/raw/model_inputs/CONSTRAINED for the record.

Writes ../00_data/processed/:
  cost_components.csv   discounted system cost 2025-2050 (2025 present value) by technology, group and cost type
                        (capital, fixed O&M, variable O&M, fuel; transmission = fixed O&M of existing lines)
  fleet.csv             capacity (GW), PHS/battery energy capacity (GWh), generation (TWh), capacity factor (%) and
                        full cycles per year, by scenario, year and technology group
  vre_curtailment.csv   available vs dispatched solar and wind (TWh) by technology, scenario and year
  hydro_diurnal_2050.csv, hydro_operation.csv  hydropower (95 stations + small hydro) operation
  generation_profile_2050.csv  2050 mean hourly generation (+) and charging (-) by group, dry and monsoon season
  seasonal_generation_2050.csv, monsoon_balance_2050.csv, resource_seasonal_2050.csv, demand_profile_2050.csv
  daily_profile_2050.csv  daily mean generation / charging [GW] by group (365 days)
  monthly_resource_storage_2050.csv  monthly capacity-weighted solar / wind capacity factor and storage operation
Usage (from 01_script/): python3 prepare_fig3_data.py   (about 3 min)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

FIG = Path(__file__).resolve().parents[1]
RAW = FIG / "00_data" / "raw"
OUT = FIG / "00_data" / "processed"
sys.path.insert(0, str(FIG.parent / "data_v3_20261223"))
import v3_results as v3  # noqa: E402

SCEN = {"CONSTRAINED": "CONSTRAINED", "UNCONSTRAINED": "UNCONSTRAINED"}    # figure key -> v3 run name
YEARS = (2030, 2040, 2050)
SOLAR = ["SolarPV"]
WIND = ["OnshoreWind", "OffshoreWind_Fixed", "OffshoreWind_Floating"]
VRE = SOLAR + WIND
DRY = [11, 12, 1, 2, 3, 4]                       # dry season; monsoon May-Oct
WET = [5, 6, 7, 8, 9, 10]
MONTH = pd.date_range("2050-01-01", periods=8760, freq="h").month.values   # 29 Feb removed in the input
HOUR = np.tile(np.arange(24), 365)
DAYS = pd.Series([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], index=range(1, 13))
SEASONS = (("Dry (Nov–Apr)", np.isin(MONTH, DRY)), ("Monsoon (May–Oct)", ~np.isin(MONTH, DRY)))


def group(tech: str) -> str:
    """PHS, BESS, Solar, Wind, Gas, Coal, Hydro (95 stations + small hydro), Other (bioenergy, geothermal)."""
    return v3.group(tech)


def is_hydro(tech: str) -> bool:
    return tech.startswith("Hydro_") or tech == "SmallHydro"


def open_run(scen: str) -> xr.Dataset:
    return v3.open_run(SCEN[scen])


def cost_components(ds: xr.Dataset, scen: str) -> pd.DataFrame:
    """Capital, fixed O&M, variable O&M and fuel by technology (model breakdowns; variable O&M = variable cost
    minus fuel). The remainder of the model cost is the fixed O&M of existing transmission lines."""
    techs = [str(t) for t in ds.tech.values]
    var = ds.cost_var_breakdown.sum(["year", "zone"]).to_pandas()
    fuel = ds.cost_fuel_breakdown.sum(["year", "zone"]).to_pandas()
    parts = {"Capital": ds.cost_newtech_breakdown.sum(["year", "zone"]).to_pandas(),
             "Fixed O&M": ds.cost_fix_breakdown.sum(["year", "zone"]).to_pandas(),
             "Variable O&M": var - fuel, "Fuel": fuel}
    rows = [dict(scenario=scen, tech=t, group=group(t), component=k, bnUSD=float(v[t]) / 1e9)
            for k, v in parts.items() for t in techs]
    d = pd.DataFrame(rows)
    lines = (float(ds.cost) - d["bnUSD"].sum() * 1e9) / 1e9                # existing lines' fixed O&M (+ new lines)
    d = pd.concat([d, pd.DataFrame([dict(scenario=scen, tech="Transmission", group="Other",
                                         component="Fixed O&M", bnUSD=lines)])], ignore_index=True)
    assert abs(d["bnUSD"].sum() - float(ds.cost) / 1e9) < 1e-6
    return d


def fleet(ds: xr.Dataset, scen: str) -> pd.DataFrame:
    techs = [str(t) for t in ds.tech.values]
    g = pd.Series([group(t) for t in techs], index=techs)
    dur = pd.Series({t: v3.duration(t) for t in techs}).dropna()
    inst = ds.install.sum("zone").to_pandas().T                           # tech x year, MW
    gen = ds.gen.sum(["hour", "month", "zone"]).to_pandas().T             # MWh
    rows = []
    for y in YEARS:
        for grp, idx in g.groupby(g).groups.items():
            cap = float(inst.loc[idx, y].sum())
            e = float((inst.loc[idx, y] * dur.reindex(idx)).sum()) if grp in ("BESS", "PHS") else np.nan
            out = float(gen.loc[idx, y].sum())
            rows.append(dict(scenario=scen, year=y, group=grp, capacity_GW=cap / 1e3, energy_GWh=e / 1e3,
                             generation_TWh=out / 1e6, capacity_factor_pct=100 * out / (cap * 8760) if cap else np.nan,
                             full_cycles_per_year=out / e if grp in ("BESS", "PHS") and e else np.nan))
    return pd.DataFrame(rows)


_CF: dict | None = None


def availability() -> dict[tuple[str, str, int], np.ndarray]:
    """Hourly availability (capacity factor) of solar PV and wind by (tech, zone, year); identical input file in
    CONSTRAINED and UNCONSTRAINED (same inode)."""
    global _CF
    if _CF is None:
        d = v3.read_input("CONSTRAINED", "tech_max_gen_profile")
        d = d[d.tech.isin(VRE)].sort_values(["tech", "zone", "year", "month", "hour"])
        _CF = {k: g["value"].to_numpy(float) for k, g in d.groupby(["tech", "zone", "year"])}
        assert all(len(v) == 8760 for v in _CF.values())
    return _CF


def curtailment(ds: xr.Dataset, scen: str) -> pd.DataFrame:
    cf = availability()
    rows = []
    for y in YEARS:
        for t in VRE:
            avail = disp = 0.0
            for z in ds.zone.values:
                cap = float(ds.install.sel(year=y, zone=z, tech=t))
                if cap > 0:
                    avail += float((cf[(t, str(z), y)] * cap).sum())
                disp += float(ds.gen.sel(year=y, zone=z, tech=t).sum())
            rows.append(dict(scenario=scen, year=y, tech=t, available_TWh=avail / 1e6, dispatched_TWh=disp / 1e6))
    d = pd.DataFrame(rows)
    d["curtailed_TWh"] = d["available_TWh"] - d["dispatched_TWh"]
    return d


def hydro_hourly(ds: xr.Dataset, year: int) -> np.ndarray:
    hydro = [t for t in (str(x) for x in ds.tech.values) if is_hydro(t)]
    return ds.gen.sel(year=year, tech=hydro).sum(["zone", "tech", "month"]).values / 1e3      # GW


def hydro_diurnal(ds: xr.Dataset, scen: str) -> pd.DataFrame:
    s = pd.Series(hydro_hourly(ds, 2050))
    rows = []
    for season, mask in SEASONS:
        prof = s[mask].groupby(HOUR[mask]).mean()
        rows += [dict(scenario=scen, season=season, hour=int(k), hydro_GW=float(v)) for k, v in prof.items()]
    return pd.DataFrame(rows)


def hydro_operation(ds: xr.Dataset, scen: str) -> pd.DataFrame:
    """Per year: hydropower generation, mean dry-season midday (09-16 h) output and mean daily output swing."""
    rows = []
    dry = np.isin(MONTH, DRY)
    mid = dry & (HOUR >= 9) & (HOUR <= 16)
    for y in YEARS:
        h = hydro_hourly(ds, y)
        swing = pd.Series(h).groupby(np.repeat(np.arange(365), 24)).agg(lambda x: x.max() - x.min()).mean()
        rows.append(dict(scenario=scen, year=y, generation_TWh=h.sum() / 1e3, dry_midday_GW=h[mid].mean(),
                         dry_night_GW=h[dry & ((HOUR >= 18) | (HOUR <= 5))].mean(), daily_swing_GW=swing))
    return pd.DataFrame(rows)


def hourly_groups(ds: xr.Dataset, var: str, year: int = 2050) -> pd.DataFrame:
    """8760 x group [MW], summed over zones."""
    fr = ds[var].sel(year=year).sum(["zone", "month"]).to_pandas()
    fr.index = np.arange(8760)
    return fr.T.groupby([group(str(t)) for t in fr.columns]).sum().T


def generation_profile(ds: xr.Dataset, scen: str) -> pd.DataFrame:
    """2050 mean hourly generation (+) and storage charging (-) by technology group, dry and monsoon seasons."""
    gen, chg = hourly_groups(ds, "gen"), hourly_groups(ds, "charge")
    rows = []
    for season, mask in SEASONS:
        for sign, frame in ((1, gen), (-1, chg)):
            prof = frame[mask].groupby(HOUR[mask]).mean() / 1e3 * sign
            for k in prof.columns:
                if (prof[k].abs() > 1e-6).any():
                    rows += [dict(scenario=scen, season=season, hour=int(h), group=k,
                                  flow="generation" if sign > 0 else "charging", GW=float(v))
                             for h, v in prof[k].items()]
    return pd.DataFrame(rows)


def daily_profile(ds: xr.Dataset, scen: str) -> pd.DataFrame:
    """Daily mean generation (+) and charging (-) [GW] in 2050 by technology group."""
    rows = []
    for sign, var in ((1, "gen"), (-1, "charge")):
        grp = hourly_groups(ds, var) / 1e3 * sign
        day = grp.groupby(np.arange(8760) // 24).mean()
        rows += [dict(scenario=scen, day=int(d), group=k, flow="generation" if sign > 0 else "charging",
                      GW=float(v)) for k in grp.columns if grp[k].abs().max() > 1e-6 for d, v in day[k].items()]
    return pd.DataFrame(rows)


def weighted_cf(ds: xr.Dataset, techs: list[str]) -> np.ndarray:
    """Hourly capacity factor [%] of `techs`, weighted by 2050 installed capacity by zone and technology."""
    cf = availability()
    av, cap = np.zeros(8760), 0.0
    for t in techs:
        for z in ds.zone.values:
            c = float(ds.install.sel(year=2050, zone=z, tech=t))
            if c > 0:
                av += cf[(t, str(z), 2050)] * c
                cap += c
    return 100 * av / cap


_INFLOW: pd.Series | None = None


def inflow_2050() -> pd.Series:
    """Hourly reservoir inflow summed over the 95 model stations in 2050 [m3/s] (same in both scenarios)."""
    global _INFLOW
    if _INFLOW is None:
        d = v3.read_input("CONSTRAINED", "reservoir_inflow")
        d = d[d.year == 2050]
        _INFLOW = d.groupby("hour")["value"].sum().sort_index()
        assert len(_INFLOW) == 8760
    return _INFLOW


def resource_seasonal(ds: xr.Dataset, scen: str) -> pd.DataFrame:
    """Dry vs monsoon 2050 resource: capacity-weighted solar and wind capacity factor and reservoir inflow."""
    rows = []
    for name, techs in (("Solar PV capacity factor [%]", SOLAR), ("Wind capacity factor [%]", WIND)):
        cf = pd.Series(weighted_cf(ds, techs))
        for season, mask in SEASONS:
            rows.append(dict(scenario=scen, metric=name, season=season, value=float(cf[mask].mean())))
    inf = inflow_2050().to_numpy()
    for season, mask in SEASONS:
        rows.append(dict(scenario=scen, metric="Reservoir inflow [m3/s]", season=season, value=float(inf[mask].mean())))
    return pd.DataFrame(rows)


_DEM: np.ndarray | None = None


def demand_2050() -> np.ndarray:
    """Hourly MSEA demand in 2050 [MW] (model input; same in both scenarios)."""
    global _DEM
    if _DEM is None:
        d = v3.read_input("CONSTRAINED", "demand")
        _DEM = d[d.year == 2050].groupby("hour")["value"].sum().sort_index().to_numpy(float)
        assert len(_DEM) == 8760
    return _DEM


def monsoon_balance(ds: xr.Dataset, scen: str) -> pd.DataFrame:
    """Seasonal energy balance 2050, mean daily values [GWh/day]: generation by group, storage charging (PHS,
    battery), demand (model input) and the residual gen - charge - demand (= transmission losses)."""
    gen, chg = hourly_groups(ds, "gen"), hourly_groups(ds, "charge")
    dem = demand_2050()
    rows = []
    for season, mask in SEASONS:
        n = mask.sum() / 24
        gg = gen[mask].sum() / n / 1e3
        cc = chg[mask].sum() / n / 1e3
        for k, v in gg.items():
            rows.append(dict(scenario=scen, season=season, item=f"gen_{k}", GWh_day=float(v)))
        for k in ("PHS", "BESS"):
            rows.append(dict(scenario=scen, season=season, item=f"charge_{k}", GWh_day=float(cc.get(k, 0.0))))
        d = dem[mask].sum() / n / 1e3
        rows.append(dict(scenario=scen, season=season, item="demand", GWh_day=float(d)))
        rows.append(dict(scenario=scen, season=season, item="residual_losses",
                         GWh_day=float(gg.sum() - cc.sum() - d)))
    return pd.DataFrame(rows)


def demand_profile() -> pd.DataFrame:
    """2050 mean hourly demand (model input, MSEA total) by hour of day, dry and monsoon seasons [GW]."""
    dem = demand_2050() / 1e3
    rows = []
    for season, mask in SEASONS:
        prof = pd.Series(dem[mask]).groupby(HOUR[mask]).mean()
        rows += [dict(season=season, hour=int(h), demand_GW=float(v)) for h, v in prof.items()]
    return pd.DataFrame(rows)


def monthly_resource_storage(runs: dict[str, xr.Dataset], daily: pd.DataFrame) -> pd.DataFrame:
    """By month, 2050: capacity-weighted solar and wind capacity factor [%] (weights of each scenario; the
    UNCONSTRAINED metrics are prefixed 'UNCONSTRAINED ') and PHS / battery discharge and charging [mean GW]."""
    rows = []
    for scen, ds in runs.items():
        tag = "" if scen == "CONSTRAINED" else "UNCONSTRAINED "
        for name, techs in (("Solar PV", SOLAR), ("Wind", WIND)):
            cf = pd.Series(weighted_cf(ds, techs)).groupby(MONTH).mean()
            rows += [dict(metric=f"{tag}{name} capacity factor [%]", month=int(m), value=float(v))
                     for m, v in cf.items()]
    month_of_day = np.repeat(np.arange(1, 13), DAYS.values)
    for scen in runs:
        tag = "" if scen == "CONSTRAINED" else "UNCONSTRAINED "
        for flow, lab in (("generation", "discharge"), ("charging", "charging")):
            q = daily[(daily.scenario == scen) & (daily.flow == flow)].pivot(index="day", columns="group", values="GW")
            q = q.groupby(month_of_day[q.index]).mean()
            for k, name in (("PHS", "PHS"), ("BESS", "Battery storage")):
                rows += [dict(metric=f"{tag}{name} {lab} [GW]", month=int(m), value=float(abs(v)))
                         for m, v in q[k].items()]
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    keys = ("cost", "fleet", "vre", "hydro", "hydro_op", "profile", "resource", "balance", "daily")
    parts = {k: [] for k in keys}
    runs = {}
    for scen in SCEN:
        ds = open_run(scen)
        runs[scen] = ds
        parts["cost"].append(cost_components(ds, scen))
        parts["fleet"].append(fleet(ds, scen))
        parts["vre"].append(curtailment(ds, scen))
        parts["hydro"].append(hydro_diurnal(ds, scen))
        parts["hydro_op"].append(hydro_operation(ds, scen))
        parts["profile"].append(generation_profile(ds, scen))
        parts["resource"].append(resource_seasonal(ds, scen))
        parts["balance"].append(monsoon_balance(ds, scen))
        parts["daily"].append(daily_profile(ds, scen))
    names = {"cost": "cost_components", "fleet": "fleet", "vre": "vre_curtailment", "hydro": "hydro_diurnal_2050",
             "hydro_op": "hydro_operation", "profile": "generation_profile_2050", "resource": "resource_seasonal_2050",
             "balance": "monsoon_balance_2050", "daily": "daily_profile_2050"}
    for k, name in names.items():
        pd.concat(parts[k], ignore_index=True).to_csv(OUT / f"{name}.csv", index=False)   # rewrites in place (links)
    demand_profile().to_csv(OUT / "demand_profile_2050.csv", index=False)
    daily = pd.concat(parts["daily"], ignore_index=True)
    monthly_resource_storage(runs, daily).to_csv(OUT / "monthly_resource_storage_2050.csv", index=False)
    prof = pd.concat(parts["profile"], ignore_index=True)             # seasonal totals = mean GW x hours
    days = {"Dry (Nov–Apr)": 181, "Monsoon (May–Oct)": 184}
    prof["TWh"] = prof["GW"] * prof["season"].map(days) / 1e3
    sea = prof.groupby(["scenario", "season", "group", "flow"], as_index=False)["TWh"].sum()
    sea.to_csv(OUT / "seasonal_generation_2050.csv", index=False)
    c = pd.concat(parts["cost"]).pivot_table(index="scenario", values="bnUSD", aggfunc="sum")
    print("system cost (bn USD, 2025 PV):", c["bnUSD"].round(2).to_dict())
    f = pd.concat(parts["fleet"])
    print(f[f.year == 2050].pivot_table(index="group", columns="scenario",
                                        values=["capacity_GW", "energy_GWh", "generation_TWh"]).round(1))
    v = pd.concat(parts["vre"]).groupby(["scenario", "year"])[["available_TWh", "curtailed_TWh"]].sum()
    print((100 * v["curtailed_TWh"] / v["available_TWh"]).round(1).unstack())


if __name__ == "__main__":
    main()
