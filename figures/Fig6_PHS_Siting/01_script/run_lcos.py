#!/usr/bin/env python3
"""Fig. 5 step 3: levelised cost of storage (LCOS) of the selected PHS sites and of battery storage per country.

Plant-level method of ../../fig5_storage_lcos (PLAN_v2.md); charging electricity at a constant 40 USD/MWh (user
2026-11-18, after Ember 2024: solar 38-46 USD/MWh in Vietnam and Thailand), charged energy = E_y / round-trip efficiency:
  LCOS = sum_y (annualised capital + fixed O&M + variable O&M x E_y + p_charge x E_y / RTE) d_y / sum_y E_y d_y,
         y = build year ... build year + lifetime - 1,  d_y = 1.0456^-(y - build year)
  v3 (2026-12-23): real rates in constant 2025 USD: discount 4.56 %/yr (7 % nominal / 2.33 % inflation), PHS WACC
         from the v3 finance inputs (0 % allowed: annuity = capex / L), fixed O&M 21 USD/kW/yr, variable O&M 0,
         round trip 0.91 x 0.88 = 0.801, lifetime 70 yr, lines 50 yr (v3 transmission lifetime), road 25 yr;
         technology = the site's v3 bin '<D>-hour CL <ISO3> <bin>' 
  E_y  = capacity factor x power x 8,760 h; capacity factor of the site's technology (country x loop x duration);
         where that technology has no dispatch in the scenario (the site meets the merged country target), E_y =
         country PHS fleet cycles (discharge per MWh of PHS energy capacity) x the site's energy capacity
         in its own scenario (D7): [build, 2039] -> 2030 value, [2040, 2049] -> 2040, >= 2050 -> 2050; if the
         technology has no output in that model year, the nearest model year with output is used
  annualised capital = sum_c cost_c x CRF(r_c, L_c): PHS plant capital at the PHS WACC of the site's country in its own
         scenario (model finance inputs; user 2026-11-18), split into construction (capex / L per yr) and financing
         (capex x [CRF(WACC, L) - 1/L]) following Hatton et al. 2026; L = 70 yr (model lifetime); grid connection
         (line + substation) and grid reinforcement L = 40 yr, road L = 25 yr (MSR lifetimes); power, energy,
         discharge and every cost of a partly built site scale with its built share
  transmission O&M: not included (user, 2026-11-16); fixed / variable O&M = model input rates of the site's PHS technology (USD/MW/yr, USD/MWh)
Battery benchmark: the same formula per country and scenario for each new battery cohort (1/2/4-hour; additions in
2030/2040/2050; model investment cost of the build year; 15-yr life; no grid or road cost), aggregated as total
discounted cost / total discounted discharge.
Reads [cases/<tag>/]siting_selected.csv. Writes ../00_data/processed/[cases/<tag>/]lcos_sites.csv, lcos_bess.csv.
Usage (from 01_script/): python3 run_lcos.py [--tag THA]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import v3_inputs as v3
from run_siting import SCEN, YEARS

FIG = Path(__file__).resolve().parents[1]
RAW, PROC = FIG / "00_data" / "raw", FIG / "00_data" / "processed"
OUT = PROC                                                    # set per case in main()
R = v3.discount_rate()                                        # 4.56 %/yr real (v3; was 7 %)
TL_FOM = 0.0                                                  # transmission O&M dropped (user, 2026-11-16)
CHARGE_PRICE = 40.0                       # USD/MWh charged (user 2026-11-18; Ember 2024 solar cost, VN and TH)
LIFE = dict(phs=v3.lifetime("50-hour CL VNM AAA"), line=v3.line_lifetime(), road=25)   # 70 / 50 (v3) / 25 (MSR) yr
CODE = {"Thailand": "THA", "Vietnam": "VNM", "Laos": "LAO", "Cambodia": "KHM", "Myanmar": "MMR"}
BESS_TECHS = ["1-hour Battery", "2-hour Battery", "4-hour Battery"]


def crf(n: int, r: float = R) -> float:
    """Capital recovery factor; 1 / n at r = 0 (concessional public debt, real rate floored at 0)."""
    return v3.crf(n, r)


def phs_wacc(scenario: str, country: str, tech: str) -> float:
    """Real WACC of a PHS technology in a country and scenario (v3 finance inputs, as PREP-SHOT)."""
    return v3.phs_wacc(scenario, country, tech)


SCEN_OF_RATES = "CONSTRAINED"                 # set per site: technology rates of the site's own scenario


def rate(stem: str, tech: str, year: int, scenario: str | None = None) -> float:
    """v3 technology input (tech_fixed_OM_cost, tech_variable_OM_cost, storage_*_efficiency, tech_investment_cost)."""
    return v3.tech_rate(scenario or SCEN_OF_RATES, stem, tech, year)


def step_year(y: int) -> int:
    return 2030 if y < 2040 else (2040 if y < 2050 else 2050)


PHS_TECH = r"^(\d+)-hour (CL|OL) "          # new PHS (v3 names carry a cost bin after the country)
FLEET = "PHS fleet"


def fleet_cycles(gen: pd.Series, ins: pd.Series) -> float:
    """Country PHS fleet utilisation: annual discharge [MWh] per MWh of energy capacity (all loop types and
    durations; energy capacity = power x duration)."""
    phs = [t for t in gen.index if re.match(PHS_TECH, str(t))]
    cap = sum(float(ins[t]) * int(re.match(PHS_TECH, str(t)).group(1)) for t in phs)
    return float(sum(float(gen[t]) for t in phs) / cap) if cap > 0 else 0.0


def capacity_factors(ds: xr.Dataset) -> dict:
    """Capacity factor (zone x technology) per model year, plus the column 'PHS fleet' = fleet cycles / 8,760 h
    (used with the site's energy capacity in MWh as its 'dispatch power')."""
    gen = ds.gen.sum(["hour", "month"])
    out = {}
    for y in YEARS:
        g, ins = gen.sel(year=y).to_pandas(), ds.install.sel(year=y).to_pandas()
        cf = (g / (ins * 8760)).where(ins > 0.01)
        cyc = [fleet_cycles(g.loc[z], ins.loc[z]) for z in cf.index]
        cf[FLEET] = np.where(np.asarray(cyc) > 0, np.asarray(cyc) / 8760, np.nan)
        out[y] = cf
    return out


def levelise(power_MW: float, build: int, life: int, annual_capital: dict, cf: dict, zone: str, tech: str,
             dispatch_MW: float | None = None, om_tech: str | None = None, charge_price: float = 0.0) -> dict:
    """Discounted cost by component and discounted discharge for one plant; annual_capital {component: USD/yr}.
    Discharge = capacity factor of `tech` x dispatch_MW (default power_MW) x 8,760 h; O&M rates of `om_tech`
    (default `tech`)."""
    om = om_tech or tech
    num = {k: 0.0 for k in list(annual_capital) + ["fixed O&M", "variable O&M"]
           + (["charging"] if charge_price > 0 else [])}
    den = 0.0
    for y in range(build, build + life):
        sy = step_year(y)
        c = np.nan
        for yy in sorted(YEARS, key=lambda v: (abs(v - sy), v)):    # nearest model year with output
            c = cf[yy].loc[zone, tech] if (tech in cf[yy].columns and zone in cf[yy].index) else np.nan
            if np.isfinite(c):
                break
        c = 0.0 if not np.isfinite(c) else float(c)
        e = c * (power_MW if dispatch_MW is None else dispatch_MW) * 8760
        d = (1 + R) ** -(y - build)
        for k, v in annual_capital.items():
            num[k] += v * d
        num["fixed O&M"] += rate("tech_fixed_OM_cost", om, min(y, 2050)) * power_MW * d
        num["variable O&M"] += rate("tech_variable_OM_cost", om, min(y, 2050)) * e * d
        if charge_price > 0:                                 # electricity bought to charge the discharged energy
            rte = (rate("storage_charge_efficiency", om, min(y, 2050))
                   * rate("storage_discharge_efficiency", om, min(y, 2050)))
            num["charging"] += charge_price * e / rte * d
        den += e * d
    return dict(num=num, den=den)


def site_lcos() -> pd.DataFrame:
    global SCEN_OF_RATES
    sites = pd.read_csv(PROC / "candidates.csv", low_memory=False).set_index("id")
    com = pd.read_csv(OUT / "siting_selected.csv")
    cfs = {s: capacity_factors(xr.open_dataset(RAW / "results" / f)) for s, f in SCEN.items()}
    rows = []
    for r in com.itertuples():
        st = sites.loc[r.id]
        SCEN_OF_RATES = r.scenario
        f = float(r.used_fraction)                         # built share scales power, energy, discharge, costs
        dur = min((6, 18, 50, 200), key=lambda d: abs(d - st["duration_h"]))
        tech = f"{dur}-hour {st['site_type']} {CODE[st['country']]} {st['site_class']}"     # v3 technology (bin)
        cf = cfs[r.scenario]
        cf_tech, dispatch = tech, None
        if not any(tech in cf[y].columns and np.isfinite(cf[y].loc[st["country"], tech]) for y in YEARS):
            # the site's technology class has no dispatch in this scenario (it meets the merged country target):
            # discharge = country PHS fleet cycles x the site's energy capacity
            cf_tech, dispatch = FLEET, f * st["energy_GWh"] * 1e3
        w = phs_wacc(r.scenario, st["country"], tech)          # PHS WACC of this country and scenario
        cap = {"construction": f * st["capex_USD"] / LIFE["phs"],
               "financing": f * st["capex_USD"] * (crf(LIFE["phs"], w) - 1.0 / LIFE["phs"]),
               "grid": f * st["grid_cost_USD"] * (crf(LIFE["line"]) + TL_FOM),
               "reinforcement": f * st["reinf_cost_USD"] * (crf(LIFE["line"]) + TL_FOM),
               "road": f * st["road_cost_USD"] * crf(LIFE["road"])}
        lv = levelise(f * st["power_MW"], int(r.build_year), LIFE["phs"], cap, cf, st["country"], cf_tech, dispatch,
                      om_tech=tech, charge_price=CHARGE_PRICE)
        den = lv["den"]
        comp = {f"lcos_{k.replace(' ', '_').replace('&', '').lower()}": (v / den if den > 0 else np.nan)
                for k, v in lv["num"].items()}
        rows.append(dict(scenario=r.scenario, id=r.id, site_label=r.site_label, admin_label=r.admin_label,
                         province_label=r.province_label,
                         country=st["country"], site_type=st["site_type"], tech=tech, dispatch_basis=cf_tech,
                         res_a=st["res_a"], res_b=st["res_b"],
                         build_year=r.build_year,
                         used_fraction=f, energy_GWh=f * st["energy_GWh"], power_MW=f * st["power_MW"],
                         duration_h=st["duration_h"], disc_discharge_MWh=den,
                         latitude=st["latitude"], longitude=st["longitude"], phs_wacc=w, **comp,
                         lcos_capital=comp["lcos_construction"] + comp["lcos_financing"],
                         lcos_USD_per_MWh=sum(v for v in comp.values() if np.isfinite(v))))   # capital not double-counted
    return pd.DataFrame(rows)


def bess_lcos() -> pd.DataFrame:
    global SCEN_OF_RATES
    rows = []
    for s, f in SCEN.items():
        SCEN_OF_RATES = s
        ds = xr.open_dataset(RAW / "results" / f)
        cf = capacity_factors(ds)
        ins = {y: ds.install.sel(year=y).to_pandas() for y in YEARS}
        for zone in [str(z) for z in ds.zone.values]:
            num = den = 0.0
            for tech in BESS_TECHS:
                prev = 0.0
                for y in YEARS:
                    p = float(ins[y].loc[zone, tech])
                    add = max(p - prev, 0.0) if y > YEARS[0] else p
                    prev = p
                    if add < 0.01:
                        continue
                    cap = {"capital": rate("tech_investment_cost", tech, y) * add * crf(v3.lifetime(tech))}
                    lv = levelise(add, y, 15, cap, cf, zone, tech)
                    num += sum(lv["num"].values()); den += lv["den"]
            if den > 0:
                rows.append(dict(scenario=s, country=zone, lcos_USD_per_MWh=num / den))
        ds.close()
    return pd.DataFrame(rows)


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="case name (00_data/processed/cases/<tag>/)")
    OUT = PROC / "cases" / ap.parse_args().tag if ap.parse_args().tag else PROC
    a = site_lcos()
    a.to_csv(OUT / "lcos_sites.csv", index=False)
    b = bess_lcos()
    b.to_csv(OUT / "lcos_bess.csv", index=False)
    print(a.groupby(["scenario", "country"])["lcos_USD_per_MWh"].median().round(0).unstack().to_string())
    print(b.pivot(index="country", columns="scenario", values="lcos_USD_per_MWh").round(0).to_string())


if __name__ == "__main__":
    main()
