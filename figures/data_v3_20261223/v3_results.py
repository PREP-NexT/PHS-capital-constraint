"""Access layer for the v3 PREP-SHOT results (runs of 2026-12-23 by Zhanwei Liu on input_v3_20261223).

Every figure script that uses v3 results should import this module instead of hard-coding file names:

    import sys; sys.path.insert(0, "<storage>/3_result/data_v3_20261223")
    import v3_results as v3
    ds = v3.open_run("CONSTRAINED")          # costs already rescaled to 2025 present value
    demand = v3.read_input("CONSTRAINED", "demand")

Cost basis. The v3 configs have no ``base_year``; PREP-SHOT then discounts to the first modeled year (2030)
instead of 2025, so every reported cost is (1 + d)^5 = 1.25 times the 2025 present value
(d = 4.5638 %, real). ``open_run`` divides all cost variables by this factor. Capacities, dispatch and
``public_debt_newtech`` (the left side of the public-capital constraint) do not depend on ``base_year``
(PREP-SHOT test ``test_base_year_scales_npv_uniformly_without_changing_upfront_debt``) and are left as they are.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
INPUT = HERE.parents[1] / "inputs" / "input_v3_20261223"          # open-source package layout
SOURCE = HERE                                   # put the MSEA_<scenario>_v3.nc results here
DISCOUNT = 0.04563786378
BASE_YEAR_FACTOR = (1 + DISCOUNT) ** 5          # 2030 -> 2025 present value
COUNTRIES = ["Thailand", "Vietnam", "Myanmar", "Cambodia", "Laos"]
YEARS = (2030, 2040, 2050)
WEATHER_YEARS = tuple(range(2004, 2025))        # 2024 = base input (CONSTRAINED)
BASE_WEATHER = 2024
COST_VARS = ("cost", "cost_fix", "cost_var", "cost_newtech", "cost_newline", "income",
             "cost_fix_breakdown", "cost_var_breakdown", "cost_fuel_breakdown", "cost_newtech_breakdown",
             "cost_newline_breakdown")


def path(name: str) -> Path:
    """Result file of scenario ``name`` (e.g. 'CONSTRAINED', 'PPP_RDF', 'CONSTRAINED_weather2010')."""
    local = HERE / f"MSEA_{name}_v3.nc"
    if local.exists():
        return local
    remote = SOURCE / local.name
    if remote.exists():
        raise PermissionError(f"{remote} exists but has not been copied (readable only by Zhanwei Liu?)")
    raise FileNotFoundError(local)


def available() -> list[str]:
    return sorted(p.name[5:-6] for p in HERE.glob("MSEA_*_v3.nc"))


def open_run(name: str, rescale: bool = True) -> xr.Dataset:
    """Open a result; cost variables in 2025 present value unless ``rescale`` is False."""
    ds = xr.open_dataset(path(name))
    if rescale:
        ds = ds.assign({k: ds[k] / BASE_YEAR_FACTOR for k in COST_VARS if k in ds})
        ds.attrs["cost_basis"] = "2025 present value (reported values / 1.25)"
    return ds


def read_input(name: str, stem: str) -> pd.DataFrame:
    """Input CSV of a scenario: the scenario's own file if it has one, else the CONSTRAINED base file."""
    own = INPUT / "scenarios" / name / "input" / f"{stem}.csv"
    return pd.read_csv(own if own.exists() else INPUT / "input" / f"{stem}.csv")


@lru_cache(maxsize=None)
def summary() -> pd.DataFrame:
    """Zhanwei Liu's summary of all 46 runs, with system cost in 2025 present value (bn USD)."""
    d = pd.read_csv(HERE / "summary_46_scenarios_v3.csv")
    d["scenario"] = d.scenario.str.replace("^MSEA_", "", regex=True).str.replace("_v3$", "", regex=True)
    d["cost_bn_2025pv"] = d.p_obj_usd / BASE_YEAR_FACTOR / 1e9
    return d.set_index("scenario")


# ------------------------------------------------------------------ technology helpers
def is_phs(tech: str) -> bool:
    return " CL " in tech or " OL " in tech or tech.endswith("PSH")


def is_battery(tech: str) -> bool:
    return "Battery" in tech


def duration(tech: str) -> float:
    """Storage duration in hours from the technology name (nan for others)."""
    m = re.match(r"(\d+)-hour", tech)
    return float(m.group(1)) if m else float("nan")


def group(tech: str) -> str:
    """Figure groups of Figs 3-5: PHS, BESS, Solar, Wind, Gas, Coal, Hydro, Other."""
    if is_phs(tech):
        return "PHS"
    if is_battery(tech):
        return "BESS"
    if tech == "SolarPV":
        return "Solar"
    if "Wind" in tech:
        return "Wind"
    if tech in ("Gas", "Coal"):
        return tech
    if tech.startswith("Hydro") or tech == "SmallHydro":
        return "Hydro"
    return "Other"
