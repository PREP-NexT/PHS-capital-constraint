"""v3 PREP-SHOT inputs and results used by the siting and LCOS steps (2026-12-23).

Inputs: hard links of storage/1_data/input_v3_20261223 in ../00_data/raw/model_inputs_v3/{base,<SCENARIO>}/ (a
scenario file overrides the base file, as in the model). Results: ../00_data/raw/results/MSEA_<SCENARIO>_v3.nc
(hard links of 3_result/data_v3_20261223). Only capacities and dispatch are read from the results, which do not
depend on the cost basis (see data_v3_20261223/README.md), so the raw files are opened directly.

All rates are real (constant 2025 USD): discount rate 4.56 %/yr (7 % nominal / 2.33 % expected inflation); PHS WACC
from the finance files (real; concessional public debt floored at 0, held as 1e-6 in the input).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

FIG = Path(__file__).resolve().parents[1]
RAW = FIG / "00_data" / "raw"
INPUTS = RAW / "model_inputs_v3"
RESULTS = RAW / "results"
SCENARIOS = ("CONSTRAINED", "MITIGATION", "UNCONSTRAINED")
PHS_NEW = re.compile(r"^(\d+)-hour (CL|OL) ([A-Z]{3}) (AAA|AA|A)$")   # new PHS: <D>-hour <type> <ISO3> <bin>
BINS = ("AAA", "AA", "A")                                             # cheapest first


def result_path(scenario: str) -> Path:
    return RESULTS / f"MSEA_{scenario}_v3.nc"


@lru_cache(maxsize=None)
def read(scenario: str, stem: str) -> pd.DataFrame:
    own = INPUTS / scenario / f"{stem}.csv"
    return pd.read_csv(own if own.exists() else INPUTS / "base" / f"{stem}.csv")


def discount_rate(scenario: str = "CONSTRAINED") -> float:
    """Real discount rate of the model (one value for all zones and years)."""
    v = read(scenario, "economic_discount_factor")["value"].unique()
    if len(v) != 1:
        raise ValueError(f"expected one discount rate, got {v}")
    return float(v[0])


def line_cost_per_mw_km() -> float:
    """Greenfield transmission investment cost of the model [USD/MW/km]."""
    v = read("CONSTRAINED", "transmission_investment_cost")["value"].unique()
    if len(v) != 1:
        raise ValueError(f"expected one line cost, got {v}")
    return float(v[0])


def line_lifetime() -> int:
    v = read("CONSTRAINED", "transmission_lifetime")["value"].unique()
    if len(v) != 1:
        raise ValueError(f"expected one line lifetime, got {v}")
    return int(v[0])


def tech_rate(scenario: str, stem: str, tech: str, year: int) -> float:
    """Year-dependent technology input (cost, efficiency): value of the latest model year <= year (else first)."""
    d = read(scenario, stem)
    d = d[d["tech"] == tech]
    if d.empty:
        raise KeyError(f"{tech} not in {stem} ({scenario})")
    yrs = d["year"].astype(int)
    pick = yrs[yrs <= year].max() if (yrs <= year).any() else yrs.min()
    return float(d.loc[yrs == pick, "value"].iloc[0])


def lifetime(tech: str, scenario: str = "CONSTRAINED") -> int:
    d = read(scenario, "tech_lifetime")
    v = d.loc[d["tech"] == tech, "value"].unique()
    if len(v) != 1:
        raise ValueError(f"{tech}: lifetimes {v}")
    return int(v[0])


def phs_wacc(scenario: str, zone: str, tech: str) -> float:
    """WACC (real) of a technology in a zone: public x public rate + private debt x its rate + rest x equity rate,
    as PREP-SHOT; values below 1e-5 (the model's stand-in for 0 %) are returned as 0."""
    pub = read(scenario, "finance_public_debt_ratio").set_index("tech")["value"][tech]
    prv = read(scenario, "finance_private_debt_ratio").set_index("tech")["value"][tech]

    def cost(stem: str) -> float:
        d = read(scenario, stem)
        return float(d.loc[(d["tech"] == tech) & (d["zone"] == zone), "value"].iloc[0])

    w = (float(pub) * cost("finance_cost_of_public_debt") + float(prv) * cost("finance_cost_of_private_debt")
         + (1 - float(pub) - float(prv)) * cost("finance_cost_of_private_equity"))
    return 0.0 if w < 1e-5 else w


def crf(n: int, r: float) -> float:
    """Capital recovery factor; 1 / n at r = 0 (no division by zero)."""
    if abs(r) < 1e-9:
        return 1.0 / n
    return r / (1 - (1 + r) ** -n)
