#!/usr/bin/env python3
"""Fig. 2, v3 basis (2026-12-23): public investment, public-capital constraint, budget-share curve, existing PHS.

Writes to ../00_data/processed/:
  public_investment_v3_history.csv     IRENASTAT public investment (all technologies) 2015-2024 by country,
                                       million 2023 USD and billion 2025 USD (x 1.0566)
  public_investment_v3_projection.csv  yearly public capital 2025-2050 by country = 2015-2024 mean (2025 USD) x
                                       GDP_y / GDP_2025 (World Bank 2025 x SSP2, finance_data_v3.xlsx Public_capital);
                                       share for storage and grids = 100 % (v3). Modeled-year constraint = sum of the
                                       yearly amounts 2026-2030, 2031-2040, 2041-2050 (asserted against the input).
  fund_curve_v3.csv                    PHS (and battery) 2050 capacity vs the constraint: CONSTRAINED and the budget-
                                       share runs (10/50/150/200 % of the 2015-2024 base) plus UNCONSTRAINED. GW and
                                       system cost from v3_results.summary() (all runs); GWh and public capital used
                                       from the result files when they are readable (USE_NC), otherwise empty.
  existing_phs_v3.csv                  existing PHS of the model (6-hour PSH in tech_existing, incl. Bac Ai, commission
                                       year 2029, counted from 2030)
Inputs: ../00_data/raw/v3/ (hard links; see SOURCES.md). No model runs.
Usage : python3 prepare_fig2_v3_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

FIG = Path(__file__).resolve().parents[1]
RAW = FIG / "00_data" / "raw" / "v3"
OUT = FIG / "00_data" / "processed"
sys.path.insert(0, str(FIG.parent / "data_v3_20261223"))
import v3_results as v3  # noqa: E402

USD2023_TO_2025 = 1.0566
WINDOW = range(2015, 2025)
PERIODS = {2030: range(2026, 2031), 2040: range(2031, 2041), 2050: range(2041, 2051)}
SHARES = {10: "CONSTRAINED_avg2015-2024_share10", 50: "CONSTRAINED_avg2015-2024_share50", 100: "CONSTRAINED",
          150: "CONSTRAINED_avg2015-2024_share150", 200: "CONSTRAINED_avg2015-2024_share200"}
USE_NC = True                     # read GWh and public capital used from the nc files that are readable
ISO = {"KHM": "Cambodia", "LAO": "Laos", "MMR": "Myanmar", "THA": "Thailand", "VNM": "Vietnam"}


def irena_history() -> pd.DataFrame:
    d = json.loads((RAW / "finance" / "PUBFIN_2026_H2.json").read_text())
    dims = [d["dimension"][k]["category"] for k in d["id"]]
    keys = [sorted(cat["index"], key=cat["index"].get) for cat in dims]
    idx = pd.MultiIndex.from_product(keys, names=["iso", "tech", "year_idx"])
    s = pd.Series(d["value"], index=idx, dtype=float).fillna(0.0)
    years = dims[2]["label"]
    s.index = s.index.set_levels([years[k] for k in s.index.levels[2]], level=2)
    out = s.groupby(["iso", "year_idx"]).sum().reset_index(name="musd_2023")
    out["country"] = out.iso.map(ISO)
    out["year"] = out.year_idx.astype(int)
    out = out[out.year.isin(WINDOW)][["year", "country", "musd_2023"]]
    out["bnusd_2025"] = out.musd_2023 * USD2023_TO_2025 / 1e3
    mean = out.groupby("country").musd_2023.mean()
    check = {"Thailand": 191, "Vietnam": 685, "Myanmar": 58, "Cambodia": 66, "Laos": 399}   # input_v3 README 5.11
    assert all(abs(mean[k] - v) < 1 for k, v in check.items()), mean
    return out.sort_values(["year", "country"]).reset_index(drop=True)


def gdp() -> pd.DataFrame:
    """GDP (2025 USD) by year 2025-2050 and country, cached values of finance_data_v3.xlsx Public_capital."""
    ws = openpyxl.load_workbook(RAW / "finance" / "finance_data_v3.xlsx", data_only=True)["Public_capital"]
    rows = list(ws.iter_rows(values_only=True))
    head = next(i for i, r in enumerate(rows) if r[0] == "Year" and r[8] == "Cambodia")
    names = [str(x) for x in rows[head][8:13]]
    body = [r for r in rows[head + 1:] if isinstance(r[0], int)]
    return pd.DataFrame([r[8:13] for r in body], index=[r[0] for r in body], columns=names).astype(float)


def projection(hist: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = hist.groupby("country").bnusd_2025.mean()                       # 2025 level, 100 % share
    g = gdp()
    yearly = (g / g.loc[2025]) * base[g.columns]
    yearly = yearly[v3.COUNTRIES]
    cons = pd.DataFrame({y: yearly.loc[list(p)].sum() for y, p in PERIODS.items()}).T
    model = pd.read_csv(RAW / "inputs" / "CONSTRAINED_finance_public_debt_max_zone.csv").pivot(
        index="year", columns="zone", values="value")[v3.COUNTRIES] / 1e9
    # rtol 1e-4: the workbook uses the unrounded CPI multiplier (1.05658), the README rounds it to 1.0566
    assert np.allclose(cons.values, model.loc[list(PERIODS)].values, rtol=1e-4), (cons, model)
    proj = yearly.reset_index(names="year").melt(id_vars="year", var_name="country", value_name="bnusd_2025")
    cons.index.name = "modeled_year"
    return proj, cons


def constraint_sums() -> dict[int, pd.Series]:
    out = {}
    for sh in SHARES:
        f = RAW / "inputs" / ("CONSTRAINED_finance_public_debt_max_zone.csv" if sh == 100 else
                              f"share{sh}_finance_public_debt_max_zone.csv")
        out[sh] = pd.read_csv(f).groupby("year").value.sum() / 1e9
        assert np.allclose(out[sh], out.get(100, out[sh]) * sh / 100 if 100 in out else out[sh])
    for sh in SHARES:
        assert np.allclose(out[sh], out[100] * sh / 100, rtol=1e-6), sh
    return out


def nc_values(name: str) -> dict[str, float]:
    try:
        ds = v3.open_run(name)
    except (FileNotFoundError, PermissionError):
        return {}
    inst = ds.install.sel(year=2050).to_pandas().sum()
    phs = [t for t in inst.index if v3.is_phs(t)]
    bat = [t for t in inst.index if v3.is_battery(t)]
    pub = ds.public_debt_newtech.sum(["zone", "tech"]).to_pandas() / 1e9
    return {"phs_energy_GWh": sum(inst[t] * v3.duration(t) for t in phs) / 1e3,
            "bess_energy_GWh": sum(inst[t] * v3.duration(t) for t in bat) / 1e3,
            "phs_power_GW_nc": inst[phs].sum() / 1e3,
            **{f"public_capital_used_{y}_bnUSD": float(pub.loc[y]) for y in v3.YEARS}}


def fund_curve() -> pd.DataFrame:
    s = v3.summary()
    cons = constraint_sums()
    rows = []
    for sh, name in list(SHARES.items()) + [(None, "UNCONSTRAINED")]:
        r = s.loc[name]
        row = dict(scenario=name, share_pct=sh, phs_power_GW=r.phs_2050_gw, bess_power_GW=r.battery_2050_gw,
                   system_cost_bnUSD_2025pv=r.cost_bn_2025pv)
        if sh is not None:
            row.update({f"constraint_{y}_bnUSD": cons[sh].loc[y] for y in v3.YEARS})
            row["constraint_sum_bnUSD"] = cons[sh].sum()
        if USE_NC:
            nv = nc_values(name)
            if nv:
                assert abs(nv.pop("phs_power_GW_nc") - r.phs_2050_gw) < 0.02, name
            row.update(nv)
        rows.append(row)
    return pd.DataFrame(rows)


def existing_phs() -> pd.DataFrame:
    te = pd.read_csv(RAW / "inputs" / "CONSTRAINED_tech_existing.csv")
    e = te[te.tech.str.endswith("PSH")].copy()
    e["duration_h"] = e.tech.map(v3.duration)
    e["energy_GWh"] = e.capacity * e.duration_h / 1e3
    e["in_model_from"] = np.where(e.commission_year < 2030, 2030, e.commission_year)
    e["name"] = e.capacity.map({1000.0: "Lam Ta Khong", 171.0: "Bhumibol", 360.0: "Srinagarind (units 4-5)",
                                1200.0: "Bac Ai"})
    assert abs(e.capacity.sum() - 2731) < 1e-6, e.capacity.sum()
    return e[["name", "tech", "zone", "commission_year", "in_model_from", "capacity", "duration_h", "energy_GWh"]]


def main() -> None:
    h = irena_history()
    h.to_csv(OUT / "public_investment_v3_history.csv", index=False)
    proj, cons = projection(h)
    proj.to_csv(OUT / "public_investment_v3_projection.csv", index=False)
    cons.to_csv(OUT / "public_capital_constraint_v3.csv")
    f = fund_curve()
    f.to_csv(OUT / "fund_curve_v3.csv", index=False)
    e = existing_phs()
    e.to_csv(OUT / "existing_phs_v3.csv", index=False)
    print(h.groupby("year").bnusd_2025.sum().round(3).to_string())
    print("mean 2015-2024 [bn 2025 USD/yr]:", round(h.groupby("year").bnusd_2025.sum().mean(), 3))
    print(cons.round(3).to_string(), cons.sum(1).round(3).to_string(), sep="\n")
    print(f.round(2).to_string())
    print(e.to_string())


if __name__ == "__main__":
    main()
