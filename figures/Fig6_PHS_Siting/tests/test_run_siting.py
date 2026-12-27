"""Tests for the target and pool rules of run_siting.py (merged country targets, pool, shared-river caps)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_script"))
from run_siting import build_pool, deduct_existing, fallback_pairs, objective_cost, site_groups, water_caps  # noqa: E402


def test_groups_are_country_tech_duration_class_and_bin():
    c = pd.DataFrame(dict(region=["Thailand", "Thailand", "Vietnam_North"], site_type=["CL", "CL", "CL"],
                          duration_h=[50.0, 18.0, 61.0], site_class=["AA", "A", "AAA"]))
    assert list(site_groups(c)) == ["Thailand|CL|50|AA", "Thailand|CL|18|A", None]


def test_fallback_order_costlier_bins_then_cheaper_then_shorter_duration():
    tiers = fallback_pairs(["Thailand|CL|50|AA"])["Thailand|CL|50|AA"]
    order = tiers[-1]
    assert order[:3] == ["Thailand|CL|50|AA", "Thailand|CL|50|A", "Thailand|CL|50|AAA"]
    assert order[3:6] == ["Thailand|CL|18|AAA", "Thailand|CL|18|AA", "Thailand|CL|18|A"]
    assert all(t == order[:k + 2] for k, t in enumerate(tiers))           # cumulative


def test_fallback_in_vietnam_tries_the_other_half_with_the_same_bin_first():
    order = fallback_pairs(["Vietnam_South|CL|50|AAA"])["Vietnam_South|CL|50|AAA"][-1]
    assert order[:4] == ["Vietnam_South|CL|50|AAA", "Vietnam_North|CL|50|AAA", "Vietnam_South|CL|50|AA",
                         "Vietnam_North|CL|50|AA"]


def test_pool_keeps_cheapest_sites_per_kwh_and_per_kw():
    # a: cheap per kWh but little power; b: cheap per kW but costly per kWh; c: expensive on both
    cand = pd.DataFrame(dict(id=["a", "b", "c"], group="G", site_type="CL", water_frac=np.nan,
                             energy_GWh=[100.0, 1.0, 1.0], power_MW=[1.0, 100.0, 1.0],
                             siting_cost_USD=[1e8, 1e8, 1e9]))
    tg = pd.DataFrame(dict(group="G", E=[10.0], P=[10.0]))
    pool = build_pool(cand, tg, factor=1.0, minimum=1)
    assert set(pool["id"]) == {"a", "b"}


def test_water_caps_use_pumping_flow_and_shared_downstream_reaches():
    pool = pd.DataFrame(dict(id=["o1", "o2", "c1"], site_type=["OL", "OL", "CL"], q_pump=[100.0, 50.0, np.nan]))
    rivers = pd.DataFrame(dict(id=["o1", "o2"], src_reach=[1, 2], q_src_m3s=[20.0, 30.0],
                               downstream=["1;2;3", "2;3"]))
    caps = {int(round(rhs)): (list(idx), list(coef)) for idx, coef, rhs in water_caps(pool, rivers)}
    assert caps[20] == ([0], [100.0])                    # reach 1: only o1 draws at or above it
    assert caps[30] == ([0, 1], [100.0, 50.0])           # reach 2: o1 upstream and o2


def test_objective_cost_is_present_value_of_the_annual_fixed_costs_over_the_phs_life():
    sites = pd.DataFrame(dict(capex_USD=[100.0], grid_cost_USD=[10.0], reinf_cost_USD=[20.0], road_cost_USD=[5.0],
                              power_MW=[2.0]))
    r = 0.04563786378                                    # v3 real discount rate; lines 50 yr (v3)
    crf = lambda n: r / (1 - (1 + r) ** -n)
    af70 = 1 / crf(70)
    expect = 100.0 + 30.0 * crf(50) * af70 + 5.0 * crf(25) * af70 + 3.0 * 2.0 * af70
    assert objective_cost(sites, fom_rate=np.array([3.0]))[0] == pytest.approx(expect)


def test_existing_plant_is_deducted_from_its_region_targets_in_priority_order():
    tg = pd.DataFrame(dict(scenario="S", group=["Vietnam_South|CL|18", "Vietnam_North|OL|200"], year=2050,
                           E=[163.0, 123.0], P=[9056.0, 617.0]))
    plant = dict(region="Vietnam_South", site_type="OL", dur=6, start_year=2029, E=8.4, P=1200.0)
    out = deduct_existing(tg, [plant]).set_index("group")
    assert out.loc["Vietnam_South|CL|18", "E"] == pytest.approx(154.6)
    assert out.loc["Vietnam_South|CL|18", "P"] == pytest.approx(7856.0)
    assert out.loc["Vietnam_North|OL|200", "E"] == pytest.approx(123.0)      # other region untouched


def test_deduction_never_goes_below_zero_and_spills_to_the_next_group():
    tg = pd.DataFrame(dict(scenario="S", group=["R|OL|6", "R|CL|18"], year=2050, E=[5.0, 50.0], P=[800.0, 2000.0]))
    plant = dict(region="R", site_type="OL", dur=6, start_year=2029, E=8.4, P=1200.0)
    out = deduct_existing(tg, [plant]).set_index("group")
    assert out.loc["R|OL|6", "E"] == pytest.approx(0.0) and out.loc["R|OL|6", "P"] == pytest.approx(0.0)
    assert out.loc["R|CL|18", "E"] == pytest.approx(46.6) and out.loc["R|CL|18", "P"] == pytest.approx(1600.0)
