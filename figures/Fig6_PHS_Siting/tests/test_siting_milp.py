"""Tests for the Fig. 5 site-selection MILP (run from the figure folder: python3 -m pytest tests -q)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_script"))
from siting_milp import SitingModel, split_vietnam_targets  # noqa: E402

YEARS = [2030, 2040, 2050]


def _sites(rows: list[dict]) -> pd.DataFrame:
    base = dict(site_type="CL", res_a="", res_b="", pair="", energy_GWh=10.0, power_MW=500.0,
                total_cost_USD=1e9, group="A|CL|18")
    d = pd.DataFrame([{**base, **r} for r in rows])
    d["pair"] = np.where(d["pair"] == "", d["id"], d["pair"])
    return d


def _targets(scen: str, group: str, e: dict[int, float]) -> dict:
    return {(scen, group, y): (v, 0.0) for y, v in e.items()}


def test_reservoir_is_used_at_most_once():
    # s1 and s2 share reservoir R1 (two sizes of one pair); s3 is separate and more expensive
    sites = _sites([dict(id="s1", res_a="R1", res_b="R2", pair="P", total_cost_USD=1e9),
                    dict(id="s2", res_a="R1", res_b="R2", pair="P", total_cost_USD=1e9),
                    dict(id="s3", res_a="R3", res_b="R4", total_cost_USD=5e9)])
    m = SitingModel(sites, _targets("S", "A|CL|18", {2030: 0, 2040: 0, 2050: 20}), ["S"], YEARS)
    sol = m.solve_min_cost()
    built = set(sol.built("S", 2050))
    assert built == {"s3", "s1"} or built == {"s3", "s2"}


def test_open_loop_site_is_built_as_a_fraction():
    sites = _sites([dict(id="o1", site_type="OL", energy_GWh=100.0, power_MW=500.0, total_cost_USD=10e9,
                         group="A|OL|200")])
    m = SitingModel(sites, _targets("S", "A|OL|200", {2030: 5, 2040: 10, 2050: 10}), ["S"], YEARS)
    sol = m.solve_min_cost()
    assert sol.fraction("S", "o1", 2030) == pytest.approx(0.05, abs=1e-6)
    assert sol.fraction("S", "o1", 2050) == pytest.approx(0.10, abs=1e-6)
    disc = 1.04563786378 ** -10          # v3 real discount rate
    assert sol.cost["S"] == pytest.approx(10e9 * (0.05 + 0.05 * disc), rel=1e-6)


def test_build_is_monotone_and_discounted():
    sites = _sites([dict(id="a", total_cost_USD=1e9), dict(id="b", total_cost_USD=1e9)])
    m = SitingModel(sites, _targets("S", "A|CL|18", {2030: 10, 2040: 10, 2050: 20}), ["S"], YEARS)
    sol = m.solve_min_cost()
    assert len(sol.built("S", 2030)) == 1 and len(sol.built("S", 2050)) == 2
    assert set(sol.built("S", 2030)) <= set(sol.built("S", 2050))
    assert sol.cost["S"] == pytest.approx(1e9 + 1e9 * 1.04563786378 ** -20, rel=1e-6)


def _two_ol_sites() -> pd.DataFrame:
    return _sites([dict(id="o1", site_type="OL", energy_GWh=100.0, power_MW=500.0, total_cost_USD=1e9,
                        group="A|OL|200"),
                   dict(id="o2", site_type="OL", energy_GWh=100.0, power_MW=500.0, total_cost_USD=2e9,
                        group="A|OL|200")])


def test_shared_river_caps_open_loop_withdrawals():
    # o1 draws upstream (checkpoint flow 20 m3/s), o2 downstream (checkpoint flow 30); Hunt's flow 100 for both
    caps = [(np.array([0]), np.array([100.0]), 20.0), (np.array([0, 1]), np.array([100.0, 100.0]), 30.0)]
    m = SitingModel(_two_ol_sites(), _targets("S", "A|OL|200", {2030: 0, 2040: 0, 2050: 25}), ["S"], YEARS,
                    final_caps=caps)
    sol = m.solve_min_cost()
    assert sol.fraction("S", "o1", 2050) == pytest.approx(0.20, abs=1e-6)
    assert sol.fraction("S", "o2", 2050) == pytest.approx(0.05, abs=1e-6)
    assert sol.shortfall["S"]["E_short"].sum() == pytest.approx(0.0, abs=1e-6)


def test_target_above_water_limit_is_reported_as_shortfall():
    caps = [(np.array([0]), np.array([100.0]), 20.0), (np.array([0, 1]), np.array([100.0, 100.0]), 30.0)]
    m = SitingModel(_two_ol_sites(), _targets("S", "A|OL|200", {2030: 0, 2040: 0, 2050: 40}), ["S"], YEARS,
                    final_caps=caps)
    sol = m.solve_min_cost()
    short = sol.shortfall["S"].set_index("year")
    assert short.loc[2050, "E_short"] == pytest.approx(10.0, abs=1e-6)       # 30 GWh of water-feasible capacity
    assert sol.fraction("S", "o1", 2050) + sol.fraction("S", "o2", 2050) == pytest.approx(0.30, abs=1e-6)


def test_overlapping_open_loop_sites_share_one_valley():
    caps = [(np.array([0, 1]), np.array([1.0, 1.0]), 1.0)]                # same valley at two dam heights
    m = SitingModel(_two_ol_sites(), _targets("S", "A|OL|200", {2030: 0, 2040: 0, 2050: 150}), ["S"], YEARS,
                    final_caps=caps)
    sol = m.solve_min_cost()
    assert sol.fraction("S", "o1", 2050) + sol.fraction("S", "o2", 2050) == pytest.approx(1.0, abs=1e-6)
    assert sol.shortfall["S"].set_index("year").loc[2050, "E_short"] == pytest.approx(50.0, abs=1e-6)


def test_other_technology_fills_only_the_gap_of_its_duration_class():
    # OL target 30 GWh but OL water allows 10; a costly same-duration CL site fills the gap; the cheap OL is used fully
    sites = _sites([dict(id="o1", site_type="OL", energy_GWh=100.0, power_MW=500.0, total_cost_USD=1e9,
                         group="A|OL|200"),
                    dict(id="c1", energy_GWh=20.0, power_MW=100.0, total_cost_USD=5e9, group="A|CL|200"),
                    dict(id="c2", energy_GWh=40.0, power_MW=200.0, total_cost_USD=1e9, group="A|CL|200")])
    caps = [(np.array([0]), np.array([1.0]), 0.1)]
    m = SitingModel(sites, _targets("S", "A|OL|200", {2030: 0, 2040: 0, 2050: 30}), ["S"], YEARS,
                    final_caps=caps, combos={"A|OL|200": [["A|OL|200", "A|CL|200"]]})
    sol = m.solve_min_cost()
    assert sol.fraction("S", "o1", 2050) == pytest.approx(0.1, abs=1e-6)
    assert set(sol.built("S", 2050)) == {"o1", "c2"}                       # cheapest fill of the 20 GWh gap
    short = sol.shortfall["S"].set_index(["group", "year"])
    assert short.loc[("A|OL|200", 2050), "E_short"] == pytest.approx(20.0, abs=1e-6)   # own-technology gap
    assert short.loc[("A|OL|200 tier 1", 2050), "E_short"] == pytest.approx(0.0, abs=1e-6)   # filled


def test_same_type_shorter_duration_fills_before_other_type_shorter():
    # 200 h OL target 30 GWh, no 200 h sites; 50 h OL (dearer) must be used before 50 h CL (cheaper)
    sites = _sites([dict(id="o50", site_type="OL", energy_GWh=30.0, power_MW=600.0, total_cost_USD=5e9,
                         group="A|OL|50"),
                    dict(id="c50", energy_GWh=30.0, power_MW=600.0, total_cost_USD=1e9, group="A|CL|50")])
    tiers = {"A|OL|200": [["A|OL|200", "A|CL|200"], ["A|OL|200", "A|CL|200", "A|OL|50"],
                          ["A|OL|200", "A|CL|200", "A|OL|50", "A|CL|50"]]}
    m = SitingModel(sites, _targets("S", "A|OL|200", {2030: 0, 2040: 0, 2050: 30}), ["S"], YEARS, combos=tiers,
                    min_share=np.array([np.nan, np.nan]))
    assert m.solve_min_cost().built("S", 2050) == ["o50"]


def test_partial_build_has_a_minimum_share():
    sites = _sites([dict(id="o1", site_type="OL", energy_GWh=100.0, power_MW=500.0, total_cost_USD=10e9,
                         group="A|OL|200")])
    m = SitingModel(sites, _targets("S", "A|OL|200", {2030: 0, 2040: 0, 2050: 10}), ["S"], YEARS,
                    min_share=np.array([0.25]))
    assert m.solve_min_cost().fraction("S", "o1", 2050) == pytest.approx(0.25)


def test_whole_build_when_no_minimum_share():
    sites = _sites([dict(id="o1", site_type="OL", energy_GWh=100.0, power_MW=500.0, total_cost_USD=10e9,
                         group="A|OL|200")])
    m = SitingModel(sites, _targets("S", "A|OL|200", {2030: 0, 2040: 0, 2050: 10}), ["S"], YEARS,
                    min_share=np.array([np.nan]))
    assert m.solve_min_cost().fraction("S", "o1", 2050) == pytest.approx(1.0)


def test_last_fallback_tier_is_strict():
    # 200 h OL target 50 GWh; only 30 GWh of candidates in the whole chain -> infeasible, not a shortfall
    sites = _sites([dict(id="c50", energy_GWh=30.0, power_MW=600.0, total_cost_USD=1e9, group="A|CL|50")])
    tiers = {"A|OL|200": [["A|OL|200", "A|CL|200"], ["A|OL|200", "A|CL|200", "A|CL|50"]]}
    m = SitingModel(sites, _targets("S", "A|OL|200", {2030: 0, 2040: 0, 2050: 50}), ["S"], YEARS, combos=tiers)
    with pytest.raises(RuntimeError):
        m.solve_min_cost()


def test_partial_linear_build_of_a_200_hour_closed_loop_site():
    sites = _sites([dict(id="c200", energy_GWh=100.0, power_MW=500.0, total_cost_USD=10e9, group="A|CL|200")])
    m = SitingModel(sites, _targets("S", "A|CL|200", {2030: 0, 2040: 0, 2050: 10}), ["S"], YEARS,
                    min_share=np.array([0.0]))
    assert m.solve_min_cost().fraction("S", "c200", 2050) == pytest.approx(0.10)


def test_sites_closer_than_the_minimum_distance_are_not_both_built():
    # two cheap partial 200 h sites in conflict; target needs 30 GWh -> one is built (at 0.3), not two halves
    sites = _sites([dict(id="a", energy_GWh=100.0, power_MW=500.0, total_cost_USD=1e9, group="A|OL|200"),
                    dict(id="b", energy_GWh=100.0, power_MW=500.0, total_cost_USD=1e9, group="A|OL|200")])
    m = SitingModel(sites, _targets("S", "A|OL|200", {2030: 0, 2040: 0, 2050: 30}), ["S"], YEARS,
                    min_share=np.array([0.0, 0.0]), conflicts=[(0, 1)])
    sol = m.solve_min_cost()
    assert len(sol.built("S", 2050)) == 1


def test_vietnam_targets_split_and_move_when_no_candidates():
    t = pd.DataFrame([dict(zone="Vietnam", site_type="OL", dur=200, year=2050, E=100.0, P=500.0)])
    groups_with_sites = {"Vietnam_North|OL|200"}
    out = split_vietnam_targets(t, groups_with_sites)
    assert out.loc[out.group == "Vietnam_North|OL|200", "E"].sum() == pytest.approx(100.0)
    assert "Vietnam_South|OL|200" not in set(out.group)
