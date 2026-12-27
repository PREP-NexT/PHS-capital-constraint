"""Tests for the open-loop water rules (source river within the tunnel reach; no river wholly in another country;
Hunt's design rule for the usable share)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_script"))
from water_rules import RiverNet, pick_source, water_fraction  # noqa: E402


def _net() -> RiverNet:
    # 1 -> 2 -> 3 (all Malaysia)                    : wholly foreign river
    # 10 -> 11 -> 12 (Thailand, border, Malaysia)    : touches Thailand
    # 20 (Malaysia) -> 21 (Thailand)                 : flows into Thailand downstream
    # 31 (Thailand) -> 30 (Malaysia), 32 small tributary of 30 (Malaysia): upstream main stem in Thailand
    rows = [(1, 2, 500, 400.0), (2, 3, 600, 450.0), (3, 0, 700, 500.0),
            (10, 11, 100, 60.0), (11, 12, 150, 70.0), (12, 0, 200, 80.0),
            (20, 21, 100, 50.0), (21, 0, 200, 90.0),
            (31, 30, 300, 40.0), (32, 30, 10, 2.0), (30, 0, 320, 45.0)]
    df = pd.DataFrame(rows, columns=["HYRIV_ID", "NEXT_DOWN", "UPLAND_SKM", "DIS_AV_CMS"])
    countries = {1: {"Malaysia"}, 2: {"Malaysia"}, 3: {"Malaysia"},
                 10: {"Thailand"}, 11: {"Thailand", "Malaysia"}, 12: {"Malaysia"},
                 20: {"Malaysia"}, 21: {"Thailand"},
                 31: {"Thailand"}, 32: {"Malaysia"}, 30: {"Malaysia"}}
    return RiverNet(df, countries)


@pytest.mark.parametrize("reach, allowed", [(1, False), (10, True), (20, True), (30, True)])
def test_river_wholly_in_another_country_is_forbidden(reach, allowed):
    assert _net().touches(reach, "Thailand") is allowed


def test_source_is_the_largest_allowed_reach():
    reach, q = pick_source([1, 2, 10, 11], _net(), "Thailand")       # 1, 2 are larger but wholly Malaysian
    assert (reach, q) == (11, 70.0)


def test_no_allowed_reach_gives_no_source():
    assert pick_source([1, 2], _net(), "Thailand") == (None, 0.0)


@pytest.mark.parametrize("q_src, q_pump, f", [(66.9, 306.95, 66.9 / 306.95), (900.0, 306.95, 1.0), (0.0, 50.0, 0.0)])
def test_pumping_may_use_up_to_the_full_mean_flow(q_src, q_pump, f):
    # user rule 2026-11-16: usable flow = 100 % of the river's long-term mean discharge
    assert water_fraction(q_src, q_pump) == pytest.approx(f)


def test_downstream_path_includes_the_source():
    assert _net().downstream(10) == [10, 11, 12]
