"""Tests for the closed-loop rule: both reservoirs inside the site's own country."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from shapely.geometry import Point, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_script"))
from border_rules import both_reservoirs_inside  # noqa: E402

COUNTRY = box(0, 0, 100_000, 100_000)            # 100 km square, metric CRS


def test_reservoir_points_decide_when_available():
    assert both_reservoirs_inside(COUNTRY, upper=Point(50_000, 50_000), lower=Point(60_000, 50_000))
    assert not both_reservoirs_inside(COUNTRY, upper=Point(50_000, 50_000), lower=Point(101_000, 50_000))


def test_footprint_polygon_decides_without_points():
    assert both_reservoirs_inside(COUNTRY, footprint=box(10_000, 10_000, 12_000, 12_000))
    assert not both_reservoirs_inside(COUNTRY, footprint=box(99_000, 10_000, 101_000, 12_000))


@pytest.mark.parametrize("x_km, sep_km, inside", [(50.0, 3.0, True), (1.5, 3.0, False), (4.9, 3.0, True)])
def test_fallback_circle_with_radius_equal_to_separation(x_km, sep_km, inside):
    assert both_reservoirs_inside(COUNTRY, pair_point=Point(x_km * 1000, 50_000), separation_km=sep_km) is inside
