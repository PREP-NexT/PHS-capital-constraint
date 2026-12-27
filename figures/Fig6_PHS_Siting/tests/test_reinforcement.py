"""Tests for the grid-reinforcement path (ReEDS/reVX rule: trace along existing lines to the capital)."""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_script"))
from reinforcement import ReinforcementNetwork, reinforcement_cost_per_mw  # noqa: E402

KM = 1000.0


def _net(lines: list[LineString], **kw) -> ReinforcementNetwork:
    return ReinforcementNetwork(gpd.GeoSeries(lines, crs="ESRI:54009"), **kw)


def test_path_follows_lines_and_counts_snaps_and_gaps():
    # A: 0-10 km, B: 10.5-20 km (0.5 km snap, connected), C: 30-40 km (10 km gap to B)
    net = _net([LineString([(0, 0), (10 * KM, 0)]),
                LineString([(10.5 * KM, 0), (20 * KM, 0)]),
                LineString([(30 * KM, 0), (40 * KM, 0)])], snap_m=2 * KM)
    km = net.km_to((0.0, 0.0), np.array([[40 * KM, 0.0]]))
    assert km[0] == pytest.approx(40.0, abs=1e-6)


def test_route_prefers_existing_lines_over_shorter_gaps():
    # direct gap of 5 km from the start line to the capital line vs a 30 km detour along existing lines
    net = _net([LineString([(0, 0), (1 * KM, 0)]),                                  # capital line
                LineString([(6 * KM, 0), (7 * KM, 0)]),                             # start line (5 km gap)
                LineString([(1 * KM, 0), (1 * KM, 14 * KM), (7 * KM, 14 * KM), (7 * KM, 0)])],  # detour, joined
               snap_m=0.5 * KM)
    km = net.km_to((0.0, 0.0), np.array([[7 * KM, 0.0]]))
    assert km[0] == pytest.approx(1 + 14 + 6 + 14, abs=1e-6)                         # along lines, no gap


def test_point_is_snapped_to_nearest_node_and_snap_distance_counts():
    net = _net([LineString([(0, 0), (10 * KM, 0)])], snap_m=2 * KM)
    km = net.km_to((0.0, 0.0), np.array([[10 * KM, 3 * KM]]))
    assert km[0] == pytest.approx(10 + 3, abs=1e-6)


def test_reinforcement_cost_is_half_of_greenfield_line_cost():
    assert reinforcement_cost_per_mw(100.0, line_usd_per_mw_km=500.0, share=0.5) == pytest.approx(25_000.0)
