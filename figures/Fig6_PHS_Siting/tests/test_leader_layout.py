"""Tests of the map marker spreading and leader-line layout of Fig. 6 (leader_layout.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_script"))

from leader_layout import (
    Column,
    Label,
    LayoutConfig,
    conflicts,
    segment_distance,
    solve_layout,
    spread_markers,
)


def pairwise_min(p: np.ndarray) -> float:
    return min(np.hypot(*(p[i] - p[j])) for i in range(len(p)) for j in range(i + 1, len(p)))


def test_spread_markers_separates_coincident_points():
    points = np.array([[10.0, 10.0], [10.0, 10.0], [10.05, 10.0]])

    moved = spread_markers(points, min_dist=1.7)

    assert pairwise_min(moved) >= 1.7 - 1e-3
    assert np.abs(moved - points).max() < 2.0
    assert np.allclose(points, [[10.0, 10.0], [10.0, 10.0], [10.05, 10.0]])      # input not mutated


def test_spread_markers_leaves_distant_points_in_place():
    points = np.array([[0.0, 0.0], [5.0, 0.0]])

    assert np.allclose(spread_markers(points, min_dist=1.7), points)


def test_spread_markers_stacks_near_coincident_points_north_south():
    points = np.array([[10.0, 10.02], [10.1, 10.0]])            # almost on top of each other, first one northern

    moved = spread_markers(points, min_dist=2.0)

    assert moved[0, 0] - moved[1, 0] == pytest.approx(-0.1)     # east-west positions unchanged
    assert moved[0, 1] - moved[1, 1] >= 1.99


def test_labels_of_one_column_keep_the_north_to_south_order_of_their_sites():
    sites = [(30.0, 46.0), (36.0, 40.0), (33.0, 34.0)]
    labels = [Label(f"s{i}", s, ("W",), 10.0) for i, s in enumerate(sites)]
    columns = {"W": Column(x=22.0, y_lo=25.0, y_hi=55.0, direction=1)}

    placed = solve_layout(labels, columns, sites, [], LayoutConfig(), seed=4, iterations=20_000)

    assert [p.y for p in placed] == sorted((p.y for p in placed), reverse=True)


def test_spread_markers_keeps_points_where_allowed():
    points = np.array([[10.0, 10.0], [10.5, 10.0]])

    moved = spread_markers(points, min_dist=1.7, allowed=lambda i, p: i != 0 or p[0] >= 9.999)

    assert moved[0, 0] >= 9.999
    assert pairwise_min(moved) >= 1.7 - 1e-3


@pytest.mark.parametrize("a, b, expected", [
    (((0, 0), (10, 0)), ((5, -5), (5, 5)), 0.0),        # crossing
    (((0, 0), (10, 0)), ((0, 2), (10, 2)), 2.0),        # parallel
    (((0, 0), (10, 0)), ((13, 4), (13, 9)), 5.0),       # apart, end to end
])
def test_segment_distance(a, b, expected):
    assert segment_distance(a, b) == pytest.approx(expected)


def test_solve_layout_routes_a_dense_cluster_without_conflicts():
    # Arrange: five sites 1.7 mm apart or more, labelled in one column on the left
    sites = [(30.0, 40.0), (30.2, 41.8), (30.1, 38.2), (32.0, 40.9), (34.0, 39.0)]
    labels = [Label(f"s{i}", s, ("W",), 10.0) for i, s in enumerate(sites)]
    columns = {"W": Column(x=22.0, y_lo=25.0, y_hi=55.0, direction=1)}
    config = LayoutConfig()

    # Act
    placed = solve_layout(labels, columns, markers=sites, obstacles=[], config=config, seed=1, iterations=40_000)

    # Assert
    assert conflicts(placed, sites, [], config) == []
    for p, s in zip(placed, sites):
        end = np.array(p.path[-1])
        assert np.hypot(*(end - s)) == pytest.approx(config.end_radius)
        assert all(a[0] == pytest.approx(b[0]) or a[1] == pytest.approx(b[1]) for a, b in zip(p.path, p.path[1:]))
    ys = sorted(p.y for p in placed)
    assert min(np.diff(ys)) >= config.pitch - 1e-6


def test_solve_layout_keeps_pinned_label_height():
    sites = [(30.0, 40.0), (30.0, 35.0)]
    labels = [Label("a", sites[0], ("W",), 10.0, pin_y=45.0), Label("b", sites[1], ("W",), 10.0)]
    columns = {"W": Column(x=22.0, y_lo=25.0, y_hi=55.0, direction=1)}

    placed = solve_layout(labels, columns, sites, [], LayoutConfig(), seed=2, iterations=5_000)

    assert placed[0].y == pytest.approx(45.0)


def test_conflicts_reports_a_leader_through_a_foreign_marker():
    sites = [(30.0, 40.0), (26.0, 40.0)]
    labels = [Label("far", sites[0], ("W",), 8.0, pin_y=40.0), Label("near", sites[1], ("W",), 8.0, pin_y=50.0)]
    columns = {"W": Column(x=22.0, y_lo=25.0, y_hi=55.0, direction=1)}
    config = LayoutConfig()
    placed = solve_layout(labels, columns, sites, [], config, seed=3, iterations=0)
    straight = [placed[0].__class__(placed[0].name, "W", 40.0, ((22.0, 40.0), (29.2, 40.0))), placed[1]]

    found = conflicts(straight, sites, [], config)

    assert ("marker", "far", "near") in found


def test_solve_layout_is_deterministic():
    sites = [(30.0, 40.0), (31.0, 43.0), (33.0, 37.0)]
    labels = [Label(f"s{i}", s, ("W",), 10.0) for i, s in enumerate(sites)]
    columns = {"W": Column(x=22.0, y_lo=25.0, y_hi=55.0, direction=1)}

    a = solve_layout(labels, columns, sites, [], LayoutConfig(), seed=5, iterations=3_000)
    b = solve_layout(labels, columns, sites, [], LayoutConfig(), seed=5, iterations=3_000)

    assert a == b
