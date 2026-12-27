"""Tests for existing / planned PHS handling (no new site overlaps an existing or planned plant)."""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_script"))
from existing_phs import overlaps_existing  # noqa: E402


def test_candidates_within_the_buffer_of_an_existing_plant_are_flagged():
    fp = gpd.GeoDataFrame(dict(id=["near", "far"]),
                          geometry=[box(0, 0, 1000, 1000), box(20_000, 0, 21_000, 1000)], crs="ESRI:54009")
    plants = gpd.GeoDataFrame(dict(name=["P"]), geometry=[Point(5_500, 500)], crs="ESRI:54009")
    out = overlaps_existing(fp, plants, buffer_m=5_000)
    assert out == {"near"}
