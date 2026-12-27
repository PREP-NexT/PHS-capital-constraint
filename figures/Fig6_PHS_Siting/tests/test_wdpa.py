"""The protected-area screen must read every part of the three-part WDPA download."""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_script"))
import wdpa  # noqa: E402


def _part(folder: Path, wdpa_id: int, x: float) -> Path:
    path = folder / f"part_{wdpa_id}.shp"
    gpd.GeoDataFrame({"WDPAID": [wdpa_id]}, geometry=[box(x, 0, x + 1, 1)], crs=4326).to_file(path)
    return path


def test_default_parts_are_the_three_existing_files():
    assert len(wdpa.WDPA_PARTS) == 3
    assert len({p.resolve() for p in wdpa.WDPA_PARTS}) == 3
    assert all(p.exists() for p in wdpa.WDPA_PARTS)


def test_read_wdpa_returns_polygons_from_every_part(tmp_path):
    parts = [_part(tmp_path, i, x) for i, x in ((1, 0.0), (2, 10.0), (3, 20.0))]

    out = wdpa.read_wdpa(bbox=(-1, -1, 30, 2), columns=["WDPAID"], parts=parts)

    assert sorted(out["WDPAID"]) == [1, 2, 3]
    assert out.crs.to_epsg() == 4326


def test_read_wdpa_keeps_only_polygons_in_the_box(tmp_path):
    parts = [_part(tmp_path, i, x) for i, x in ((1, 0.0), (2, 10.0), (3, 20.0))]

    out = wdpa.read_wdpa(bbox=(9, -1, 12, 2), columns=["WDPAID"], parts=parts)

    assert list(out["WDPAID"]) == [2]


def test_read_wdpa_raises_when_a_part_is_missing(tmp_path):
    parts = [_part(tmp_path, 1, 0.0), tmp_path / "absent.shp"]

    with pytest.raises(FileNotFoundError):
        wdpa.read_wdpa(bbox=(-1, -1, 30, 2), columns=["WDPAID"], parts=parts)
