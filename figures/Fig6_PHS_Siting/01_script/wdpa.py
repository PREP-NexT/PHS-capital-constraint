"""World Database on Protected Areas (WDPA, February 2025) polygons for the protected-area screen.

The shapefile download is split into three equal parts; all three must be read (until 2026-11-29 only the first
was used, which missed protected sites). Part 0 sits in msr_layers/, parts 1 and 2 in msr_layers/wdpa_part{1,2}/.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import pandas as pd

_LAYERS = Path(__file__).resolve().parents[1] / "00_data" / "raw" / "msr_layers"
_NAME = "WDPA_Feb2025_Public_shp-polygons.shp"
WDPA_PARTS: tuple[Path, ...] = (_LAYERS / _NAME, _LAYERS / "wdpa_part1" / _NAME, _LAYERS / "wdpa_part2" / _NAME)


def read_wdpa(bbox: tuple[float, float, float, float], columns: list[str],
              parts: Sequence[Path] = WDPA_PARTS) -> gpd.GeoDataFrame:
    """Polygons of every WDPA part that meet `bbox` (lon/lat). Raises if a part is missing."""
    missing = [str(p) for p in parts if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"WDPA part(s) missing: {missing}")
    frames = [gpd.read_file(p, bbox=bbox, columns=columns) for p in parts]
    found = [f for f in frames if len(f)]
    if not found:
        return frames[0]
    return gpd.GeoDataFrame(pd.concat(found, ignore_index=True), geometry="geometry", crs=found[0].crs)
