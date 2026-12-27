"""Closed-loop (CL) rule for Fig. 5 (user decision 2026-11-15): both reservoirs of a pair lie in the site's own
country. Evidence used, in order of preference (all geometries in one metric CRS):
  1. reservoir points (upper / lower latitude-longitude from the ANU atlas tables), both inside the country;
  2. the reservoir and dam polygons from the atlas KML, inside the country (tolerance `tol_m` for digitising);
  3. otherwise a circle around the pair point with radius = reservoir separation (the pair point is close to the
     midpoint of the two reservoirs: median offset 1.6 km, p95 5.6 km), inside the country.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry
from shapely.prepared import prep

TOL_M = 100.0


def both_reservoirs_inside(country: BaseGeometry, upper: BaseGeometry | None = None,
                           lower: BaseGeometry | None = None, footprint: BaseGeometry | None = None,
                           pair_point: BaseGeometry | None = None, separation_km: float | None = None,
                           tol_m: float = TOL_M, country_tol=None) -> bool:
    """`country` and `country_tol` (country buffered by tol_m) may be shapely-prepared geometries."""
    if upper is not None and lower is not None:
        return bool(country.contains(upper) and country.contains(lower))
    if footprint is not None:
        return bool((country_tol if country_tol is not None else country.buffer(tol_m)).contains(footprint))
    if pair_point is not None and separation_km is not None:
        return bool(country.contains(pair_point.buffer(separation_km * 1000.0)))
    raise ValueError("no reservoir points, footprint or pair point given")


def cl_border_flags(sites: pd.DataFrame, fp: gpd.GeoSeries, fp_from_kml: np.ndarray, atlas: pd.DataFrame,
                    countries: gpd.GeoDataFrame, metric: str) -> pd.DataFrame:
    """Per CL row: evidence used ('points' / 'kml' / 'circle') and whether both reservoirs are in its country.
    `atlas` = ANU tables with Pair Identifier, Energy (GWh), Storage time (h), Upper/Lower latitude/longitude."""
    key = ["Pair Identifier", "Energy (GWh)", "Storage time (h)"]
    a = atlas.drop_duplicates(key).set_index(key)
    cl = sites.index[sites["site_type"] == "CL"]
    k = pd.MultiIndex.from_arrays([sites.loc[cl, "pair"], sites.loc[cl, "atlas_E"].astype(float),
                                   sites.loc[cl, "atlas_h"].astype(float)])
    pts = a.reindex(k)
    up = gpd.GeoSeries(gpd.points_from_xy(pts["Upper longitude"], pts["Upper latitude"]), crs=4326).to_crs(metric)
    lo = gpd.GeoSeries(gpd.points_from_xy(pts["Lower longitude"], pts["Lower latitude"]), crs=4326).to_crs(metric)
    pair = gpd.GeoSeries(gpd.points_from_xy(sites.loc[cl, "longitude"], sites.loc[cl, "latitude"]),
                         crs=4326).to_crs(metric)
    fpm = fp.iloc[cl].to_crs(metric)
    poly = dict(zip(countries.index, countries.to_crs(metric).geometry))      # countries indexed by name
    prepared = {c: (prep(g), prep(g.buffer(TOL_M))) for c, g in poly.items()}
    rows = []
    for j, i in enumerate(cl):
        c, c_tol = prepared[sites.at[i, "country"]]
        has_pts = np.isfinite(pts["Upper latitude"].iat[j]) and np.isfinite(pts["Lower latitude"].iat[j])
        if has_pts:
            ok, how = both_reservoirs_inside(c, upper=up.iat[j], lower=lo.iat[j]), "points"
        elif fp_from_kml[i]:
            ok, how = both_reservoirs_inside(c, footprint=fpm.iat[j], country_tol=c_tol), "kml"
        else:
            ok, how = both_reservoirs_inside(c, pair_point=pair.iat[j],
                                             separation_km=float(sites.at[i, "sep_km"])), "circle"
        rows.append(dict(idx=i, border_evidence=how, both_reservoirs_in_country=ok))
    return pd.DataFrame(rows).set_index("idx")
