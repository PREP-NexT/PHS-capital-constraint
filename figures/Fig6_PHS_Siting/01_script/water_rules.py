"""Open-loop (OL) water rules for Fig. 5 (user decisions 2026-11-15).

Hunt et al.'s site table gives one river discharge per 5-degree tile (all 13 sites in 100-105E / 5-10N carry
757.25 m3/s, the Kelantan in Malaysia), so the source river of each OL site is identified here from HydroRIVERS:
  candidate reaches  : reaches within the site's tunnel length + 2 km of the site point
  allowed reaches    : the river's course (downstream path to the outlet + upstream main stem, by upstream area)
                       touches the site's own country, i.e. rivers wholly in another country are forbidden
  source reach       : the allowed candidate with the largest long-term mean discharge Q_src
Usable flow (user rule 2026-11-16): pumping may use up to 100 % of the river's long-term mean discharge, so a
site with design pumping flow Q_pump can be built to the share
  f = min(1, Q_src / Q_pump)
and several sites on one river share it: for every source reach r, sum over sites whose source is r or upstream
of r of x_i * Q_pump_i <= Q_r (x_i = built share; this also gives x_i <= f_i).
"""
from __future__ import annotations

from collections import defaultdict

import pandas as pd


class RiverNet:
    """HydroRIVERS topology (HYRIV_ID, NEXT_DOWN, UPLAND_SKM, DIS_AV_CMS) with the countries each reach touches."""

    def __init__(self, reaches: pd.DataFrame, countries: dict[int, set[str]], max_steps: int = 20_000):
        r = reaches.set_index("HYRIV_ID")
        self.next = r["NEXT_DOWN"].astype(int).to_dict()
        self.upland = r["UPLAND_SKM"].astype(float).to_dict()
        self.q = r["DIS_AV_CMS"].astype(float).to_dict()
        self.countries = countries
        self.up = defaultdict(list)
        for k, d in self.next.items():
            if d in self.next:
                self.up[d].append(k)
        self.max_steps = max_steps
        self._touch: dict[tuple[int, str], bool] = {}

    def downstream(self, reach: int) -> list[int]:
        out, cur = [], reach
        while cur in self.next and len(out) < self.max_steps:
            out.append(cur)
            cur = self.next[cur]
        return out

    def upstream_main(self, reach: int) -> list[int]:
        out, cur = [], reach
        while self.up.get(cur) and len(out) < self.max_steps:
            cur = max(self.up[cur], key=lambda k: self.upland[k])
            out.append(cur)
        return out

    def touches(self, reach: int, country: str) -> bool:
        """True if the river's course (downstream + upstream main stem) has any reach in `country`."""
        key = (reach, country)
        if key not in self._touch:
            course = self.downstream(reach) + self.upstream_main(reach)
            self._touch[key] = any(country in self.countries.get(k, ()) for k in course)
        return self._touch[key]


def pick_source(candidates: list[int], net: RiverNet, country: str) -> tuple[int | None, float]:
    """Largest-discharge candidate reach whose river touches `country`; (None, 0) if there is none."""
    best, q = None, 0.0
    for k in sorted(candidates, key=lambda k: -net.q.get(k, 0.0)):
        if net.touches(k, country):
            best, q = k, net.q[k]
            break
    return best, q


def water_fraction(q_src: float, q_need: float) -> float:
    """Buildable share = usable river discharge / the site's design pumping flow, at most 1."""
    if q_need <= 0:
        return 0.0
    return float(min(1.0, max(q_src, 0.0) / q_need))


def ol_sources(sites: pd.DataFrame, rivers_shp, countries, metric: str, bbox: tuple, margin_km: float = 2.0,
               min_q: float = 1.0) -> pd.DataFrame:
    """Source river of every OL row of `sites` (columns id, country, latitude, longitude, tunnel_km, q_pump):
    src_reach, q_src, water_frac and the downstream reach path (';'-joined) for the shared-river constraints.
    `countries`: GeoDataFrame with columns name, geometry (the countries reaches are tagged with)."""
    import geopandas as gpd                                   # local: keeps the rules above import-light

    ol = sites[sites["site_type"] == "OL"]
    riv = gpd.read_file(rivers_shp, bbox=bbox, where=f"DIS_AV_CMS >= {min_q}",
                        columns=["HYRIV_ID", "NEXT_DOWN", "UPLAND_SKM", "DIS_AV_CMS"])
    tag = gpd.sjoin(riv[["HYRIV_ID", "geometry"]], countries[["name", "geometry"]].to_crs(riv.crs),
                    predicate="intersects", how="inner")
    cmap: dict[int, set[str]] = defaultdict(set)
    for h, n in zip(tag["HYRIV_ID"], tag["name"]):
        cmap[int(h)].add(n)
    net = RiverNet(riv.drop(columns="geometry"), cmap)
    rm = riv.to_crs(metric).reset_index(drop=True)
    pts = gpd.GeoSeries(gpd.points_from_xy(ol["longitude"], ol["latitude"]), crs=4326).to_crs(metric)
    reach_m = (ol["tunnel_km"].fillna(0).values + margin_km) * 1000.0
    pi, ri = rm.sindex.query(pts.buffer(reach_m).values, predicate="intersects")
    rows = []
    for j, (_, s) in enumerate(ol.iterrows()):
        cand = rm.iloc[ri[pi == j]]
        cand = cand[cand.distance(pts.iat[j]) <= reach_m[j]]
        src, q = pick_source([int(h) for h in cand["HYRIV_ID"]], net, s["country"])
        rows.append(dict(id=s["id"], src_reach=src, q_src_m3s=q,
                         water_frac=water_fraction(q, float(s["q_pump"])),
                         q_max_any_m3s=float(cand["DIS_AV_CMS"].max()) if len(cand) else 0.0,
                         downstream=";".join(map(str, net.downstream(src))) if src is not None else ""))
    return pd.DataFrame(rows)
