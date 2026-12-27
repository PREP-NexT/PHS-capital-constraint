#!/usr/bin/env python3
"""Fig. 5 step 1: PHS candidate sites in mainland Southeast Asia, screened and costed.

Candidates
  closed-loop (CL): ANU global greenfield atlas (FABDEM 2024), classes AAA/AA/A, all system sizes; capital cost of
                    the v2 PHS dataset (1_data/phs_dataset_v2, 2025 USD) since 2026-12-23 (v3)
  open-loop (OL):   Hunt et al. seasonal pumped storage sites (all)
Footprints
  CL: union of the two reservoir polygons and their dams from the atlas KML of the pair's system size
  OL: circle around the site point with area = land requirement (no polygons available)
Screening (MSR rules, VUB-HYDR/model_supply_regions v1.0.0 / IRENA MSR toolset; user decisions 2026-11-15)
  protected areas  : exclude if the footprint intersects any WDPA polygon (WDPA Feb 2025, all polygons of all three parts)
  elevation        : exclude if site elevation > 4,000 m (SRTM)
  road buffer      : exclude if the site is > 50 km from a GRIP road (types 1-5; MSR MSEA setting)
  China territory  : exclude sites inside China's territory in the standard map GS(2024)0650 (as Fig. 2a)
  CL cross-border  : exclude if a reservoir lies outside the site's country (border_rules.py)
  OL no water      : exclude if no river within the tunnel reach may be used (water_rules.py); the usable
                     share of a site is min(1, river mean discharge / design pumping flow)
Connection and reinforcement costs (P = site power; distances in Mollweide ESRI:54009, within the own country)
  grid connection  = (L x d_grid + 75,970 USD/MW substation) x P; L = 505 USD/MW/km (v3 input), PREP-SHOT
                     transmission_line_investment_cost (= MSR value); d_grid = site to the capital-connected
                     OSM network (2 km snapping; Hanoi / Ho Chi Minh City for northern / southern Vietnam)
  reinforcement    = 0.5 x L x d_reinf x P (ReEDS / reVX: 50 % of a greenfield line along existing lines);
                     d_reinf = path along the same OSM lines from the grid connection point (snapped to the nearest
                     node) to the capital (reinforcement.py)
  grid layer       = OpenStreetMap lines of 110 kV and above plus lines without a voltage tag (planet project extract,
                     prepare_grid_layer.py; user decision 2026-12-02; before: gridfinder for d_grid and all-voltage
                     country OSM files for d_reinf)
  road             = 435,490 USD/km x d_road x P / 50 MW (MSR per-50-MW reference plant)
  transmission O&M = not included (user, 2026-11-16)
  siting cost      = PHS capital + grid connection + reinforcement + road (run_siting.py replaces it by the
                     present value of all fixed LCOS costs, objective_cost)
Writes ../00_data/processed/: candidates.csv, ol_rivers.csv, footprints.gpkg, screening_funnel.csv.
Usage (from 01_script/): python3 prepare_candidates.py   (about 20-30 min; KML parsing in parallel)
"""
from __future__ import annotations

import glob
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from border_rules import cl_border_flags
from reinforcement import ReinforcementNetwork, reinforcement_cost_per_mw
from water_rules import ol_sources
from wdpa import read_wdpa
import v3_inputs as v3

FIG = Path(__file__).resolve().parents[1]
RAW = FIG / "00_data" / "raw"
OUT = FIG / "00_data" / "processed"
GRID_LAYER = OUT / "osm_lines_110kv_msea.gpkg"            # prepare_grid_layer.py
MSEA = ["Vietnam", "Cambodia", "Laos", "Thailand", "Myanmar"]
ISO3 = {"VNM": "Vietnam", "KHM": "Cambodia", "LAO": "Laos", "THA": "Thailand", "MMR": "Myanmar"}
ISO2 = {"Vietnam": "VN", "Cambodia": "KH", "Laos": "LA", "Thailand": "TH", "Myanmar": "MM"}
BBOX = (91.5, 4.5, 110.5, 29.5)                      # lon_min, lat_min, lon_max, lat_max
RIVER_BBOX = (88.0, 0.0, 112.0, 34.0)                 # whole river courses (Mekong, Salween, Kelantan, ...)
VN_NORTH_LAT = 17.0
CL_CLASSES = {"AAA", "AA", "A"}
METRIC = "ESRI:54009"                                 # Mollweide, as MSR
ELEV_MAX_M = 4000.0
ROAD_BUFFER_KM = 50.0                                 # MSR MSEA run (user, 2026-11-16; 100 km was not binding)
SUBSTATION_USD_PER_MW = 75_970.0                      # MSR (IRENA cost parameters)
ROAD_USD_PER_KM = 435_490.0                           # MSR
ROAD_REF_PLANT_MW = 50.0                              # MSR reference plant
REINF_SHARE = 0.5                                     # ReEDS / reVX
TL_FOM_SHARE = 0.0                                    # transmission O&M dropped (user, 2026-11-16; ReEDS 1.5 %)
TL_LIFE, DISCOUNT = v3.line_lifetime(), v3.discount_rate()   # v3: 50 yr, 4.56 %/yr real (unused: O&M share 0)
GRID_SNAP_M = 2000.0                                  # lines closer than 2 km are treated as connected
TILE = re.compile(r"^n(0[5-9]|1\d|2\d)_e(09[1-9]|10\d|110)_")   # MSEA atlas tiles


TL_USD_PER_MW_KM = v3.line_cost_per_mw_km()          # v3 input: 505 USD/MW/km (was 500 in the earlier input)
TL_FOM_PV = TL_FOM_SHARE * (1 - (1 + DISCOUNT) ** -TL_LIFE) / DISCOUNT     # PV of 1.5 %/yr over 40 yr at 7 %


def size_prefix(system_size: str) -> str:
    """'15GWh, 18h' -> '15GWh_18h' (atlas KML file prefix)."""
    return system_size.replace(", ", "_").strip()


def parse_kml(args: tuple[str, set]) -> dict:
    """{(prefix, reservoir or 'reservoir Dam'): Polygon} for the wanted reservoir ids in one KML file."""
    path, wanted = args
    prefix = Path(path).name.split("_summary_")[0]
    out = {}
    with open(path, encoding="utf-8", errors="ignore") as fh:
        text = fh.read()
    for m in re.finditer(r"<Placemark>\s*<name>([^<]+)</name>(.*?)</Placemark>", text, flags=re.S):
        name = m.group(1).strip()
        res = name.replace(" Dam", "")
        if not TILE.match(res) or res not in wanted:
            continue
        polys = []
        for c in re.findall(r"<outerBoundaryIs>\s*<LinearRing>\s*<coordinates>(.*?)</coordinates>", m.group(2), re.S):
            pts = [tuple(map(float, p.split(",")[:2])) for p in c.split()]
            if len(pts) >= 3:
                polys.append(Polygon(pts).buffer(0))
        if polys:
            out[(prefix, name)] = unary_union(polys)
    return out


def load_sites() -> pd.DataFrame:
    cl = pd.read_excel(RAW / "sites" / "cl_phs_combined.xlsx")
    cl = cl[cl["country"].isin(MSEA) & cl["Class"].astype(str).str.upper().isin(CL_CLASSES)].copy()
    # v3 (2026-12-23): site capital cost of the v2 PHS dataset (1_data/phs_dataset_v2, 2025 USD; the cost model of
    # the v3 PREP-SHOT bins), same site ids; sites missing from v2 (within 5 km of Bac Ai) keep their old cost and
    # are excluded later by the 5-km rule. in_v3_set = the site belongs to a v3 PREP-SHOT cost bin.
    v2 = pd.read_excel(RAW / "sites_v2" / "cl_phs_combined_v2.xlsx", usecols=["id", "total_capital_cost [USD]"])
    v2 = v2.set_index("id")["total_capital_cost [USD]"]
    cl["in_v3_set"] = cl["id"].isin(v2.index)
    cl["capex_v1_USD"] = cl["total_capital_cost [USD]"]
    cl["total_capital_cost [USD]"] = cl["id"].map(v2).fillna(cl["total_capital_cost [USD]"])
    cl["site_type"] = "CL"
    cl["site_class"] = cl["Class"].astype(str).str.upper()
    cl["pair"] = cl["Pair Identifier"].astype(str)
    res = cl["pair"].str.split(" & ", expand=True)
    cl["res_a"], cl["res_b"] = res[0].str.strip(), res[1].str.strip()
    cl["kml_prefix"] = cl["System Size"].astype(str).map(size_prefix)
    cl["footprint_km2"] = pd.to_numeric(cl["land requirement [km2]"], errors="coerce")
    cl = cl.rename(columns={"Reservoir Separation [km]": "sep_km", "Energy Capacity [GWh]": "atlas_E",
                            "Storage Duration [h]": "atlas_h"})
    ol = pd.read_excel(RAW / "sites" / "ol_phs_combined_202510.xlsx")
    ol = ol[ol["country"].isin(MSEA)].copy()
    ol["site_type"] = "OL"
    ol["in_v3_set"] = False             # Hunt 1,401-site set; the v3 open-loop bins use another design set
    ol["site_class"] = ol["cost_class"].astype(str).str.upper()
    ol["pair"] = ol["id"]
    ol["res_a"] = ol["res_b"] = ol["kml_prefix"] = ""
    ol["footprint_km2"] = pd.to_numeric(ol["land requirement [km2]"], errors="coerce")
    ol = ol.rename(columns={"tunnel_lenght_km": "tunnel_km", "river_discharge_m3_s": "q_hunt",
                            "pumping_flow_m3_s": "q_pump"})
    keep = ["id", "site_type", "site_class", "country", "latitude", "longitude", "pair", "res_a", "res_b",
            "kml_prefix", "Power [MW]", "Adjusted_Duration [h]", "total_capital_cost [USD]", "footprint_km2",
            "sep_km", "atlas_E", "atlas_h", "tunnel_km", "q_hunt", "q_pump", "in_v3_set", "capex_v1_USD"]
    s = pd.concat([cl.reindex(columns=keep), ol.reindex(columns=keep)], ignore_index=True)
    s = s.rename(columns={"Power [MW]": "power_MW", "Adjusted_Duration [h]": "duration_h",
                          "total_capital_cost [USD]": "capex_USD"})
    s["energy_GWh"] = s["power_MW"] * s["duration_h"] / 1e3
    s["region"] = np.where(s["country"] == "Vietnam",
                           np.where(s["latitude"] >= VN_NORTH_LAT, "Vietnam_North", "Vietnam_South"), s["country"])
    return s.reset_index(drop=True)


def footprints(s: pd.DataFrame) -> tuple[gpd.GeoSeries, np.ndarray]:
    """Footprint per row and whether it comes from the atlas KML (else a circle with the land requirement)."""
    wanted = set(s.loc[s.site_type == "CL", "res_a"]) | set(s.loc[s.site_type == "CL", "res_b"])
    wanted |= {w + " Dam" for w in wanted}
    prefixes = set(s.loc[s.site_type == "CL", "kml_prefix"])
    files = [str(p) for p in sorted((RAW / "atlas_kml").glob("*.kml")) if p.name.split("_summary_")[0] in prefixes]
    polys: dict = {}
    with ProcessPoolExecutor(max_workers=min(32, len(files))) as ex:
        for part in ex.map(parse_kml, [(f, wanted) for f in files]):
            polys.update(part)
    geoms, from_kml = [], np.zeros(len(s), bool)
    for k, r in enumerate(s.itertuples()):
        if r.site_type == "CL":
            parts = [polys.get((r.kml_prefix, n)) for n in (r.res_a, r.res_b, r.res_a + " Dam", r.res_b + " Dam")]
            parts = [p for p in parts if p is not None]
            if parts:
                geoms.append(unary_union(parts)); from_kml[k] = True; continue
        geoms.append(None)
    g = gpd.GeoSeries(geoms, crs=4326)
    pts = gpd.GeoSeries([Point(xy) for xy in zip(s.longitude, s.latitude)], crs=4326).to_crs(METRIC)
    area_m2 = s["footprint_km2"].fillna(1.0).clip(lower=0.01) * 1e6
    circles = gpd.GeoSeries([p.buffer(np.sqrt(a / np.pi)) for p, a in zip(pts, area_m2)], crs=METRIC).to_crs(4326)
    g = g.where(g.notna(), circles)
    print(f"  footprints: {len(s)} sites, CL polygons from KML for {from_kml.sum()} (circle otherwise)")
    return g, from_kml


def nearest(points_m: gpd.GeoSeries, lines: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Distance [km] to the nearest line and the nearest point on it (the grid connection point, POI)."""
    _, tree_i = lines.sindex.nearest(points_m, return_all=False)
    seg = shapely.shortest_line(np.asarray(points_m.values), np.asarray(lines.geometry.values)[tree_i])
    poi = np.array([np.asarray(g.coords)[-1] for g in seg])
    return shapely.length(seg) / 1e3, poi


# capital zones; Vietnam: northern sites (>= 17 N) connect to the network of Hanoi, southern to Ho Chi Minh City
CAPITALS = {
    "Myanmar": [("Naypyidaw", 96.12972, 19.7450, lambda d: np.ones(len(d), bool))],
    "Thailand": [("Bangkok", 100.50180, 13.7563, lambda d: np.ones(len(d), bool))],
    "Laos": [("Vientiane", 102.60000, 17.9700, lambda d: np.ones(len(d), bool))],
    "Cambodia": [("Phnom Penh", 104.92000, 11.5700, lambda d: np.ones(len(d), bool))],
    "Vietnam": [("Hanoi", 105.83420, 21.0278, lambda d: (d["latitude"] >= VN_NORTH_LAT).values),
                ("Ho Chi Minh City", 106.62970, 10.8231, lambda d: (d["latitude"] < VN_NORTH_LAT).values)],
}


def capital_network(lines: gpd.GeoDataFrame, lon: float, lat: float) -> gpd.GeoDataFrame:
    """Lines (metric CRS) of the connected network nearest to the capital point (lines within GRID_SNAP_M are
    connected); isolated networks, e.g. in northern Myanmar, are left out."""
    u = lines.buffer(GRID_SNAP_M / 2).union_all()
    parts = list(u.geoms) if u.geom_type == "MultiPolygon" else [u]
    cap = gpd.GeoSeries([Point(lon, lat)], crs=4326).to_crs(lines.crs).iloc[0]
    part = parts[int(np.argmin([p.distance(cap) for p in parts]))]
    return lines[lines.intersects(part)].reset_index(drop=True)


def connections(s: pd.DataFrame, pts: gpd.GeoSeries, countries: gpd.GeoDataFrame) -> None:
    """Road, grid connection and reinforcement distances per site (adds columns to s in place)."""
    roads = gpd.read_file(RAW / "msr_layers" / "Roads_GRIPGlobal.shp", bbox=BBOX, columns=["GP_RTP"])
    roads = roads[roads["GP_RTP"] <= 5].to_crs(METRIC).reset_index(drop=True)
    grid = gpd.read_file(GRID_LAYER, layer="lines").to_crs(METRIC).reset_index(drop=True)
    for col in ("road_dist_km", "grid_dist_km", "grid_dist_any_km", "poi_x", "poi_y", "reinf_km"):
        s[col] = np.nan
    s["grid_network"] = ""
    for c in countries.itertuples():                       # within-country networks only (as MSR clips per country)
        name = ISO3[c.iso3]
        idx = np.flatnonzero((s["country"] == name).values)
        if not len(idx):
            continue
        r_c = gpd.clip(roads, c.geometry)
        g_c = gpd.clip(grid, c.geometry)
        r_c, g_c = r_c[~r_c.is_empty].reset_index(drop=True), g_c[~g_c.is_empty].reset_index(drop=True)
        p_c = pts.iloc[idx].reset_index(drop=True)
        s.loc[s.index[idx], "road_dist_km"] = nearest(p_c, r_c)[0]
        s.loc[s.index[idx], "grid_dist_any_km"] = nearest(p_c, g_c)[0]
        net = ReinforcementNetwork(g_c.geometry.reset_index(drop=True), snap_m=GRID_SNAP_M)
        print(f"  {name}: OSM network {net.n} nodes, {net.n_components} pieces, {net.n_gaps} gap links")
        for cap, lon, lat, mask in CAPITALS[name]:            # grid network that leads to the capital zone
            sel = idx[mask(s.iloc[idx])]
            if not len(sel):
                continue
            km, poi = nearest(pts.iloc[sel].reset_index(drop=True), capital_network(g_c, lon, lat))
            s.loc[s.index[sel], "grid_dist_km"] = km
            s.loc[s.index[sel], "poi_x"], s.loc[s.index[sel], "poi_y"] = poi[:, 0], poi[:, 1]
            s.loc[s.index[sel], "grid_network"] = cap
            cxy = gpd.GeoSeries([Point(lon, lat)], crs=4326).to_crs(METRIC).iloc[0]
            s.loc[s.index[sel], "reinf_km"] = net.km_to((cxy.x, cxy.y), poi)


def china_territory() -> gpd.GeoSeries:
    cn = gpd.read_file(RAW / "china_map" / "china_provinces_GS2024-0650.geojson", bbox=BBOX)
    cn = cn[cn.geom_type.isin(["Polygon", "MultiPolygon"])].to_crs(4326)
    return gpd.GeoSeries([cn.union_all()], crs=4326)


def load_footprints(s: pd.DataFrame) -> tuple[gpd.GeoSeries, np.ndarray]:
    cache = OUT / "footprints.gpkg"
    if cache.exists():                                               # reuse parsed footprints (same candidate ids)
        old = gpd.read_file(cache, layer="footprints")
        if list(old["id"]) == list(s["id"]) and "fp_kml" in old.columns:
            print("  footprints: reused footprints.gpkg")
            return old.geometry, old["fp_kml"].astype(bool).values
    return footprints(s)


def atlas_tables() -> pd.DataFrame:
    cols = ["Pair Identifier", "Energy (GWh)", "Storage time (h)", "Upper latitude", "Upper longitude",
            "Lower latitude", "Lower longitude"]
    a = pd.concat([pd.read_csv(f, usecols=cols) for f in sorted(glob.glob(str(RAW / "sites" / "atlas_processed" / "*.csv")))])
    a = a[a["Upper longitude"].between(BBOX[0], BBOX[2]) & a["Upper latitude"].between(BBOX[1], BBOX[3])]
    return a.astype({"Energy (GWh)": float, "Storage time (h)": float})


def costs(s: pd.DataFrame) -> None:
    s["grid_cost_USD"] = (TL_USD_PER_MW_KM * s["grid_dist_km"] + SUBSTATION_USD_PER_MW) * s["power_MW"]
    s["reinf_cost_USD"] = reinforcement_cost_per_mw(s["reinf_km"], TL_USD_PER_MW_KM, REINF_SHARE) * s["power_MW"]
    s["road_cost_USD"] = ROAD_USD_PER_KM * s["road_dist_km"] * s["power_MW"] / ROAD_REF_PLANT_MW
    s["tl_fom_pv_USD"] = TL_FOM_PV * (s["grid_cost_USD"] + s["reinf_cost_USD"])
    s["total_cost_USD"] = s["capex_USD"] + s["grid_cost_USD"] + s["reinf_cost_USD"] + s["road_cost_USD"]
    s["siting_cost_USD"] = s["total_cost_USD"] + s["tl_fom_pv_USD"]
    s["unit_cost_USD_per_kWh"] = s["siting_cost_USD"] / (s["energy_GWh"] * 1e6)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s = load_sites()
    print(f"candidates: {len(s)} ({(s.site_type == 'CL').sum()} CL AAA-A, {(s.site_type == 'OL').sum()} OL); "
          f"line cost {TL_USD_PER_MW_KM:.0f} USD/MW/km (PREP-SHOT), transmission O&M PV factor {TL_FOM_PV:.3f}")
    geom, fp_kml = load_footprints(s)
    fp = gpd.GeoDataFrame(s[["id"]], geometry=geom.values, crs=4326)
    countries = gpd.read_file(RAW / "map" / "msea_basemap_GS2024-0650.gpkg", layer="countries").to_crs(METRIC)
    countries["name"] = countries["iso3"].map(ISO3)
    areas = read_wdpa(BBOX, ["WDPAID", "NAME", "DESIG_ENG", "STATUS"])          # all three parts
    hit = gpd.sjoin(fp, areas[["WDPAID", "NAME", "geometry"]], predicate="intersects", how="inner")
    s["in_protected_area"] = s["id"].isin(hit["id"])
    s["protected_area_name"] = s["id"].map(hit.groupby("id")["NAME"].first())
    with rasterio.open(RAW / "msr_layers" / "srtm30_e_w_merged.tif") as src:
        s["elevation_m"] = [v[0] for v in src.sample(zip(s.longitude, s.latitude))]
    pts = gpd.GeoSeries([Point(xy) for xy in zip(s.longitude, s.latitude)], crs=4326).to_crs(METRIC)
    connections(s, pts, countries)
    # CL: both reservoirs in the own country
    b = cl_border_flags(s, geom, fp_kml, atlas_tables(), countries[["name", "geometry"]].set_index("name"), METRIC)
    s["border_evidence"] = b["border_evidence"].reindex(s.index)
    s["excl_cross_border"] = ~b["both_reservoirs_in_country"].reindex(s.index).fillna(True).astype(bool)
    print("  CL border evidence:", s["border_evidence"].value_counts().to_dict())
    # OL: source river in reach, not wholly foreign; Hunt's design rule
    w = ol_sources(s, RAW / "rivers" / "HydroRIVERS_v10_as.shp", countries[["name", "geometry"]], METRIC, RIVER_BBOX)
    w[["id", "src_reach", "q_src_m3s", "downstream"]].to_csv(OUT / "ol_rivers.csv", index=False)
    s = s.merge(w.drop(columns=["downstream"]), on="id", how="left")
    s["excl_no_water"] = (s["site_type"] == "OL") & (s["water_frac"].fillna(0) <= 0)
    pts_ll = gpd.GeoSeries([Point(xy) for xy in zip(s.longitude, s.latitude)], crs=4326)
    s["excl_china_territory"] = pts_ll.within(china_territory().iloc[0]).values
    s["excl_protected"] = s["in_protected_area"]
    s["excl_elevation"] = s["elevation_m"] > ELEV_MAX_M
    s["excl_road_buffer"] = s["road_dist_km"] > ROAD_BUFFER_KM
    s["screened_in"] = ~(s["excl_china_territory"] | s["excl_protected"] | s["excl_elevation"]
                         | s["excl_road_buffer"] | s["excl_cross_border"] | s["excl_no_water"])
    costs(s)
    s.to_csv(OUT / "candidates.csv", index=False)
    fp.assign(screened_in=s["screened_in"].values, site_type=s["site_type"].values, fp_kml=fp_kml).to_file(
        OUT / "footprints.gpkg", layer="footprints", driver="GPKG")
    rows = []
    for (t, c), g in s.groupby(["site_type", "country"]):
        rows.append(dict(site_type=t, country=c, candidates=len(g), china_territory=int(g.excl_china_territory.sum()),
                         protected=int(g.excl_protected.sum()), elevation=int(g.excl_elevation.sum()),
                         road_buffer=int(g.excl_road_buffer.sum()), cross_border=int(g.excl_cross_border.sum()),
                         no_water=int(g.excl_no_water.sum()), screened_in=int(g.screened_in.sum()),
                         GWh_in=float(g.loc[g.screened_in, "energy_GWh"].sum())))
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "screening_funnel.csv", index=False)
    print(f.to_string(index=False))
    print(s.groupby("site_type")[["grid_dist_km", "reinf_km", "road_dist_km"]].describe().round(1).T.to_string())


if __name__ == "__main__":
    main()
