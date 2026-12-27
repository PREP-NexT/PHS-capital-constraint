#!/usr/bin/env python3
"""Fig. 2 (PHS finance in MSEA): data preparation.

Reads ../00_data/raw/ (hard links; see ../00_data/raw/SOURCES.md) and writes ../00_data/processed/:
  map_layers.gpkg      countries and major rivers (Strahler order >= 6) clipped to the map window (panel a)
  phs_sites.csv        PHS candidate sites in MSEA with investment cost (panel a): closed-loop = ANU AAA/AA/A pairs flagged
                       Non-overlapping; open-loop = Hunt sites after the 250 USD/MWh screening; WDPA protected areas
                       and closed-loop pairs with a reservoir outside the site's country removed (siting-model rule)
  phs_sites_funnel.csv sites removed by the protected-area and cross-border screens, by loop type
  phs_projects.csv     operating PHS plants (pumped-storage units only) with year and lender (panel b)
  phs_potential.csv    existing (1,531 MW x 6 h, estimated) and the energy of the plotted sites by loop type, GWh (panel a inset)
  public_investment_history.csv / _projection.csv   IRENA public power investment 2015-2023 and the GDP-driven
                       projection 2024-2050 split 13.5% storage & grid / 86.5% generation & end use (panel b)
  fund_curve.csv       2050 PHS (and BESS) energy capacity vs public capital used for PHS: moderate BESS cost at
                       nine public-capital levels, plus UNCONSTRAINED (panel c)
Code adapted from Fig1_Paradox/99_legacy/fig1_mapping_phs_and_finance_envir/generate_figure1.py (sites, map) and
figSI_financing_constraint/generate_figure2_20261012.py (scenario extraction). Usage (from 01_script/):
python3 prepare_fig2_data.py
"""
from __future__ import annotations

import re
import sys
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import box

FIG = Path(__file__).resolve().parents[1]
RAW = FIG / "00_data" / "raw"
OUT = FIG / "00_data" / "processed"
MSEA = ["Vietnam", "Cambodia", "Laos", "Thailand", "Myanmar"]
WINDOW = dict(lon_min=88.0, lon_max=112.0, lat_min=3.0, lat_max=30.0)   # a little wider than the plotted map
YEAR = 2050
FUND_ORDER = ["0.5", "0.75", "mid", "1.25", "1.5", "1.75", "high", "2.25", "2.5"]
FUND_LABEL = {"0.5": "0.5×", "0.75": "0.75×", "mid": "1× (GDP-driven)", "1.25": "1.25×", "1.5": "1.5×",
              "1.75": "1.75×", "high": "2×", "2.25": "2.25×", "2.5": "2.5×"}
COST_COL = "investment_cost_per_MWh [USD/MWh]"


@lru_cache(maxsize=1)
def china_territory() -> gpd.GeoDataFrame:
    """Territory in China's official standard map GS(2024)0650 (province polygons, boundary lines excluded),
    clipped to the map window."""
    bbox = (WINDOW["lon_min"], WINDOW["lat_min"], WINDOW["lon_max"], WINDOW["lat_max"])
    cn = gpd.read_file(RAW / "map" / "china_provinces_GS2024-0650.geojson", bbox=bbox)
    cn = cn[cn.geom_type.isin(["Polygon", "MultiPolygon"])].to_crs(4326)
    return gpd.clip(cn, box(*bbox))[["geometry"]]


def map_layers() -> None:
    bbox = (WINDOW["lon_min"], WINDOW["lat_min"], WINDOW["lon_max"], WINDOW["lat_max"])
    countries = gpd.read_file(RAW / "map" / "ne_10m_admin_0_countries_chn.shp", bbox=bbox)
    name = next(c for c in ("NAME", "ADMIN") if c in countries.columns)
    countries = countries[[name, "geometry"]].rename(columns={name: "name"})
    countries["msea"] = countries["name"].str.upper().isin([c.upper() for c in MSEA])
    # remove any MSEA area that China's standard map GS(2024)0650 shows as Chinese territory
    cn = china_territory().union_all() if hasattr(gpd.GeoSeries, "union_all") else china_territory().unary_union
    before = countries.loc[countries["msea"]].to_crs(6933).area.sum() / 1e6
    countries.loc[countries["msea"], "geometry"] = countries.loc[countries["msea"]].geometry.difference(cn)
    removed = before - countries.loc[countries["msea"]].to_crs(6933).area.sum() / 1e6
    print(f"removed {removed:,.0f} km2 of MSEA polygons inside China's GS(2024)0650 territory")
    rivers = gpd.read_file(RAW / "map" / "HydroRIVERS_v10_as.shp", bbox=bbox)
    rivers = rivers[rivers["ORD_STRA"] >= 6][["ORD_STRA", "geometry"]]
    out = OUT / "map_layers.gpkg"
    out.unlink(missing_ok=True)
    countries.to_file(out, layer="countries", driver="GPKG")
    rivers.to_file(out, layer="rivers", driver="GPKG")
    print(f"map layers: {len(countries)} countries, {len(rivers)} river segments")


CL_CLASSES = ("AAA", "AA", "A")
OL_MAX_COST = 250.0          # USD/MWh, Hunt `energy_storage_costs_without_cascade_hydrology` (2_model/phs_treatment/openloop)
OL_HUNT_COST = "energy_storage_costs_without_cascade_hydrology"
sys.path.insert(0, str(FIG.parent / "Fig6_PHS_Siting" / "01_script"))
from wdpa import read_wdpa  # noqa: E402  (all three WDPA parts)
from border_rules import both_reservoirs_inside  # noqa: E402  (siting-model CL cross-border rule, evidence 1)

METRIC = "ESRI:54009"        # Mollweide, as the siting model (Fig6_PHS_Siting/01_script/prepare_candidates.py)


def _cross_border(cl: pd.DataFrame) -> pd.Series:
    """True where the upper or lower reservoir point of a closed-loop pair lies outside the pair's country
    (country polygons of the siting model: msea_basemap_GS2024-0650.gpkg; same test as border_rules.py, evidence 1)."""
    from shapely.prepared import prep
    countries = gpd.read_file(RAW / "map" / "msea_basemap_GS2024-0650.gpkg", layer="countries").to_crs(METRIC)
    poly = {n: prep(g) for n, g in zip(countries["name"], countries.geometry)}
    up = gpd.GeoSeries(gpd.points_from_xy(cl["Upper longitude"], cl["Upper latitude"]), crs=4326).to_crs(METRIC)
    lo = gpd.GeoSeries(gpd.points_from_xy(cl["Lower longitude"], cl["Lower latitude"]), crs=4326).to_crs(METRIC)
    inside = [both_reservoirs_inside(poly[c], upper=u, lower=l) for c, u, l in zip(cl["country"], up, lo)]
    return pd.Series(~np.array(inside), index=cl.index)


def _wdpa_circle_hit(d: pd.DataFrame) -> pd.Series:
    """True where a circle (area = land requirement) around the site's mid-point meets a WDPA polygon (Feb 2025).
    Only used for the few sites that have no WDPA flag from the Fig. 5 screening."""
    pts = gpd.GeoSeries(gpd.points_from_xy(d["longitude"], d["latitude"]), crs=4326, index=d.index).to_crs(6933)
    radius = np.sqrt(d["land_km2"].fillna(1.0).clip(lower=0.01) / np.pi) * 1000.0
    fp = gpd.GeoDataFrame(geometry=pts.buffer(radius).to_crs(4326), index=d.index)
    bbox = tuple(fp.total_bounds)
    areas = read_wdpa(bbox, ["WDPAID"])
    hit = gpd.sjoin(fp, areas[["geometry"]], predicate="intersects", how="inner").index.unique()
    return pd.Series(d.index.isin(hit), index=d.index)


def _screen_wdpa(d: pd.DataFrame, flags: pd.DataFrame, on_left: list[str], on_right: list[str]) -> pd.DataFrame:
    """Add `protected`: the Fig. 5 WDPA flag where the site is in the Fig. 5 candidate list, else a direct test."""
    m = d.merge(flags, left_on=on_left, right_on=on_right, how="left", validate="m:1")
    known = m["in_protected_area"].notna()
    m["protected"] = m["in_protected_area"].fillna(False).astype(bool)
    if (~known).any():
        m.loc[~known, "protected"] = _wdpa_circle_hit(m.loc[~known])
    print(f"  WDPA flag from Fig. 5 for {known.sum()} sites, tested directly for {(~known).sum()}")
    return m.drop(columns=["in_protected_area", "pair", "atlas_E", "atlas_h"], errors="ignore")


def phs_sites() -> pd.DataFrame:
    """Panel-a sites: closed-loop = ANU AAA/AA/A non-overlapping pairs (MSEA rows);
    open-loop = Hunt sites after the 250 USD/MWh cost screening; protected areas (WDPA) removed from both."""
    flags = pd.read_csv(RAW / "phs_sites" / "fig5_wdpa_flags.csv")
    cl = pd.read_csv(RAW / "phs_sites" / "cl_msea_planet_aaa_a_nonoverlap.csv")
    assert cl["Class"].isin(CL_CLASSES).all() and (cl["Non-overlapping"] == 1).all()
    cl = cl.rename(columns={"Country": "country", "mid_lat": "latitude", "mid_lon": "longitude",
                            "Energy (GWh)": "energy_GWh", "land requirement [km2]": "land_km2"})
    cl = _screen_wdpa(cl, flags[flags["site_type"] == "CL"][["pair", "atlas_E", "atlas_h", "in_protected_area"]],
                      ["Pair Identifier", "energy_GWh", "Storage time (h)"], ["pair", "atlas_E", "atlas_h"])
    cl["cross_border"] = _cross_border(cl)
    cl["site_type"] = "Closed-loop"
    ol = pd.read_excel(RAW / "phs_sites" / "ol_phs_combined_202510.xlsx",
                       usecols=["id", "country", "latitude", "longitude", "Energy [GWh]", "land requirement [km2]",
                                COST_COL, OL_HUNT_COST])
    ol = ol[ol["country"].isin(MSEA)].rename(columns={"Energy [GWh]": "energy_GWh", "land requirement [km2]": "land_km2"})
    assert ol[OL_HUNT_COST].between(0, OL_MAX_COST, inclusive="right").all(), "open-loop cost screening not applied"
    ol = _screen_wdpa(ol, flags[flags["site_type"] == "OL"][["id", "in_protected_area"]], ["id"], ["id"])
    ol["site_type"] = "Open-loop"
    ol["cross_border"] = False
    d = pd.concat([cl, ol], ignore_index=True)
    d["removed"] = d["protected"] | d["cross_border"]
    funnel = (d.groupby("site_type").agg(candidates=("protected", "size"), protected=("protected", "sum"),
                                         cross_border=("cross_border", "sum"), removed=("removed", "sum"))
              .assign(kept=lambda x: x.candidates - x.removed))
    funnel.to_csv(OUT / "phs_sites_funnel.csv")
    print(funnel.to_string())
    d = d[~d["removed"]].copy()
    d["capex_kUSD_per_MWh"] = pd.to_numeric(d[COST_COL], errors="coerce") / 1000.0
    s = d[["site_type", "country", "latitude", "longitude", "energy_GWh", "capex_kUSD_per_MWh"]].dropna(
        subset=["capex_kUSD_per_MWh", "latitude", "longitude"]).reset_index(drop=True)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(s["longitude"], s["latitude"]), crs=4326,
                           index=s.index)
    hit = gpd.sjoin(pts, china_territory(), predicate="within", how="inner").index.unique()
    in_cn = s.index.isin(hit)
    print(f"dropped {in_cn.sum()} PHS sites inside China's GS(2024)0650 territory")
    s = s[~in_cn]
    s["country_group"] = np.where((s["country"] == "Vietnam") & (s["latitude"] >= 17.0), "Vietnam_North",
                                  np.where(s["country"] == "Vietnam", "Vietnam_South", s["country"]))
    quota = {"Vietnam_North": 5, "Vietnam_South": 5}           # 10 per country; Vietnam as 5 North + 5 South
    s = s.sort_values("capex_kUSD_per_MWh").reset_index(drop=True)
    cheap = pd.concat([g.head(quota.get(k, 10)) for k, g in s.groupby("country_group")]).index
    s["cheapest10"] = s.index.isin(cheap)
    return s


def phs_projects() -> pd.DataFrame:
    """Operating PHS plants in MSEA (pumped-storage units only), from the sourced table compiled on 2026-11-10."""
    p = pd.read_csv(RAW / "projects" / "phs_plants_msea_curated.csv")
    p["cumulative_MW"] = p.sort_values("commission_year")["power_MW"].cumsum()
    return p.sort_values("commission_year").reset_index(drop=True)


def _duration_h(tech: str) -> float | None:
    m = re.match(r"(\d+)-hour", tech)
    return float(m.group(1)) if m else None


def _is_phs(tech: str) -> bool:
    t = tech.lower().replace("-", " ")
    return "battery" not in t and ("psh" in t or " cl " in t or " ol " in t)


def _scenario(nc: Path) -> dict:
    ds = xr.open_dataset(nc)
    techs = [str(t) for t in ds["tech"].values]
    yi = int(np.where(ds["year"].values == YEAR)[0][0])
    inst = ds["install"].values[yi]                          # (zone, tech) MW
    fund = ds["public_debt_newtech"].values                  # public debt by (year, zone, tech), USD
    phs = [i for i, t in enumerate(techs) if _is_phs(t)]
    bess = [i for i, t in enumerate(techs) if "battery" in t.lower()]
    e = lambda idx: sum(inst[:, i].sum() * _duration_h(techs[i]) for i in idx) / 1e3   # GWh
    out = dict(phs_energy_GWh=e(phs), bess_energy_GWh=e(bess), phs_power_GW=inst[:, phs].sum() / 1e3,
               bess_power_GW=inst[:, bess].sum() / 1e3, public_capital_phs_bnUSD=fund[:, :, phs].sum() / 1e9,
               public_capital_total_bnUSD=fund.sum() / 1e9)
    ds.close()
    return out


def fund_curve() -> pd.DataFrame:
    rows = []
    for nc in sorted((RAW / "results").glob("*_input_8760_invirena*_bcostmod.nc")):
        level = re.search(r"invirena([a-z0-9.]+)_bcost", nc.name).group(1)
        rows.append(dict(scenario="public capital limited", level=level, label=FUND_LABEL.get(level, level),
                         file=nc.name, **_scenario(nc)))
    nc = RAW / "results" / "20260415_input_8760_infinite_bcostmod.nc"
    rows.append(dict(scenario="UNCONSTRAINED", level="infinite", label="UNCONSTRAINED", file=nc.name, **_scenario(nc)))
    d = pd.DataFrame(rows)
    d["order"] = [FUND_ORDER.index(l) if l in FUND_ORDER else 99 for l in d["level"]]
    return d.sort_values("order").drop(columns="order").reset_index(drop=True)


# ---------------------------------------------------------------- public investment (panel b)
CPI_2022_TO_2025 = 1.1                    # finance_data.xlsx, IEA_IRENA_public_inv!D21 (BLS CPI, rounded)
STORAGE_GRID_SHARE = 0.135                # IEA WEI 2025 Southeast Asia: grids + storage 12-15% of investment
HIST_YEARS = range(2019, 2024)
SHEET = "IEA_IRENA_public_inv"
COUNTRY_ROWS = {"Cambodia": 0, "Laos": 1, "Myanmar": 2, "Thailand": 3, "Vietnam": 4}


def public_investment_history() -> pd.DataFrame:
    """IRENA public investment in power by country and year (all technologies), 2015-2023, billion 2025 USD.
    Same file and parsing as the legacy Fig. 1 panel e; its 2019-2023 sums equal finance_data.xlsx B23:B27."""
    df = pd.read_excel(RAW / "finance" / "msea_pub_inv_track_2022USD.xlsx", sheet_name="Sheet1", header=None)
    starts = [(c, df.iloc[0, c]) for c in range(1, df.shape[1])
              if pd.notna(df.iloc[0, c]) and df.iloc[0, c] not in ("tech", "category", "year")]
    rows = []
    for i, (c0, country) in enumerate(starts):
        c1 = starts[i + 1][0] if i + 1 < len(starts) else df.shape[1]
        block = df.iloc[4:, c0:c1].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        for yr, val in zip(df.iloc[4:, 0], block.sum(axis=1)):
            if str(yr).isdigit() and 2015 <= int(yr) <= 2023:
                rows.append(dict(country=country, year=int(yr), musd_2022=val))
    h = pd.DataFrame(rows)
    h["bnusd_2025"] = h["musd_2022"] * CPI_2022_TO_2025 / 1e3
    return h


def gdp_index() -> pd.DataFrame:
    """SSP2 GDP relative to 2024 per country (finance_data.xlsx rows 32-36, cached values)."""
    import openpyxl
    ws = openpyxl.load_workbook(RAW / "finance" / "finance_data.xlsx", data_only=True)[SHEET]
    out = []
    for country, k in COUNTRY_ROWS.items():
        vals = [ws.cell(row=32 + k, column=c).value for c in range(2, 6)]
        for yr, v in zip((2024, 2030, 2040, 2050), vals):
            out.append(dict(country=country, year=yr, gdp_index=v / vals[0]))
    return pd.DataFrame(out)


def public_investment_projection(hist: pd.DataFrame) -> pd.DataFrame:
    """5-year average (2019-2023) = 2024 level, grown with SSP2 GDP (linear between 2024/2030/2040/2050)."""
    avg = hist[hist["year"].isin(HIST_YEARS)].groupby("country")["bnusd_2025"].mean()
    g = gdp_index()
    years = np.arange(2024, 2051)
    rows = []
    for country, base in avg.items():
        gc = g[g["country"] == country]
        idx = np.interp(years, gc["year"], gc["gdp_index"])
        rows += [dict(country=country, year=int(y), total_bnusd_2025=base * i) for y, i in zip(years, idx)]
    pr = pd.DataFrame(rows).groupby("year", as_index=False)["total_bnusd_2025"].sum()
    pr["storage_grid_bnusd_2025"] = pr["total_bnusd_2025"] * STORAGE_GRID_SHARE
    pr["generation_enduse_bnusd_2025"] = pr["total_bnusd_2025"] - pr["storage_grid_bnusd_2025"]
    return pr


def model_cap_bnusd() -> float:
    """Sum of the CONSTRAINED zone caps (finance_data.xlsx F40:H44 = public_debt_upper_bound_zone), billion USD."""
    import openpyxl
    ws = openpyxl.load_workbook(RAW / "finance" / "finance_data.xlsx", data_only=True)[SHEET]
    return sum(ws.cell(row=r, column=c).value for r in range(40, 45) for c in range(6, 9)) / 1e9


# ---------------------------------------------------------------- PHS potential (panel a inset)
MSEA_ZONES = ["KHM", "LAO", "MMR", "THA", "VNM_N", "VNM_S"]
EXISTING_DURATION_H = 6.0                 # user choice for the estimated energy of the existing fleet


def phs_potential(projects: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    """Greenfield PHS energy of the plotted sites (closed-loop AAA-A non-overlapping + cost-screened open-loop, outside
    protected areas), by loop type, against the estimated energy of the existing fleet."""
    pot = sites.groupby("site_type")["energy_GWh"].sum().rename("GWh").reset_index().rename(columns={"site_type": "loop"})
    pot["sites"] = pot["loop"].map(sites["site_type"].value_counts())
    pot.insert(0, "bar", "Potential")
    exist = pd.DataFrame([dict(bar="Existing", loop="Open-loop (estimated, 6 h)",
                               GWh=projects["power_MW"].sum() * EXISTING_DURATION_H / 1e3)])
    return pd.concat([exist, pot], ignore_index=True)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    map_layers()
    s = phs_sites(); s.to_csv(OUT / "phs_sites.csv", index=False)
    print(f"PHS sites: {len(s)} ({s.cheapest10.sum()} cheapest-10 flagged)")
    p = phs_projects(); p.to_csv(OUT / "phs_projects.csv", index=False)
    print(p[["plant", "units", "power_MW", "commission_year", "lender_group", "cumulative_MW"]].to_string(index=False))
    pp = phs_potential(p, s); pp.to_csv(OUT / "phs_potential.csv", index=False)
    print(pp.round(1).to_string(index=False))
    # 2026-12-23: panel b/c data of the paper runs (public_investment_*, fund_curve) are built from the v3 inputs by
    # prepare_fig2_v3_data.py; their raw files and last outputs are in 99_legacy/20261223_paper_runs/.
    print("panel b/c data: run prepare_fig2_v3_data.py")

if __name__ == "__main__":
    main()
