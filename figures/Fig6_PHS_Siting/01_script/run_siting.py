#!/usr/bin/env python3
"""Fig. 5 step 2: recommended PHS deployment (cheapest siting) for CONSTRAINED and MITIGATION.

Targets (user rule 2026-11-16, second revision): model PHS power and energy by country x loop type x duration in
2030/2040/2050 (Vietnam split 46/54 North/South). Only where a group cannot meet its target may sites of the other
loop type of the same duration in the same country fill the gap (fallback pairs, siting_milp.py). One joint
mixed-integer programme per scenario (siting_milp.py), all countries together (or the countries given with
--countries), each reservoir used once, open-loop (OL) sites partly developable, with
  OL water caps   for every source reach r: sum over OL sites drawing at r or upstream of x_i Q_pump_i <= Q_r
                  (pumping may use up to 100 % of the river's mean discharge; water_rules.py; ol_rivers.csv)
  OL valley caps  OL sites whose footprints overlap (one valley at several dam heights): sum x <= 1 per clique
Targets that the candidates cannot meet are reported as shortfall (penalised slack), not capped beforehand.
Each selected site gets the name of its smallest named administrative unit (GADM 4.1: ADM_3 for Vietnam,
Thailand, Cambodia and Myanmar; ADM_2 for Laos, the finest levels available there; the next coarser level where
GADM gives no name). Figure labels drop diacritics (admin_label); the original names stay in admin_name.
Writes ../00_data/processed/[cases/<tag>/]siting_selected.csv (+ siting_targets.csv, siting_pool.csv,
siting_shortfall.csv).
Usage (from 01_script/): python3 run_siting.py [--countries Thailand --tag THA] [--whole --tag whole_sites]
(--whole, 2026-12-24: no partly built sites; every site 0 or 1)
"""
from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import xarray as xr

import v3_inputs as v3
from existing_phs import BUFFER_M, overlaps_existing
from siting_milp import SitingModel, split_vietnam_targets

FIG = Path(__file__).resolve().parents[1]
RAW, PROC = FIG / "00_data" / "raw", FIG / "00_data" / "processed"
OUT = PROC                                                    # set per case in main()
METRIC = "ESRI:54009"
OVERLAP_MIN = 0.01                                            # overlap share of the smaller footprint
YEARS = [2030, 2040, 2050]
SCEN = {s: v3.result_path(s).name for s in ("CONSTRAINED", "MITIGATION")}   # v3 runs of 2026-12-23
TARGET_DURS = (6, 18, 50, 200)
POOL_FACTOR, POOL_MIN = 4.0, 150
ISO = {"Myanmar": "MMR", "Thailand": "THA", "Laos": "LAO", "Vietnam": "VNM", "Cambodia": "KHM"}
ADMIN_LEVEL = {"MMR": 3, "THA": 3, "LAO": 2, "VNM": 3, "KHM": 3}      # finest GADM level per country


def model_targets(nc: Path) -> pd.DataFrame:
    """New PHS of the model by zone x type x duration x cost bin (v3 names '<D>-hour <CL|OL> <ISO3> <bin>'; power
    [MW] from `install`, energy [GWh] = power x duration). Existing PHS ('6-hour PSH', incl. Bac Ai from 2030) is
    not a target."""
    ds = xr.open_dataset(nc)
    rows = []
    for t in ds.tech.values:
        t = str(t)
        m = v3.PHS_NEW.match(t)
        if not m:
            continue
        for z in ds.zone.values:
            for y in YEARS:
                p = float(ds.install.sel(year=y, zone=z, tech=t))
                if p > 0.01:
                    if CODE[str(z)] != m.group(3):
                        raise ValueError(f"{t} built in {z}")
                    rows.append(dict(zone=str(z), site_type=m.group(2), dur=int(m.group(1)), bin=m.group(4),
                                     year=y, E=p * int(m.group(1)) / 1e3, P=p))
    ds.close()
    return pd.DataFrame(rows)


def site_groups(c: pd.DataFrame) -> pd.Series:
    """Group 'region|type|duration class|bin' (a site serves the class within +-2 h, so 60-h atlas sites have no
    group; bin = atlas class AAA/AA/A of a closed-loop site, the v3 PREP-SHOT cost bin)."""
    dur = pd.Series(np.nan, index=c.index)
    for d in TARGET_DURS:
        dur[(c["duration_h"] - d).abs() < 2] = d
    g = (c["region"] + "|" + c["site_type"] + "|" + dur.map(lambda v: "" if np.isnan(v) else str(int(v)))
         + "|" + c["site_class"].astype(str))
    return g.where(dur.notna(), None)


MIN_DIST_M = 5_000.0                                          # user 2026-11-16: new sites at least 5 km apart
CHAIN = [200, 50, 18, 6]                                     # duration classes, longest first
MIN_SHARE_200H = 0.0                                          # user 2026-11-16: 50-h and 200-h sites partly built, any share
R = v3.discount_rate()                                        # 4.56 %/yr real (v3; was 7 % nominal)
LIFE = dict(phs=v3.lifetime("50-hour CL VNM AAA"), line=v3.line_lifetime(), road=25)   # 70 / 50 (v3) / 25 (MSR) yr
CODE = {"Thailand": "THA", "Vietnam": "VNM", "Laos": "LAO", "Cambodia": "KHM", "Myanmar": "MMR"}


def crf(n: int, r: float = R) -> float:
    return v3.crf(n, r)


def objective_cost(sites: pd.DataFrame, fom_rate: np.ndarray) -> np.ndarray:
    """Siting cost [USD at build year] = present value over the PHS life (70 yr, 4.56 % real) of the annual fixed costs in
    the LCOS: capital, PHS fixed O&M, grid connection, grid reinforcement and road (variable O&M depends on
    dispatch and is left out). Lines and roads are annualised over their own lives (40 / 25 yr)."""
    af = 1 / crf(LIFE["phs"])
    return (sites["capex_USD"].values
            + (sites["grid_cost_USD"].values + sites["reinf_cost_USD"].values) * crf(LIFE["line"]) * af
            + sites["road_cost_USD"].values * crf(LIFE["road"]) * af
            + np.asarray(fom_rate, float) * sites["power_MW"].values * af)


def site_tech(sites: pd.DataFrame) -> pd.Series:
    """v3 PREP-SHOT technology of each site: '<D>-hour <type> <ISO3> <bin>'."""
    part = sites["group"].str.split("|")
    return part.str[2] + "-hour " + sites["site_type"] + " " + sites["country"].map(CODE) + " " + part.str[3]


def fom_rates(sites: pd.DataFrame) -> np.ndarray:
    """PHS fixed O&M [USD/MW/yr] of each site's own technology (v3 input: 21,000 for every PHS technology)."""
    return np.array([v3.tech_rate("CONSTRAINED", "tech_fixed_OM_cost", k, 2030) for k in site_tech(sites)])


def fallback_pairs(groups) -> dict[str, list[list[str]]]:
    """Fallback tiers per target group 'region|type|d|bin' (v3, 2026-12-23; extends the user rule of 2026-11-16 to
    cost bins). In order: the other half of Vietnam with the same bin; then the next costlier bins of the same type and
    duration (own region, then the other Vietnam half); then the cheaper bins; then the same type at the next shorter
    duration, bins AAA -> A (200 -> 50 -> 18 -> 6 h). Open-loop sites are not candidates in v3 (no open-loop
    capacity in any v3 run, and the v3 open-loop bins use another design set), so the other loop type is not a tier.
    Each tier is cumulative (it contains all earlier groups)."""
    out = {}
    for g in groups:
        region, typ, dur, b = g.split("|")
        halves = [region] + ([h for h in ("Vietnam_North", "Vietnam_South") if h != region]
                             if region.startswith("Vietnam") else [])
        i = v3.BINS.index(b)
        same_d = list(v3.BINS[i:]) + list(reversed(v3.BINS[:i]))      # own and costlier bins, then cheaper
        seq = [f"{h}|{typ}|{dur}|{bb}" for bb in same_d for h in halves]
        for d in CHAIN[CHAIN.index(int(dur)) + 1:]:
            seq += [f"{h}|{typ}|{d}|{bb}" for bb in v3.BINS for h in halves]
        seq = seq[1:]                                                    # first entry is g itself
        out[g] = [[g] + seq[:k + 1] for k in range(len(seq))]
    return out


TIGHT_FACTOR = 1.5


def reservoir_capacity(grp: pd.DataFrame) -> float:
    """Energy [GWh] of a group with one design per reservoir (greedy, largest designs first; minimum distance
    ignored): an upper estimate of what the siting model can build from the group."""
    used, tot = set(), 0.0
    for r in grp.sort_values("energy_GWh", ascending=False).itertuples():
        keys = {k for k in (r.res_a, r.res_b) if k} or {r.id}
        if keys & used:
            continue
        used |= keys
        tot += r.energy_GWh
    return tot


def tight_groups(cand: pd.DataFrame, tg: pd.DataFrame) -> list[str]:
    """Target groups whose own candidates hold less than TIGHT_FACTOR x their largest energy target; only these get
    fallback tiers (keeps the pool small; the others are met by their own bin or reported as shortfall)."""
    need = tg.groupby("group")["E"].max()
    have = cand.groupby("group").apply(reservoir_capacity)
    return sorted(g for g, e in need.items() if e > 0 and have.get(g, 0.0) < TIGHT_FACTOR * e)


def deduct_existing(tg: pd.DataFrame, plants: list[dict]) -> pd.DataFrame:
    """Deduct plants that the model does not hold (e.g. Bac Ai) from the targets of their region, from their start
    year on: first the plant's own loop type and duration class, then the other loop type of that class, then the
    region's remaining groups, largest first. Energy and power are deducted separately; no target goes below zero."""
    tg = tg.copy()
    for pl in plants:
        own = f"{pl['region']}|{pl['site_type']}|{pl['dur']}"
        other = f"{pl['region']}|{'CL' if pl['site_type'] == 'OL' else 'OL'}|{pl['dur']}"
        for (scen, year), idx in tg[tg["group"].str.startswith(pl["region"] + "|")].groupby(["scenario", "year"]).groups.items():
            if year < pl["start_year"]:
                continue
            sub = tg.loc[idx]
            order = sorted(idx, key=lambda i: (sub.at[i, "group"] != own, sub.at[i, "group"] != other, -sub.at[i, "E"]))
            for kind, amount in (("E", pl["E"]), ("P", pl["P"])):
                left = float(amount)
                for i in order:
                    take = min(left, float(tg.at[i, kind]))
                    tg.at[i, kind] -= take
                    left -= take
                    if left <= 1e-9:
                        break
    return tg


def distance_conflicts(pool: pd.DataFrame, min_m: float) -> list[tuple[int, int]]:
    """Pairs of pool sites whose footprints are closer than min_m (they cannot both be built)."""
    fp = gpd.read_file(PROC / "footprints.gpkg", layer="footprints")
    fp = fp[fp["id"].isin(pool["id"])].to_crs(METRIC).reset_index(drop=True)
    j = gpd.sjoin(fp[["id", "geometry"]], fp[["id", "geometry"]], predicate="dwithin", distance=min_m)
    j = j[j["id_left"] < j["id_right"]]
    pos = dict(zip(pool["id"], pool.index))
    return sorted({(min(pos[a], pos[b]), max(pos[a], pos[b])) for a, b in zip(j["id_left"], j["id_right"])})


def pool_targets(tg: pd.DataFrame, tiers: dict[str, list[list[str]]]) -> pd.DataFrame:
    """Pool sizing: every group of a tier is sized to that tier's combined target."""
    rows = [tg]
    for lst in tiers.values():
        for parts in lst:
            t = tg[tg["group"].isin(parts)].groupby(["scenario", "year"], as_index=False)[["E", "P"]].sum()
            rows += [t.assign(group=g) for g in parts]
    return pd.concat(rows, ignore_index=True)


def build_pool(cand: pd.DataFrame, tg: pd.DataFrame, factor: float = POOL_FACTOR,
               minimum: int = POOL_MIN) -> pd.DataFrame:
    """Per group, the union of the cheapest candidates per kWh until their energy reaches `factor` x the largest
    energy target and the cheapest per kW until their power reaches `factor` x the largest power target (at least
    `minimum` sites per kWh); open-loop energy and power are counted at their water-limited share."""
    keep = []
    mx = tg.groupby("group")[["E", "P"]].max()
    for g, grp in cand.groupby("group"):
        if g not in mx.index:
            continue
        f = np.ones(len(grp))                                  # river flow no longer limits a site
        grp = grp.assign(_e=grp["energy_GWh"] * f, _p=grp["power_MW"] * f,
                         _ce=grp["siting_cost_USD"] / grp["energy_GWh"], _cp=grp["siting_cost_USD"] / grp["power_MW"])
        by_e = grp.sort_values("_ce")
        n_e = int((by_e["_e"].cumsum() < factor * mx.loc[g, "E"]).sum()) + 1
        by_p = grp.sort_values("_cp")
        n_p = int((by_p["_p"].cumsum() < factor * mx.loc[g, "P"]).sum()) + 1
        ids = set(by_e["id"].head(max(n_e, minimum))) | set(by_p["id"].head(n_p))
        keep.append(grp[grp["id"].isin(ids)].drop(columns=["_e", "_p", "_ce", "_cp"]))
    return pd.concat(keep).reset_index(drop=True)


def water_caps(pool: pd.DataFrame, rivers: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Shared-river caps: for every source reach r of a pool OL site, sum of x_i Q_pump_i over the OL sites whose
    source is r or lies upstream of r (r on their downstream path) <= Q_r (100 % of the mean discharge)."""
    ol = pool.index[pool["site_type"] == "OL"]
    rv = rivers.set_index("id")
    path = {i: set(str(rv.at[pool.at[i, "id"], "downstream"]).split(";")) - {"", "nan"} for i in ol}
    q_at = {}
    for i in ol:
        r = rv.at[pool.at[i, "id"], "src_reach"]
        if pd.notna(r):
            q_at[str(int(r))] = float(rv.at[pool.at[i, "id"], "q_src_m3s"])
    caps = []
    for r, q in q_at.items():
        m = np.array([i for i in ol if r in path[i]], int)
        caps.append((m, pool.loc[m, "q_pump"].astype(float).values, q))
    for i in ol:                                           # no usable source: not buildable
        if not path[i]:
            caps.append((np.array([i]), np.array([1.0]), 0.0))
    return caps


def valley_caps(pool: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """OL sites whose footprints overlap (same valley at several dam heights): at most one valley per clique."""
    ol = pool[pool["site_type"] == "OL"]
    if len(ol) < 2:
        return []
    fp = gpd.read_file(PROC / "footprints.gpkg", layer="footprints")
    fp = fp[fp["id"].isin(ol["id"])].to_crs(METRIC).reset_index(drop=True)
    pairs = gpd.sjoin(fp, fp, predicate="intersects")
    pairs = pairs[pairs["id_left"] < pairs["id_right"]]
    geo = fp.set_index("id").geometry
    g = nx.Graph()
    for a, b in zip(pairs["id_left"], pairs["id_right"]):
        inter = geo[a].intersection(geo[b]).area
        if inter > OVERLAP_MIN * min(geo[a].area, geo[b].area):
            g.add_edge(a, b)
    pos = dict(zip(pool["id"], pool.index))
    return [(np.array([pos[k] for k in c]), np.ones(len(c)), 1.0) for c in nx.find_cliques(g) if len(c) > 1]


def ascii_name(name: str) -> str:
    """Name without diacritics for figure labels (Myriad Pro lacks some Vietnamese letters): Sơn Vĩ -> Son Vi."""
    name = str(name).replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.combining(c))


def admin_names(sites: pd.DataFrame) -> pd.DataFrame:
    """Smallest named GADM unit of each site point: the finest level, or the next coarser level where GADM has
    no name ('NA', e.g. the tambons of Omkoi district, Thailand)."""
    pts = gpd.GeoDataFrame(sites[["id", "country"]].copy(),
                           geometry=gpd.points_from_xy(sites["longitude"], sites["latitude"]), crs=4326)
    out = []
    for iso, lvl in ADMIN_LEVEL.items():
        sub = pts[pts["country"].map(ISO) == iso]
        if sub.empty:
            continue
        cols = ["GID_0"] + [f"NAME_{k}" for k in range(1, lvl + 1)]
        adm = gpd.read_file(RAW / "admin" / "gadm_410-levels.gpkg", layer=f"ADM_{lvl}", where=f"GID_0 = '{iso}'",
                            columns=cols)
        j = gpd.sjoin_nearest(sub, adm[cols + ["geometry"]].to_crs(4326), how="left", max_distance=0.05)
        for r in j.drop_duplicates("id").itertuples():
            name, level = None, None
            for k in range(lvl, 0, -1):
                v = getattr(r, f"NAME_{k}")
                if isinstance(v, str) and v.strip() and v.strip().upper() not in ("NA", "N.A.", "UNKNOWN"):
                    name, level = v.strip(), k
                    break
            out.append(dict(id=r.id, admin_name=name, admin_level=level, province=r.NAME_1,
                            admin_label=ascii_name(name), province_label=ascii_name(r.NAME_1)))
    return pd.DataFrame(out)


ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]


def site_labels(sel: pd.DataFrame) -> pd.Series:
    """Figure name of each site: its admin unit, with Roman numerals when several selected sites (over both
    scenarios) share the unit: sites of panel a (CONSTRAINED) first, then the others, each north to south (e.g.
    Omkoi I, Omkoi II); the same site keeps its name in every panel."""
    first = set(sel.loc[sel["scenario"] == "CONSTRAINED", "id"])            # sites shown in panel a come first
    u = sel.drop_duplicates("id")[["id", "country", "admin_label", "latitude", "longitude"]]
    u = u.assign(_b=~u["id"].isin(first))
    out = {}
    for _, g in u.groupby(["country", "admin_label"]):
        g = g.sort_values(["_b", "latitude", "longitude"], ascending=[True, False, True])
        for k, r in enumerate(g.itertuples()):
            out[r.id] = r.admin_label if len(g) == 1 else f"{r.admin_label} {ROMAN[k]}"
    return sel["id"].map(out)


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--countries", nargs="*", default=None, help="restrict to these countries (a case run)")
    ap.add_argument("--tag", default="", help="case name; outputs go to 00_data/processed/cases/<tag>/")
    ap.add_argument("--whole", action="store_true",
                    help="no partly built sites: every site is built whole or not at all (binary)")
    a = ap.parse_args()
    OUT = PROC / "cases" / a.tag if a.tag else PROC
    OUT.mkdir(parents=True, exist_ok=True)
    cand = pd.read_csv(PROC / "candidates.csv", keep_default_na=False, na_values=[""])
    cand = cand[cand["screened_in"].astype(str) == "True"].copy()
    # v3: only sites of the v3 PREP-SHOT cost bins (closed-loop sites of phs_dataset_v2); see fallback_pairs
    cand = cand[cand["in_v3_set"].astype(str) == "True"].copy()
    if a.countries:
        cand = cand[cand["country"].isin(a.countries)]
    for col in ("res_a", "res_b"):
        cand[col] = cand[col].fillna("").astype(str)
    cand["pair"] = cand["pair"].astype(str)
    cand["group"] = site_groups(cand)
    cand = cand[cand["group"].notna()].copy()
    cand["siting_cost_USD"] = objective_cost(cand, fom_rates(cand))     # replaces the candidate-table value
    plants = pd.read_csv(PROC / "existing_planned_phs.csv")                # no overlap with existing / planned PHS
    pg = gpd.GeoDataFrame(plants, geometry=gpd.points_from_xy(plants.longitude, plants.latitude), crs=4326)
    fp = gpd.read_file(PROC / "footprints.gpkg", layer="footprints")
    fp = fp[fp["id"].isin(cand["id"])].to_crs(METRIC)
    near = overlaps_existing(fp, pg)
    print(f"excluded {len(near)} candidates within {BUFFER_M / 1e3:.0f} km of existing or planned PHS")
    cand = cand[~cand["id"].isin(near)]
    tg = pd.concat([split_vietnam_targets(model_targets(RAW / "results" / f), set(cand["group"])).assign(scenario=s)
                    for s, f in SCEN.items()], ignore_index=True)
    if a.countries:
        tg = tg[tg["group"].str.split("|").str[0].str.replace("_North", "").str.replace("_South", "")
                .isin(a.countries)]
    missing = plants[~plants["in_model"].astype(bool)]                    # e.g. Bac Ai: not in PREP-SHOT
    dedu = [dict(region=("Vietnam_North" if r.latitude >= 17 else "Vietnam_South") if r.country == "Vietnam"
                 else r.country, site_type=r.site_type, dur=min(TARGET_DURS, key=lambda d: abs(d - r.duration_h)),
                 start_year=r.start_year, E=r.energy_GWh, P=r.power_MW) for r in missing.itertuples()]
    tg = deduct_existing(tg, dedu)
    print("deducted from targets:", [(d["region"], d["site_type"], d["dur"], d["E"], d["P"]) for d in dedu])
    tight = tight_groups(cand, tg)
    print("target groups that may need fallback (one-design-per-reservoir capacity < "
          f"{TIGHT_FACTOR} x target):", tight)
    pairs = {g: v for g, v in fallback_pairs(set(tg["group"])).items() if g in tight}
    tg.to_csv(OUT / "siting_targets.csv", index=False)
    sites = build_pool(cand, pool_targets(tg, pairs))
    sites.to_csv(OUT / "siting_pool.csv", index=False)
    caps = valley_caps(sites)                                 # river-flow caps dropped (user, 2026-11-16)
    print(f"pool {len(sites)} sites ({(sites.site_type == 'OL').sum()} OL); final-year caps {len(caps)}")
    targets = {(r.scenario, r.group, r.year): (r.E, r.P) for r in tg.itertuples()}
    partial = sites["group"].str.split("|").str[2].isin(["50", "200"])
    share = np.where(partial & ~a.whole, MIN_SHARE_200H, np.nan)   # 50 h and 200 h: linear partial build (user);
    #                                                             --whole: NaN = binary for every site
    conf = distance_conflicts(sites, MIN_DIST_M)
    print(f"{len(conf)} site pairs closer than {MIN_DIST_M / 1e3:.0f} km")
    m = SitingModel(sites, targets, list(SCEN), YEARS, final_caps=caps, combos=pairs, min_share=share,
                    conflicts=conf)
    if m.unmet:
        print("targets without candidates:", sorted({g for _, g, _ in m.unmet}))
    sol = m.solve_min_cost()
    short = pd.concat([sol.shortfall[s].assign(scenario=s) for s in SCEN], ignore_index=True)
    tt = pd.DataFrame([dict(scenario=k[0], group=k[1], year=k[2], E_target=v[0], P_target=v[1])
                       for k, v in m.targets.items()])
    short = short.merge(tt, on=["scenario", "group", "year"], how="right").fillna({"E_short": 0.0, "P_short": 0.0})
    short = short[(short["E_short"] > 1e-3) | (short["P_short"] > 1e-3)]
    short.to_csv(OUT / "siting_shortfall.csv", index=False)
    if len(short):
        print("SHORTFALL (target not met):\n" + short.round(1).to_string(index=False))
    sel = pd.concat([sol.table(s, sites) for s in SCEN], ignore_index=True)
    sel = sel.merge(sites.drop(columns=["group"]), on="id", how="left")
    sel["energy_used_GWh"] = sel["used_fraction"] * sel["energy_GWh"]
    sel["power_used_MW"] = sel["used_fraction"] * sel["power_MW"]
    sel = sel.merge(admin_names(sel.drop_duplicates("id")), on="id", how="left")
    sel["site_label"] = site_labels(sel)
    sel.to_csv(OUT / "siting_selected.csv", index=False)
    print({s: round(c / 1e9, 2) for s, c in sol.cost.items()}, "bn USD (discounted site cost)")
    print(sel.groupby(["scenario", "country"])["energy_used_GWh"].sum().round(0).unstack().to_string())
    print(sel[["scenario", "id", "country", "site_type", "site_label", "province_label", "grid_dist_km", "energy_used_GWh"]]
          .round(1).to_string(index=False))


if __name__ == "__main__":
    main()
