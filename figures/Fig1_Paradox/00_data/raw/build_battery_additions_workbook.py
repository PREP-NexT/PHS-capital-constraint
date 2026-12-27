"""Build Battery_additions_IEA_2020_2025.xlsx.

Collects the two IEA battery-addition charts (utility-scale, behind-the-meter),
estimates region-level GWh from GW x IEA average duration, and bundles the
other storage tables gathered for Fig. 1 (EIA-860 ownership, GESDB summaries,
MSEA financing deals). See DATA_METHODOLOGY.md for the method and caveats.

Run: python build_battery_additions_workbook.py
"""
from __future__ import annotations

import html
import io
import re
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_FILE = HERE / "Battery_additions_IEA_2020_2025.xlsx"
EIA_FILE = HERE / "3_4_Energy_Storage_Y2025.xlsx"
GESDB_FILE = HERE / "GESDB_Project_Data_by2021.csv"

IEA_CHARTS = "https://www.iea.org/data-and-statistics/charts/"
IEA_SLUGS = {
    "utility": "global-utility-scale-installations-in-selected-countries-and-regions-2020-2025",
    "btm": "behind-the-meter-additions-in-selected-countries-and-regions-2020-2025",
}
IEA_COMMENTARY = (
    "https://www.iea.org/commentaries/"
    "battery-storage-is-scaling-up-and-taking-on-a-larger-system-role"
)
DURATION_COL = "Average duration"
REGION_ALIASES = {"Australia and New Zealand": "Australia"}
TECH_TLM = "Subsystems.0.Storage Device.Technology Mid-Type"


# --------------------------------------------------------------------------
# IEA charts
# --------------------------------------------------------------------------
def fetch_chart_csv(slug: str) -> pd.DataFrame:
    """Read the CSV that IEA embeds in a chart page (GW, rows = years)."""
    req = urllib.request.Request(IEA_CHARTS + slug, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        page = resp.read().decode("utf-8", errors="replace")
    for tag in re.findall(r"<[^>]*data-chart-identifier[^>]*>", page):
        attrs = dict(re.findall(r'(data-chart-[a-z]+)="([^"]*)"', tag))
        if attrs.get("data-chart-identifier") == slug:
            frame = pd.read_csv(io.StringIO(html.unescape(attrs["data-chart-csv"])),
                                sep=";", index_col=0)
            frame.index.name = "year"
            return frame
    raise ValueError(f"chart {slug!r} not found on IEA page")


def region_cols(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c != DURATION_COL]


def estimate_gwh(gw: pd.DataFrame) -> pd.DataFrame:
    """GWh = GW x the global average duration of the same year and sector."""
    return gw[region_cols(gw)].mul(gw[DURATION_COL], axis=0)


def harmonise(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rename(columns=REGION_ALIASES)


def global_summary(util_gw: pd.DataFrame, btm_gw: pd.DataFrame,
                   util_gwh: pd.DataFrame, btm_gwh: pd.DataFrame) -> pd.DataFrame:
    summary = pd.DataFrame({
        "utility_GW": util_gw[region_cols(util_gw)].sum(axis=1),
        "btm_GW": btm_gw[region_cols(btm_gw)].sum(axis=1),
        "utility_GWh_est": util_gwh.sum(axis=1),
        "btm_GWh_est": btm_gwh.sum(axis=1),
    })
    summary["total_GW"] = summary.utility_GW + summary.btm_GW
    summary["total_GWh_est"] = summary.utility_GWh_est + summary.btm_GWh_est
    summary["implied_duration_h"] = summary.total_GWh_est / summary.total_GW
    summary["btm_share_of_GW_%"] = 100 * summary.btm_GW / summary.total_GW
    summary["china_share_of_utility_GW_%"] = 100 * util_gw["China"] / summary.utility_GW
    return summary


def text_crosscheck(util: pd.DataFrame, btm: pd.DataFrame) -> pd.DataFrame:
    """IEA commentary statements next to the chart values (2025 unless noted)."""
    tot = harmonise(util)[region_cols(util)].add(harmonise(btm)[region_cols(btm)])
    rows = [
        ("China total", "just over 63 GW", tot.loc[2025, "China"]),
        ("China utility-scale", "around 55 GW", util.loc[2025, "China"]),
        ("China behind-the-meter", "about 8 GW", btm.loc[2025, "China"]),
        ("US total", "19 GW", tot.loc[2025, "United States"]),
        ("US utility-scale", "over 16 GW", util.loc[2025, "United States"]),
        ("US behind-the-meter", "nearly 3 GW", btm.loc[2025, "United States"]),
        ("Europe total", "around 6.2 GW (slightly below 2024)", tot.loc[2025, "Europe"]),
        ("Europe utility-scale", "about 4.6 GW (more than doubled)", util.loc[2025, "Europe"]),
        ("Europe utility-scale 2025/2024 ratio", "> 2", util.loc[2025, "Europe"] / util.loc[2024, "Europe"]),
        ("Australia total", "nearly 8 GW", tot.loc[2025, "Australia"]),
        ("Australia utility-scale", "around 4.2 GW", util.loc[2025, "Australia"]),
        ("Australia utility-scale 2024", "under 1 GW", util.loc[2024, "Australia"]),
        ("Australia behind-the-meter", "about 3.4 GW", btm.loc[2025, "Australia"]),
        ("Australia behind-the-meter 2024", "roughly 0.2 GW", btm.loc[2024, "Australia"]),
        ("Middle East total", "topped 3 GW", tot.loc[2025, "Middle East"]),
        ("Utility-scale average duration 2025", "three hours", util.loc[2025, DURATION_COL]),
        ("Utility-scale average duration 2023", "around two hours", util.loc[2023, DURATION_COL]),
    ]
    out = pd.DataFrame(rows, columns=["item", "commentary_text", "chart_value"])
    out["note"] = ""
    out.loc[out.item.str.startswith("Europe"), "note"] = "MISMATCH: Europe chart data differ from the commentary text"
    return out


# --------------------------------------------------------------------------
# US EIA-860 and GESDB summaries
# --------------------------------------------------------------------------
def eia_ownership() -> pd.DataFrame:
    parts = []
    for sheet in ("Operable", "Proposed"):
        raw = pd.read_excel(EIA_FILE, sheet_name=sheet, header=1)
        bat = raw[raw["Technology"] == "Batteries"].copy()
        bat["MW"] = pd.to_numeric(bat["Nameplate Capacity (MW)"], errors="coerce")
        grp = bat.groupby("Sector Name").MW.agg(units="size", GW=lambda s: s.sum() / 1000)
        grp["share_%"] = 100 * grp.GW / grp.GW.sum()
        grp.insert(0, "status", sheet)
        parts.append(grp.reset_index())
    return pd.concat(parts, ignore_index=True)


def _parse_yy(series: pd.Series) -> pd.Series:
    """GESDB stores M/D/YY; map years beyond 2026 back a century."""
    dt = pd.to_datetime(series, format="%m/%d/%y", errors="coerce")
    return dt.where(dt.dt.year <= 2026, dt - pd.DateOffset(years=100))


def _tech_group(tech: object) -> str:
    return {"Pumped hydro storage": "PHS", "Lithium-ion battery": "Li-ion"}.get(tech, "Other")


def gesdb_tables() -> dict[str, pd.DataFrame]:
    raw = pd.read_csv(GESDB_FILE, low_memory=False, dtype=str, encoding_errors="replace")
    raw["tech_group"] = raw[TECH_TLM].map(_tech_group)
    raw["kw"] = pd.to_numeric(raw["Rated Power (kW)"], errors="coerce")
    raw["kwh"] = pd.to_numeric(raw["Storage Capacity (kWh)"], errors="coerce")

    status_groups = {
        "Operational": ["Operational"],
        "Under construction": ["Under Construction"],
        "Announced/contracted": ["Announced", "Contracted"],
        "Decommissioned": ["De-Commissioned"],
    }
    cap_rows = []
    for label, statuses in status_groups.items():
        sub = raw[raw.Status.isin(statuses)]
        for tech, g in sub.groupby("tech_group"):
            cap_rows.append((label, tech, len(g), g.kw.sum() / 1e6, g.kwh.sum() / 1e6))
    capacity = pd.DataFrame(cap_rows, columns=["status_group", "tech_group", "projects", "GW", "GWh"])

    oper = raw[raw.Status == "Operational"]
    own_rows = []
    for basis in ("Ownership Model", "Utility Type"):
        piv = oper.pivot_table(index=basis, columns="tech_group", values="kw", aggfunc="sum") / 1e6
        for cat, row in piv.fillna(0).iterrows():
            for tech, gw in row.items():
                own_rows.append((basis, cat, tech, gw, 100 * gw / piv[tech].sum()))
    ownership = pd.DataFrame(own_rows, columns=["field", "category", "tech_group", "GW", "share_of_tech_%"])

    oper = oper.assign(
        announce_to_commission_yr=(_parse_yy(oper["Commissioned Date"]) - _parse_yy(oper["Announced Date"])).dt.days / 365.25,
        construction_to_commission_yr=(_parse_yy(oper["Commissioned Date"]) - _parse_yy(oper["Constructed Date"])).dt.days / 365.25,
    )
    lead_rows = []
    for metric in ("announce_to_commission_yr", "construction_to_commission_yr"):
        valid = oper[oper[metric].notna() & (oper[metric] >= 0)]
        for tech, g in valid.groupby("tech_group"):
            q = g[metric].quantile([0.25, 0.5, 0.75])
            lead_rows.append((metric, tech, len(g), q[0.25], q[0.5], q[0.75]))
    lead = pd.DataFrame(lead_rows, columns=["metric", "tech_group", "n", "p25", "median", "p75"])
    return {"capacity": capacity, "ownership": ownership, "leadtime": lead}


# --------------------------------------------------------------------------
# Hand-collected MSEA financing deals (press / DFI pages; NOT yet checked
# against primary documents)
# --------------------------------------------------------------------------
def msea_deals() -> pd.DataFrame:
    cols = ["project", "country", "technology", "scope", "borrower_type", "size_usd_m",
            "size_note", "lenders", "date_reported", "source_url", "verification"]
    unverified = "press/search snippet; primary document not opened"
    rows = [
        ("Bac Ai pumped storage (1,200 MW)", "Vietnam", "PHS", "MSEA", "State (EVN)", 802.5,
         "total investment VND 21.1 trn", "six loans ~EUR 480m: AFD (EUR 76m first loan), KfW, EIB, JICA, CDP, Proparco and others",
         "2025-12-28",
         "https://vietnamnet.vn/en/afd-provides-76-million-eur-loan-for-vn-s-first-pumped-storage-hydropower-plant-2476976.html",
         unverified),
        ("Gulf (GRE) solar + BESS", "Thailand", "Solar + BESS", "MSEA", "Private", 350.0,
         "126 MW PV + 151 MWh BESS + 68 MW standalone PV",
         "ADB 75 (own) + DBS B-loan 50 + parallel DFIs 150 (DEG, DFC Canada, EFA) + LEAP fund 75",
         "2026-02-16",
         "https://solarquarter.com/2026/02/16/adb-and-gre-secure-350-million-to-develop-thailands-solar-plus-bess-projects/",
         unverified),
        ("SchneiTec 150 MW PV + 30 MW BESS", "Cambodia", "Solar + BESS", "MSEA", "Private", 124.0,
         "financing arranged by DEG for the PV + 30 MW BESS plant; NOT the 500 MW / 1 GWh BESS",
         "DEG-arranged (AIIB project page also exists)", "",
         "https://www.deginvest.de/Newsroom/News/News-Details_882368-2.html; https://ewsdata.rightsindevelopment.org/projects/AIIB-000926/",
         unverified),
        ("Pursat 500 MW / 1,000 MWh BESS (SchneiTec)", "Cambodia", "BESS", "MSEA", "Private", None,
         "operating since 2026-03; financing structure not found", "not disclosed in sources found",
         "2026-03-13", "https://www.enerdata.net/publications/daily-energy-news/cambodia-starts-operations-500-mw1000-mwh-bess-project.html",
         unverified),
        ("Takeo 250 MW / 500 MWh BESS", "Cambodia", "BESS", "MSEA", "Government / EDC", 63.44,
         "approved June 2026",
         "ADB concessional loan 40 + ADF grant 5 + GCF/UK co-finance 18.44", "2026-06-30",
         "https://www.ess-news.com/2026/06/30/adb-approves-63-44-million-for-cambodia-battery-storage-project/",
         unverified),
        ("EVN pilot BESS (50 MW / 50 MWh)", "Vietnam", "BESS", "MSEA", "State (EVN)", 30.17,
         "estimated cost; approval/discussion stage",
         "ADB non-sovereign loan + GEAPP grants", "",
         "https://theinvestor.vn/adb-evn-discuss-investment-in-30-mln-battery-energy-storage-system-project-in-vietnam-d11820.html",
         unverified),
        ("Southern Thailand wind + BESS (ADB 53174-001)", "Thailand", "Wind + BESS", "MSEA", "Private", 7.2,
         "ADB loan amount only; probably the Lom Ligor entry in energy_storage_projects_msea.xlsx - verify",
         "ADB (with Clean Technology Fund)", "",
         "https://www.adb.org/projects/53174-001/main", unverified),
        ("MSR Green Energy BESS (100 MW / 400 MWh), Sabah", "Malaysia", "BESS", "Peer (outside 5-country scope)",
         "Private", None, "RM 408.2m", "AmBank (commercial bank)", "2025-05-02",
         "https://www.malaymail.com/news/money/2025/05/02/ambank-approves-rm4082m-financing-for-msr-green-energys-bess-project-in-sabah/175329",
         unverified),
    ]
    return pd.DataFrame(rows, columns=cols)


# --------------------------------------------------------------------------
# Workbook
# --------------------------------------------------------------------------
def readme(summary: pd.DataFrame) -> pd.DataFrame:
    lines = [
        ("title", "Battery storage additions (IEA 2020-2025) with estimated GWh, plus supporting storage tables"),
        ("built", f"{date.today().isoformat()} by build_battery_additions_workbook.py"),
        ("IEA source", "IEA analysis based on Benchmark Mineral Intelligence Ltd (2026); charts updated 26 May 2026; CC BY 4.0"),
        ("IEA commentary", IEA_COMMENTARY),
        ("IEA chart 1", IEA_CHARTS + IEA_SLUGS["utility"]),
        ("IEA chart 2", IEA_CHARTS + IEA_SLUGS["btm"]),
        ("how values were read", "From the CSV embedded in each chart page (the page says CSV download is unavailable); not read off the image"),
        ("unit", "GW (and GWh for estimates) of ANNUAL additions; not cumulative; no retirements"),
        ("GWh method", "GWh_est = GW x IEA 'Average duration' (h) of the same year and sector. IEA gives ONE global duration per year and sector, applied to every region."),
        ("ESTIMATE WARNING", "Regional durations differ from the global average, so region GWh are rough. Example: CNESA China 2025 new-type storage = 189.48 GWh / 66.43 GW = 2.85 h (different scope), vs IEA global utility-scale 2.93 h."),
        ("region notes", "'Rest of world' contains all of mainland SE Asia. Utility chart says 'Australia'; behind-the-meter chart says 'Australia and New Zealand' (harmonised to 'Australia' in combined sheets)."),
        ("Europe warning", "Europe chart values disagree with the commentary text; see sheet iea_text_crosscheck. Treat Europe with caution."),
        ("sheet iea_utility_GW / iea_btm_GW", "raw IEA values (GW) + average duration (h)"),
        ("sheet iea_utility_GWh_est / iea_btm_GWh_est", "estimated GWh by region"),
        ("sheet iea_total_GW / iea_total_GWh_est", "utility + behind-the-meter by region"),
        ("sheet iea_global_summary", "global sums, implied duration, behind-the-meter share, China share"),
        ("sheet iea_text_crosscheck", "commentary statements vs chart values"),
        ("sheet eia860_us_ownership", "US batteries by EIA sector, from 3_4_Energy_Storage_Y2025.xlsx (Operable, Proposed)"),
        ("sheet gesdb_capacity / gesdb_ownership / gesdb_leadtime", "summaries of GESDB_Project_Data_by2021.csv; data end ~2020, CAPEX column empty, Li-ion total only ~1.4 GW, so NOT current"),
        ("sheet msea_financing_deals", "hand-collected deals from press/DFI pages; not verified against primary documents"),
        ("2025 global total (est.)", f"{summary.loc[2025, 'total_GW']:.1f} GW / {summary.loc[2025, 'total_GWh_est']:.0f} GWh (est.)"),
    ]
    return pd.DataFrame(lines, columns=["item", "note"])


def main() -> None:
    util = fetch_chart_csv(IEA_SLUGS["utility"])
    btm = fetch_chart_csv(IEA_SLUGS["btm"])
    util_h, btm_h = harmonise(util), harmonise(btm)
    util_gwh, btm_gwh = estimate_gwh(util_h), estimate_gwh(btm_h)
    regions = region_cols(util_h)
    total_gw = util_h[regions].add(btm_h[regions])
    total_gwh = util_gwh.add(btm_gwh)
    summary = global_summary(util_h, btm_h, util_gwh, btm_gwh)

    # Guard against a silent change of the IEA chart layout.
    assert abs(util.loc[2025, "China"] - 55.10) < 0.5, "unexpected China utility value"
    assert set(region_cols(util_h)) == set(region_cols(btm_h)), "region sets differ"

    gesdb = gesdb_tables()
    sheets = {
        "README": readme(summary).set_index("item"),
        "iea_utility_GW": util,
        "iea_btm_GW": btm,
        "iea_utility_GWh_est": util_gwh.assign(**{"duration_h_used": util[DURATION_COL]}),
        "iea_btm_GWh_est": btm_gwh.assign(**{"duration_h_used": btm[DURATION_COL]}),
        "iea_total_GW": total_gw,
        "iea_total_GWh_est": total_gwh,
        "iea_global_summary": summary,
        "iea_text_crosscheck": text_crosscheck(util_h, btm_h).set_index("item"),
        "eia860_us_ownership": eia_ownership().set_index("status"),
        "gesdb_capacity": gesdb["capacity"].set_index("status_group"),
        "gesdb_ownership": gesdb["ownership"].set_index("field"),
        "gesdb_leadtime": gesdb["leadtime"].set_index("metric"),
        "msea_financing_deals": msea_deals().set_index("project"),
    }
    with pd.ExcelWriter(OUT_FILE, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.round(3).to_excel(writer, sheet_name=name)
            ws = writer.sheets[name]
            ws.freeze_panes = "B2"
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:40])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 70)
    print(f"wrote {OUT_FILE} ({len(sheets)} sheets)")


if __name__ == "__main__":
    main()
