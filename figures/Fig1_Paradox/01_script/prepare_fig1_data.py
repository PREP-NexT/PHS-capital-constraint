#!/usr/bin/env python3
"""Build Fig. 1 source data from published reports (no model outputs).

Panel a — LCOS ($/kWh) of PSH vs Li-ion LFP by duration, 100 MW systems, 2021 and 2030
          values, digitized from PNNL-33283 (2022) Figures 6.3 and 6.5 (marker centroids by
          colour; y calibrated on the chart gridlines; reading precision about ±$0.005/kWh).
          Plus Lazard LCOS v11.0 (2026) unsubsidized ranges for 100 MW 2-h and 4-h BESS
          (printed values, page 21). Plus PNNL-34458 (2023) Fig. 15 conventional PSH LCOS range
          (bar edges read from the PDF vector paths).
Panel a, right — LCOS at zero charging cost: NREL ATB 2025 (2025/2035/2050; computed by
          process_atb_storage_lcos.py, which must run first) and ETC (2025) Exhibit 1.32 (2035,
          printed ranges, real 2024 USD -> 2025 USD with CPI-U).
Panel b — annual additions 2020–2025 (IEA batteries; GEM pumped storage), and cumulative
          installed capacity: IEA (2024) Fig. 2.1 storage bars (2023, STEPS 2030, NZE 2030),
          digitized by segment colour, with the printed NZE totals used as a check.
Inputs:  ../00_data/raw/ (hard links to storage/1_data/energy_storage_dataset).
Outputs: ../00_data/processed/fig1_source_data.xlsx (one sheet per panel element).
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
DATA = FIG / "00_data" / "raw"
PROCESSED = FIG / "00_data" / "processed"
PNNL = DATA / "PNNL-33283_2022_Grid_Energy_Storage_Cost_Performance.pdf"
IEA = DATA / "IEA_2024_Batteries_and_Secure_Energy_Transitions.pdf"
IEA_ADD = DATA / "Battery_additions_IEA_2020_2025.xlsx"
GEM = DATA / "Global-Hydropower-Tracker-March-2026.xlsx"
PNNL_PSH = DATA / "PNNL_Pumped_Storage_Hydropower.pdf"   # PNNL-34458 (2023)
ATB_LCOS = PROCESSED / "nrel_atb2025_storage_lcos" / "atb2025_storage_lcos.xlsx"   # run process_atb_storage_lcos.py first
CPI_2021, CPI_2024, CPI_2025 = 270.970, 313.689, 321.943   # BLS CPI-U (CUUR0000SA0), annual averages

DURATIONS = [2, 4, 6, 8, 10, 24, 100]
REGIONS = ["China", "United States", "Europe", "Australia", "Middle East", "Rest of world"]


# ── Panel a: PNNL LCOS digitization ────────────────────────────────────────────
def _pnnl_chart(page: int, tmp: Path) -> np.ndarray:
    subprocess.run(["pdfimages", "-f", str(page), "-l", str(page), "-png", str(PNNL),
                    str(tmp / f"p{page}")], check=True)
    return np.array(Image.open(next(tmp.glob(f"p{page}-*.png"))).convert("RGB")).astype(int)


def _gridlines(im: np.ndarray) -> list[float]:
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    W = im.shape[1]
    grey = (abs(r - g) < 6) & (abs(g - b) < 6) & (r > 215) & (r < 245)
    rows = np.where(grey[:, int(W * 0.15):int(W * 0.75)].mean(1) > 0.5)[0]
    groups: list[list[int]] = []
    for y in rows:
        (groups[-1].append(y) if groups and y - groups[-1][-1] <= 1 else groups.append([y]))
    return [float(np.mean(gr)) for gr in groups]


def digitize_pnnl(page: int, top_value: float, year: int, tmp: Path) -> pd.DataFrame:
    im = _pnnl_chart(page, tmp)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    gl = _gridlines(im)                      # top gridline = top_value, bottom = $0.10
    step = (gl[-1] - gl[0]) / (len(gl) - 1)
    to_val = lambda y: top_value - (y - gl[0]) / step * 0.10
    masks = {"PSH": (b > 140) & (b < 200) & (r < 120) & (g > 95) & (g < 145) & (b - r > 50),
             "Li-ion LFP": (r > 215) & (g > 100) & (g < 160) & (b < 90)}
    rows = []
    for tech, m in masks.items():
        lab, n = ndimage.label(ndimage.binary_dilation(m, iterations=1))
        idx = range(1, n + 1)
        for (y, x), s in zip(ndimage.center_of_mass(m, lab, idx), ndimage.sum(m, lab, idx)):
            if s > 8 and 100 < x < 1040 and gl[0] - 5 < y < gl[-1] + 60:
                rows.append((tech, x, y))
    pts = pd.DataFrame(rows, columns=["tech", "x", "y"])
    # 14 columns: 100 MW (2..100 h) then 1,000 MW; columns are equally spaced
    lfp_x = np.sort(pts.loc[pts.tech == "Li-ion LFP", "x"].values)
    centers = np.linspace(lfp_x.min(), lfp_x.max(), 14)
    pts["col"] = [int(np.argmin(abs(centers - x))) for x in pts.x]
    agg = pts.groupby(["tech", "col"]).y.mean().reset_index()   # hollow diamonds may split
    agg["power_MW"] = np.where(agg.col < 7, 100, 1000)
    agg["duration_h"] = [DURATIONS[c % 7] for c in agg.col]
    agg["lcos_usd_per_kWh"] = agg.y.map(to_val).round(3)
    agg["year"] = year
    agg["source"] = f"PNNL-33283 (2022), Fig. 6.{3 if year == 2021 else 5}, digitized"
    return agg.drop(columns=["col", "y"])


def lazard_rows() -> pd.DataFrame:
    # Lazard LCOE+ (June 2026), LCOS v11.0, p.21, unsubsidized utility-scale standalone, $/MWh
    return pd.DataFrame([
        ("Li-ion (Lazard, US)", 2, 215, 414), ("Li-ion (Lazard, US)", 4, 210, 292)],
        columns=["tech", "duration_h", "lcos_low_usd_per_MWh", "lcos_high_usd_per_MWh"]).assign(
        year=2026, source="Lazard LCOS v11.0 (2026), p.21, unsubsidized")


def pnnl2023_psh_rows() -> pd.DataFrame:
    """PNNL-34458 (DeSomber et al., 2023) Fig. 15 (PDF p.36): LCOS ranges ($/MWh) for conventional and
    emerging PSH. Read from the PDF's vector paths: bar edges mapped linearly from the plot frame
    (x = 0..900 $/MWh); tick-label centres agree within about 1 $/MWh."""
    import fitz  # PyMuPDF
    page = fitz.open(PNNL_PSH)[35]
    frame = next(d["rect"] for d in page.get_drawings()
                 if d.get("color") and abs(d["color"][0] - 0.44) < 0.02 and d["rect"].width > 200 and d["rect"].height > 150)
    to_val = lambda x: (x - frame.x0) / frame.width * 900
    bars = sorted((it[1] for d in page.get_drawings() if d.get("fill") and abs(d["fill"][0] - 0.94) < 0.01
                   for it in d["items"] if it[0] == "re"), key=lambda r: r.y0)
    names = ["Hybrid modular closed-loop scalable PSH", "Shell Hydro Battery small-scale PSH", "Pressurized vessel PSH",
             "Geomechanical PSH", "PSH with submersible pump-turbines and motor-generators", "Conventional PSH"]
    assert len(bars) == len(names), "unexpected number of bars in PNNL-34458 Fig. 15"
    return pd.DataFrame({"tech": names, "lcos_low_usd_per_MWh": [round(to_val(r.x0)) for r in bars],
                         "lcos_high_usd_per_MWh": [round(to_val(r.x1)) for r in bars]}).assign(
        source="PNNL-34458 (2023) Fig. 15, p.22 (PDF p.36); data from Koritarov et al. 2022 and Viswanathan et al. 2022; "
               "read from PDF vector paths")


def atb_rows() -> pd.DataFrame:
    """ATB 2025 LCOS at zero charging cost (2025 USD/MWh), from process_atb_storage_lcos.py output.

    All three ATB cost cases are kept. Per case: Li-ion has one value per duration; PSH has
    min/median/max over national resource classes. Plotted range = lowest to highest value across
    all cases (and classes); central marker = Moderate (PSH: Moderate median).
    """
    d = pd.read_excel(ATB_LCOS, "detail_2025_2035_2050")
    cases = ("Advanced", "Moderate", "Conservative")
    sel = [("Li-ion 4 h", 4, lambda y: (y.group == "Li-ion battery") & (y.duration_h == 4)),
           ("Li-ion 10 h", 10, lambda y: (y.group == "Li-ion battery") & (y.duration_h == 10)),
           ("PSH 10 h, two new reservoirs", 10, lambda y: y.group == "PSH, two new reservoirs"),
           ("PSH 10 h, one new reservoir", 10, lambda y: y.group == "PSH, one new reservoir")]
    rows = []
    for yr in (2025, 2035, 2050):
        y = d[d.cost_year == yr]
        for lab, h, f in sel:
            g = y[f(y)]
            row = {"year": yr, "tech": lab, "duration_h": h, "n_classes": g.TechDetail.nunique()}
            for c in cases:
                v = g[g.CostCase == c].lcos
                row |= {f"{c}_min": v.min(), f"{c}_median": v.median(), f"{c}_max": v.max()}
            row |= {"lcos_low_usd2025_per_MWh": g.lcos.min(),
                    "lcos_central_usd2025_per_MWh": row["Moderate_median"],
                    "lcos_high_usd2025_per_MWh": g.lcos.max()}
            rows.append(row)
    return pd.DataFrame(rows).round(1).assign(
        range_definition="low/high = min/max across Advanced, Moderate and Conservative cases (and PSH classes); "
                         "central = Moderate (PSH: Moderate median over classes)",
        charging_price_usd_per_MWh=0,
        source="NREL ATB 2025 v1 inputs; LCOS computed in process_atb_storage_lcos.py")


def etc_rows() -> pd.DataFrame:
    """ETC (2025) Power Systems Transformation, Exhibit 1.32 (p.61): cost of delivered electricity in 2035
    at an electricity input cost of 0 USD/MWh (printed bar ends). The report states costs in real 2024 USD
    (e.g. p.78); converted to 2025 USD with CPI-U."""
    printed = [("Li-ion 4 h", 4, 30, 65, "Short/hourly duration (up to 8 h); modelled as a 4-h system (p.59)"),
               ("Li-ion 10 h", 10, 50, 95, "Medium-long duration (8–50 h); modelled as a 10-h system (p.59)"),
               ("PHS 10 h", 10, 85, 150, "Medium-long duration (8–50 h); modelled as a 10-h system (p.59)")]
    df = pd.DataFrame(printed, columns=["tech", "duration_h", "lcos_low_usd2024_per_MWh",
                                        "lcos_high_usd2024_per_MWh", "category"])
    for b in ("low", "high"):
        df[f"lcos_{b}_usd2025_per_MWh"] = (df[f"lcos_{b}_usd2024_per_MWh"] * CPI_2025 / CPI_2024).round(1)
    return df.assign(year=2035, charging_price_usd_per_MWh=0,
                     source="ETC (2025) Power Systems Transformation, Exhibit 1.32, p.61 (printed values)")


# ── Panel b: additions and IEA projections ─────────────────────────────────────
def lcos_float_rows(pnnl: pd.DataFrame) -> pd.DataFrame:
    """One row per floating bar in Fig. 1a (2025 USD/MWh): tech group -> source -> year -> variant.

    PNNL 2022/2023 values are taken as 2021 USD (PNNL's cost year; the report states no dollar year)
    and converted with CPI-U 2025/2021. Lazard (June 2026) is used as published. ATB and ETC are
    already in 2025 USD. PNNL ranges merge the 100 MW and 1,000 MW systems (labels carry no MW).
    """
    f21 = CPI_2025 / CPI_2021
    rows = []
    def add(group, source, year, variant, lo, hi, mid, basis, dollars):
        rows.append(dict(tech_group=group, source=source, year=year, variant=variant, lcos_low=lo,
                         lcos_central=mid, lcos_high=hi, charging=basis, dollar_basis=dollars))
    inc, zero = "included", "zero"
    pn = pnnl.assign(v=pnnl.lcos_usd_per_kWh * 1000 * f21)
    for yr in (2021, 2030):
        v = pn[(pn.tech == "PSH") & (pn.year == yr) & (pn.duration_h == 10)].v
        add("PHS", "PNNL 2022", str(yr), "10 h", v.min(), v.max(), None, inc, "2021 USD x CPI")
    conv = pnnl2023_psh_rows().set_index("tech").loc["Conventional PSH"]
    add("PHS", "PNNL 2023", "2021", "Conventional, 10 h", conv.lcos_low_usd_per_MWh * f21,
        conv.lcos_high_usd_per_MWh * f21, None, inc, "2021 USD x CPI")
    atb = atb_rows()
    for yr in (2025, 2035, 2050):
        for t, lab in (("PSH 10 h, two new reservoirs", "10 h, two new reservoirs"),
                       ("PSH 10 h, one new reservoir", "10 h, one new reservoir")):
            r = atb[(atb.year == yr) & (atb.tech == t)].iloc[0]
            add("PHS", "NREL ATB 2025", str(yr), lab, r.lcos_low_usd2025_per_MWh, r.lcos_high_usd2025_per_MWh,
                r.lcos_central_usd2025_per_MWh, zero, "2023 USD x CPI")
    etc = etc_rows().set_index("tech")
    add("PHS", "ETC 2025", "2035", "10 h", etc.loc["PHS 10 h", "lcos_low_usd2025_per_MWh"],
        etc.loc["PHS 10 h", "lcos_high_usd2025_per_MWh"], None, zero, "2024 USD x CPI")
    for yr in (2021, 2030):
        for h in (4, 10):
            v = pn[(pn.tech == "Li-ion LFP") & (pn.year == yr) & (pn.duration_h == h)].v
            add("BESS", "PNNL 2022", str(yr), f"Li-ion LFP {h} h", v.min(), v.max(), None, inc, "2021 USD x CPI")
    for (h, lo, hi, avg) in ((2, 215, 414, 315), (4, 210, 292, 251)):     # Lazard p.21 ranges, p.38 averages
        add("BESS", "Lazard 2026", "2026", f"Li-ion {h} h", lo, hi, avg, inc, "as published (2026)")
    for yr in (2025, 2035, 2050):
        for h in (4, 10):
            r = atb[(atb.year == yr) & (atb.tech == f"Li-ion {h} h")].iloc[0]
            add("BESS", "NREL ATB 2025", str(yr), f"Li-ion {h} h", r.lcos_low_usd2025_per_MWh,
                r.lcos_high_usd2025_per_MWh, r.lcos_central_usd2025_per_MWh, zero, "2023 USD x CPI")
    for h in (4, 10):
        r = etc.loc[f"Li-ion {h} h"]
        add("BESS", "ETC 2025", "2035", f"Li-ion {h} h", r.lcos_low_usd2025_per_MWh, r.lcos_high_usd2025_per_MWh,
            None, zero, "2024 USD x CPI")
    return pd.DataFrame(rows).round({"lcos_low": 1, "lcos_central": 1, "lcos_high": 1})


def lcos_merged_rows(fl: pd.DataFrame) -> pd.DataFrame:
    """Fig. 1a bars: one per technology x source x year (2025 USD/MWh). Durations (Li-ion 2-10 h)
    and ATB PHS reservoir configurations (one or two new reservoirs) are merged into one range."""
    fl = fl.assign(dur=fl.variant.str.extract(r"(\d+) h", expand=False).astype(float))
    out = (fl.groupby(["tech_group", "source", "year"], sort=False)
             .agg(lcos_low=("lcos_low", "min"), lcos_high=("lcos_high", "max"),
                  dur_min=("dur", "min"), dur_max=("dur", "max"),
                  merged_variants=("variant", lambda v: "; ".join(v)), charging=("charging", "first"),
                  dollar_basis=("dollar_basis", "first")).reset_index())
    out["durations_h"] = [f"{a:.0f}" if a == b else f"{a:.0f}–{b:.0f}" for a, b in zip(out.dur_min, out.dur_max)]
    return out.drop(columns=["dur_min", "dur_max"])


# Printed PNNL-33283 values take precedence over chart digitization where the report states them.
PNNL_PRINTED = [  # (tech, power_MW, duration_h, year, USD/kWh, where printed)
    ("PSH", 1000, 10, 2021, 0.11, "PNNL-33283 PDF pp. 9, 150, 159: 'PSH ($0.11/kWh)' at 1,000 MW, 10 h"),
]


def apply_pnnl_printed(lcos: pd.DataFrame) -> pd.DataFrame:
    out = lcos.assign(value_basis="digitized from chart")
    for tech, mw, h, yr, val, note in PNNL_PRINTED:
        m = (out.tech == tech) & (out.power_MW == mw) & (out.duration_h == h) & (out.year == yr)
        out.loc[m, "lcos_usd_per_kWh"] = val
        out.loc[m, "value_basis"] = f"printed: {note}"
    return out


# IHA World Hydropower Outlook: pumped storage stock and additions as published in each edition.
IHA_PHS = pd.DataFrame([
    (2023, 179.0, 6.5, "IHA 2024 World Hydropower Outlook",
     "https://www.hydropower.org/publications/2024-world-hydropower-outlook"),
    (2024, 189.0, 8.4, "IHA 2025 World Hydropower Outlook",
     "https://www.hydropower.org/publications/2025-world-hydropower-outlook"),
    (2025, 201.0, 11.7, "IHA 2026 World Hydropower Outlook",
     "https://www.hydropower.org/news/year-of-the-water-battery-global-pumped-storage-capacity-surpasses-200-gw"),
], columns=["year", "stock_reported_GW", "added_GW", "source", "url"])


def waterfall_rows(iea_fig: pd.DataFrame, bess_add: pd.DataFrame) -> pd.DataFrame:
    """Values plotted in Fig. 1b (GW). PHS: IHA 2023 stock + IHA 2024 and 2025 additions; 2030 = IEA NZE
    (Fig. 2.1, digitized). BESS: IEA 2023 stock (printed) + IEA 2024 and 2025 additions; 2030 = IEA NZE (printed).
    The PHS end-2025 value is the running total (199.1 GW); IHA reports 201 GW after restating earlier years."""
    iha = IHA_PHS.set_index("year")
    b = bess_add.sum(axis=1)
    series = {
        "PHS": (iha.loc[2023, "stock_reported_GW"], iha.loc[2024, "added_GW"], iha.loc[2025, "added_GW"],
                float(iea_fig.loc["NZE 2030", "Pumped hydro"]),
                ("IHA 2024", "IHA 2025", "IHA 2026", "IEA 2024 NZE, Fig. 2.1 digitized")),
        "BESS": (86.0, float(b[2024]), float(b[2025]), 1200.0,
                 ("IEA 2024 p.86 printed", "IEA 2026 commentary", "IEA 2026 commentary", "IEA 2024 NZE, printed")),
    }
    rows = []
    for tech, (s23, a24, a25, s30, src) in series.items():
        s25 = s23 + a24 + a25
        rows += [(tech, "2023", "stock", 0.0, s23, src[0]),
                 (tech, "2024 addition", "step", s23, a24, src[1]),
                 (tech, "2025 addition", "step", s23 + a24, a25, src[2]),
                 (tech, "2025", "stock", 0.0, s25, "running total"),
                 (tech, "2026–2030 addition (IEA NZE scenario)", "scen_step", s25, s30 - s25, "2030 minus 2025"),
                 (tech, "2030 (IEA NZE scenario)", "scen_stock", 0.0, s30, src[3])]
    return pd.DataFrame(rows, columns=["tech", "row", "kind", "base_GW", "value_GW", "source"]).round(
        {"base_GW": 2, "value_GW": 2})


def additions() -> tuple[pd.DataFrame, pd.DataFrame]:
    years = list(range(2020, 2026))
    bess = pd.read_excel(IEA_ADD, "iea_total_GW").set_index("year").reindex(index=years, columns=REGIONS).fillna(0)
    d = pd.read_excel(GEM, "Data")
    phs = d[d["Technology Type"].str.contains("pumped storage", na=False)
            & (d.Status == "operating") & d["Start Year"].isin(years)].copy()
    def reg(r):
        c = r["Country/Area 1"]
        if c in ("China", "United States", "Australia"): return c
        if r["Region 1"] == "Europe": return "Europe"
        if r["Subregion 1"] == "Western Asia": return "Middle East"
        return "Rest of world"
    phs["region"] = phs.apply(reg, axis=1)
    phs_gw = (phs.pivot_table(index="Start Year", columns="region", values="Capacity (MW)", aggfunc="sum") / 1e3)
    return phs_gw.reindex(index=years, columns=REGIONS).fillna(0), bess


def digitize_iea_storage(tmp: Path) -> pd.DataFrame:
    """Measure stacked-bar segment heights in IEA (2024) Fig. 2.1 (storage subplot)."""
    subprocess.run(["pdftoppm", "-f", "68", "-l", "68", "-r", "400", "-png", str(IEA), str(tmp / "iea68")],
                   check=True)
    im = np.array(Image.open(next(tmp.glob("iea68*.png"))).convert("RGB")).astype(int)
    H, W, _ = im.shape
    y0, x0 = int(H * 0.33), int(W * 0.53)
    sub = im[y0:int(H * 0.48), x0:int(W * 0.80)]
    r, g, b = sub[..., 0], sub[..., 1], sub[..., 2]
    # gridlines (1600/1200/800/400 GW) and baseline (0 GW): long grey rows
    grey = (abs(r - g) < 12) & (abs(g - b) < 12) & (r < 235) & (r > 60)
    rows = np.where(grey.mean(1) > 0.3)[0]
    grp: list[list[int]] = []
    for y in rows:
        (grp[-1].append(y) if grp and y - grp[-1][-1] <= 2 else grp.append([y]))
    lines = [float(np.mean(v)) for v in grp][-5:]          # 1600, 1200, 800, 400, 0
    gw_vals = np.array([1600, 1200, 800, 400, 0])
    px_per_gw = np.polyfit(gw_vals, lines, 1)[0] * -1
    base = lines[-1]
    colours = {"Utility-scale batteries": (96, 72, 120), "Behind-the-meter batteries": (176, 160, 192),
               "Pumped hydro": (248, 192, 0), "Other storage": (216, 216, 192)}
    near = lambda rgb: (abs(r - rgb[0]) < 22) & (abs(g - rgb[1]) < 22) & (abs(b - rgb[2]) < 22)
    bar_mask = near(colours["Utility-scale batteries"]) | near(colours["Pumped hydro"])
    cols = np.where(bar_mask.sum(0) > 5)[0]
    bars = [c for c in np.split(cols, np.where(np.diff(cols) > 3)[0] + 1) if len(c) > 20]
    out = {}
    for case, c in zip(["2023", "STEPS 2030", "NZE 2030"], bars):
        mid = c[len(c) // 4: 3 * len(c) // 4]
        seg = {k: float(np.median(near(rgb)[: int(base), :][:, mid].sum(0))) / px_per_gw
               for k, rgb in colours.items()}
        out[case] = seg
    df = pd.DataFrame(out).T.round(0)
    df["Total"] = df.sum(axis=1)
    df["source"] = "IEA (2024) Batteries and Secure Energy Transitions, Fig. 2.1, digitized"
    return df




def main() -> None:
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        lcos = apply_pnnl_printed(pd.concat([digitize_pnnl(152, 1.30, 2021, tmp),
                                             digitize_pnnl(155, 1.20, 2030, tmp)]))
        iea = digitize_iea_storage(tmp)
    phs_add, bess_add = additions()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "fig1_source_data.xlsx"
    with pd.ExcelWriter(out) as w:
        lcos.sort_values(["year", "power_MW", "tech", "duration_h"]).to_excel(w, "a_LCOS_PNNL", index=False)
        lazard_rows().to_excel(w, "a_LCOS_Lazard", index=False)
        pnnl2023_psh_rows().to_excel(w, "a_LCOS_PNNL2023_PSH", index=False)
        atb_rows().to_excel(w, "a_LCOS0_ATB2025", index=False)
        etc_rows().to_excel(w, "a_LCOS0_ETC2025", index=False)
        fl = lcos_float_rows(lcos)
        fl.to_excel(w, "a_LCOS_floating_2025USD", index=False)
        lcos_merged_rows(fl).to_excel(w, "a_LCOS_merged_2025USD", index=False)
        waterfall_rows(iea, bess_add).to_excel(w, "b_waterfall_plotted", index=False)   # values drawn in Fig. 1b
        IHA_PHS.to_excel(w, "b_PHS_IHA", index=False)
        phs_add.round(3).to_excel(w, "b_check_PHS_GEM_not_plotted")
        bess_add.round(3).to_excel(w, "b_additions_BESS_IEA")
        iea.to_excel(w, "b_capacity_IEA_Fig2.1")
        pd.DataFrame([
            ("IEA 2024 text p.68", "NZE 2030", "All storage", 1500),
            ("IEA 2024 text p.68", "NZE 2030", "Batteries (utility + BTM)", 1200),
            ("IEA 2024 text p.86 (PDF)", "2023", "Batteries (utility + BTM)", 86),
            ("IEA 2024 text p.86 (PDF), 'over 760'", "STEPS 2030", "Batteries (utility + BTM)", 760),
            ("IEA 2024 text p.86 (PDF)", "NZE 2030", "Batteries (utility + BTM)", 1200),
            ("IHA 2024 World Hydropower Outlook", "2023", "Pumped storage", 179),
            ("IHA 2025 World Hydropower Outlook", "2024 installed", "Pumped storage", 189),
            ("IHA 2026 World Hydropower Outlook", "2025 installed", "Pumped storage", 201),
        ], columns=["source", "case", "technology", "GW"]).to_excel(w, "b_printed_checks", index=False)
    print(lcos[lcos.power_MW == 100].pivot_table(index="duration_h", columns=["year", "tech"],
                                                 values="lcos_usd_per_kWh").to_string())
    print(iea.to_string())
    print(f"saved {out}")


if __name__ == "__main__":
    main()
