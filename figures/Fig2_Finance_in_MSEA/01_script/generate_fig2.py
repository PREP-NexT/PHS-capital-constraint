#!/usr/bin/env python3
"""Fig. 2 (Fig. 1 of the renumbered paper, 2026-12-23): PHS in mainland Southeast Asia (MSEA) — large potential,
little built, public capital the limit.

Since 2026-12-23 (PANEL_B = "none", user): two panels, a = map (left column), b = fund curve (former panel c,
right column, B_AXES); the schematic is dropped. The three-panel description below applies to PANEL_B =
"schematic" / "investment".
Panels (layout 2026-11-17; text 7-8 pt, letters 9 pt):
  a  PHS candidate sites in MSEA (closed-loop: ANU AAA-A non-overlapping pairs; open-loop: Hunt sites after cost screening; protected areas removed) coloured by capital cost, existing PHS (GEM; Bac Ai under construction) in grey,
     inset (no x axis): existing PHS energy (1,531 MW x 6 h, estimated) vs greenfield potential.
  b  general PHS plant schematic (closed or open loop).
  c  2050 PHS capacity vs the public-capital constraint summed over the modeled years (v3 runs since 2026-12-23:
     CONSTRAINED = 100 % of the 2015-2024 IRENA public energy investment, budget-share runs 10/50/150/200 %, and
     UNCONSTRAINED). y = GWh when every result file is readable, else GW from v3_results.summary() (C_Y = "auto").
  Optional (PANEL_B = "investment"): panel b = IRENA public investment 2015-2024 and the v3 constraint built from
  it; the run always also writes it as a stand-alone panel fig2_public_investment_v3.{pdf,png}.
  Data: prepare_fig2_v3_data.py -> 00_data/processed/*_v3.csv (and prepare_fig2_data.py for the map layers).
  The former panel b (public investment projection) is Supplementary Fig. ../../FigS2_Public_Capital/.

Run prepare_fig2_data.py first. Usage (from 01_script/): python3 generate_fig2.py
Output: ../02_runs/<YYYYMMDD_HHMMSS>/ (fig2.{pdf,png}, fig2_data.xlsx, fig2_caption.md, provenance/),
then copied to ../03_uptodate/ (always the latest run).
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
DATA = FIG / "00_data" / "processed"
OUT = FIG / "02_runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
MM = 1 / 25.4
W, H = 183.0, 115.0                                        # figure size, mm

PHS, BESS, INK, GREY = "#0072B2", "#DC2626", "#333333", "#777777"   # as Fig. 1
PHS_LIGHT, PHS_PALE, NEUTRAL = "#56B4E9", "#A9D3F0", "#D9D9D9"
PHS_SENS, PHS_SENS_TXT = "#C8C8C8", "#A6A6A6"   # panel c sensitivity dots / labels: light grey (secondary)
CONSTRAINED_COL = "#3B3B3B"                     # CONSTRAINED scenario colour, as Figs 3-4
GRID = dict(lw=0.3, color="#DDDDDD")                                   # as Fig. 1
FS_LABEL, FS_TICK, FS_NOTE, FS_SMALL, FS_LETTER = 8, 7, 7, 7, 9         # pt; user 2026-11-17: text 7-8, letters 9
MAP = dict(lon=(92.0, 110.0), lat=(5.0, 29.0))
# Colour roles (P). Defaults = the published figure; colour variants override some keys (see VARIANTS).
P = dict(land="#D9D9D9", border="#555555", river="#4682B4", country_text="#2B2B2B",
         capex=["#D4EEFF", "#5B9BD5", "#1A4080"], site_key="#5B9BD5",
         inset_exist=PHS, inset_pot=PHS,
         gen_fill=NEUTRAL, phs_fill=PHS_PALE, phs_label=PHS,
         proj_line=INK, proj_label=INK, hist_line=INK,
         c_xlabel=INK, sens_dot=PHS_SENS, sens_txt=PHS_SENS_TXT, base_dot=CONSTRAINED_COL, base_label=CONSTRAINED_COL,
         unc_edge="#D4A017", unc_label="#B8860B", unc_value="#B8860B", c_band=None)   # golden UNCONSTRAINED
VARIANTS = {
    "V0_current": {},
    "V1_orange_capital": dict(proj_line="#E69F00", proj_label="#B47A00", c_xlabel="#B47A00",
                              base_label="#B47A00", sens_txt="#C98A00"),
    "V2_warm_navy": dict(land="#ECE6DA", border="#8C8475", country_text="#4A4236", gen_fill="#E4DED3",
                         inset_exist="#0B3C5D", base_dot="#0B3C5D", unc_edge="#0B3C5D"),
    "V3_recommended": dict(land="#ECE6DA", border="#8C8475", country_text="#4A4236", gen_fill="#E4DED3",
                           inset_exist="#0B3C5D", base_dot="#0B3C5D", unc_edge="#0B3C5D",
                           proj_line="#E69F00", proj_label="#B47A00", c_xlabel="#B47A00",
                           base_label="#B47A00", sens_txt="#C98A00", c_band="#FFF4E0",
                           capex=["#0B3C5D", "#3A8DCC", "#CFE6F6"]),
    "V4_green_capital": dict(land="#ECE6DA", border="#8C8475", country_text="#4A4236", gen_fill="#E4DED3",
                             inset_exist="#0B3C5D", base_dot="#0B3C5D", unc_edge="#0B3C5D",
                             proj_line="#009E73", proj_label="#00785A", c_xlabel="#00785A",
                             base_label="#00785A", sens_txt="#2E9A7E", c_band="#E8F6F1"),
    "V5_cheap_dark_map": dict(capex=["#0B3C5D", "#3A8DCC", "#CFE6F6"], land="#EFEFEF", border="#7A7A7A"),
}
HALO = [pe.withStroke(linewidth=1.6, foreground="white")]
# ---- relief and mountain-range labels for panel a (2026-11-28, user: option B as a set of variants)
RELIEF: dict | None = None               # set below: grey by height (user 2026-11-29)
SHOW_RANGES = False                      # ten range names (2026-11-29), dropped by the user for the systems
SHOW_SYSTEMS = True                      # GMBA level-4 mountain systems: dashed light-grey outline + 5 pt label
SYSTEM_EDGE, SYSTEM_FS = "#A6A6A6", 5
SYSTEM_DASH = (0, (3, 2))
N_RANGES, RANGE_FS = 10, 4               # user 2026-11-29: top ten, 4 pt, may wrap, no text overlap
DEM = FIG / "00_data" / "raw" / "relief" / "msea_dem_noaa_ncei.tif"
RELIEF_STYLES = {   # mode: grey = hillshade on the grey land; elev = grey darkening with height + hillshade;
                    # tint = faint green-tan hypsometric tint + hillshade. lo/hi: shade factor range.
    "R0_labels_only": None,
    "R1_grey_soft": dict(mode="grey", lo=0.86, hi=1.06, ve=6),
    "R2_grey_strong": dict(mode="grey", lo=0.72, hi=1.10, ve=10),
    "R3_grey_by_height": dict(mode="elev", lo=0.82, hi=1.06, ve=6),
    "R4_hypsometric_tint": dict(mode="tint", lo=0.84, hi=1.06, ve=6),
}
RELIEF = RELIEF_STYLES["R3_grey_by_height"]           # published (user 2026-11-29)
# (superseded 2026-11-29 by range_labels(): top ten by candidate energy, placed automatically)
# anchors placed by hand inside each range (checked against GMBA v2 outlines clipped to the five countries);
# (lon, lat, rotation in degrees, label)
RANGES = [(94.05, 19.9, 78, "Arakan Mountains"), (98.75, 21.25, 0, "Shan Hills"),
          (101.05, 19.75, 72, "Luang Prabang Range"), (107.35, 14.3, -68, "Annamite Range"),
          (98.95, 11.7, -80, "Tenasserim Hills")]
RANGE_COL = "#4D4D4D"
XS = 1.0                                 # panel c x-unit scale (1 = billion USD)
XB, XGAP, X_UNC = 10.0, 0.9 * XS, 12.6 * XS     # panel c: x break after 10 bn USD; UNCONSTRAINED past it
XCOL = "public_capital_cap_bnUSD"         # panel c x: CONSTRAINED constraint summed over the modeled years 2030-2050
                                         # (sum of finance_data.xlsx F40:H44 = model input) x multiplier (user 2026-12-12)
YB, YGAP = (3500.0, 5000.0), 400.0       # panel c (paper runs): y break between 3,500 and 5,000 GWh
PANEL_B = "none"                         # "none" (2026-12-23, user: schematic dropped; Fig. 1 of the renumbered paper
                                         # = a map + b fund curve), "schematic" or "investment" (v3 public-capital basis)
C_Y = "auto"                             # panel c y: "GW", "GWh" or "auto" (GWh once every budget-share nc is readable)
XB3, X_UNC3 = 115.0, 132.0               # panel c (v3): x break after 115 bn USD; UNCONSTRAINED past it
SHARE_LABEL = {10: "10%", 50: "50%", 150: "150%", 200: "200%"}
B_AXES = (110.0, 17.0, 64.0, 84.0)       # PANEL_B = "none": panel b axes x, y, w, h [mm]
B_HEAD_X = 96.0                          # PANEL_B = "none": x of the panel-b letter [mm]

mpl.rcParams.update({                            # identical to Fig1_Paradox/01_script/generate_fig1.py
    "font.family": "Myriad Pro", "axes.labelweight": "bold",
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": FS_LABEL,
    "axes.labelsize": FS_LABEL, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_TICK, "axes.titlesize": FS_LABEL,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3,
    "ytick.major.size": 3, "legend.frameon": False, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK, "hatch.linewidth": 0.6,
})
mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Myriad Pro",
                     "mathtext.bf": "Myriad Pro:bold"})


def axes_mm(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
    """Axes placed in mm from the figure's bottom-left corner."""
    return fig.add_axes([x / W, y / H, w / W, h / H])


def letter(fig: plt.Figure, x: float, y: float, s: str) -> None:
    fig.text(x / W, y / H, s, fontsize=FS_LETTER, fontweight="bold", va="top", ha="left")


# ---------------------------------------------------------------- panel a
def relief_rgba(msea: gpd.GeoDataFrame, style: dict) -> tuple[np.ndarray, list[float]]:
    """Hillshaded DEM inside the five countries (transparent elsewhere) as an RGBA image and its extent."""
    import rasterio
    from rasterio import features
    from matplotlib.colors import LightSource, to_rgb
    with rasterio.open(DEM) as src:
        dem = src.read(1).astype(float)
        tr, (h, w) = src.transform, src.shape
        b = src.bounds
    inside = features.geometry_mask(msea.to_crs(4326).geometry, out_shape=(h, w), transform=tr, invert=True)
    z = np.clip(dem, 0, None)
    dy = abs(tr.e) * 111_000
    dx = tr.a * 111_000 * np.cos(np.deg2rad(17.0))
    hs = LightSource(azdeg=315, altdeg=45).hillshade(z, vert_exag=style["ve"], dx=dx, dy=dy)  # 0..1
    fac = style["lo"] + (style["hi"] - style["lo"]) * hs
    base = np.array(to_rgb(P["land"]))
    if style["mode"] == "grey":
        rgb = base[None, None, :] * np.ones_like(z)[..., None]
    elif style["mode"] == "elev":                          # lighter lowlands, darker mountains
        t = np.clip(z / 2500.0, 0, 1)[..., None]
        rgb = (1 - t) * np.array(to_rgb("#E6E6E6")) + t * np.array(to_rgb("#A8A8A8"))
    else:                                                  # faint hypsometric tint
        cm = LinearSegmentedColormap.from_list("hyps", ["#E3EBDD", "#E9E4D2", "#D9CDB4", "#C9BBA0"])
        rgb = cm(np.clip(z / 2500.0, 0, 1))[..., :3]
    rgb = np.clip(rgb * fac[..., None], 0, 1)
    rgba = np.dstack([rgb, inside.astype(float)])
    return rgba, [b.left, b.right, b.bottom, b.top]


def _wrap(name: str) -> str:
    """Two lines for long names, split at the space nearest the middle."""
    if len(name) <= 12 or " " not in name:
        return name
    sp = [i for i, ch in enumerate(name) if ch == " "]
    k = min(sp, key=lambda i: abs(i - len(name) / 2))
    return name[:k] + "\n" + name[k + 1:]


def range_labels(fig: plt.Figure, ax: plt.Axes) -> pd.DataFrame:
    """Italic labels for the N_RANGES GMBA ranges with the most candidate energy."""
    g = gpd.read_file(DATA / "mountain_ranges.gpkg", layer="ranges").sort_values("rank_energy").head(N_RANGES)
    return place_labels(fig, ax, g, RANGE_FS, RANGE_COL)


def place_labels(fig: plt.Figure, ax: plt.Axes, g: gpd.GeoDataFrame, fs: float, col: str) -> pd.DataFrame:
    """Each label at the first point inside its polygon (representative point, then a grid ordered by distance
    from it) where it overlaps no other text, key or inset and stays inside the map; one line, then wrapped."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    taken = [t.get_window_extent(r) for t in fig.findobj(mpl.text.Text)
             if t.get_text().strip() and t.get_visible() and t.figure is fig]
    taken += [a.get_tightbbox(r) for a in ax.child_axes]                 # inset bars, colour bar
    ax_box = ax.get_window_extent(r)
    halo = [pe.withStroke(linewidth=1.0, foreground="white")]
    rows = []
    for row in g.itertuples():
        geom = row.geometry
        rp = geom.representative_point()
        x0, y0, x1, y1 = geom.bounds
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1e-9, 0.12), np.arange(y0, y1 + 1e-9, 0.12))
        import shapely
        ok = shapely.contains_xy(geom, xs.ravel(), ys.ravel())
        pts = [(rp.x, rp.y)] + sorted(zip(xs.ravel()[ok], ys.ravel()[ok]),
                                      key=lambda q: (q[0] - rp.x) ** 2 + (q[1] - rp.y) ** 2)
        placed = None
        for text in (row.label, _wrap(row.label)):
            for x, y in pts:
                t = ax.text(x, y, text, fontsize=fs, fontstyle="italic", color=col, ha="center",
                            va="center", zorder=6, linespacing=1.0, path_effects=halo)
                bb = t.get_window_extent(r).expanded(1.06, 1.15)
                inside = ax_box.x0 <= bb.x0 and bb.x1 <= ax_box.x1 and ax_box.y0 <= bb.y0 and bb.y1 <= ax_box.y1
                if inside and not any(bb.overlaps(o) for o in taken):
                    placed = (x, y, text)
                    taken.append(bb)
                    break
                t.remove()
            if placed:
                break
        if placed is None:
            print(f"range label not placed: {row.label}")
        rows.append(dict(rank=row.rank_energy, range=row.label, gmba_id=row.GMBA_V2_ID, sites=row.sites,
                         energy_GWh=row.energy_GWh, label_lon=placed[0] if placed else np.nan,
                         label_lat=placed[1] if placed else np.nan))
    return pd.DataFrame(rows)


def system_labels(fig: plt.Figure, ax: plt.Axes) -> pd.DataFrame:
    """5 pt italic labels for the GMBA level-4 mountain systems, placed like range_labels (no text overlap)."""
    sy = gpd.read_file(DATA / "mountain_ranges.gpkg", layer="systems_display").to_crs(4326)
    sy = sy.assign(label=sy["system"].str.replace(" (SE Asia)", "", regex=False), rank_energy=range(1, len(sy) + 1),
                   GMBA_V2_ID=np.nan)                    # largest system first
    return place_labels(fig, ax, sy, SYSTEM_FS, "#6E6E6E")


def panel_map(ax: plt.Axes) -> pd.DataFrame:
    countries = gpd.read_file(DATA / "map_layers.gpkg", layer="countries")
    rivers = gpd.read_file(DATA / "map_layers.gpkg", layer="rivers")
    msea = countries[countries["msea"]]                     # MSEA only: no sea, other land or outside rivers
    cmap = LinearSegmentedColormap.from_list("capex", P["capex"])
    msea.plot(ax=ax, color=P["land"], edgecolor=P["border"], linewidth=0.35, zorder=2)
    if RELIEF:
        img, ext = relief_rgba(msea, RELIEF)
        ax.imshow(img, extent=ext, origin="upper", interpolation="bilinear", zorder=2.5, rasterized=True)
    gpd.clip(rivers, msea.union_all() if hasattr(msea, "union_all") else msea.unary_union).plot(
        ax=ax, color=P["river"], linewidth=0.35, alpha=0.7, zorder=3)
    if SHOW_SYSTEMS:                     # inner edges only: parts on the coast/outer border are left to the borders
        sy = gpd.read_file(DATA / "mountain_ranges.gpkg", layer="systems_display").to_crs(4326)
        outline = msea.to_crs(4326).union_all().boundary.buffer(0.03)
        edges = gpd.GeoSeries(sy.boundary.difference(outline), crs=4326)
        edges.plot(ax=ax, color=SYSTEM_EDGE, linewidth=0.5, linestyle=SYSTEM_DASH, zorder=4.5)

    s = pd.read_csv(DATA / "phs_sites.csv").sort_values("capex_kUSD_per_MWh", ascending=False)
    vmin, vmax = s["capex_kUSD_per_MWh"].quantile([0.01, 0.99])   # USD/kWh; 1st-99th percentile, linear
    norm = Normalize(vmin=vmin, vmax=vmax)
    ax.scatter(s["longitude"], s["latitude"], c=s["capex_kUSD_per_MWh"], cmap=cmap, norm=norm,
               s=2.5, linewidths=0, zorder=4, rasterized=True)          # cheapest sites drawn last (on top)
    msea.plot(ax=ax, facecolor="none", edgecolor=P["border"], linewidth=0.35, zorder=5)   # borders over sites

    ax.set_xlim(*MAP["lon"]); ax.set_ylim(*MAP["lat"])
    ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(MAP["lat"]))))
    ax.set_axis_off()
    for name, (x, y) in {"Myanmar": (96.0, 22.6), "Laos": (102.9, 19.95), "Thailand": (101.0, 15.95),
                         "Cambodia": (104.9, 12.9), "Vietnam": (106.4, 16.6)}.items():
        ax.text(x, y, name, fontsize=FS_TICK, fontweight="bold", color=P["country_text"], ha="center", va="center",
                zorder=6, path_effects=HALO)

    # keys in the bottom-left corner (Andaman Sea), no card
    kw = dict(transform=ax.transAxes, zorder=8, color=INK, path_effects=HALO)
    ax.scatter([0.035], [0.290], s=7, color=P["site_key"], edgecolors="none", transform=ax.transAxes, zorder=8,
               clip_on=False)
    ax.text(0.055, 0.290, "Potential PHS sites", fontsize=FS_SMALL, fontweight="bold", va="center", **kw)
    ax.text(0.14, 0.094, "Capital cost\n[USD/kWh]", fontsize=FS_SMALL, ha="center", va="bottom",
            multialignment="center", linespacing=1.1, **kw)       # 1.4 mm above the colour bar
    cax = ax.inset_axes([0.02, 0.065, 0.24, 0.017], zorder=8)
    cb = plt.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.4)
    cb.set_ticks([50, 150, 250])
    cb.ax.tick_params(labelsize=FS_SMALL, length=1.5, width=0.4, pad=1)
    # existing PHS (operating; Bac Ai under construction), GEM Global Hydropower Tracker (as Fig. 5)
    ex = pd.read_csv(FIG / "00_data" / "raw" / "projects" / "existing_phs_gem.csv")
    ax.scatter(ex["longitude"], ex["latitude"], s=16, color="#8C8C8C", edgecolors="white", linewidths=0.5, zorder=9)
    pos = {"Bhumibol": (99.35, 17.45, "left"), "Lam Ta Khong": (101.9, 14.9, "left"),
           "Srinagarind": (98.75, 14.1, "right"), "Bac Ai": (109.15, 11.9, "left")}
    for r in ex.itertuples():
        x, y, ha = pos.get(r.name, (r.longitude + 0.3, r.latitude, "left"))
        name = f"{r.name}\n(under\nconstruction)" if r.status == "construction" else f"{r.name}\n(operational)"   # 3 lines: stays off the gutter
        ax.text(x, y, name, fontsize=FS_SMALL, ha=ha, va="center", color="#4D4D4D", zorder=9, linespacing=1.0,
                path_effects=HALO)
    ax.scatter([0.035], [0.330], s=10, color="#8C8C8C", edgecolors="white", linewidths=0.5, transform=ax.transAxes,
               zorder=8, clip_on=False)
    ax.text(0.055, 0.330, "Existing PHS", fontsize=FS_SMALL, fontweight="bold", va="center", **kw)
    if SHOW_SYSTEMS:                                         # boundary keys (user 2026-11-29)
        for yk, col, ls, lw, lab in ((0.250, SYSTEM_EDGE, SYSTEM_DASH, 0.8, "Mountain system"),
                                     (0.210, P["border"], "-", 0.6, "Country border")):
            ax.plot([0.018, 0.052], [yk, yk], color=col, ls=ls, lw=lw, transform=ax.transAxes, zorder=8,
                    clip_on=False)
            ax.text(0.055, yk, lab, fontsize=FS_SMALL, fontweight="bold", va="center", **kw)
    return s.drop(columns=["cheapest10"])


def inset_potential(ax_map: plt.Axes) -> pd.DataFrame:
    """Greenfield potential (closed- + open-loop, blue, top) vs existing PHS (estimated, grey, bottom): horizontal
    bars on a log axis in GWh drawn at the top. Placed north of Laos/Vietnam, east of northern Myanmar."""
    ax = ax_map.inset_axes([0.60, 0.80, 0.28, 0.075], zorder=8)
    d = pd.read_csv(DATA / "phs_potential.csv")
    exv3 = pd.read_csv(DATA / "existing_phs_v3.csv")           # model fleet from 2030, incl. Bac Ai (v3)
    ex = exv3["energy_GWh"].sum()
    d = pd.concat([d[d["bar"] != "Existing"],
                   pd.DataFrame([dict(bar="Existing", loop="model fleet from 2030 (6 h, incl. Bac Ai)", GWh=ex)])])
    pot = d.loc[d["bar"] == "Potential", "GWh"].sum()          # closed- + open-loop
    x0, h = 1.0, 0.62                                           # log axis starts at 1 GWh
    ax.barh(0, pot - x0, left=x0, height=h, color=P["inset_pot"], lw=0)
    ax.barh(1, ex - x0, left=x0, height=h, color="#8C8C8C", lw=0)            # grey as the existing-PHS dots
    e = int(np.floor(np.log10(pot)))
    ax.text(pot * 1.5, 0, rf"$\mathbf{{{pot / 10 ** e:.1f}\times10^{{{e}}}}}$", va="center", ha="left",
            fontsize=FS_SMALL, color=INK, clip_on=False)      # at the bar end, no background fill; GWh (axis unit)
    ax.text(ex * 1.5, 1, f"{ex:.0f} ({exv3['capacity'].sum() / 1e3:.1f} GW × 6 h)", va="center", ha="left", fontsize=FS_SMALL, color=INK)
    ax.set_xscale("log"); ax.set_xlim(x0, 3e6); ax.set_ylim(1.6, -0.6)
    ax.minorticks_off()
    ax.xaxis.tick_top()
    ax.set_xticks([1, 1e2, 1e4, 1e6], ["1", "$10^2$", "$10^4$", "$10^6$"])
    ax.set_yticks([0, 1], ["Potential", "Existing"])
    ax.tick_params(axis="x", labelsize=FS_SMALL, length=2, width=0.5, pad=1)
    ax.tick_params(axis="y", labelsize=FS_SMALL, length=0, pad=2)
    for sp, on in (("top", True), ("left", False), ("bottom", False), ("right", False)):
        ax.spines[sp].set_visible(on)
    ax.spines["top"].set_linewidth(0.5)
    ax.set_title("PHS energy capacity [GWh]", fontsize=FS_SMALL, fontweight="bold", loc="center", pad=7, color=INK)
    ax.patch.set_alpha(0)
    return d


# ---------------------------------------------------------------- panel b: PHS illustration
ILLUSTRATION = FIG / "00_data" / "raw" / "phs_sites" / "PHS illustration.png"
TITLE_BOX = (0, 0, 610, 95)           # x0, y0, x1, y1 [px] of the title pill drawn into the original image (removed, user 2026-12-02)
FAINT_ALPHA = 40                      # near-transparent remnants of erased text are cleared


def load_illustration() -> np.ndarray:
    """PHS illustration (user) without its own title and with a clean transparent margin, cropped to its content."""
    from PIL import Image
    rgba = np.array(Image.open(ILLUSTRATION).convert("RGBA"))
    x0, y0, x1, y1 = TITLE_BOX
    rgba[y0:y1, x0:x1, 3] = 0
    rgba[rgba[..., 3] < FAINT_ALPHA, 3] = 0
    rows, cols = np.where(rgba[..., 3] > 0)
    return rgba[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def panel_schematic(ax: plt.Axes) -> None:
    """Place the illustration in the panel, centred, as large as the panel allows."""
    img = load_illustration()
    ax.axis("off")
    ax.imshow(img, interpolation="lanczos", aspect="equal", zorder=1)


# ---------------------------------------------------------------- panel b
def panel_investment(ax: plt.Axes) -> pd.DataFrame:
    h = pd.read_csv(DATA / "public_investment_history.csv")
    h = h[h["year"] >= 2019].groupby("year", as_index=False)["bnusd_2025"].sum()
    pr = pd.read_csv(DATA / "public_investment_projection.csv")
    yrs, sg, tot = pr["year"], pr["storage_grid_bnusd_2025"], pr["total_bnusd_2025"]
    avg5 = h["bnusd_2025"].mean()
    ax.fill_between(yrs, 0, tot - sg, color=P["gen_fill"], lw=0, zorder=2)          # generation & end use (86.5%)
    ax.fill_between(yrs, tot - sg, tot, color=P["phs_fill"], lw=0, zorder=2)     # storage & grid (13.5%) on top
    ax.plot(yrs, tot, color=P["proj_line"], lw=1.0, zorder=4)                          # projection, solid
    ax.plot(h["year"], h["bnusd_2025"], color=P["hist_line"], lw=1.0, marker="o", ms=2.6, mfc=P["hist_line"], mec="white",
            mew=0.4, zorder=5)
    ax.plot([2019, 2024], [avg5, avg5], color=INK, lw=0.7, ls=(0, (3, 1.5)), zorder=4)
    ax.text(2022.4, avg5 + 0.04, "5-year\naverage", fontsize=FS_SMALL, ha="center", va="bottom", color=INK,
            linespacing=1.05)
    peak = h.loc[h["bnusd_2025"].idxmax()]
    ax.annotate("Historical", (peak["year"], peak["bnusd_2025"]), xytext=(peak["year"] + 1.6, 1.22),
                fontsize=FS_SMALL, fontweight="bold", ha="center", va="bottom", color=INK,
                arrowprops=dict(arrowstyle="-|>", lw=0.5, color=INK, shrinkA=1, shrinkB=2.5, mutation_scale=5))
    a, b = int(np.searchsorted(yrs, 2030)), int(np.searchsorted(yrs, 2044))
    ang = np.degrees(np.arctan2(tot.iloc[b] - tot.iloc[a], yrs.iloc[b] - yrs.iloc[a]))
    ax.text(2036.5, float(np.interp(2036.5, yrs, tot)) + 0.06,
            "$\\mathbf{CONSTRAINED}$ $\\mathbf{scenario}$\nPublic capital constraint\nincreases with GDP projection (SSP2)",
            fontsize=FS_SMALL, ha="center", va="bottom", color=P["proj_label"], rotation=ang, rotation_mode="anchor",
            transform_rotates_text=True, linespacing=1.1)
    xs = 2041.0                                              # PHS and generation labels share this x
    ax.text(xs, float(np.interp(xs, yrs, tot - sg / 2)), "PHS", fontsize=FS_SMALL, fontweight="bold",
            ha="center", va="center", color=P["phs_label"], rotation=ang, rotation_mode="anchor",
            transform_rotates_text=True)
    ax.text(xs, float(np.interp(xs, yrs, tot - sg)) / 2, "Power generation, end use, etc.", fontsize=FS_SMALL,
            ha="center", va="center", color=INK)
    ax.set_xlim(2018.4, 2050); ax.set_ylim(0, 2.0)          # room for the whole 2019 dot
    ax.set_xticks([2019, 2023, 2030, 2040, 2050]); ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xlabel("Year")
    ax.set_ylabel("Public capital investment in\nregional power sector [billion USD]")
    out = pr.merge(h.rename(columns={"bnusd_2025": "irena_hist_bnusd_2025"}), on="year", how="outer")
    out["avg_2019_2023_bnusd_2025"] = avg5
    return out


# ---------------------------------------------------------------- panel c
def fx(x: np.ndarray | float) -> np.ndarray:
    return np.asarray(x, dtype=float)


def fy(y: np.ndarray | float) -> np.ndarray:
    """Data -> plotted y with a break between YB[0] and YB[1]."""
    y = np.asarray(y, dtype=float)
    return np.where(y <= YB[0], y, YB[0] + YGAP + (y - YB[1]))


def break_marks(ax: plt.Axes) -> None:
    """Hide the spine across each gap and draw a pair of slanted ticks at its ends."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    ux = lambda v: (v - x0) / (x1 - x0)
    uy = lambda v: (v - y0) / (y1 - y0)
    d = 0.012
    a, b = ux(XB + 0.2 * XS), ux(XB + XGAP - 0.2 * XS)
    ax.plot([a, b], [0, 0], transform=ax.transAxes, color="white", lw=2.2, clip_on=False, zorder=10)
    for xb in (a, b):
        ax.plot([xb - d, xb + d], [-1.8 * d, 1.8 * d], transform=ax.transAxes, color=INK, lw=0.7,
                clip_on=False, zorder=11)
    a, b = uy(YB[0] + 80), uy(YB[0] + YGAP - 80)
    ax.plot([0, 0], [a, b], transform=ax.transAxes, color="white", lw=2.2, clip_on=False, zorder=10)
    for yb in (a, b):
        ax.plot([-1.6 * d, 1.6 * d], [yb - d, yb + d], transform=ax.transAxes, color=INK, lw=0.7,
                clip_on=False, zorder=11)


def model_caps_musd() -> tuple[float, float]:
    """CONSTRAINED public capital limits [million USD] (finance_data.xlsx, IEA_IRENA_public_inv F40:H44, the model's
    public_debt_upper_bound_zone): total of the three model periods, and the 2050 period alone. The limit applies to
    the upfront public share of the investment cost of new capacity (neither annualized nor discounted) in each
    model year (v3 code, checked 2026-12-23)."""
    import openpyxl
    ws = openpyxl.load_workbook(DATA / "finance_data.xlsx", data_only=True)["IEA_IRENA_public_inv"]
    total = sum(ws.cell(row=r, column=c).value for r in range(40, 45) for c in range(6, 9)) / 1e6
    return total, sum(ws.cell(row=r, column=8).value for r in range(40, 45)) / 1e6


def panel_fund(ax: plt.Axes) -> pd.DataFrame:
    f = pd.read_csv(DATA / "fund_curve.csv")
    total, _ = model_caps_musd()                         # check: the 1x value equals the summed model input
    assert abs(f.loc[f["level"] == "mid", XCOL].iloc[0] * 1e3 - total) < 1e-6, (total, f[XCOL])
    lim = f[f["level"].isin(["0.5", "mid", "1.5", "high", "2.5"])]          # 75/125/175/225% dropped
    unc = f[f["scenario"] == "UNCONSTRAINED"].iloc[0]
    sens = lim[lim["level"] != "mid"]
    ax.scatter(fx(sens[XCOL]), fy(sens["phs_energy_GWh"]), s=12, color=P["sens_dot"],
               edgecolors="white", linewidths=0.4, zorder=4)
    mult = {"0.5": "0.5×", "1.5": "1.5×", "high": "2×", "2.5": "2.5×"}
    DOT_R_PT = (12 ** 0.5 + 0.4) / 2              # dot radius incl. white edge [pt]; -0.8 pt below = glyph side bearing of "1"
    labels = {}
    for _, r in sens.iterrows():          # 0.5x left of its dot; 1.5x-2.5x right of their dots
        x, y = float(fx(r[XCOL])), float(fy(r["phs_energy_GWh"]))
        left = r["level"] == "0.5"
        labels[r["level"]] = ax.text(x - 0.22 * XS if left else x + 0.22 * XS, y, mult[r["level"]], fontsize=FS_SMALL,
                                     ha="right" if left else "left", va="center", color=P["sens_txt"])
    # one explanatory note below, centred on an arrow that points up to the '2.5x' label (replaces the legend)
    ax.set_xlim(0, X_UNC + 1.6 * XS); ax.set_ylim(0, float(fy(6000)))         # fix limits before measuring the label
    bb = labels["2.5"].get_window_extent(renderer=ax.figure.canvas.get_renderer())
    (lx0, ly0), (lx1, _) = ax.transData.inverted().transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    ax_ = (lx0 + lx1) / 2
    ty = 220.0                                                    # bottom of the note (clear of the x-axis break)
    ax.text(ax_, ty, "Public capital constraint\nrelative to the\nCONSTRAINED scenario", fontsize=FS_SMALL,
            ha="center", va="bottom", color=P["sens_txt"], linespacing=1.0)
    ax.annotate("", xy=(ax_, ly0 - 40), xytext=(ax_, ty + 900),
                arrowprops=dict(arrowstyle="-|>", lw=0.5, color=P["sens_txt"], mutation_scale=5,
                                shrinkA=0, shrinkB=0))

    base = lim[lim["level"] == "mid"].iloc[0]
    bx, by = float(fx(base[XCOL])), float(fy(base["phs_energy_GWh"]))
    # same outer width as the diamond: sqrt(22) pt + 0.9 pt outline -> circle diameter 5.6 pt (s = 31)
    ax.scatter(bx, by, s=31, color=P["base_dot"], edgecolors="none", zorder=5)    # 2x the other dots
    ax.text(bx, by + 280, "CONSTRAINED\nscenario", fontsize=FS_SMALL, fontweight="bold", color=P["base_label"],
            ha="center", va="bottom", linespacing=1.05)                 # over the dot, as UNCONSTRAINED
    ax.text(bx, by - 230, f"{base['phs_energy_GWh']:,.0f} GWh", fontsize=FS_SMALL, ha="center", va="top",
            color=P["base_label"])

    uy = float(fy(unc["phs_energy_GWh"]))
    ax.scatter(X_UNC, uy, s=22, marker="D", color=P["unc_edge"], edgecolors=P["unc_edge"], linewidths=0.9, zorder=4)
    ax.text(X_UNC, uy + 170, "UNCONSTRAINED\nscenario", fontsize=FS_SMALL, fontweight="bold", ha="center", va="bottom",
            color=P["unc_label"], linespacing=1.05)
    ax.text(X_UNC, uy - 230, f"{unc['phs_energy_GWh']:,.0f} GWh", fontsize=FS_SMALL, ha="center", va="top",
            color=P["unc_value"])

    ax.set_xlim(0, X_UNC + 1.6 * XS); ax.set_ylim(0, float(fy(6000)))
    ax.set_xticks([0, 2, 4, 6, 8, 10, X_UNC], ["0", "2", "4", "6", "8", "10", "Unconstrained"])
    yt = [0, 1000, 2000, 3000, 5000, 6000]
    ax.set_yticks(fy(yt), [f"{v:,}" for v in yt])          # thousands commas (user 2026-11-18)
    ax.grid(axis="y", **GRID); ax.set_axisbelow(True)
    ax.set_xlabel("Public capital constraint for PHS over 2030–2050 [billion USD]", color=P["c_xlabel"])  # user 2026-12-12
    if P["c_band"]:                                        # range of capital the region can plausibly mobilise
        lo, hi = lim[XCOL].min(), lim[XCOL].max()
        ax.axvspan(lo - 0.4 * XS, hi + 0.4 * XS, color=P["c_band"], zorder=0, lw=0)
    ax.set_ylabel("PHS energy capacity\nin 2050 [GWh]")
    break_marks(ax)
    return f


# ---------------------------------------------------------------- panel c (v3, 2026-12-23)
def c_y_mode(f: pd.DataFrame) -> str:
    if C_Y != "auto":
        return C_Y
    return "GWh" if f["phs_energy_GWh"].notna().all() else "GW"


def panel_fund_v3(ax: plt.Axes, two_line_xlabel: bool = False) -> pd.DataFrame:
    """2050 PHS capacity vs the constraint summed over the modeled years [bn USD]; budget-share runs + UNCONSTRAINED."""
    f = pd.read_csv(DATA / "fund_curve_v3.csv")
    mode = c_y_mode(f)
    ycol, unit, top = ("phs_energy_GWh", "GWh", 6000.0) if mode == "GWh" else ("phs_power_GW", "GW", 130.0)
    lim = f[f["share_pct"].notna()].sort_values("share_pct")
    unc = f[f["scenario"] == "UNCONSTRAINED"].iloc[0]
    base = lim[lim["share_pct"] == 100].iloc[0]
    sens = lim[lim["share_pct"] != 100]
    dy = 0.045 * top
    ax.scatter(sens["constraint_sum_bnUSD"], sens[ycol], s=12, color=P["sens_dot"], edgecolors="white",
               linewidths=0.4, zorder=4)
    for _, r in sens.iterrows():
        ax.text(r["constraint_sum_bnUSD"] + 2.5, r[ycol], SHARE_LABEL[int(r["share_pct"])], fontsize=FS_SMALL,
                ha="left", va="center", color=P["sens_txt"])
    ax.text(0.03, 0.97, "Labels: public capital constraint\nrelative to the CONSTRAINED scenario", fontsize=FS_SMALL,
            ha="left", va="top", color=P["sens_txt"], linespacing=1.0, transform=ax.transAxes)
    ax.scatter(base["constraint_sum_bnUSD"], base[ycol], s=31, color=P["base_dot"], edgecolors="none", zorder=5)
    ax.text(base["constraint_sum_bnUSD"] - 3, base[ycol] + 1.2 * dy, "CONSTRAINED\nscenario", fontsize=FS_SMALL,
            fontweight="bold", color=P["base_label"], ha="center", va="bottom", linespacing=1.05)
    ax.text(base["constraint_sum_bnUSD"] + 3, base[ycol] - 0.6 * dy, f"{base[ycol]:,.0f} {unit}", fontsize=FS_SMALL,
            ha="left", va="top", color=P["base_label"])
    ax.scatter(X_UNC3, unc[ycol], s=22, marker="D", color=P["unc_edge"], edgecolors=P["unc_edge"], linewidths=0.9,
               zorder=4)
    ax.text(X_UNC3, unc[ycol] + 0.7 * dy, "UNCONSTRAINED\nscenario", fontsize=FS_SMALL, fontweight="bold",
            ha="center", va="bottom", color=P["unc_label"], linespacing=1.05)
    ax.text(X_UNC3, unc[ycol] - 0.7 * dy, f"{unc[ycol]:,.0f} {unit}", fontsize=FS_SMALL, ha="center", va="top",
            color=P["unc_value"])
    ax.set_xlim(0, X_UNC3 + 12)
    ax.set_ylim(0, top * 1.12)
    ax.set_xticks([0, 25, 50, 75, 100, X_UNC3], ["0", "25", "50", "75", "100", "Unconstrained"])
    ax.grid(axis="y", **GRID)
    ax.set_axisbelow(True)
    sep = "\n" if two_line_xlabel else " "
    ax.set_xlabel(f"Public capital constraint for PHS{sep}over 2030–2050 [billion USD]", color=P["c_xlabel"])
    ax.set_ylabel(f"PHS {'energy' if unit == 'GWh' else 'power'} capacity\nin 2050 [{unit}]")
    (x0, x1) = ax.get_xlim()
    a, b = (XB3 + 1.5 - x0) / (x1 - x0), (XB3 + 6.5 - x0) / (x1 - x0)
    ax.plot([a, b], [0, 0], transform=ax.transAxes, color="white", lw=2.2, clip_on=False, zorder=10)
    for xb in (a, b):
        ax.plot([xb - 0.012, xb + 0.012], [-0.022, 0.022], transform=ax.transAxes, color=INK, lw=0.7,
                clip_on=False, zorder=11)
    return f.assign(c_y_unit=unit)


# ---------------------------------------------------------------- panel b alternative (v3 public-capital basis)
def panel_investment_v3(ax: plt.Axes) -> pd.DataFrame:
    """IRENA public investment 2015-2024 (all technologies) and the yearly public capital that the v3 constraint
    assumes (100 % of the 2015-2024 mean, grown with GDP); modeled-year constraints = sums of the shaded periods."""
    h = pd.read_csv(DATA / "public_investment_v3_history.csv").groupby("year", as_index=False)["bnusd_2025"].sum()
    pr = pd.read_csv(DATA / "public_investment_v3_projection.csv").groupby("year", as_index=False)["bnusd_2025"].sum()
    cons = pd.read_csv(DATA / "public_capital_constraint_v3.csv", index_col=0).sum(axis=1)
    mean = h["bnusd_2025"].mean()
    shade = {2030: (2025.5, 2030.5), 2040: (2030.5, 2040.5), 2050: (2040.5, 2050.5)}
    for k, (y, (a, b)) in enumerate(shade.items()):
        xx = np.linspace(a, b, 50)
        ax.fill_between(xx, 0, np.interp(xx, pr.year, pr.bnusd_2025), color=P["phs_fill"] if k % 2 == 0 else "#C7E1F3",
                        lw=0, zorder=1)
        ax.text((a + b) / 2, 0.12, f"{y}\n{cons.loc[y]:.1f}", ha="center", va="bottom", fontsize=FS_SMALL,
                fontweight="bold", color=PHS, linespacing=1.0, zorder=3)
    ax.bar(h.year, h.bnusd_2025, width=0.7, color="#8C8C8C", lw=0, zorder=3)
    ax.plot([2014.6, 2024.4], [mean, mean], color=INK, lw=0.8, ls=(0, (3, 1.5)), zorder=4)
    ax.text(2017.6, 4.3, "IRENA public investment", fontsize=FS_SMALL, ha="left", va="center", color=INK)
    ax.text(2019.3, mean + 0.1, f"Mean {mean:.2f}", fontsize=FS_SMALL, ha="center", va="bottom", color=INK)
    ax.plot(pr.year, pr.bnusd_2025, color=INK, lw=1.0, zorder=4)
    ax.text(2038, 3.1, "Mean grown with GDP (SSP2)", fontsize=FS_SMALL, ha="center", va="bottom", color=INK)
    ax.text(2038, 1.25, "Constraint of each modeled year\n= sum over its period", fontsize=FS_SMALL,
            ha="center", va="bottom", color=PHS, linespacing=1.0)
    ax.set_xlim(2014.3, 2050.7)
    ax.set_ylim(0, 4.6)
    ax.set_xticks([2015, 2020, 2025, 2030, 2040, 2050])
    ax.set_xlabel("Year")
    ax.set_ylabel("Public investment in energy,\nfive countries [billion USD]")
    ax.grid(axis="y", **GRID)
    ax.set_axisbelow(True)
    out = pr.rename(columns={"bnusd_2025": "projection_bnUSD"}).merge(
        h.rename(columns={"bnusd_2025": "irena_bnUSD"}), on="year", how="outer")
    out["irena_mean_2015_2024_bnUSD"] = mean
    return out


def investment_standalone() -> None:
    fig = plt.figure(figsize=(90 * MM, 62 * MM))
    ax = fig.add_axes([17 / 90, 11 / 62, 70 / 90, 43 / 62])
    panel_investment_v3(ax)
    fig.text(2 / 90, 58.0 / 62, "Public investment and the public capital constraint [billion USD]", fontsize=FS_LABEL,
             fontweight="bold", va="baseline")
    save_pub(fig, "fig2_public_investment_v3")


# ---------------------------------------------------------------- output
def save_pub(fig: plt.Figure, stem: str) -> None:
    for ext, kw in (("pdf", {"dpi": 600}), ("png", {"dpi": 300})):
        fig.savefig(OUT / f"{stem}.{ext}", transparent=False, facecolor="white", **kw)
    plt.close(fig)


def write_outputs(sheets: dict[str, pd.DataFrame]) -> None:
    with pd.ExcelWriter(OUT / "fig2_data.xlsx") as xw:                    # journal Source Data file
        for name, d in sheets.items():
            d.to_excel(xw, sheet_name=name[:31], index=False)
    prov = OUT / "provenance"
    prov.mkdir()
    for f in (HERE / "prepare_fig2_data.py", HERE / "prepare_fig2_v3_data.py", HERE / "generate_fig2.py", FIG / "METHODOLOGY_uptodate.md",
              FIG / "fig2_caption.md"):
        if f.exists():
            shutil.copy2(f, prov / f.name)
    if (FIG / "fig2_caption.md").exists():
        shutil.copy2(FIG / "fig2_caption.md", OUT / "fig2_caption.md")
    lines = [f"run: {OUT.name}"] + [f"processed: {p.name} md5 {hashlib.md5(p.read_bytes()).hexdigest()}"
                                    for p in sorted(DATA.iterdir()) if p.is_file()]
    lines.append(f"python {sys.version.split()[0]}, matplotlib {mpl.__version__}, pandas {pd.__version__}, "
                 f"geopandas {gpd.__version__}")
    (prov / "run.log").write_text("\n".join(lines) + "\n")


def sync_uptodate() -> None:
    """03_uptodate always mirrors the latest run."""
    dst = FIG / "03_uptodate"
    dst.mkdir(exist_ok=True)
    for f in dst.iterdir():
        if f.is_file() and f.name != "UPTODATE.md":
            f.unlink()
    files = sorted(p for p in OUT.iterdir() if p.is_file())
    for f in files:
        shutil.copy2(f, dst / f.name)
    (dst / "UPTODATE.md").write_text(
        f"# Up-to-date Fig. 2 outputs\n\n- **Run:** `02_runs/{OUT.name}` (copied automatically by "
        f"generate_fig2.py).\n- **Files:** " + ", ".join(f"`{f.name}`" for f in files) + ".\n"
        "- Every run replaces these files; earlier versions stay in 02_runs/.\n")


def build_figure() -> tuple[plt.Figure, dict[str, pd.DataFrame]]:
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax_a = axes_mm(fig, 4, 6, 80, 104)                    # left column: a (full height)
    sites = panel_map(ax_a)
    pot = inset_potential(ax_a)
    ranges = range_labels(fig, ax_a) if SHOW_RANGES else None
    if SHOW_SYSTEMS:
        ranges = system_labels(fig, ax_a)
    inv = None
    if PANEL_B == "none":                                 # two panels: a map, b fund curve over the right column
        ax_c = axes_mm(fig, *B_AXES)
        headings = ((2, 114, "a", "Pumped hydro storage (PHS) potential"),
                    (B_HEAD_X, 114, "b", "Least-cost energy expansion modeling"))
    else:                                                 # three panels: b over c in the right column
        ax_s = axes_mm(fig, 98, 57.5, 83, 53)
        ax_c = axes_mm(fig, 112, 11, 64, 36)
        if PANEL_B == "investment":
            ax_s.set_position([112 / W, 66 / H, 66 / W, 40 / H])
            inv = panel_investment_v3(ax_s)
        else:
            panel_schematic(ax_s)
        title_b = "Public investment and the constraint" if PANEL_B == "investment" else "PHS plant schematic"
        headings = ((2, 114, "a", "Pumped hydro storage (PHS) potential"), (96, 114, "b", title_b),
                    (96, 54.5, "c", "Least-cost energy expansion modeling"))
    fund = panel_fund_v3(ax_c, two_line_xlabel=PANEL_B == "none")
    for x, y, k, title in headings:
        base = (y - 2.8) / H                       # common baseline for letter and title
        fig.text(x / W, base, k, fontsize=FS_LETTER, fontweight="bold", va="baseline", ha="left")
        fig.text((x + 4.5) / W, base, title, fontsize=FS_LABEL, fontweight="bold", va="baseline", ha="left")
    fund_key = "b_fund_curve_v3" if PANEL_B == "none" else "c_fund_curve_v3"
    inv_key = "public_investment_v3" if PANEL_B == "none" else "b_public_investment_v3"
    return fig, {"a_sites": sites, "a_inset_potential": pot,
                 "a_existing_phs": pd.read_csv(FIG / "00_data" / "raw" / "projects" / "existing_phs_gem.csv"),
                 "a_existing_phs_v3": pd.read_csv(DATA / "existing_phs_v3.csv"),
                 fund_key: fund, inv_key: inv if inv is not None else
                 panel_investment_v3(plt.figure().add_subplot()),
                 **({"a_mountain_ranges": ranges} if ranges is not None else {})}


def main() -> None:
    OUT.mkdir(parents=True)
    fig, sheets = build_figure()
    save_pub(fig, "fig2")
    plt.close("all")
    investment_standalone()
    write_outputs(sheets)
    sync_uptodate()
    print(f"wrote {OUT}; 03_uptodate synced")


def colour_variants() -> None:
    """Render every palette in VARIANTS to 02_runs/<ts>_colour_variants/ (03_uptodate is not touched)."""
    global OUT
    OUT = OUT.with_name(OUT.name + "_colour_variants")
    OUT.mkdir(parents=True)
    default = dict(P)
    lines = ["# Fig. 2 colour variants", "", "Rendered by `generate_fig2.py --variants`; 03_uptodate unchanged.", ""]
    for name, over in VARIANTS.items():
        P.clear(); P.update(default); P.update(over)
        fig, _ = build_figure()
        save_pub(fig, name)
        lines.append(f"- `{name}`: " + (", ".join(f"{k}={v}" for k, v in over.items()) or "published colours"))
    P.clear(); P.update(default)
    (OUT / "VARIANTS.md").write_text("\n".join(lines) + "\n")
    prov = OUT / "provenance"; prov.mkdir()
    shutil.copy2(HERE / "generate_fig2.py", prov / "generate_fig2.py")
    print(f"wrote {len(VARIANTS)} variants to {OUT}")


def relief_variants() -> None:
    """Render panel-a relief/mountain variants to 02_runs/<ts>_relief_variants/ (03_uptodate is not touched)."""
    global OUT, RELIEF, SHOW_RANGES
    OUT = OUT.with_name(OUT.name + "_relief_variants")
    OUT.mkdir(parents=True)
    lines = ["# Fig. 2a relief variants (2026-11-28)", "",
             "Rendered by `generate_fig2.py --relief`; 03_uptodate unchanged. All variants show the five "
             "biggest mountain ranges (italic labels).", ""]
    for name, style in RELIEF_STYLES.items():
        RELIEF, SHOW_RANGES = style, True
        fig, _ = build_figure()
        save_pub(fig, name)
        plt.close(fig)
        lines.append(f"- `{name}`: " + (", ".join(f"{k}={v}" for k, v in style.items()) if style else
                                         "flat grey land, labels only"))
    RELIEF, SHOW_RANGES = None, False
    (OUT / "VARIANTS.md").write_text("\n".join(lines) + "\n")
    prov = OUT / "provenance"; prov.mkdir()
    shutil.copy2(HERE / "generate_fig2.py", prov / "generate_fig2.py")
    print(f"wrote {len(RELIEF_STYLES)} relief variants to {OUT}")


if __name__ == "__main__":
    if "--relief" in sys.argv:
        relief_variants()
    else:
        colour_variants() if "--variants" in sys.argv else main()
