"""Shared style, PREP-SHOT loaders and output helpers for the 2026-11-30 Supplementary figures.

Used by the Supplementary figure folders FigS3-FigS15 and FigInternal_Sensitivity. Style follows Figs 3-6 (Myriad Pro, 7-8 pt text, 9 pt
letters, technology and scenario colours of Figs 3 and 5). Each figure script copies this file into its
run's provenance/ folder.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

MM = 1 / 25.4
PHS, BESS, INK, GREY = "#0072B2", "#DC2626", "#333333", "#777777"
SC = {"CONSTRAINED": "#3B3B3B", "UNCONSTRAINED": "#D4A017", "MITIGATION": "#7B3294"}
SC_TXT = {"CONSTRAINED": "#3B3B3B", "UNCONSTRAINED": "#B8860B", "MITIGATION": "#7B3294"}
TECH = {"PHS": PHS, "BESS": BESS, "Solar": "#F0E442", "Wind": "#009E73", "Gas": "#8C5A3C", "Coal": "#4D4D4D",
        "Hydro": "#7FB8D8", "Other": "#BBBBBB"}
NAMES = {"PHS": "PHS", "BESS": "Battery storage", "Solar": "Solar PV", "Wind": "Wind", "Gas": "Gas", "Coal": "Coal",
         "Hydro": "Hydropower", "Other": "Bioenergy & geothermal"}
TECHS = list(NAMES)
PALE = 0.5
COUNTRIES = ["Thailand", "Vietnam", "Myanmar", "Cambodia", "Laos"]       # SI order (user 2026-11-30)
YEARS = (2030, 2040, 2050)
DRY = [11, 12, 1, 2, 3, 4]                                               # dry season; wet season May-Oct
MONTH = pd.date_range("2050-01-01", periods=8760, freq="h").month.values
HOUR = np.tile(np.arange(24), 365)
FS, FS_HEAD, FS_LETTER = 7, 8, 9
GRID = dict(lw=0.3, color="#DDDDDD")
LIB = Path(__file__).resolve()

mpl.rcParams.update({
    "font.family": "Myriad Pro", "axes.labelweight": "bold", "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK, "text.color": INK,
})


def alpha(k: str) -> float:
    """Storage solid, other technologies pale (as Figs 3 and 5)."""
    return 1.0 if k in ("PHS", "BESS") else PALE


# ---------------------------------------------------------------- PREP-SHOT results
V3_DIR = LIB.parents[1] / "data_v3_20261223"            # v3 runs of 2026-12-23 (see its README.md)


def group(tech: str) -> str:
    """Technology -> group of Figs 3-5 (same rule as Fig3_Impact/01_script/prepare_fig3_data.py). Handles the old
    names and the v3 names (hydropower stations Hydro_<id>, OffshoreWind_Fixed / _Floating)."""
    if "Battery" in tech:
        return "BESS"
    if "PSH" in tech or " CL " in tech or " OL " in tech:
        return "PHS"
    if tech.startswith("Hydro_"):
        return "Hydro"
    if tech.startswith("OffshoreWind"):
        return "Wind"
    return {"Hydropower": "Hydro", "SmallHydro": "Hydro", "SolarPV": "Solar", "OnshoreWind": "Wind",
            "OffshoreWind": "Wind", "Bioenergy": "Other", "Geothermal": "Other"}.get(tech, tech)


def duration(tech: str) -> float:
    m = re.match(r"(\d+)-hour", tech)
    return float(m.group(1)) if m else np.nan


def open_run(path: Path) -> xr.Dataset:
    return xr.open_dataset(path)


def v3():
    """The v3 access layer data_v3_20261223/v3_results.py (costs rescaled to 2025 present value)."""
    if str(V3_DIR) not in sys.path:
        sys.path.insert(0, str(V3_DIR))
    import v3_results
    return v3_results


def open_v3(name: str) -> xr.Dataset:
    """v3 result `name` (e.g. 'CONSTRAINED'), costs in 2025 present value."""
    return v3().open_run(name)


def techs(ds: xr.Dataset) -> list[str]:
    return [str(t) for t in ds.tech.values]


def energy_capacity(ds: xr.Dataset, year: int = 2050) -> pd.DataFrame:
    """Installed storage energy capacity [GWh] by zone (rows) and PHS / BESS (columns)."""
    inst = ds.install.sel(year=year).to_pandas()                      # zone x tech, MW
    out = {}
    for g in ("PHS", "BESS"):
        cols = [t for t in inst.columns if group(t) == g]
        out[g] = (inst[cols] * pd.Series({t: duration(t) for t in cols})).sum(axis=1) / 1e3
    return pd.DataFrame(out)


def generation(ds: xr.Dataset, year: int = 2050) -> pd.DataFrame:
    """Annual generation [TWh] by zone x group; storage rows are discharge."""
    g = ds.gen.sel(year=year).sum(["hour", "month"]).to_pandas()        # zone x tech, MWh
    return g.T.groupby([group(t) for t in g.columns]).sum().T.reindex(columns=TECHS, fill_value=0) / 1e6


def net_import(ds: xr.Dataset, year: int = 2050) -> pd.Series:
    """Annual net import [TWh] by zone (imports minus exports, before losses)."""
    e = ds.trans_export.sel(year=year).sum(["hour", "month"]).to_pandas()   # zone1 (from) x zone2 (to), MWh
    return (e.sum(axis=0) - e.sum(axis=1)) / 1e6


def read_wide(path: Path) -> pd.DataFrame:
    """PREP-SHOT year x tech sheet (row 0 = tech, row 1 = 'year')."""
    return pd.read_excel(path, header=0).drop(0).set_index("tech").astype(float)


def cost_by_zone(ds: xr.Dataset, inputs: Path) -> pd.DataFrame:
    """Discounted system cost [bn USD] by zone, technology group and component (capital, fixed O&M, variable
    O&M, fuel, transmission). Fuel (not part of the variable-O&M breakdown) is rebuilt from it as in Fig. 3; new transmission
    lines are split equally between the two zones they connect. Sums to the model's total cost.
    v3 runs (with `cost_fuel_breakdown`; `inputs` unused, may be None): fuel = cost_fuel_breakdown, variable O&M =
    cost_var_breakdown - fuel; the fixed O&M of existing lines (cost_fix - cost_fix_breakdown, not stored by zone)
    is split equally between the two zones of each existing line, weighted by line capacity."""
    v3run = "cost_fuel_breakdown" in ds
    if not v3run:
        fp, vo = read_wide(inputs / "fuel_price.xlsx"), read_wide(inputs / "technology_variable_OM_cost.xlsx")
    rows = []
    line_share = _existing_line_share(ds) if v3run else None
    for z in ds.zone.values:
        var = ds.cost_var_breakdown.sel(zone=z).to_pandas()            # year x tech
        if v3run:
            fuel = ds.cost_fuel_breakdown.sel(zone=z).sum("year").to_pandas()
            var = var - ds.cost_fuel_breakdown.sel(zone=z).to_pandas()
        else:
            fuel = pd.Series(0.0, index=var.columns)
            for t in ("Coal", "Gas", "Bioenergy"):
                fuel[t] = sum(var.loc[y, t] * fp.loc[y, t] / vo.loc[y, t] for y in var.index if vo.loc[y, t])
        parts = {"Capital": ds.cost_newtech_breakdown.sel(zone=z).sum("year").to_pandas(),
                 "Fixed O&M": ds.cost_fix_breakdown.sel(zone=z).sum("year").to_pandas(),
                 "Variable O&M": var.sum(), "Fuel": fuel}
        for k, v in parts.items():
            rows += [dict(zone=str(z), tech=t, group=group(t), component=k, bnUSD=float(v[t]) / 1e9)
                     for t in v.index]
        line = ds.cost_newline_breakdown.sum("year")
        tl = 0.5 * float(line.sel(zone1=z).sum() + line.sel(zone2=z).sum())
        if v3run:
            tl += float(ds.cost_fix - ds.cost_fix_breakdown.sum()) * line_share[str(z)]
        rows.append(dict(zone=str(z), tech="Transmission", group="Transmission", component="Transmission",
                         bnUSD=tl / 1e9))
    d = pd.DataFrame(rows)
    gap = float(ds.cost) / 1e9 - d["bnUSD"].sum()
    assert abs(gap) < 1e-3, f"cost_by_zone does not sum to model cost (gap {gap:.4f} bn USD)"
    return d


def _existing_line_share(ds: xr.Dataset) -> dict[str, float]:
    """Share of each zone in the existing transmission capacity (each line counted half per end), v3 input."""
    t = v3().read_input("CONSTRAINED", "transmission_existing")
    t = t[t.year == t.year.max()] if "year" in t else t
    z1, z2 = [c for c in t.columns if c not in ("year", "unit", "value")][:2]
    share = {str(z): 0.0 for z in ds.zone.values}
    for _, r in t.iterrows():
        for z in (r[z1], r[z2]):
            if z in share:
                share[z] += 0.5 * float(r["value"])
    tot = sum(share.values())
    return {k: v / tot for k, v in share.items()}


def demand_v3(name: str, zone: str, year: int = 2050) -> np.ndarray:
    """Hourly demand of one zone [GW] from the v3 input (8760 values)."""
    d = v3().read_input(name, "demand")
    d = d[(d.zone == zone) & (d.year == year)].sort_values("hour")
    assert len(d) == 8760
    return d["value"].to_numpy(float) / 1e3


def season_masks() -> dict[str, np.ndarray]:
    dry = np.isin(MONTH, DRY)
    return {"Dry season (Nov–Apr)": dry, "Wet season (May–Oct)": ~dry}


def hourly_zone(ds: xr.Dataset, zone: str, year: int = 2050) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Hourly generation and charging [GW] by group for one zone, and its net import [GW]."""
    g = ds.gen.sel(year=year, zone=zone).isel(month=0).to_pandas() / 1e3        # hour x tech
    c = ds.charge.sel(year=year, zone=zone).isel(month=0).to_pandas() / 1e3
    gg = g.T.groupby([group(t) for t in g.columns]).sum().T.reindex(columns=TECHS, fill_value=0)
    cc = c.T.groupby([group(t) for t in c.columns]).sum().T.reindex(columns=["PHS", "BESS"], fill_value=0)
    e = ds.trans_export.sel(year=year).isel(month=0)
    imp = (e.sel(zone2=zone).sum("zone1") - e.sel(zone1=zone).sum("zone2")).values / 1e3
    return gg, cc, imp


def demand_zone(inputs: Path, zone: str, year: int = 2050) -> np.ndarray:
    raw = pd.read_excel(inputs / "demand.xlsx", header=None)
    col = list(raw.iloc[0]).index(zone)
    body = raw.iloc[2:]
    return body[body[0].ffill().astype(int) == year].iloc[:, col].astype(float).values / 1e3      # GW


# ---------------------------------------------------------------- outputs
class Run:
    """One run folder 02_runs/<ts>, provenance and the 03_uptodate mirror."""

    def __init__(self, script: str, stem: str) -> None:
        self.script = Path(script).resolve()
        self.fig = self.script.parents[1]
        self.stem = stem
        self.out = self.fig / "02_runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.out.mkdir(parents=True)

    def save(self, fig: plt.Figure) -> None:
        for ext, kw in (("pdf", {"dpi": 600}), ("png", {"dpi": 300})):
            fig.savefig(self.out / f"{self.stem}.{ext}", facecolor="white", **kw)
        plt.close(fig)

    def finish(self, sheets: dict[str, pd.DataFrame], inputs: list[Path]) -> None:
        if sheets:
            with pd.ExcelWriter(self.out / f"{self.stem}_data.xlsx") as xw:
                for k, v in sheets.items():
                    v.to_excel(xw, sheet_name=k[:31], index=False)
        cap = self.fig / f"{self.stem}_caption.md"
        if cap.exists():
            shutil.copy2(cap, self.out / cap.name)
        prov = self.out / "provenance"
        prov.mkdir()
        shutil.copy2(self.script, prov / self.script.name)
        shutil.copy2(LIB, prov / LIB.name)
        if "si_panels" in sys.modules:
            shutil.copy2(LIB.with_name("si_panels.py"), prov / "si_panels.py")
        md5 = "\n".join(f"  {os.path.relpath(p, self.fig)}  md5 {hashlib.md5(p.read_bytes()).hexdigest()}"
                        for p in inputs)
        (prov / "run.log").write_text(
            f"run: {self.out.name}\ninputs:\n{md5}\npython {sys.version.split()[0]}, matplotlib {mpl.__version__}, "
            f"pandas {pd.__version__}, xarray {xr.__version__}\n")
        dst = self.fig / "03_uptodate"
        dst.mkdir(exist_ok=True)
        for f in dst.iterdir():
            if f.is_file():
                f.unlink()
        files = sorted(p for p in self.out.iterdir() if p.is_file())
        for f in files:
            shutil.copy2(f, dst / f.name)
        (dst / "UPTODATE.md").write_text(f"# Up-to-date {self.stem}\n\n- Run: `02_runs/{self.out.name}`\n- Files: "
                                         + ", ".join(f"`{f.name}`" for f in files) + "\n")
        print(f"wrote {self.out}; 03_uptodate synced")


def letter(fig: plt.Figure, x_mm: float, y_mm: float, h_mm: float, s: str, title: str = "") -> None:
    """Panel letter (9 pt bold) and optional title (8 pt bold) with its baseline at y_mm from the bottom."""
    fig.text(x_mm / (fig.get_figwidth() / MM), y_mm / h_mm, s, fontsize=FS_LETTER, fontweight="bold",
             va="baseline")
    if title:
        fig.text((x_mm + 4) / (fig.get_figwidth() / MM), y_mm / h_mm, title, fontsize=FS_HEAD,
                 fontweight="bold", va="baseline")


def axes_mm(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
    W, H = fig.get_figwidth() / MM, fig.get_figheight() / MM
    return fig.add_axes([x / W, y / H, w / W, h / H])


COMP = {"Capital": "#0072B2", "Fixed O&M": "#56B4E9", "Variable O&M": "#CC79A7", "Fuel": "#E69F00",
        "Transmission": "#999999"}          # Okabe-Ito, as Supplementary Fig. 8


def stacked(ax: plt.Axes, pos: float, parts: dict[str, float], colours: dict[str, str], width: float,
            horizontal: bool = True, alphas: dict[str, float] | None = None, **kw) -> None:
    """Diverging stacked bar at pos: positive parts stacked from 0 upward/rightward, negative ones downward."""
    up = down = 0.0
    for k, v in parts.items():
        if not v:
            continue
        base = up if v > 0 else down
        a = (alphas or {}).get(k, 1.0)
        if horizontal:
            ax.barh(pos, v, left=base, height=width, color=colours[k], alpha=a, lw=0, zorder=3, **kw)
        else:
            ax.bar(pos, v, bottom=base, width=width, color=colours[k], alpha=a, lw=0, zorder=3, **kw)
        if v > 0:
            up += v
        else:
            down += v
