"""Fig. 5 site-selection model: joint multi-year PHS siting as a mixed-integer programme (HiGHS via SciPy).

Decision x[s, i, t] = built share of candidate i by year t in scenario s.
  build rule per site via min_share: NaN = whole (binary); 0 = any share in [0, 1]; m > 0 = 0 or [m, 1]
  (Fig. 5 since 2026-11-16: 200-hour sites m = 0.25, all other sites whole)
Constraints
  monotone            x[s,i,t] >= x[s,i,t-1]                       (once built, stays built)
  targets             sum_{i in g} E_i x[s,i,t] + uE[s,g,t] >= E[s,g,t];  same for power with uP
  fallback tiers      for target group g, cumulative tiers T_1 c T_2 c ... of groups (other loop type same duration,
                      then same type next shorter duration, then other type, ...): sum_{i in T_k} E_i x + vE_k >=
                      sum of the targets of T_k; each vE_k is penalised, so tier k is used only for what
                      tiers < k cannot meet
  strict last tier    the last (widest) tier of every target group has no slack: energy and power are met
  minimum distance    for every pair (i, j) of sites closer than the minimum distance: on_i + on_j <= 1
  build rule          whole (binary), or 0 / at least a minimum share (semi-continuous, via an on/off binary)
  reservoir exclusive sum_{i uses reservoir r} x[s,i,2050] <= 1    (each physical reservoir used by one row)
  final-year caps     sum_i a_ji x[s,i,2050] <= b_j                (Fig. 5: OL valleys, overlapping footprints;
                                                                   river-flow caps dropped 2026-11-16)
Objective (cost of scenario s)
  sum_i sum_t DF_t * c_i * (x[s,i,t] - x[s,i,t-1]) + M_E sum uE + M_P sum uP,   DF_t = 1.0456^-(t-2030) (v3 real rate)
  c_i = site cost (siting_cost_USD); uE, uP >= 0 = unmet target (shortfall), penalised far above any site cost
Use
  solve_min_cost      cheapest siting per scenario (the recommended deployment) and its shortfall
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix

DISCOUNT = 0.04563786378        # v3 real discount rate (7 % nominal / 2.33 % inflation; was 7 %)
SCALE = 1e9                      # costs handled in billion USD inside the solver
TOL = 1e-6
VN_SPLIT = {"Vietnam_North": 0.46, "Vietnam_South": 0.54}
PENALTY_E = 10.0                 # bn USD per GWh of unmet energy target (site costs are < 0.5 bn USD per GWh)
PENALTY_P = 1.0                  # bn USD per MW of unmet power target (site costs are < 0.05 bn USD per MW)
COMBO_FACTOR = 10.0              # unmet fallback-tier target is penalised ten times more (100 bn USD/GWh)
COST_COL = "siting_cost_USD"


def split_vietnam_targets(t: pd.DataFrame, groups_with_sites: set[str]) -> pd.DataFrame:
    """Targets per group 'region|type|dur[|bin]'. Vietnam is split 46/54 North/South; a share whose group has no
    candidate sites moves to the other half when that half has candidates (v5 rule)."""
    rows = []
    for r in t.itertuples():
        key = f"{r.site_type}|{int(r.dur)}" + (f"|{r.bin}" if "bin" in t.columns else "")
        if r.zone != "Vietnam":
            rows.append(dict(group=f"{r.zone}|{key}", year=r.year, E=r.E, P=r.P))
            continue
        for reg, share in VN_SPLIT.items():
            other = "Vietnam_South" if reg == "Vietnam_North" else "Vietnam_North"
            g, g_other = f"{reg}|{key}", f"{other}|{key}"
            if g not in groups_with_sites and g_other in groups_with_sites:
                g = g_other
            rows.append(dict(group=g, year=r.year, E=r.E * share, P=r.P * share))
    return pd.DataFrame(rows).groupby(["group", "year"], as_index=False)[["E", "P"]].sum()


@dataclass
class Solution:
    ids: list
    years: list
    x: dict                                        # scenario -> array (n_sites, n_years)
    cost: dict = field(default_factory=dict)       # scenario -> USD (discounted to 2030), sites only
    shortfall: dict = field(default_factory=dict)  # scenario -> DataFrame(group, year, E_short, P_short)

    def built(self, scen: str, year: int, tol: float = TOL) -> list:
        col = self.years.index(year)
        return [self.ids[i] for i in np.flatnonzero(self.x[scen][:, col] > tol)]

    def fraction(self, scen: str, site_id: str, year: int) -> float:
        return float(self.x[scen][self.ids.index(site_id), self.years.index(year)])

    def table(self, scen: str, sites: pd.DataFrame) -> pd.DataFrame:
        """Long table: one row per site built by 2050 with build year and used fraction."""
        x = self.x[scen]
        rows = []
        for i in np.flatnonzero(x[:, -1] > TOL):
            first = next(self.years[k] for k in range(len(self.years)) if x[i, k] > TOL)
            r = sites.iloc[i]
            rows.append(dict(scenario=scen, id=r["id"], build_year=first, used_fraction=float(x[i, -1]),
                             **{f"fraction_{y}": float(x[i, k]) for k, y in enumerate(self.years)}))
        return pd.DataFrame(rows)


class SitingModel:
    def __init__(self, sites: pd.DataFrame, targets: dict, scenarios: list[str], years: list[int],
                 final_caps: list[tuple[np.ndarray, np.ndarray, float]] | None = None,
                 combos: dict[str, list[list[str]]] | None = None, min_share: np.ndarray | None = None,
                 conflicts: list[tuple[int, int]] | None = None):
        self.sites = sites.reset_index(drop=True)
        self.ids = list(self.sites["id"])
        self.n, self.T = len(self.sites), len(years)
        self.years, self.scenarios = list(years), list(scenarios)
        self.targets = targets
        self.final_caps = list(final_caps or [])
        # build rule per site: NaN = whole (binary), 0 = any share, m > 0 = 0 or at least m (semi-continuous)
        self.min_share = (np.where(self.sites["site_type"] == "OL", 0.0, np.nan) if min_share is None
                          else np.asarray(min_share, float))
        self.ol = ~np.isnan(self.min_share)                         # sites with a continuous share
        self.conflicts = list(conflicts or [])
        in_conflict = np.zeros(self.n, bool)
        for a, b in self.conflicts:
            in_conflict[[a, b]] = True
        # on/off binary for semi-continuous sites and for continuous sites that take part in a distance conflict
        self.semi = np.flatnonzero((self.min_share > 0) | (self.ol & in_conflict))
        self.semi_pos = {int(i): j for j, i in enumerate(self.semi)}
        df = np.array([(1 + DISCOUNT) ** -(y - years[0]) for y in years] + [0.0])
        col = COST_COL if COST_COL in self.sites else "total_cost_USD"
        c = self.sites[col].values / SCALE
        self.cost_coef = np.outer(c, df[:-1] - df[1:])              # (n, T): sum_t DF_t c (x_t - x_{t-1})
        groups = self.sites["group"].values
        self.members = {g: np.flatnonzero(groups == g) for g in pd.unique(groups)}
        self.combo, self.hard = set(), set()
        tiers = {f"{g} tier {k + 1}": parts for g, lst in (combos or {}).items() for k, parts in enumerate(lst)}
        last: dict = {}
        for name, parts in tiers.items():
            idx = np.concatenate([self.members.get(g, np.array([], int)) for g in parts])
            tot: dict = {}
            for (s, g, y), (e, p) in targets.items():
                if g in parts:
                    te, tp = tot.get((s, y), (0.0, 0.0))
                    tot[(s, y)] = (te + e, tp + p)
            if len(idx) and tot:
                self.members[name] = idx
                self.combo.add(name)
                last[name.rsplit(" tier ", 1)[0]] = name
                self.targets = {**self.targets, **{(s, name, y): v for (s, y), v in tot.items()}}
        self.hard = set(last.values())
        targets = self.targets
        self.unmet = sorted({(s, g, y) for (s, g, y), (e, p) in targets.items()
                             if (e > 0 or p > 0) and g not in self.members})
        cl = np.flatnonzero(~self.ol)
        res = pd.concat([pd.DataFrame({"r": self.sites.loc[cl, c2].values, "i": cl}) for c2 in ("res_a", "res_b")])
        res = res[res["r"].astype(str) != ""]
        self.reservoir_sets = [g["i"].unique() for _, g in res.groupby("r") if g["i"].nunique() > 1]

    # ---------------------------------------------------------------- building blocks
    def _v(self, k: int, i: np.ndarray | int, t: int) -> np.ndarray | int:
        return (k * self.n + i) * self.T + t

    def _target_rows(self, scens: list[str]) -> list[tuple]:
        """(k, group, year, kind, rhs) for every positive target with candidates."""
        out = []
        for k, s in enumerate(scens):
            for (s2, g, y), (e, p) in sorted(self.targets.items()):
                if s2 != s or g not in self.members:
                    continue
                if e > 0:
                    out.append((k, g, y, "E", e))
                if p > 0:
                    out.append((k, g, y, "P", p))
        return out

    def _build(self, scens: list[str]):
        nx = len(scens) * self.n * self.T
        trows = self._target_rows(scens)
        ns = len(scens) * len(self.semi) * self.T                     # on/off of semi-continuous sites
        nv = nx + len(trows) + ns
        rows, cols, vals, lb, ub = [], [], [], [], []
        r = 0

        def add(cs, vs, lo, hi):
            nonlocal r
            rows.extend([r] * len(cs)); cols.extend(cs); vals.extend(vs); lb.append(lo); ub.append(hi); r += 1

        for k in range(len(scens)):
            for t in range(1, self.T):                                  # monotone
                for i in range(self.n):
                    add([self._v(k, i, t), self._v(k, i, t - 1)], [1.0, -1.0], 0.0, np.inf)
            for m in self.reservoir_sets:                               # each reservoir at most once
                add(list(self._v(k, m, self.T - 1)), [1.0] * len(m), -np.inf, 1.0)
            for idx, coef, rhs in self.final_caps:                      # water / valley caps
                add(list(self._v(k, np.asarray(idx), self.T - 1)), list(np.asarray(coef, float)), -np.inf,
                    float(rhs))
        for k in range(len(scens)):                                     # 0 or at least min share
            for j, i in enumerate(self.semi):
                for t in range(self.T):
                    yv = nx + len(trows) + (k * len(self.semi) + j) * self.T + t
                    add([self._v(k, i, t), yv], [1.0, -1.0], -np.inf, 0.0)
                    add([self._v(k, i, t), yv], [1.0, -float(self.min_share[i])], 0.0, np.inf)
        for k in range(len(scens)):                                     # minimum distance: not both built
            def on(i: int) -> int:                                      # built indicator in the final year
                if i in self.semi_pos:
                    return nx + len(trows) + (k * len(self.semi) + self.semi_pos[i]) * self.T + self.T - 1
                return int(self._v(k, i, self.T - 1))
            for a, b in self.conflicts:
                add([on(a), on(b)], [1.0, 1.0], -np.inf, 1.0)
        for j, (k, g, y, kind, rhs) in enumerate(trows):                # targets with shortfall slack
            t, m = self.years.index(y), self.members[g]
            coef = self.sites["energy_GWh" if kind == "E" else "power_MW"].values[m]
            add(list(self._v(k, m, t)) + [nx + j], list(coef) + [1.0], rhs, np.inf)
        c = np.zeros(nv)
        for k in range(len(scens)):
            for t in range(self.T):
                c[self._v(k, np.arange(self.n), t)] = self.cost_coef[:, t]
        c[nx:nx + len(trows)] = [(PENALTY_E if tr[3] == "E" else PENALTY_P) * (COMBO_FACTOR if tr[1] in self.combo else 1.0)
                  for tr in trows]
        integ = np.zeros(nv)
        for k in range(len(scens)):
            for t in range(self.T):
                integ[self._v(k, np.flatnonzero(~self.ol), t)] = 1
        integ[nx + len(trows):] = 1
        strict = [0.0 if tr[1] in self.hard else np.inf for tr in trows]     # last tier: no shortfall allowed
        lo, hi = np.zeros(nv), np.r_[np.ones(nx), strict, np.ones(ns)]
        A = csr_matrix(coo_matrix((vals, (rows, cols)), shape=(len(lb), nv)))
        return c, A, np.asarray(lb), np.asarray(ub), integ, lo, hi, nx, trows

    @staticmethod
    def _solve(c, A, lb, ub, integ, lo, hi, gap=1e-6, time_limit=600):
        res = milp(c, constraints=LinearConstraint(A, lb, ub), integrality=integ, bounds=Bounds(lo, hi),
                   options=dict(disp=False, mip_rel_gap=gap, time_limit=time_limit))
        if res.x is None:
            raise RuntimeError(f"MILP failed: {res.message}")
        return res.x

    # ---------------------------------------------------------------- recommended deployment
    def solve_min_cost(self, only: str | None = None) -> Solution:
        out = Solution(self.ids, self.years, {})
        for s in ([only] if only else self.scenarios):
            c, A, lb, ub, integ, lo, hi, nx, trows = self._build([s])
            xv = self._solve(c, A, lb, ub, integ, lo, hi)
            x = np.clip(xv[:nx].reshape(self.n, self.T), 0, 1)
            x[~self.ol] = np.round(x[~self.ol])
            out.x[s] = x
            out.cost[s] = float((self.cost_coef * x).sum() * SCALE)
            sh = pd.DataFrame([dict(group=g, year=y, kind=kind, short=max(float(xv[nx + j]), 0.0))
                               for j, (_, g, y, kind, _) in enumerate(trows)])
            if sh.empty:
                out.shortfall[s] = pd.DataFrame(columns=["group", "year", "E_short", "P_short"])
            else:
                sh = sh.pivot_table(index=["group", "year"], columns="kind", values="short", aggfunc="sum",
                                    fill_value=0.0).reset_index()
                out.shortfall[s] = sh.rename(columns={"E": "E_short", "P": "P_short"}).reindex(
                    columns=["group", "year", "E_short", "P_short"], fill_value=0.0)
        return out
