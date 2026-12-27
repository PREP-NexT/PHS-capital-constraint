"""Grid-reinforcement path of a PHS site to its capital, following the ReEDS / reVX network-reinforcement rule.

ReEDS (model documentation, 'Network reinforcement'; reVX least_cost_xmission, ReinforcementLineCosts):
  the path is traced along existing transmission lines, "for as long as possible", from the site's point of
  interconnection (POI) to the network node of its region (here: the capital); the reinforcement cost per MW is
  50 % of the greenfield cost of a new line along that path. User decision (2026-11-15): the line voltage is not
  considered, so cost per MW = 0.5 x greenfield line cost [USD/MW/km] x path length [km].

Network: OSM power lines of one country (metric CRS). Line ends closer than `snap_m` to a node of another piece of
network are joined (as the 2 km rule used for gridfinder); remaining pieces are linked by gap edges whose routing
weight is `gap_penalty` x length, so routes follow existing lines and cross gaps only where needed (reVX gives line
cells a near-zero routing cost). The reported length counts lines, snaps and gaps alike; the POI is snapped to its
nearest network node and that snap distance is counted too.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

GAP_PENALTY = 1000.0


def reinforcement_cost_per_mw(path_km: float | np.ndarray, line_usd_per_mw_km: float,
                              share: float = 0.5) -> float | np.ndarray:
    """ReEDS / reVX: reinforcement cost [USD/MW] = share x greenfield line cost x path length."""
    return share * line_usd_per_mw_km * np.asarray(path_km, float)


def _components(n: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    g = coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def _link_to_other_component(tree: cKDTree, xy: np.ndarray, nodes: np.ndarray, comp: np.ndarray,
                             max_m: float = np.inf) -> tuple[list, list, list]:
    """For each node in `nodes`: an edge to the nearest node of another component (within max_m)."""
    eu, ev, ew = [], [], []
    n = len(xy)
    for i in nodes:
        for k in (8, 64, 512, n):
            d, j = tree.query(xy[i], k=min(k, n), distance_upper_bound=max_m)
            d, j = np.atleast_1d(d), np.atleast_1d(j)
            ok = (j < n)
            other = ok & (comp[np.minimum(j, n - 1)] != comp[i])
            if other.any():
                f = np.flatnonzero(other)[0]
                eu.append(i); ev.append(int(j[f])); ew.append(float(d[f]))
                break
            if (~ok).any() or k >= n:                       # ran past max_m or the whole network
                break
    return eu, ev, ew


class ReinforcementNetwork:
    """Graph of existing lines; `km_to` gives the reinforcement path length from points to a capital."""

    def __init__(self, lines: gpd.GeoSeries, snap_m: float = 2000.0, gap_penalty: float = GAP_PENALTY):
        coords, ends, eu, ev = [], [], [], []
        for geom in lines.explode(index_parts=False):
            if geom is None or geom.is_empty or geom.length == 0:
                continue
            xy = np.asarray(geom.coords)[:, :2]
            b = len(coords)
            coords.extend(map(tuple, xy))
            ends.extend([b, b + len(xy) - 1])
            eu.extend(range(b, b + len(xy) - 1)); ev.extend(range(b + 1, b + len(xy)))
        uniq, inv = np.unique(np.round(np.asarray(coords, float), 1), axis=0, return_inverse=True)
        inv = inv.ravel()
        self.xy, self.n = uniq, len(uniq)
        self.tree = cKDTree(uniq)
        u, v = inv[np.asarray(eu, int)], inv[np.asarray(ev, int)]
        keep = u != v
        u, v = u[keep], v[keep]
        w = np.hypot(*(uniq[u] - uniq[v]).T)
        ends = np.unique(inv[np.asarray(ends, int)])
        # snaps: line ends to the nearest node of another piece within snap_m (connected network)
        comp = _components(self.n, u, v)
        su, sv, sw = _link_to_other_component(self.tree, uniq, ends, comp, max_m=snap_m)
        U, V, L = np.r_[u, su], np.r_[v, sv], np.r_[w, sw]
        comp = _components(self.n, U, V)
        self.n_components = int(comp.max()) + 1
        # gaps: line ends of every remaining piece to the nearest node of another piece
        gu, gv, gw = (_link_to_other_component(self.tree, uniq, ends, comp)
                      if self.n_components > 1 else ([], [], []))
        self.n_gaps = len(gu)
        U, V = np.r_[U, gu].astype(int), np.r_[V, gv].astype(int)
        L, Wt = np.r_[L, gw], np.r_[L, np.asarray(gw, float) * gap_penalty]
        # one edge per node pair (the lightest), stored as (min, max)
        a, b = np.minimum(U, V), np.maximum(U, V)
        order = np.lexsort((Wt, b, a))
        a, b, L, Wt = a[order], b[order], L[order], Wt[order]
        first = np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1])]
        a, b, L, Wt = a[first], b[first], L[first], Wt[first]
        self.graph = coo_matrix((Wt, (a, b)), shape=(self.n, self.n)).tocsr()
        self.lengths = coo_matrix((L, (a, b)), shape=(self.n, self.n)).tocsr()

    def _km_from(self, src: int) -> np.ndarray:
        """Length [km] of the least-weight route from `src` to every node (inf where unreachable)."""
        dist, pred = dijkstra(self.graph, directed=False, indices=src, return_predecessors=True)
        reach = np.flatnonzero(np.isfinite(dist) & (pred >= 0))
        p = pred[reach]
        step = np.asarray(self.lengths[np.minimum(p, reach), np.maximum(p, reach)]).ravel() / 1e3
        km = np.full(self.n, np.inf)
        km[src] = 0.0
        order = np.argsort(dist[reach])                       # a node's predecessor is settled before it
        for node, pp, s in zip(reach[order], p[order], step[order]):
            km[node] = km[pp] + s
        return km

    def km_to(self, capital_xy: tuple[float, float], points_xy: np.ndarray) -> np.ndarray:
        """Reinforcement path length [km] from each point (snapped to its nearest node) to the capital node;
        unreachable nodes fall back to the straight-line distance (treated as a gap)."""
        _, cap = self.tree.query(capital_xy)
        km = self._km_from(int(cap))
        pts = np.atleast_2d(np.asarray(points_xy, float))
        d_snap, node = self.tree.query(pts)
        out = km[node] + d_snap / 1e3
        bad = ~np.isfinite(out)
        if bad.any():
            out[bad] = np.hypot(*(pts[bad] - np.asarray(capital_xy, float)).T) / 1e3
        return out
