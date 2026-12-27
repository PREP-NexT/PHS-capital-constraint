"""Marker spreading and orthogonal leader-line layout for the Fig. 6 map. All lengths are mm on paper.

A leader runs from a label column to the marker of its site, horizontally and vertically only:
  straight  label level with the site
  L         horizontal at the label height, then vertical into the marker
  Z         horizontal, vertical in a free channel, horizontal into the marker
Label heights, columns, route types and channels are chosen by simulated annealing so that leaders keep clear of
other markers, of each other (no crossing, no close parallel runs), of label texts and of fixed obstacles.
"""
from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np

Point = tuple[float, float]
Rect = tuple[float, float, float, float]               # x0, y0, x1, y1; a segment is a rectangle of zero width
TEXT_MARKER_CLEAR = 0.8                                # least distance from a label text to a marker centre
OBSTACLE_CLEAR = 0.2                                   # least distance to fixed obstacles and other label texts


@dataclass(frozen=True)
class Label:
    name: str
    site: Point
    sides: tuple[str, ...]                             # columns the label may use
    width: float                                       # text width
    pin_y: float | None = None                         # fixed label height


@dataclass(frozen=True)
class Column:
    x: float                                           # where the leaders start
    y_lo: float
    y_hi: float
    direction: int                                     # +1: sites right of x, text left of x; -1: the reverse


@dataclass(frozen=True)
class LayoutConfig:
    pitch: float = 3.0                                 # least distance between label centres in one column
    text_height: float = 2.4
    text_pad: float = 0.5                              # between text and leader start
    end_radius: float = 0.85                           # leader stops this far from the marker centre
    marker_clear: float = 1.25                         # least distance from a leader to any other marker centre
    parallel_clear: float = 1.3                        # least distance between parallel runs of two leaders
    corner_clear: float = 0.8                          # least distance between non-parallel parts of two leaders
    min_stub: float = 1.2                              # shortest tidy last segment
    min_jog: float = 1.5                               # shortest tidy vertical step of a Z route
    offset_cost: float = 1.0                           # soft cost per mm between a label and the height of its site
    order_cost: float = 15.0                           # soft cost of two labels listed against their sites' order


@dataclass(frozen=True)
class Placement:
    name: str
    side: str
    y: float
    path: tuple[Point, ...]


@dataclass(frozen=True)
class _State:
    side: str
    y: float
    kind: str                                          # "L" or "Z"
    frac: float                                        # position of the Z channel between column and site


@dataclass(frozen=True)
class _Shape:
    side: str
    y: float
    segments: tuple[Rect, ...]
    text: Rect
    bounds: Rect
    site_y: float


# ---------------------------------------------------------------- markers
def spread_markers(points: np.ndarray, min_dist: float, allowed: Callable[[int, np.ndarray], bool] | None = None,
                   iterations: int = 500, stack_below: float = 0.2) -> np.ndarray:
    """Copy of `points` pushed apart, as little as needed, until no two are closer than `min_dist`.
    Points closer than `stack_below` have no readable direction and are separated north-south (northern one up).
    `allowed(i, p)` vetoes a new position of point i (e.g. one outside its country)."""
    p = np.array(points, dtype=float)
    start = p.copy()
    n = len(p)
    for _ in range(iterations):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                v = p[j] - p[i]
                d = float(np.hypot(*v))
                if d >= min_dist - 1e-4:
                    continue
                if np.hypot(*(start[j] - start[i])) < stack_below:
                    u = np.array([0.0, 1.0 if start[j, 1] > start[i, 1] else -1.0])
                    along = abs(v[0])
                    push = (math.sqrt(max(min_dist ** 2 - along ** 2, 0.0)) - v @ u) / 2 + 1e-4
                else:
                    u = v / d if d > 1e-9 else np.array([math.cos(i + j), math.sin(i + j)])
                    push = (min_dist - d) / 2 + 1e-4
                ok_i = allowed is None or allowed(i, p[i] - u * push)
                ok_j = allowed is None or allowed(j, p[j] + u * push)
                if not (ok_i or ok_j):                       # both vetoed (e.g. at a border): try turned directions
                    for ang in (math.pi / 4, -math.pi / 4, math.pi / 2, -math.pi / 2):
                        c, sn = math.cos(ang), math.sin(ang)
                        w = np.array([c * u[0] - sn * u[1], sn * u[0] + c * u[1]])
                        pw = (min_dist - abs(float(v @ w))) / 2 + 1e-4 if d > 1e-9 else push
                        ok_i = allowed(i, p[i] - w * pw)
                        ok_j = allowed(j, p[j] + w * pw)
                        if ok_i or ok_j:
                            u, push = w, pw
                            break
                if ok_i:
                    p[i] = p[i] - u * push * (1 if ok_j else 2)
                if ok_j:
                    p[j] = p[j] + u * push * (1 if ok_i else 2)
                moved = moved or ok_i or ok_j
        if not moved:
            break
    return p


# ---------------------------------------------------------------- geometry
def _rect(a: Point, b: Point) -> Rect:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))


def _distance(a: Rect, b: Rect) -> float:
    return math.hypot(max(a[0] - b[2], b[0] - a[2], 0.0), max(a[1] - b[3], b[1] - a[3], 0.0))


def segment_distance(a: Sequence[Point], b: Sequence[Point]) -> float:
    """Distance between two horizontal or vertical segments (0 when they cross or touch)."""
    return _distance(_rect(*a), _rect(*b))


def _path(label: Label, st: _State, col: Column, cfg: LayoutConfig) -> tuple[Point, ...] | None:
    (sx, sy), d, r = label.site, col.direction, cfg.end_radius
    if d * (sx - col.x) <= r:
        return None
    if abs(st.y - sy) < 1e-6:
        return ((col.x, sy), (sx - d * r, sy))
    if st.kind == "L":
        if abs(st.y - sy) <= r:
            return None
        return ((col.x, st.y), (sx, st.y), (sx, sy + math.copysign(r, st.y - sy)))
    first, last = col.x + d * 0.5, sx - d * (r + 0.4)
    if d * (last - first) < 0:
        return None
    xc = first + st.frac * (last - first)
    return ((col.x, st.y), (xc, st.y), (xc, sy), (sx - d * r, sy))


def _text_box(label: Label, y: float, col: Column, cfg: LayoutConfig) -> Rect:
    near, far = col.x - col.direction * cfg.text_pad, col.x - col.direction * (cfg.text_pad + label.width)
    return (min(near, far), y - cfg.text_height / 2, max(near, far), y + cfg.text_height / 2)


def _shape(label: Label, path: tuple[Point, ...], side: str, y: float, col: Column, cfg: LayoutConfig) -> _Shape:
    """Leader segments, text box and common bounds of one label."""
    segs = tuple(_rect(a, b) for a, b in pairwise(path))
    box = _text_box(label, y, col, cfg)
    every = segs + (box,)
    bounds = (min(r[0] for r in every), min(r[1] for r in every), max(r[2] for r in every), max(r[3] for r in every))
    return _Shape(side, y, segs, box, bounds, label.site[1])


# ---------------------------------------------------------------- penalties
def _single(label: Label, shape: _Shape, markers: Sequence[Point], obstacles: Sequence[Rect],
            cfg: LayoutConfig) -> list[tuple[str, int, float]]:
    """Violations of one leader against the markers and fixed obstacles: (kind, index, penalty)."""
    out = []
    own = label.site
    x0, y0, x1, y1 = shape.bounds
    reach = max(cfg.marker_clear, TEXT_MARKER_CLEAR)
    for k, (mx, my) in enumerate(markers):
        if mx < x0 - reach or mx > x1 + reach or my < y0 - reach or my > y1 + reach:     # too far to matter
            continue
        if abs(mx - own[0]) < 1e-9 and abs(my - own[1]) < 1e-9:
            continue
        d = min(_distance(s, (mx, my, mx, my)) for s in shape.segments)
        if d < cfg.marker_clear - 1e-6:
            out.append(("marker", k, 1000.0 * (1 + cfg.marker_clear - d)))
        if _distance(shape.text, (mx, my, mx, my)) < TEXT_MARKER_CLEAR:
            out.append(("text_marker", k, 600.0))
    for k, box in enumerate(obstacles):
        if _distance(shape.bounds, box) >= OBSTACLE_CLEAR:
            continue
        hits = sum(_distance(r, box) < OBSTACLE_CLEAR for r in shape.segments + (shape.text,))
        if hits:
            out.append(("obstacle", k, 600.0 * hits))
    return out


def _pair(a: _Shape, b: _Shape, cfg: LayoutConfig) -> list[tuple[str, float]]:
    """Violations between two leaders and their labels: (kind, penalty)."""
    out = []
    if a.side == b.side and abs(a.y - b.y) < cfg.pitch - 1e-6:
        out.append(("overlap", 3000.0 + 3000.0 * (cfg.pitch - abs(a.y - b.y)) / cfg.pitch))
    if _distance(a.bounds, b.bounds) >= max(cfg.parallel_clear, cfg.corner_clear):
        return out
    for lead, other in ((a, b), (b, a)):
        if any(_distance(s, other.text) < OBSTACLE_CLEAR for s in lead.segments):
            out.append(("text", 600.0))
    for s in a.segments:
        for t in b.segments:
            d = _distance(s, t)
            if d < 1e-9:
                out.append(("cross", 500.0))
                continue
            flat_s, flat_t = s[3] - s[1] < 1e-9, t[3] - t[1] < 1e-9
            lo, hi = (0, 2) if flat_s else (1, 3)
            run = min(s[hi], t[hi]) - max(s[lo], t[lo])
            if flat_s == flat_t and run > 0.3 and d < cfg.parallel_clear - 1e-6:
                out.append(("parallel", 250.0 + 20.0 * run + 100.0 * (cfg.parallel_clear - d)))
            elif d < cfg.corner_clear - 1e-6:
                out.append(("corner", 120.0))
    return out


def _tidiness(label: Label, st: _State, path: tuple[Point, ...], cfg: LayoutConfig) -> float:
    """Soft cost: short leaders with few bends, labels near their sites, no tiny segments."""
    length = sum(abs(b[0] - a[0]) + abs(b[1] - a[1]) for a, b in pairwise(path))
    cost = 0.5 * length + 4.0 * (len(path) - 2) + cfg.offset_cost * abs(st.y - label.site[1])
    last = math.dist(path[-2], path[-1])
    if len(path) > 2 and last < cfg.min_stub:
        cost += 30.0
    if len(path) == 4:
        if abs(path[2][1] - path[1][1]) < cfg.min_jog:
            cost += 30.0
        if abs(path[1][0] - path[0][0]) < cfg.min_stub:
            cost += 10.0
    return cost


# ---------------------------------------------------------------- search
class _Problem:
    def __init__(self, labels: Sequence[Label], columns: dict[str, Column], markers: Sequence[Point],
                 obstacles: Sequence[Rect], cfg: LayoutConfig):
        self.labels, self.columns, self.markers = list(labels), columns, list(markers)
        self.obstacles, self.cfg = list(obstacles), cfg

    def evaluate(self, i: int, st: _State) -> tuple[float, _Shape | None]:
        label, col = self.labels[i], self.columns[st.side]
        path = _path(label, st, col, self.cfg)
        if path is None:
            return math.inf, None
        shape = _shape(label, path, st.side, st.y, col, self.cfg)
        hard = sum(p for _, _, p in _single(label, shape, self.markers, self.obstacles, self.cfg))
        return hard + _tidiness(label, st, path, self.cfg), shape

    def pair_cost(self, a: _Shape, b: _Shape) -> float:
        swapped = a.side == b.side and (a.y - b.y) * (a.site_y - b.site_y) < 0
        return sum(p for _, p in _pair(a, b, self.cfg)) + (self.cfg.order_cost if swapped else 0.0)

    def initial(self) -> list[_State]:
        """Labels at their site heights, pushed apart column by column."""
        states: list[_State | None] = [None] * len(self.labels)
        for side, col in self.columns.items():
            members = [i for i, lab in enumerate(self.labels) if lab.sides[0] == side]
            top = col.y_hi
            for i in sorted(members, key=lambda k: -self.labels[k].site[1]):
                pin = self.labels[i].pin_y
                y = pin if pin is not None else max(min(self.labels[i].site[1], top), col.y_lo)
                top = y - self.cfg.pitch
                states[i] = _State(side, y, "L", 0.5)
        return [s for s in states if s is not None]

    def propose(self, states: list[_State], rng: random.Random) -> dict[int, _State]:
        i = rng.randrange(len(states))
        label, st = self.labels[i], states[i]
        col = self.columns[st.side]
        clip = lambda y, c: min(max(y, c.y_lo), c.y_hi)
        move = rng.random()
        if rng.random() < 0.08 and label.pin_y is None:                      # redraw one label completely
            return {i: _State(st.side, clip(label.site[1] + rng.gauss(0, 6.0), col), rng.choice("LZ"), rng.random())}
        if move < 0.15:                                                     # swap heights within a column
            mates = [j for j, s in enumerate(states) if j != i and s.side == st.side
                     and self.labels[j].pin_y is None]
            if mates and label.pin_y is None:
                j = rng.choice(mates)
                return {i: replace(st, y=states[j].y), j: replace(states[j], y=st.y)}
        if move < 0.22 and len(label.sides) > 1:
            side = rng.choice([s for s in label.sides if s != st.side])
            c = self.columns[side]
            return {i: replace(st, side=side, y=clip(rng.uniform(c.y_lo, c.y_hi), c))}
        if move < 0.37:
            return {i: replace(st, kind="Z" if st.kind == "L" else "L", frac=rng.random())}
        if move < 0.52:
            return {i: replace(st, kind="Z", frac=min(max(st.frac + rng.gauss(0, 0.15), 0.0), 1.0))}
        if label.pin_y is not None:
            return {i: replace(st, kind=rng.choice("LZ"), frac=rng.random())}
        if move < 0.60:                                                     # level with the site
            return {i: replace(st, y=clip(label.site[1], col))}
        return {i: replace(st, y=clip(st.y + rng.gauss(0, rng.choice((0.3, 1.5, 7.0))), col))}


def _anneal(prob: _Problem, rng: random.Random, iterations: int, t_start: float = 400.0,
            t_end: float = 0.3) -> list[_State]:
    n = len(prob.labels)
    states = prob.initial()
    scored = [prob.evaluate(i, s) for i, s in enumerate(states)]
    own, shapes = [c for c, _ in scored], [s for _, s in scored]
    invalid = [i for i, s in enumerate(shapes) if s is None]
    for i in invalid:                                                       # fall back to a valid start
        for _ in range(2000):
            col = prob.columns[states[i].side]
            trial = _State(states[i].side, rng.uniform(col.y_lo, col.y_hi), rng.choice("LZ"), rng.random())
            own[i], shapes[i] = prob.evaluate(i, trial)
            if shapes[i] is not None:
                states[i] = trial
                break
        else:
            raise ValueError(f"no valid leader for label {prob.labels[i].name!r}")
    pair = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            pair[i][j] = pair[j][i] = prob.pair_cost(shapes[i], shapes[j])
    total = sum(own) + sum(pair[i][j] for i in range(n) for j in range(i + 1, n))
    best, best_states = total, list(states)
    for k in range(iterations):
        temp = t_start * (t_end / t_start) ** (k / iterations)
        change = prob.propose(states, rng)
        new = {i: prob.evaluate(i, s) for i, s in change.items()}
        if any(shape is None for _, shape in new.values()):
            continue
        rows = {i: [0.0 if j == i else prob.pair_cost(shape, new[j][1] if j in new else shapes[j]) for j in range(n)]
                for i, (_, shape) in new.items()}
        ids = list(new)
        both = len(ids) == 2
        delta = sum(new[i][0] - own[i] + sum(rows[i]) - sum(pair[i]) for i in ids)
        if both:                                                            # the shared pair was counted twice
            a, b = ids
            delta -= rows[a][b] - pair[a][b]
        if delta > 0 and rng.random() >= math.exp(-delta / temp):
            continue
        for i in ids:
            states[i], own[i], shapes[i] = change[i], new[i][0], new[i][1]
        for i in ids:
            for j in range(n):
                pair[i][j] = pair[j][i] = rows[i][j]
        total += delta
        if total < best - 1e-9:
            best, best_states = total, list(states)
    return best_states


def solve_layout(labels: Sequence[Label], columns: dict[str, Column], markers: Sequence[Point],
                 obstacles: Sequence[Rect], config: LayoutConfig, seed: int = 0,
                 iterations: int = 400_000) -> list[Placement]:
    """Best label heights and leader routes found, in the order of `labels`. Deterministic for a given seed."""
    prob = _Problem(labels, columns, markers, obstacles, config)
    states = _anneal(prob, random.Random(seed), iterations)
    return [Placement(lab.name, s.side, s.y, _path(lab, s, columns[s.side], config) or ())
            for lab, s in zip(labels, states)]


def conflicts(placed: Sequence[Placement], markers: Sequence[Point], obstacles: Sequence[Rect],
              config: LayoutConfig, labels: Sequence[Label] | None = None,
              columns: dict[str, Column] | None = None) -> list[tuple]:
    """Remaining clearance violations. Without `labels`, each leader's site is inferred from its end point and the
    text boxes are not checked."""
    def site_of(p: Placement) -> Point:
        end = p.path[-1]
        return min(markers, key=lambda m: abs(math.dist(m, end) - config.end_radius))

    sites = {lab.name: lab.site for lab in labels} if labels else {p.name: site_of(p) for p in placed}
    names = {tuple(site): name for name, site in sites.items()}
    widths = {lab.name: lab for lab in labels} if labels else {}
    shapes = []
    for p in placed:
        segs = tuple(_rect(a, b) for a, b in pairwise(p.path))
        if columns and p.name in widths:
            shapes.append(_shape(widths[p.name], p.path, p.side, p.y, columns[p.side], config))
        else:
            empty = (math.inf, math.inf, math.inf, math.inf)
            bounds = (min(r[0] for r in segs), min(r[1] for r in segs), max(r[2] for r in segs),
                      max(r[3] for r in segs))
            shapes.append(_Shape(p.side, p.y, segs, empty, bounds, sites[p.name][1]))
    out: list[tuple] = []
    for p, shape in zip(placed, shapes):
        label = Label(p.name, tuple(sites[p.name]), (p.side,), 0.0)
        for kind, k, _ in _single(label, shape, markers, obstacles, config):
            out.append((kind, p.name, names.get(tuple(markers[k]), f"marker{k}") if "marker" in kind else k))
    for i in range(len(placed)):
        for j in range(i + 1, len(placed)):
            out += [(kind, placed[i].name, placed[j].name) for kind, _ in _pair(shapes[i], shapes[j], config)]
    return out
