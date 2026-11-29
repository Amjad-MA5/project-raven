"""Road following: look ahead from every open end, extend the road found there, or bridge a short gap.

This is a bounded refinement of the global graph, never a replacement for it. From an open
end the model is run on a window centred ahead along the road's heading. Road connected to
the end that leaves it roughly straight on is added to the mask, and its far end is followed
in turn. If there is none, but another open end faces this one across a short gap, the two
are joined by a *bridged* strip, which is reported separately and never counted as area.

Tracing only adds pixels; the caller rebuilds the graph from the augmented mask, so turns,
ids and quantities follow the same rules everywhere.
"""
from __future__ import annotations

import math
import time
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from ..road_tracking import grid
from ..road_tracking.analyzer import SCORE_FLOOR, read_chip
from .clean import EIGHT, _close
from .graph import map_key
from .mosaic import segment_confidence
from .skeleton import _bfs, _prune, _trace, arc_length, pixel_graph
from .stretches import dissolve, drop_dangling


@dataclass
class TraceConfig:
    look_back_m: float = 15.0
    step_m: float = 40.0
    snap_m: float = 3.0
    max_deviation_deg: float = 45.0
    gap_max_m: float = 25.0
    cone_deg: float = 30.0
    turn_deg: float = 30.0
    min_gain_m: float = 5.0          # a continuation shorter than this adds nothing
    edge_margin_m: float = 10.0      # an end this close to missing data is where the survey ends
    threshold: float = 0.5
    close_m: float = 1.0
    max_steps: int = 200             # per original open end
    max_chips: int = 500
    time_budget_s: float = 1800.0


@dataclass
class OpenEnd:
    id: int
    point: np.ndarray                # frame pixels (x, y), on the centre line
    heading: np.ndarray              # unit vector pointing out of the road
    half: float                      # half width, frame pixels
    origin: int                      # the graph end this chain started from
    steps: int = 0


@dataclass
class TraceResult:
    added: np.ndarray                # bool frame: road the look-ahead windows found
    bridged: np.ndarray              # bool frame: gaps joined without seeing road
    log: list = field(default_factory=list)
    chips: int = 0

    def summary(self) -> dict:
        return {"chips": self.chips, "outcomes": dict(sorted(Counter(e["outcome"] for e in self.log).items())),
                "added_pixels": int(self.added.sum()), "bridged_pixels": int(self.bridged.sum())}


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def tail_heading(path: np.ndarray, half: float, look_back: float) -> np.ndarray | None:
    """Outward direction at the last point of a centre line, ignoring the hook within a half width of the tip."""
    back = arc_length(path[::-1])
    skip = min(half, back[-1] / 3)
    part = path[::-1][(back >= skip) & (back <= skip + look_back)]
    if len(part) < 2:
        part = path[::-1]
    if len(part) < 2:
        return None
    axis = np.linalg.svd(part - part.mean(axis=0), full_matrices=False)[2][0]
    if np.dot(axis, part[0] - part[-1]) < 0:                  # part runs from the tip inwards
        axis = -axis
    return axis / (np.linalg.norm(axis) + 1e-12)


def open_ends(graph, resolution: float, cfg: TraceConfig, min_len_m: float = 8.0) -> list[OpenEnd]:
    """The dead ends of the graph (after stubs are dropped), in map order."""
    nodes = {k: type(n)(n.id, n.x, n.y, n.kind, n.component) for k, n in graph.nodes.items()}
    edges = dissolve(drop_dangling(graph, min_len_m), nodes, resolution)
    degree = Counter()
    for edge in edges:
        degree[edge.a] += 1
        degree[edge.b] += 1
    found = []
    for edge in edges:
        for node, path, half in ((edge.b, edge.path, edge.half), (edge.a, edge.path[::-1], edge.half[::-1])):
            if degree[node] != 1:
                continue
            widths = half[~np.isnan(half)]
            if not len(widths):
                continue
            wide = float(np.median(widths))
            heading = tail_heading(path, wide, cfg.look_back_m / resolution)
            if heading is not None:
                found.append((map_key(path[-1]), path[-1].astype(float), heading, wide))
    found.sort(key=lambda item: item[0])
    return [OpenEnd(k, point, heading, half, k) for k, (_, point, heading, half) in enumerate(found, 1)]


class _Tracer:
    def __init__(self, mask, confidence, frame, source, segmenter, valid, resolution, cfg):
        self.mask, self.confidence, self.frame = mask, confidence, frame
        self.source, self.segmenter, self.valid = source, segmenter, valid
        self.res, self.cfg = resolution, cfg
        self.result = TraceResult(np.zeros(mask.shape, bool), np.zeros(mask.shape, bool))

    def near_edge(self, point) -> bool:
        radius = max(1, int(round(self.cfg.edge_margin_m / self.res)))
        col, row = int(point[0]), int(point[1])
        return not self.valid(row - radius, col - radius, 2 * radius + 1, 2 * radius + 1).all()

    def known(self, rows: slice, cols: slice) -> np.ndarray:
        return self.mask[rows, cols] | self.result.added[rows, cols] | self.result.bridged[rows, cols]

    def extend(self, end: OpenEnd):
        """Look ahead of one end; returns ``(new ends, new centre-line length in m, joined existing road)``."""
        cfg, res, frame = self.cfg, self.res, self.frame
        step = min(cfg.step_m / res, 0.35 * grid.CHIP)
        centre = frame.to_raster(end.point + end.heading * step)
        chip = grid.window_at(centre[0], centre[1], frame.level, (frame.x0, frame.y0))
        rgb, valid = read_chip(self.source, chip)
        self.result.chips += 1
        confidence = np.where(valid, segment_confidence(self.segmenter, rgb, SCORE_FLOOR), 0)
        col0 = (chip.window[0] - frame.x0) // frame.level
        row0 = (chip.window[1] - frame.y0) // frame.level
        # the part of the window that lies inside the frame
        rows = slice(max(0, row0), min(frame.height, row0 + grid.CHIP))
        cols = slice(max(0, col0), min(frame.width, col0 + grid.CHIP))
        if rows.start >= rows.stop or cols.start >= cols.stop:
            return None
        confidence = confidence[rows.start - row0:rows.stop - row0, cols.start - col0:cols.stop - col0]
        origin = np.array((cols.start, rows.start), float)
        road = confidence >= round(cfg.threshold * 100)
        if cfg.close_m / res >= 1:
            road = _close(road, cfg.close_m / res)
        yy, xx = np.mgrid[0:road.shape[0], 0:road.shape[1]]
        dx, dy = xx + 0.5 + origin[0] - end.point[0], yy + 0.5 + origin[1] - end.point[1]
        road &= dx * end.heading[0] + dy * end.heading[1] >= -end.half                    # forward only
        parts, n = ndi.label(road, structure=EIGHT)
        reach = end.half + cfg.snap_m / res
        met = np.unique(parts[np.hypot(dx, dy) <= reach])
        component = np.isin(parts, met[met > 0])
        if not component.any():
            return None
        depth = ndi.distance_transform_edt(np.pad(component, 1))[1:-1, 1:-1]
        skeleton = _prune(skeletonize(component), lambda y, x: depth[y, x], 2.0, 3.0 / res)
        pts, nb = pixel_graph(skeleton)
        if not len(pts):
            return None
        place = pts[:, ::-1] + 0.5 + origin
        distance = np.linalg.norm(place - end.point, axis=1)
        start = int(np.argmin(distance))
        if distance[start] > end.half + reach:
            return None
        reached, previous = _bfs(start, set(range(len(pts))), nb, pts)
        degree = (nb >= 0).sum(axis=1)
        leaves = [k for k in reached if degree[k] == 1 and k != start] or [max(reached, key=reached.get)]

        known = self.known(rows, cols)
        near_known = ndi.binary_dilation(known, EIGHT, iterations=2)
        gain, look = cfg.min_gain_m / res, cfg.look_back_m / res
        taken = np.zeros(len(pts), bool)
        accepted = []
        for leaf in sorted(leaves, key=lambda k: (-reached[k], k)):
            path = _trace(previous, leaf)
            along = arc_length(place[path])
            probe = place[path][min(len(path) - 1, int(np.searchsorted(along, look)))]
            if _angle(probe - end.point, end.heading) > cfg.max_deviation_deg:
                continue
            old = near_known[pts[path, 0], pts[path, 1]]
            joined = False
            fresh = np.nonzero(~old)[0]
            if len(fresh):                                    # once on new ground, touching old road again closes a loop
                back = np.nonzero(old[fresh[0]:])[0]
                far = distance[path] > 2 * end.half + cfg.snap_m / res
                back = [b + fresh[0] for b in back if far[b + fresh[0]]]
                if back:
                    path, old, joined = path[:back[0] + 1], old[:back[0] + 1], True
            new = np.array([k for k, o in zip(path, old) if not o and not taken[k]], int)
            if len(new) < 2:
                continue
            length = float(arc_length(place[path])[-1] - arc_length(place[path])[path.index(new[0])])
            length = min(length, float(len(new)) * 1.2)
            if length < gain:
                continue
            taken[path] = True
            accepted.append((path, length, joined))
        if not accepted:
            return None

        along_paths = np.nonzero(taken)[0]
        tree = cKDTree(pts[along_paths])
        cy, cx = np.nonzero(component & ~known)
        if not len(cy):
            return None
        away, nearest = tree.query(np.stack([cy, cx], axis=1), workers=-1)
        radius = depth[pts[along_paths[nearest], 0], pts[along_paths[nearest], 1]]
        inside = away <= 1.3 * radius + 1
        cy, cx = cy[inside], cx[inside]
        self.result.added[cy + rows.start, cx + cols.start] = True
        if self.confidence is not None:
            self.confidence[cy + rows.start, cx + cols.start] = np.maximum(
                self.confidence[cy + rows.start, cx + cols.start], confidence[cy, cx])

        ends, joined_any = [], False
        for path, _, joined in accepted:
            joined_any |= joined
            if joined:
                continue
            line = place[path]
            half = float(np.median(depth[pts[path, 0], pts[path, 1]]))
            heading = tail_heading(line, half, look)
            if heading is not None:
                ends.append((line[-1], heading, half))
        return ends, sum(length for _, length, _ in accepted) * res, joined_any

    def bridge(self, end: OpenEnd, others) -> tuple[OpenEnd, float] | None:
        """The nearest open end facing this one across a gap of at most ``gap_max_m``, joined to it."""
        cfg, res = self.cfg, self.res
        best = None
        for other in others:
            across = other.point - end.point
            distance = float(np.linalg.norm(across))
            gap = distance - end.half - other.half
            if distance == 0 or gap > cfg.gap_max_m / res:
                continue
            if _angle(across, end.heading) > cfg.cone_deg or _angle(other.heading, -end.heading) > cfg.turn_deg:
                continue
            if best is None or (distance, other.id) < (best[0], best[1].id):
                best = (distance, other)
        if best is None:
            return None
        distance, other = best
        t = np.linspace(0, 1, max(2, int(distance * 2)))[:, None]
        p0, p3 = end.point, other.point
        p1, p2 = p0 + end.heading * distance / 3, p3 + other.heading * distance / 3
        curve = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3
        half = (end.half + other.half) / 2
        pad = int(math.ceil(half)) + 2
        c0, r0 = (np.floor(curve.min(axis=0)).astype(int) - pad)
        c1, r1 = (np.ceil(curve.max(axis=0)).astype(int) + pad)
        c0, r0 = max(0, c0), max(0, r0)
        c1, r1 = min(self.frame.width, c1), min(self.frame.height, r1)
        cells = np.floor(curve).astype(int) - (c0, r0)
        cells = cells[(cells[:, 0] >= 0) & (cells[:, 1] >= 0) & (cells[:, 0] < c1 - c0) & (cells[:, 1] < r1 - r0)]
        line = np.zeros((r1 - r0, c1 - c0), bool)
        line[cells[:, 1], cells[:, 0]] = True
        data = self.valid(r0, c0, r1 - r0, c1 - c0)
        if not data[line].all():                              # never bridge across missing imagery
            return None
        rows, cols = slice(r0, r1), slice(c0, c1)
        strip = (ndi.distance_transform_edt(~line) <= half - 0.5) & data & ~self.known(rows, cols)
        self.result.bridged[rows, cols] |= strip
        return other, max(0.0, distance - end.half - other.half) * res


def trace(graph, mask: np.ndarray, frame, source, segmenter, valid, resolution: float,
          cfg: TraceConfig | None = None, confidence: np.ndarray | None = None, progress=None,
          min_len_m: float = 8.0) -> TraceResult:
    """Follow every open end of ``graph``. ``confidence`` (if given) is raised in place where road is added."""
    cfg = cfg or TraceConfig()
    say = progress or (lambda message: None)
    tracer = _Tracer(mask, confidence, frame, source, segmenter, valid, resolution, cfg)
    waiting = {end.id: end for end in open_ends(graph, resolution, cfg, min_len_m)}
    say(f"tracing: {len(waiting)} open ends")
    queue = deque(sorted(waiting))
    next_id = max(waiting, default=0) + 1
    steps = Counter()
    started = reported = time.monotonic()

    def note(end, outcome, **more):
        E, N = frame.transform(source.transform) @ tuple(end.point)
        tracer.result.log.append({"end": end.origin, "step": end.steps, "E": round(E, 1), "N": round(N, 1),
                                  "outcome": outcome, **more})

    while queue:
        end = waiting.get(queue.popleft())
        if end is None:                                       # already joined from the other side
            continue
        if tracer.near_edge(end.point):
            note(end, "stopped-edge")                         # it stays available as the target of a bridge
            continue
        if (tracer.result.chips >= cfg.max_chips or steps[end.origin] >= cfg.max_steps
                or time.monotonic() - started > cfg.time_budget_s):
            note(end, "stopped-budget")
            continue
        steps[end.origin] += 1
        found = tracer.extend(end)
        if found is not None:
            ends, length, joined = found
            del waiting[end.id]
            note(end, "extended", added_m=round(length, 1))
            if joined:
                note(end, "stopped-loop")
            for point, heading, half in ends:
                waiting[next_id] = OpenEnd(next_id, point, heading, half, end.origin, end.steps + 1)
                queue.append(next_id)
                next_id += 1
        else:
            joined = tracer.bridge(end, [o for k, o in waiting.items() if k != end.id])
            if joined is None:
                note(end, "stopped-no-road")
            else:
                other, length = joined
                note(end, "bridged", bridged_m=round(length, 1), to_end=other.origin)
                del waiting[end.id], waiting[other.id]
        if time.monotonic() - reported >= 20:
            reported = time.monotonic()
            say(f"tracing: {tracer.result.chips} windows, {len(queue)} ends waiting")
    tracer.result.added &= ~mask
    return tracer.result
