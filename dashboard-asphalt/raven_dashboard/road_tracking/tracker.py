"""Keep track of road instances across chips: stable global track ids and per-track quantities.

Each analysed chip yields instances whose labels are local to the chip. The tracker gives
every one a *node*, joins nodes of neighbouring chips whose roads run into each other
across the shared core edge (same detail level, headings within ``turn_deg``), and reports
the joined nodes as one *track* with a stable id (the smallest node id), a length, an area
and a centre line in raster pixels / map coordinates.

Limits: chips of different detail levels are not linked; a bend that is spread over a chip
edge is judged only by the heading at the edge.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field

import numpy as np

from .turns import SplitResult, angle_diff

SIDES = ("left", "right", "top", "bottom")


@dataclass
class Node:
    id: int
    chip: tuple[int, int, int]           # level, i, j
    label: int
    parent: int
    length_m: float
    area_m2: float
    score: float
    path: np.ndarray                     # (n, 2) raster pixels (x, y)
    contacts: dict = field(default_factory=dict)   # side -> list[(lo, hi, axis angle or None)]
    osm_edge_id: int | None = None


class RoadTracker:
    def __init__(self, core: int, resolution: float, transform=None, turn_deg: float = 30.0, edge_m: float = 12.0):
        self.core, self.resolution, self.turn = core, float(resolution), math.radians(turn_deg)
        self.transform = tuple(transform) if transform is not None else None     # affine a,b,c,d,e,f
        self.edge_m = edge_m
        self._lock = threading.RLock()
        self._nodes: dict[int, Node] = {}
        self._by_chip: dict[tuple, dict[int, int]] = {}                        # chip -> {label: node id}
        self._root: dict[int, int] = {}
        self._osm_nodes: dict[int, int] = {}
        self._next = 1

    # ---- union-find (root = smallest id) ----------------------------------------
    def _find(self, a: int) -> int:
        while self._root[a] != a:
            self._root[a] = self._root[self._root[a]]
            a = self._root[a]
        return a

    def _union(self, a: int, b: int):
        a, b = self._find(a), self._find(b)
        if a != b:
            self._root[max(a, b)] = min(a, b)

    # ---- ingestion -------------------------------------------------------------------
    def ingest(self, chip, split: SplitResult, *, osm_edges: dict[int, int] | None = None) -> dict[int, int]:
        """Register one chip's instances; returns ``{local label: track id}``."""
        level = chip.level
        key = (chip.level, chip.i, chip.j)
        with self._lock:
            if key in self._by_chip:
                return self.track_map(chip)
            ids = {}
            x0, y0 = chip.core[0], chip.core[1]
            mpp = self.resolution * level
            for label, st in split.stretches.items():
                osm_edge_id = (osm_edges or {}).get(label)
                node = Node(self._next, key, label, st.parent, st.length_px * mpp,
                            st.area_px * mpp * mpp, st.score,
                            (st.path * level + [x0, y0]) if len(st.path) else np.zeros((0, 2)),
                            osm_edge_id=osm_edge_id)
                node.contacts = self._contacts(split.labels, label, st.path)
                self._nodes[node.id] = node
                self._root[node.id] = node.id
                ids[label] = node.id
                if osm_edge_id is not None:
                    previous = self._osm_nodes.setdefault(osm_edge_id, node.id)
                    self._union(node.id, previous)
                self._next += 1
            self._by_chip[key] = ids
            for side, (di, dj, other) in {"right": (1, 0, "left"), "left": (-1, 0, "right"),
                                          "bottom": (0, 1, "top"), "top": (0, -1, "bottom")}.items():
                neighbour = self._by_chip.get((level, chip.i + di, chip.j + dj))
                if not neighbour:
                    continue
                for a in ids.values():
                    for b in neighbour.values():
                        if self._joined(self._nodes[a].contacts.get(side, ()), self._nodes[b].contacts.get(other, ())):
                            self._union(a, b)
            return self.track_map(chip)

    def _contacts(self, labels: np.ndarray, label: int, path: np.ndarray) -> dict:
        n = labels.shape[0]
        lines = {"left": labels[:, 0], "right": labels[:, -1], "top": labels[0, :], "bottom": labels[-1, :]}
        near = self.edge_m / self.resolution                      # in core pixels at this level: refined by caller scale
        out = {}
        for side, line in lines.items():
            hit = np.nonzero(line == label)[0]
            if not len(hit):
                continue
            runs = np.split(hit, np.nonzero(np.diff(hit) > 1)[0] + 1)
            axis = self._axis(path, side, n)
            out[side] = [(int(r[0]), int(r[-1]), axis) for r in runs]
        return out

    def _axis(self, path: np.ndarray, side: str, n: int):
        """Direction (mod pi) of the centre line within a short distance of a core edge."""
        if len(path) < 2:
            return None
        dist = {"left": path[:, 0], "right": n - 1 - path[:, 0], "top": path[:, 1], "bottom": n - 1 - path[:, 1]}[side]
        close = path[dist <= max(8.0, n * 0.03)]
        if len(close) < 3:
            close = path[np.argsort(dist)[:3]]
        c = close - close.mean(0)
        if not c.any():
            return None
        vx, vy = np.linalg.svd(c, full_matrices=False)[2][0]
        return math.atan2(vy, vx) % math.pi

    def _joined(self, mine, theirs) -> bool:
        for lo, hi, ax in mine:
            for lo2, hi2, ax2 in theirs:
                if lo <= hi2 + 2 and lo2 <= hi + 2:
                    if ax is None or ax2 is None:
                        return True
                    d = abs(angle_diff(ax, ax2))
                    d = min(d, math.pi - d)
                    if d <= self.turn:
                        return True
        return False

    # ---- queries ----------------------------------------------------------------------
    def track_map(self, chip) -> dict[int, int]:
        with self._lock:
            ids = self._by_chip.get((chip.level, chip.i, chip.j), {})
            return {label: self._find(nid) for label, nid in ids.items()}

    def tracks(self) -> list[dict]:
        with self._lock:
            groups: dict[int, list[Node]] = {}
            for nid, node in self._nodes.items():
                groups.setdefault(self._find(nid), []).append(node)
            out = []
            for tid in sorted(groups):
                nodes = groups[tid]
                area = sum(n.area_m2 for n in nodes)
                osm_edge_ids = sorted({n.osm_edge_id for n in nodes if n.osm_edge_id is not None})
                track = {
                    "id": tid, "chips": sorted({"/".join(map(str, n.chip)) for n in nodes}),
                    "pieces": len(nodes), "length_m": round(sum(n.length_m for n in nodes), 2),
                    "area_m2": round(area, 2),
                    "mean_score": round(sum(n.score * n.area_m2 for n in nodes) / area / 100, 3) if area else 0.0,
                    "lines": [self._world(n.path).tolist() for n in nodes if len(n.path) > 1]}
                if osm_edge_ids:
                    track["osm_edge_ids"] = osm_edge_ids
                out.append(track)
            return out

    def _world(self, px: np.ndarray) -> np.ndarray:
        if self.transform is None:
            return px
        a, b, c, d, e, f = self.transform
        return np.stack([a * px[:, 0] + b * px[:, 1] + c, d * px[:, 0] + e * px[:, 1] + f], axis=1).round(3)

    def summary(self) -> dict:
        tracks = self.tracks()
        return {"count": len(tracks), "length_m": round(sum(t["length_m"] for t in tracks), 1),
                "area_m2": round(sum(t["area_m2"] for t in tracks), 1)}

    def geojson(self, crs: str | None = None) -> dict:
        features = [{"type": "Feature",
                     "properties": {k: t[k] for k in ("id", "pieces", "length_m", "area_m2", "mean_score", "chips",
                                                          "osm_edge_ids") if k in t},
                     "geometry": {"type": "MultiLineString", "coordinates": t["lines"]}}
                    for t in self.tracks() if t["lines"]]
        doc = {"type": "FeatureCollection", "features": features}
        if crs:
            doc["crs"] = {"type": "name", "properties": {"name": crs}}
        return doc
