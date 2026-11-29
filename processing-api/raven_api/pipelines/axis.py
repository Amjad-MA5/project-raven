"""Stationing along the road axis: Raven bills per road section ("station_from" to "station_to", metres).

The axis is a GeoJSON LineString in the orthophoto's coordinate system, drawn from the start of the
stationing (0+000). The design files hold no alignment, so the axis comes from the planner or is drawn once.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Axis:
    def __init__(self, coords):
        self.xy = np.asarray(coords, dtype=float).reshape(-1, 2)
        if len(self.xy) < 2:
            raise ValueError("the axis needs at least two points")
        d = np.diff(self.xy, axis=0)
        self.lengths = np.hypot(d[:, 0], d[:, 1])
        if not np.all(self.lengths > 0):
            keep = np.concatenate([[True], self.lengths > 0])
            self.__init__(self.xy[keep])
            return
        self.cum = np.concatenate([[0.0], np.cumsum(self.lengths)])

    @property
    def length(self) -> float:
        return float(self.cum[-1])

    @classmethod
    def from_geojson(cls, path: str | Path) -> "Axis":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        geometries = []

        def collect(obj):
            kind = obj.get("type")
            if kind == "FeatureCollection":
                for f in obj.get("features", []):
                    collect(f)
            elif kind == "Feature":
                collect(obj.get("geometry") or {})
            elif kind == "LineString":
                geometries.append(obj["coordinates"])
            elif kind == "MultiLineString":
                geometries.extend(obj["coordinates"])

        collect(data)
        if not geometries:
            raise ValueError(f"{path}: no LineString found")
        line = max(geometries, key=len)
        return cls([p[:2] for p in line])

    def locate(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Station (metres along the axis) and distance from it, for each point."""
        p = np.column_stack([np.ravel(x), np.ravel(y)]).astype(float)
        a, d = self.xy[:-1], np.diff(self.xy, axis=0)
        stations, distances = np.empty(len(p)), np.empty(len(p))
        for start in range(0, len(p), 2048):
            q = p[start:start + 2048, None, :] - a[None]
            t = np.clip((q * d[None]).sum(-1) / (self.lengths ** 2)[None], 0, 1)
            gap = np.hypot(*(q - t[..., None] * d[None]).transpose(2, 0, 1))
            k = gap.argmin(axis=1)
            rows = np.arange(len(k))
            stations[start:start + len(k)] = self.cum[k] + t[rows, k] * self.lengths[k]
            distances[start:start + len(k)] = gap[rows, k]
        return stations, distances

    def sections(self, length_m: float) -> list[tuple[float, float]]:
        edges = list(np.arange(0.0, self.length, float(length_m))) + [self.length]
        return [(float(a), float(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]
