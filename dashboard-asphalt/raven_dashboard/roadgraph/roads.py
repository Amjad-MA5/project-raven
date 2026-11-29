"""A built road graph, loaded read-only: what the dashboard serves in graph mode."""
from __future__ import annotations

import io
import json
import math
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window

from ..road_tracking import grid
from .graph import Node
from .raster import Frame
from .stretches import Stretch

OCCUPANCY = 64               # frame pixels per cell of the "is there road here" map
CACHE = 400
VIEW_LIMIT = 150             # chips listed for one view when it is wider than the live analysis allows
MAX_ID = 65535               # ids travel in the red and green channels of a PNG


def _png(array: np.ndarray) -> bytes:
    out = io.BytesIO()
    Image.fromarray(array).save(out, format="PNG")
    return out.getvalue()


class RoadGraph:
    def __init__(self, folder: Path, document: dict):
        self.folder = Path(folder)
        self.source = document["source"]
        self.frame = Frame(**document["frame"])
        self.note = document.get("note", "")
        self.design = document.get("design")
        self.osm = document.get("osm")
        a, b, c, d, e, f = self.source["transform"]
        x0, y0, level = self.frame.x0, self.frame.y0, self.frame.level
        self.transform = (a * level, b * level, a * x0 + b * y0 + c, d * level, e * level, d * x0 + e * y0 + f)
        self.resolution = float(self.source["resolution"]) * level
        self.stretches = [Stretch(
            r["id"], r["edge_id"], r["index"], r["component"], r["from_node"], r["to_node"],
            np.asarray(r["path"], float).reshape(-1, 2), np.zeros((0, 2)), r["length_m"], r["mean_width_m"],
            r["mean_score"], r["pixel_count"], r["area_m2"], r["bridged_length_m"], r["bridged_area_m2"],
            r.get("design_share"), r.get("design_area_m2"))
            for r in document["stretches"]]
        self.nodes = [Node(n["id"], n["x"], n["y"], n["kind"], n["component"]) for n in document["nodes"]]
        if self.osm is None and self.stretches and max(s.id for s in self.stretches) > MAX_ID:
            raise ValueError(f"more than {MAX_ID} stretches: the dashboard cannot show this graph")
        self._lock = threading.Lock()
        self._tracks = None
        self._labels = None
        if self.osm is not None:
            return
        self._labels = rasterio.open(self.folder / "labels.tif")
        if (self._labels.height, self._labels.width) != self.frame.shape:
            raise ValueError("labels.tif does not match graph.json")
        self._score = np.zeros(MAX_ID + 1, np.uint8)
        for s in self.stretches:
            self._score[s.id] = max(1, min(100, round(s.score * 100)))      # bridged-only stretches stay visible
        self._occupied = self._occupancy()
        self._cache: OrderedDict = OrderedDict()

    @classmethod
    def load(cls, out_dir) -> "RoadGraph":
        folder = Path(out_dir).expanduser()
        graph = folder / "graph.json"
        if not graph.is_file():
            raise ValueError(f"{folder} holds no finished road graph (graph.json is missing)")
        document = json.loads(graph.read_text())
        if "osm" not in document and not (folder / "labels.tif").is_file():
            raise ValueError(f"{folder} holds no finished road graph (labels.tif is missing)")
        return cls(folder, document)

    def close(self):
        with self._lock:
            if self._labels is not None:
                self._labels.close()

    def _occupancy(self) -> np.ndarray:
        shape = (-(-self.frame.height // OCCUPANCY), -(-self.frame.width // OCCUPANCY))
        cells = np.zeros(shape, bool)
        for _, window in self._labels.block_windows(1):
            block = self._labels.read(1, window=window)
            rows, cols = np.nonzero(block)
            cells[(rows + window.row_off) // OCCUPANCY, (cols + window.col_off) // OCCUPANCY] = True
        return cells

    def has_road(self, chip) -> bool:
        if self._labels is None:
            return False
        x0, y0, x1, y1 = chip.core
        step = OCCUPANCY * self.frame.level
        c0, c1 = max(0, (x0 - self.frame.x0) // step), -(-(x1 - self.frame.x0) // step)
        r0, r1 = max(0, (y0 - self.frame.y0) // step), -(-(y1 - self.frame.y0) // step)
        return c1 > 0 and r1 > 0 and bool(self._occupied[r0:r1, c0:c1].any())

    # ---- chip images ----------------------------------------------------------------
    def labels_chip(self, chip) -> np.ndarray:
        """Stretch ids over one chip core at the chip's resolution (nearest pixel)."""
        out = np.zeros((grid.CORE, grid.CORE), np.int64)
        frame = self.frame

        def index(start, origin, size):
            centres = start + (np.arange(grid.CORE) + 0.5) * chip.level
            at = np.floor((centres - origin) / frame.level).astype(int)
            return at, (at >= 0) & (at < size)

        cols, in_x = index(chip.core[0], frame.x0, frame.width)
        rows, in_y = index(chip.core[1], frame.y0, frame.height)
        if self._labels is None or not in_x.any() or not in_y.any():
            return out
        c0, c1 = cols[in_x][0], cols[in_x][-1] + 1
        r0, r1 = rows[in_y][0], rows[in_y][-1] + 1
        with self._lock:
            block = self._labels.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
        out[np.ix_(in_y, in_x)] = block[np.ix_(rows[in_y] - r0, cols[in_x] - c0)]
        return out

    def _images(self, chip):
        """``(labels PNG, confidence PNG)`` of a chip, or None where it has no road."""
        if self._labels is None:
            return None
        with self._lock:
            if chip in self._cache:
                self._cache.move_to_end(chip)
                return self._cache[chip]
        images = None
        if self.has_road(chip):
            ids = self.labels_chip(chip)
            if ids.any():
                encoded = np.zeros((*ids.shape, 3), np.uint8)
                encoded[..., 0], encoded[..., 1] = ids & 255, ids >> 8
                images = _png(encoded), _png(self._score[ids])
        with self._lock:
            self._cache[chip] = images
            while len(self._cache) > CACHE:
                self._cache.popitem(last=False)
        return images

    def labels_png(self, chip) -> bytes | None:
        """RGB PNG of one chip core with stretch id = red + 256 * green."""
        images = self._images(chip)
        return None if images is None else images[0]

    def confidence_png(self, chip) -> bytes | None:
        """Grey PNG: each road pixel holds its stretch's mean score (percent)."""
        images = self._images(chip)
        return None if images is None else images[1]

    # ---- what the page asks for -----------------------------------------------------
    def request(self, view, coverage, level: int | None = None) -> dict:
        """The answer to ``/api/segment`` in graph mode; same shape as the live analyzer's."""
        if self.osm is not None:
            return {"mode": "vector", "level": None, "chips": [], "masks": [], "segmenter": "graph",
                    "pending": 0, "summary": self.summary(), "error": None,
                    "model": {"state": "ready", "message": "OpenStreetMap road graph"}}
        used, chips = grid.plan_view(view, coverage, level)
        if used is None:                                       # the graph is precomputed: show it however far out
            for used in grid.LEVELS if level is None else (level,):
                chips = grid.chips_in_view(view, used, coverage, VIEW_LIMIT)
                if chips is not None:
                    break
            else:
                used, chips = None, []
        summary = self.summary()
        message = f"Road graph (precomputed): {summary['count']} stretches"
        common = {"segmenter": "graph", "pending": 0, "summary": summary, "error": None,
                  "model": {"state": "ready", "message": message}}
        if used is None:
            return {"mode": "overview", "level": None, "chips": [], "masks": [], **common}
        masks = [{"id": c.id, "level": c.level, "core": c.core, "segmenter": "graph", "tracks": {}}
                 for c in chips if self.has_road(c)]
        return {"mode": "detail", "level": used, "masks": masks,
                "chips": [{"id": c.id, "core": c.core, "state": "done"} for c in chips], **common}

    def _world(self, path: np.ndarray) -> list:
        a, b, c, d, e, f = self.transform
        return np.stack([a * path[:, 0] + b * path[:, 1] + c, d * path[:, 0] + e * path[:, 1] + f], axis=1).round(3).tolist()

    def _chips_of(self, path: np.ndarray) -> list[str]:
        """Ids of the fine-level chips whose core the centre line crosses."""
        if not len(path):
            return []
        step = grid.CORE * self.frame.level
        points = [path]
        for a, b in zip(path[:-1], path[1:]):
            n = int(math.hypot(*(b - a)) // (grid.CORE / 4))
            if n:
                points.append(a + (b - a) * (np.arange(1, n + 1) / (n + 1))[:, None])
        cells = np.unique((self.frame.to_raster(np.vstack(points)) // step).astype(int), axis=0)
        return sorted(f"{self.frame.level}/{i}/{j}" for i, j in cells)

    def tracks(self) -> list[dict]:
        """One entry per stretch, with the keys of ``RoadTracker.tracks()`` (plus widths and bridging)."""
        if self._tracks is None and self.osm is not None:
            self._tracks = [{
                "id": s.id, "chips": self._chips_of(s.path), "pieces": 1, "length_m": s.length_m,
                "lines": [self._world(s.path)], "from_node": s.from_node, "to_node": s.to_node,
                "component": s.component, "osm": self.osm["edges"][str(s.id)],
            } for s in self.stretches]
        if self._tracks is None:
            self._tracks = [{
                "id": s.id, "chips": self._chips_of(s.path), "pieces": 1, "length_m": s.length_m,
                "area_m2": s.area_m2, "mean_score": round(s.score, 3),
                "lines": [self._world(s.path)] if len(s.path) > 1 else [],
                "width_m": s.width_m, "bridged_length_m": s.bridged_length_m,
                **({} if s.design_share is None else {"design_share": s.design_share})} for s in self.stretches]
        return self._tracks

    def summary(self) -> dict:
        found = {"count": len(self.stretches), "length_m": round(sum(s.length_m for s in self.stretches), 1),
                 "area_m2": None if self.osm is not None else round(sum(s.area_m2 for s in self.stretches), 1)}
        if self.osm is not None:
            found["osm"] = {k: self.osm[k] for k in ("attribution", "license_url")}
        if self.design:
            found["design"] = self.design
        return found

    def geojson(self) -> dict:
        keys = ("id", "pieces", "length_m", "area_m2", "mean_score", "chips", "width_m", "bridged_length_m")
        document = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {k: t[k] for k in (*keys, "design_share", "osm", "from_node", "to_node", "component") if k in t},
             "geometry": {"type": "MultiLineString", "coordinates": t["lines"]}} for t in self.tracks() if t["lines"]]}
        if self.osm is not None:
            document["osm"] = self.summary()["osm"]
        if self.source.get("crs"):
            document["crs"] = {"type": "name", "properties": {"name": self.source["crs"]}}
        return document
