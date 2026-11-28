"""Road-guided navigation between neighbouring on-demand source tiles.

SAM inference is provided by the repository's segment-lidar package and is
loaded only when road following is requested. The cache keeps compact road
edge profiles, never the projected images or point batches.
"""
from __future__ import annotations

import sys
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .sampling import WindowTooLarge


class RoadNavigationError(ValueError):
    """A road-follow request could not find a usable next tile."""


class RoadNavigator:
    """Use segment-lidar's SAM 3 road prompt to choose a connected neighbour."""

    _edge_margin_m = 10.0
    _lateral_bin_m = 2.0
    _profile_cache_size = 64

    def __init__(self, ondemand):
        self.ondemand = ondemand
        self._model = None
        self._top_view = None
        self._cache: OrderedDict[tuple, dict] = OrderedDict()
        self._lock = threading.Lock()

    def _segment_lidar(self):
        if self._model is not None:
            return self._model, self._top_view

        # The repository keeps segment-lidar as a sibling package rather than
        # installing its optional SAM 3 extra into laz-loader's base env.
        sibling = Path(__file__).resolve().parents[2] / "segment-lidar"
        if sibling.is_dir() and str(sibling) not in sys.path:
            sys.path.insert(0, str(sibling))
        try:
            from segment_lidar import SamLidar, TopView
        except ImportError as exc:
            raise ImportError(
                "road following needs the segment-lidar package; use the repository's sam3 environment"
            ) from exc

        token = None
        try:
            from huggingface_hub import get_token

            token = get_token()
        except (ImportError, OSError):
            pass
        self._model = SamLidar(resolution=0.25, hf_token=token)
        self._top_view = TopView()
        return self._model, self._top_view

    def _profile(self, item, size: float, stride: float | None) -> dict:
        number, row, col, lo, hi = item
        key = (round(size, 6), None if stride is None else round(stride, 6), int(number))
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached

        source = self.ondemand.source
        try:
            batch = source.window(int_bounds=(lo, hi), max_decode=self.ondemand.limits["max_decode_points"])
        except WindowTooLarge as exc:
            raise RoadNavigationError(str(exc)) from None
        if not len(batch):
            profile = {"tile": int(number), "row": int(row), "col": int(col), "road_points": 0,
                       "cells": np.empty((0, 2), dtype=np.int64)}
            self._cache[key] = profile
            return profile

        if not {"red", "green", "blue"}.issubset(batch.dimensions):
            raise RoadNavigationError("road following needs RGB colour dimensions in the source tile")

        xyz = batch.xyz()
        rgb = np.column_stack((batch.field("red"), batch.field("green"), batch.field("blue")))
        scale = 255.0 if rgb.size and rgb.max() <= 255 else 65535.0
        points = np.column_stack((xyz, rgb / scale))

        model, top_view = self._segment_lidar()
        image = top_view.cloud_to_image(points, model.resolution)
        if image.shape[0] > 4096 or image.shape[1] > 4096 or image.shape[0] * image.shape[1] > 16_000_000:
            raise RoadNavigationError(
                "the projected tile is too large for road detection; choose a smaller tile or coarser resolution"
            )
        try:
            labels = model.segment_image(image, prompt="road")
        except ImportError as exc:
            raise ImportError(
                "road following needs SAM 3 dependencies; start laz-loader with `pixi run -e sam3 ll serve ...`"
            ) from exc
        point_labels = top_view.image_to_cloud(points, labels, model.resolution)
        road_xy = xyz[point_labels > 0, :2]
        scale_xy, offset_xy = source.scale[:2], source.offset[:2]
        bounds = (
            lo[0] * scale_xy[0] + offset_xy[0], lo[1] * scale_xy[1] + offset_xy[1],
            hi[0] * scale_xy[0] + offset_xy[0], hi[1] * scale_xy[1] + offset_xy[1],
        )
        cells = np.unique(np.floor(road_xy / self._lateral_bin_m).astype(np.int64), axis=0) if len(road_xy) else np.empty((0, 2), dtype=np.int64)
        profile = {
            "tile": int(number), "row": int(row), "col": int(col), "road_points": int(len(road_xy)),
            "bounds": bounds, "cells": cells,
        }

        self._cache[key] = profile
        self._cache.move_to_end(key)
        while len(self._cache) > self._profile_cache_size:
            self._cache.popitem(last=False)
        return profile

    @staticmethod
    def _matched_bins(a: np.ndarray, b: np.ndarray) -> int:
        if not len(a) or not len(b):
            return 0
        extended = np.concatenate((b - 1, b, b + 1))
        return int(np.count_nonzero(np.isin(a, extended)))

    def _edge_bins(self, profile: dict, direction: str, boundary: float, size: float) -> np.ndarray:
        cells = profile["cells"]
        if not len(cells):
            return np.empty(0, dtype=np.int64)
        axis = 0 if direction in ("east", "west") else 1
        lateral_axis = 1 - axis
        margin = min(self._edge_margin_m, size * 0.15)
        centres = (cells[:, axis] + 0.5) * self._lateral_bin_m
        return np.unique(cells[np.abs(centres - boundary) <= margin, lateral_axis])

    def next_tile(self, number: int, size: float, stride: float | None = None, previous: int | None = None) -> dict:
        """Return the adjacent tile whose detected road best continues this tile's road."""
        with self._lock:
            tiles = self.ondemand.tile_list(size, stride)
            # Browser tile numbers are positions in tile_list(), whose rows and
            # columns retain the full grid coordinates and can skip empty cells.
            by_number = {number: item for number, item in enumerate(tiles)}
            if number not in by_number:
                raise RoadNavigationError(f"tile {number} does not exist for this grid")
            current_item = by_number[number]
            current = self._profile(current_item, size, stride)
            if not current["road_points"]:
                raise RoadNavigationError(f"SAM 3 did not detect road in tile {number}")

            offsets = {"north": (-1, 0), "south": (1, 0), "east": (0, 1), "west": (0, -1)}
            heading = None
            if previous in by_number:
                previous_item = by_number[previous]
                heading = (
                    current["row"] - int(previous_item[1]),
                    current["col"] - int(previous_item[2]),
                )
            candidates = []
            for candidate_number, item in enumerate(tiles):
                row, col = int(item[1]), int(item[2])
                if candidate_number == number or candidate_number == previous:
                    continue
                direction = next((name for name, (dr, dc) in offsets.items()
                                  if row - current["row"] == dr and col - current["col"] == dc), None)
                if direction is None:
                    continue
                other = self._profile(item, size, stride)
                boundary_index = {"west": 0, "south": 1, "east": 2, "north": 3}[direction]
                boundary = current["bounds"][boundary_index]
                current_bins = self._edge_bins(current, direction, boundary, size)
                other_bins = self._edge_bins(other, direction, boundary, size)
                matched = self._matched_bins(current_bins, other_bins)
                if matched:
                    coverage = matched / max(1, min(len(current_bins), len(other_bins)))
                    dr, dc = offsets[direction]
                    forwardness = dr * heading[0] + dc * heading[1] if heading else 0
                    candidates.append((coverage + 0.1 * forwardness, coverage, matched, candidate_number, direction, other))

            if not candidates:
                if previous is not None:
                    return {"tile": None, "reason": f"no connected road continues beyond tile {number}"}
                return {"tile": None, "reason": f"no neighboring tile continues the road from tile {number}"}

            _, coverage, matched, target, direction, other = max(candidates, key=lambda c: (c[0], c[2]))
            return {
                "tile": int(target),
                "direction": direction,
                "road_points": int(other["road_points"]),
                "matched_edge_bins": int(matched),
                "edge_coverage": float(coverage),
            }
