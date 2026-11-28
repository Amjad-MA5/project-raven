"""Road-guided navigation between neighbouring on-demand source tiles.

SAM inference is provided by the repository's segment-lidar package and is
loaded only when road following is requested. The cache keeps road edge
profiles and small compressed previews.
"""
from __future__ import annotations

import base64
import io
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
            return self._remember(key, profile)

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
        min_x, max_y = float(xyz[:, 0].min()), float(xyz[:, 1].max())
        image_bounds = [
            min_x, max_y - image.shape[0] * model.resolution,
            min_x + image.shape[1] * model.resolution, max_y,
        ]
        preview = self._preview(image, 144)
        mask = labels > 0
        image[mask] = image[mask] * 0.35 + np.array([43, 223, 192]) * 0.65
        profile = {
            "preview": preview, "marked": self._preview(image, 512), "image_bounds": image_bounds,
            "tile": int(number), "row": int(row), "col": int(col), "road_points": int(len(road_xy)),
            "bounds": bounds, "cells": cells,
        }

        return self._remember(key, profile)

    def _remember(self, key, profile):
        self._cache[key] = profile
        self._cache.move_to_end(key)
        while len(self._cache) > self._profile_cache_size:
            self._cache.popitem(last=False)
        return profile

    @staticmethod
    def _preview(image, pixels):
        from PIL import Image

        thumbnail = Image.fromarray(image)
        thumbnail.thumbnail((pixels, pixels), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        thumbnail.save(buffer, format="JPEG", quality=85)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    def _edge_bins(self, profile: dict, direction: str, boundary: float, size: float) -> np.ndarray:
        cells = profile["cells"]
        if not len(cells):
            return np.empty(0, dtype=np.int64)
        axis = 0 if direction in ("east", "west") else 1
        lateral_axis = 1 - axis
        margin = min(self._edge_margin_m, size * 0.15)
        centres = (cells[:, axis] + 0.5) * self._lateral_bin_m
        return np.unique(cells[np.abs(centres - boundary) <= margin, lateral_axis])

    def next_tile(self, number: int, size: float, stride: float | None = None,
                  previous: int | None = None, *, aerial: bool = False) -> dict:
        """Return the strongest continuation or the full aerial view with all exits."""
        with self._lock:
            return self._connections(number, size, stride, previous, aerial)

    def _connections(self, number, size, stride, previous, aerial):
        tiles = self.ondemand.tile_list(size, stride)
        if not 0 <= number < len(tiles):
            raise RoadNavigationError(f"tile {number} does not exist for this grid")
        current = self._profile(tiles[number], size, stride)
        if "bounds" not in current:
            raise RoadNavigationError(f"tile {number} contains no points")
        if not aerial and not current["road_points"]:
            raise RoadNavigationError(f"SAM 3 did not detect road in tile {number}")

        row, col = current["row"], current["col"]
        offsets = {"north": (-1, 0, 3), "south": (1, 0, 1),
                   "east": (0, 1, 2), "west": (0, -1, 0)}
        by_cell = {(item[1], item[2]): (i, item) for i, item in enumerate(tiles)}
        heading = (0, 0)
        if previous is not None and 0 <= previous < len(tiles):
            _, prev_row, prev_col, _, _ = tiles[previous]
            heading = row - prev_row, col - prev_col

        neighbors, exits, candidates = [], [], []
        x0, y0, x1, y1 = current["bounds"]
        for direction, (dr, dc, boundary_index) in offsets.items():
            entry = by_cell.get((row + dr, col + dc))
            if entry is None or (not aerial and entry[0] == previous):
                continue
            target, item = entry
            boundary = current["bounds"][boundary_index]
            bins = self._edge_bins(current, direction, boundary, size)
            if not aerial and not len(bins):
                continue
            other = self._profile(item, size, stride)
            if aerial and "preview" in other:
                neighbors.append({"image": other["preview"], "bounds": other["image_bounds"]})
            other_bins = self._edge_bins(other, direction, boundary, size)
            matched = bins[np.isin(bins, np.concatenate((other_bins - 1, other_bins, other_bins + 1)))]
            if not len(matched):
                continue
            coverage = len(matched) / min(len(bins), len(other_bins))
            result = {"tile": target, "direction": direction, "road_points": other["road_points"],
                      "matched_edge_bins": len(matched), "edge_coverage": coverage}
            score = coverage + 0.1 * (dr * heading[0] + dc * heading[1])
            candidates.append((score, len(matched), result))
            if aerial:
                # Each group of matching bins marks a separate crossing on this edge.
                for crossing in np.split(matched, np.flatnonzero(np.diff(matched) > 2) + 1):
                    along = (float(np.median(crossing)) + 0.5) * self._lateral_bin_m
                    x, y = (along, boundary) if dr else (boundary, along)
                    exits.append({**result, "x": float(np.clip(x, x0, x1)),
                                  "y": float(np.clip(y, y0, y1))})

        if aerial:
            return {"bounds": current["bounds"], "image": current["marked"],
                    "image_bounds": current["image_bounds"], "neighbors": neighbors,
                    "road_points": current["road_points"], "exits": exits}
        if candidates:
            return max(candidates, key=lambda item: item[:2])[2]
        if previous is not None:
            return {"tile": None, "reason": f"no connected road continues beyond tile {number}"}
        return {"tile": None, "reason": f"no neighboring tile continues the road from tile {number}"}
