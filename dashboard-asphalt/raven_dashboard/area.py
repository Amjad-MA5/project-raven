"""Road area between user-drawn cuts: an outline of the mask on the map, or a two-survey comparison."""
from __future__ import annotations

import io
import math
import secrets
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from affine import Affine
from PIL import Image
from rasterio.warp import transform as transform_points

from .outline import Region, polygon, ring_area, trace
from .road_tracking.analyzer import SCORE_FLOOR
from .road_tracking.harness import RoadSegmentation
from .road_tracking.grid import ANALYSIS_LEVEL, CORE, Chip, Coverage
from .roadgraph.mosaic import build_mosaic
from .roadgraph.raster import Frame

MAX_AREA_CHIPS = 16
OUTLINE_TOLERANCE_M = 0.5    # how far the simplified polygon may leave the mask edge
MIN_HOLE_M2 = 10.0           # smaller gaps in the mask count as road
KEEP_MEASUREMENTS = 50       # measurements an invoice can still refer to


def _selection_key(model, lines, side, threshold):
    return model, threshold, tuple(map(tuple, lines)), tuple(side)


def _remember(store: OrderedDict, key, value):
    store[key] = value
    store.move_to_end(key)
    while len(store) > KEEP_MEASUREMENTS:
        store.popitem(last=False)


class RoadOnlySegmenter:
    """Wrap any dashboard method while removing its optional vehicle pixels."""

    def __init__(self, segmenter):
        self.segmenter = segmenter

    def segment(self, rgb, floor):
        result = self.segmenter.segment(rgb, floor)
        if isinstance(result, RoadSegmentation) and result.occlusions is not None:
            confidence = result.confidence.copy()
            confidence[result.occlusions] = 0
            return RoadSegmentation(confidence, result.instances, result.occlusions)
        return result


class RoadAreaCalculation:
    """Run matching method mosaics for both surveys and compare their road pixels."""

    def __init__(self, comparison, earlier, latest, analyzer):
        self.comparison = comparison
        self.earlier = earlier
        self.latest = latest
        self.analyzer = analyzer
        self._lock = threading.Lock()
        self._thread = None
        self._cuts = None
        self._side = None
        self._view = None
        self._threshold = 50
        self._key = None
        self._measurements: OrderedDict = OrderedDict()   # id -> what outline() found
        self._changes: OrderedDict = OrderedDict()        # selection -> two-survey comparison of it
        self._status = {"state": "idle", "message": "Ready to calculate road area"}

    def _selection(self, cuts, side, model, threshold):
        """Validate what the user drew; return ``(model, cut lines, side point)``."""
        model = model or self.analyzer.default_model
        if model not in self.analyzer.segmenters:
            raise ValueError(f"unknown segmentation method: {model}")
        if not isinstance(cuts, list) or not 2 <= len(cuts) <= 20:
            raise ValueError("draw at least two cuts across the road mask")
        lines, point_count = [], 0
        for cut in cuts:
            if not isinstance(cut, list) or not 2 <= len(cut) <= 500:
                raise ValueError("each cut needs 2 to 500 points")
            line = []
            for point in cut:
                if not isinstance(point, (list, tuple)) or len(point) != 2:
                    raise ValueError("cut points must be [x, y] pairs")
                x, y = map(float, point)
                if not math.isfinite(x) or not math.isfinite(y):
                    raise ValueError("cut points must be finite")
                if not (0 <= x <= self.latest.width and 0 <= y <= self.latest.height):
                    raise ValueError("cuts must stay inside the latest survey")
                line.append((x, y))
            point_count += len(line)
            lines.append(line)
        if point_count > 2000:
            raise ValueError("use fewer points across the cuts")
        if not isinstance(side, (list, tuple)) or len(side) != 2:
            raise ValueError("click the road-mask side you want to measure")
        side = tuple(map(float, side))
        if not all(math.isfinite(v) for v in side):
            raise ValueError("side point must be finite")
        if not (0 <= side[0] < self.latest.width and 0 <= side[1] < self.latest.height):
            raise ValueError("the selected side must be inside the latest survey")
        if isinstance(threshold, bool) or not isinstance(threshold, int) or not 0 <= threshold <= 100:
            raise ValueError("mask threshold must be an integer from 0 to 100")
        return model, lines, side

    def outline(self, cuts, side, model: str | None = None, threshold: int = 50) -> dict:
        """Measure the road between the cuts as a simple polygon around the mask already on the map.

        Nothing is segmented: only the latest survey's cached chips are read, however far apart. The answer
        holds either the polygon (raster pixels) and its area, or the ``missing`` chips still to be segmented.
        """
        model, lines, side = self._selection(cuts, side, model, threshold)
        results = self.analyzer.cached_results(model)
        level = ANALYSIS_LEVEL

        def load(i, j):
            png = results.get(Chip(level, i, j))
            return None if png is None else np.asarray(Image.open(io.BytesIO(png))) >= threshold

        def unknown(i, j):
            chip = Chip(level, i, j)
            return chip not in results and self.analyzer.needs(chip)

        region = Region(load, unknown, [np.asarray(line) / level for line in lines],
                        np.asarray(side) / level, CORE)
        if region.missing:
            return {"missing": [list(Chip(level, i, j).core) for i, j in sorted(region.missing)]}

        _, to_metres = self.latest.crs.linear_units_factor
        pixel_m2 = abs(self.latest.transform.determinant) * (level * to_metres) ** 2
        packed = region.masks()
        rings = polygon(trace(region, packed), OUTLINE_TOLERANCE_M / math.sqrt(pixel_m2), MIN_HOLE_M2 / pixel_m2)
        area = (ring_area(rings[0]) - sum(map(ring_area, rings[1:]))) * pixel_m2
        pixels = sum(int(region.mask(packed, key).sum()) for key in packed)
        pixel_rings = [(ring * level).round(1).tolist() for ring in rings]
        record = {
            "id": "area-" + secrets.token_hex(6), "key": _selection_key(model, lines, side, threshold),
            "method": getattr(self.analyzer.segmenters[model], "display_name", None) or model,
            "threshold": threshold, "area_m2": area, "mask_area_m2": pixels * pixel_m2,
            "rings_world": [[[round(v, 3) for v in self.latest.transform @ tuple(point)] for point in ring]
                            for ring in pixel_rings],
            "crs": self.latest.crs.to_string(),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with self._lock:
            _remember(self._measurements, record["id"], record)
        return {"measurement_id": record["id"], "area_m2": area, "mask_area_m2": pixels * pixel_m2,
                "corners": sum(map(len, rings)), "rings": pixel_rings}

    def measurement(self, measurement_id) -> dict | None:
        """A measurement ``outline`` made, with ``change``: the comparison of the same selection, or None."""
        if not isinstance(measurement_id, str):
            return None
        with self._lock:
            record = self._measurements.get(measurement_id)
            return None if record is None else {**record, "change": self._changes.get(record["key"])}

    def start(self, cuts, side, view, model: str | None = None, threshold: int = 50) -> dict:
        model, lines, side = self._selection(cuts, side, model, threshold)
        if not isinstance(view, (list, tuple)) or len(view) != 4:
            raise ValueError("the region to compare is required")
        view = tuple(map(float, view))
        if not all(math.isfinite(v) for v in view) or view[0] >= view[2] or view[1] >= view[3]:
            raise ValueError("the region to compare must have finite increasing bounds")
        if view[0] < 0 or view[1] < 0 or view[2] > self.latest.width or view[3] > self.latest.height:
            raise ValueError("the region to compare must stay inside the latest survey")
        if not all(view[0] <= x <= view[2] and view[1] <= y <= view[3]
                   for x, y in [side, *(point for line in lines for point in line)]):
            raise ValueError("all cuts and the selected side must be inside the region to compare; "
                             "measure the area first, or show them all on screen")
        chip_size = CORE * ANALYSIS_LEVEL
        columns = math.ceil((view[2] - view[0]) / chip_size) + 1
        rows = math.ceil((view[3] - view[1]) / chip_size) + 1
        if columns * rows > MAX_AREA_CHIPS:
            raise ValueError(f"the region is too large to compare: it must fit within {MAX_AREA_CHIPS} analysis "
                             "chips (about 225 m square); measuring the area has no such limit")
        with self._lock:
            if self._status["state"] == "running":
                return dict(self._status)
            self._cuts, self._side, self._view = lines, side, view
            self._threshold = threshold
            self._key = _selection_key(model, lines, side, threshold)
            self._changes.pop(self._key, None)
            name = getattr(self.analyzer.segmenters[model], "display_name", None) or model
            self._status = {"state": "running", "message": f"Waiting for {name} to load", "model": model}
            self._thread = threading.Thread(target=self._run, args=(model,), name="road-area", daemon=True)
            self._thread.start()
            return dict(self._status)

    def status(self) -> dict:
        with self._lock:
            result = dict(self._status)
        if self.comparison.road_change is not None:
            result["road_change"] = self.comparison.road_change
        return result

    def _message(self, message: str):
        with self._lock:
            self._status["message"] = message

    @staticmethod
    def _road_mask(confidence_path: Path, mask_path: Path, threshold: int):
        with rasterio.open(confidence_path) as source:
            profile = source.profile.copy()
            profile.update(count=1, dtype="uint8", compress="deflate", predictor=1)
            with rasterio.open(mask_path, "w", **profile) as destination:
                for _, window in source.block_windows(1):
                    confidence = source.read(1, window=window)
                    destination.write((confidence >= threshold).astype("uint8"), 1, window=window)

    def _view_bounds(self, source):
        x0, y0, x1, y1 = self._view
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        world = [self.latest.transform * point for point in corners]
        eastings, northings = zip(*world)
        if source.crs != self.latest.crs:
            eastings, northings = transform_points(self.latest.crs, source.crs, eastings, northings)
        pixels = [(~source.transform) * point for point in zip(eastings, northings)]
        return (min(p[0] for p in pixels), min(p[1] for p in pixels),
                max(p[0] for p in pixels), max(p[1] for p in pixels))

    def _build(self, source, label: str, output: Path, segmenter):
        self._message(f"Preparing {label} survey coverage")
        coverage = Coverage.from_source(source)
        bounds = self._view_bounds(source)
        frame = Frame.covering(source.width, source.height, ANALYSIS_LEVEL,
                               bounds=bounds, align=ANALYSIS_LEVEL)
        options = {}
        guide = self.analyzer.osm_guide if getattr(segmenter.segmenter, "osm_area", False) else None
        if guide is not None:
            def near_osm(chip):
                x0, y0, x1, y1 = chip.core
                corners = [source.transform * point for point in
                           ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
                if source.crs != self.latest.crs:
                    eastings, northings = zip(*corners)
                    corners = zip(*transform_points(source.crs, self.latest.crs, eastings, northings))
                return guide.has_roads_in_world(corners)

            options = {"offsets": ((0.0, 0.0),), "select": near_osm}
        build_mosaic(
            source, coverage, segmenter, level=ANALYSIS_LEVEL, out_path=output,
            floor=SCORE_FLOOR, frame=frame,
            progress=lambda message: self._message(f"{label} survey · {message}"),
            **options,
        )
        mask = output.with_name(f"{output.stem}-road.tif")
        self._road_mask(output, mask, self._threshold)
        output.unlink(missing_ok=True)
        return mask

    def _selected_region(self, latest_mask: Path, output: Path) -> Path:
        """Select the latest-survey road pixels on the chosen side of the cut lines."""
        with rasterio.open(latest_mask) as source:
            def in_source(points):
                eastings, northings = zip(*[self.latest.transform * point for point in points])
                if source.crs != self.latest.crs:
                    eastings, northings = transform_points(self.latest.crs, source.crs, eastings, northings)
                return list(zip(eastings, northings))

            road = source.read(1) > 0

            def to_mask(points):
                return [(~source.transform) * point for point in in_source(points)]

            def load(i, j):                                     # the mask as one chip as large as itself
                return road_square if (i, j) == (0, 0) else None

            side = max(road.shape)
            road_square = np.zeros((side, side), dtype=bool)
            road_square[:road.shape[0], :road.shape[1]] = road
            col, row = to_mask([self._side])[0]
            if not (0 <= row < road.shape[0] and 0 <= col < road.shape[1]):
                raise ValueError("the selected side falls outside the analyzed area; redraw the cuts")
            region = Region(load, lambda i, j: False, [to_mask(cut) for cut in self._cuts], (col, row), side)
            selected = region.mask(region.masks(), (0, 0))[:road.shape[0], :road.shape[1]]
            profile = source.profile.copy()
            profile.update(count=1, dtype="uint8", nodata=0, compress="deflate", predictor=1)
            with rasterio.open(output, "w", **profile) as destination:
                destination.write(selected.astype("uint8"), 1)
        return output

    def _run(self, model: str):
        try:
            state = self.analyzer.wait_for_model(model)
            if state["state"] != "ready":
                raise RuntimeError(state["message"])
            segmenter = RoadOnlySegmenter(self.analyzer.segmenters[model])
            with TemporaryDirectory(prefix="raven-area-") as directory:
                root = Path(directory)
                earlier_mask = self._build(self.earlier, "Earlier", root / "earlier-confidence.tif", segmenter)
                latest_mask = self._build(self.latest, "Latest", root / "latest-confidence.tif", segmenter)
                region_mask = self._selected_region(latest_mask, root / "selected-road-region.tif")
                self._message("Comparing road pixels on the shared image coverage")
                self.comparison.measure_roads(earlier_mask, latest_mask, region_mask=region_mask)
            with self._lock:
                _remember(self._changes, self._key, dict(self.comparison.road_change))
                self._status = {"state": "done", "message": "Road-area comparison complete"}
        except Exception as exc:
            with self._lock:
                self._status = {"state": "error", "message": str(exc)}
