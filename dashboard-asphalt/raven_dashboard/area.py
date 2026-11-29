"""On-demand road-area comparison for an earlier/latest survey pair."""
from __future__ import annotations

import threading
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.warp import transform as transform_points

from .road_tracking.analyzer import SCORE_FLOOR
from .road_tracking.harness import RoadSegmentation
from .road_tracking.grid import ANALYSIS_LEVEL, CORE, Coverage
from .roadgraph.mosaic import build_mosaic
from .roadgraph.raster import Frame

MAX_AREA_CHIPS = 16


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
        self._status = {"state": "idle", "message": "Ready to calculate road area"}

    def start(self, cuts, side, view, model: str | None = None, threshold: int = 50) -> dict:
        model = model or self.analyzer.default_model
        if model not in self.analyzer.segmenters:
            raise ValueError(f"unknown segmentation method: {model}")
        if not isinstance(cuts, list) or not 2 <= len(cuts) <= 20:
            raise ValueError("draw at least two cuts across the road mask")
        if not isinstance(view, (list, tuple)) or len(view) != 4:
            raise ValueError("the visible map region is required")
        view = tuple(map(float, view))
        if not all(math.isfinite(v) for v in view) or view[0] >= view[2] or view[1] >= view[3]:
            raise ValueError("visible map region must have finite increasing bounds")
        if view[0] < 0 or view[1] < 0 or view[2] > self.latest.width or view[3] > self.latest.height:
            raise ValueError("visible map region must stay inside the latest survey")
        chip_size = CORE * ANALYSIS_LEVEL
        columns = math.ceil((view[2] - view[0]) / chip_size) + 1
        rows = math.ceil((view[3] - view[1]) / chip_size) + 1
        if columns * rows > MAX_AREA_CHIPS:
            raise ValueError(f"zoom in so the road section fits within {MAX_AREA_CHIPS} analysis chips, then redraw")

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
                if not (view[0] <= x <= view[2] and view[1] <= y <= view[3]):
                    raise ValueError("cuts must stay inside the visible map region")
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
        if not (view[0] <= side[0] <= view[2] and view[1] <= side[1] <= view[3]):
            raise ValueError("the selected side must be inside the visible map region")
        if isinstance(threshold, bool) or not isinstance(threshold, int) or not 0 <= threshold <= 100:
            raise ValueError("mask threshold must be an integer from 0 to 100")
        with self._lock:
            if self._status["state"] == "running":
                return dict(self._status)
            self._cuts, self._side, self._view = lines, side, view
            self._threshold = threshold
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
        """Select latest-survey road pixels between the first and last cut lines."""
        from scipy import ndimage as ndi
        from rasterio.features import rasterize

        with rasterio.open(latest_mask) as source:
            world_lines, line_masks = [], []
            for cut in (self._cuts[0], self._cuts[-1]):
                points = [self.latest.transform * point for point in cut]
                eastings, northings = zip(*points)
                if source.crs != self.latest.crs:
                    eastings, northings = transform_points(self.latest.crs, source.crs, eastings, northings)
                world_lines.append({"type": "LineString", "coordinates": list(zip(eastings, northings))})
            road = source.read(1) > 0
            base_labels, _ = ndi.label(road, structure=np.ones((3, 3), dtype=bool))
            for line in world_lines:
                cut_mask = rasterize(
                    [(line, 1)], out_shape=(source.height, source.width), transform=source.transform,
                    fill=0, all_touched=True, dtype="uint8",
                ).astype(bool)
                if not np.any(cut_mask & road):
                    raise ValueError("a cut missed the asphalt mask; redraw it across the road")
                separated = ndi.label(road & ~cut_mask, structure=np.ones((3, 3), dtype=bool))[0]
                cut_components = np.unique(base_labels[cut_mask & road])
                split = any(np.unique(separated[base_labels == component]).size > 2
                            for component in cut_components if component)
                if not split:
                    raise ValueError("draw each cut all the way across the road mask so it separates both sides")
                line_masks.append(cut_mask)
            barrier = np.logical_or.reduce(line_masks)
            labels, _ = ndi.label(road & ~barrier, structure=np.ones((3, 3), dtype=bool))

            side_world = self.latest.transform * self._side
            east, north = side_world
            if source.crs != self.latest.crs:
                east, north = transform_points(self.latest.crs, source.crs, [east], [north])
                east, north = east[0], north[0]
            col, row = (~source.transform) * (east, north)
            col, row = int(math.floor(col)), int(math.floor(row))
            if not (0 <= row < source.height and 0 <= col < source.width):
                raise ValueError("selected road-mask side falls outside the analyzed area; zoom in and redraw")
            selected = int(labels[row, col])
            if not selected:
                raise ValueError("click inside the asphalt mask on the side you want to measure")
            profile = source.profile.copy()
            profile.update(count=1, dtype="uint8", nodata=0, compress="deflate", predictor=1)
            with rasterio.open(output, "w", **profile) as destination:
                destination.write((labels == selected).astype("uint8"), 1)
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
                self._status = {"state": "done", "message": "Road-area comparison complete"}
        except Exception as exc:
            with self._lock:
                self._status = {"state": "error", "message": str(exc)}
