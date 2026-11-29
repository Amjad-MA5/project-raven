"""Road area between user-drawn cuts: an outline of the mask on the map, or a two-survey comparison."""
from __future__ import annotations

import io
import math
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from affine import Affine
from PIL import Image
from rasterio.warp import transform as transform_points

from .road_tracking.analyzer import SCORE_FLOOR
from .road_tracking.harness import RoadSegmentation
from .road_tracking.grid import ANALYSIS_LEVEL, CORE, Chip, Coverage
from .roadgraph.mosaic import build_mosaic
from .roadgraph.raster import Frame

MAX_AREA_CHIPS = 16
MAX_OUTLINE_CHIPS = 144      # largest mosaic of cached masks to outline (about 900 m square on the K158 imagery)
OUTLINE_TOLERANCE_M = 0.5    # how far the simplified polygon may leave the mask edge
MIN_HOLE_M2 = 10.0           # smaller gaps in the mask count as road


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


def _between_cuts(road: np.ndarray, cut_masks: list, pixel: tuple[int, int]) -> np.ndarray:
    """The part of a road mask holding ``pixel`` (column, row) once the cuts have severed the road."""
    from scipy import ndimage as ndi

    eight = np.ones((3, 3), dtype=bool)
    base_labels, _ = ndi.label(road, structure=eight)
    for cut_mask in cut_masks:
        if not np.any(cut_mask & road):
            raise ValueError("a cut missed the asphalt mask; redraw it across the road")
        separated = ndi.label(road & ~cut_mask, structure=eight)[0]
        cut_components = np.unique(base_labels[cut_mask & road])
        split = any(np.unique(separated[base_labels == component]).size > 2
                    for component in cut_components if component)
        if not split:
            raise ValueError("draw each cut all the way across the road mask so it separates both sides")
    labels, _ = ndi.label(road & ~np.logical_or.reduce(cut_masks), structure=eight)
    col, row = pixel
    if not (0 <= row < road.shape[0] and 0 <= col < road.shape[1]):
        raise ValueError("selected road-mask side falls outside the analyzed area; zoom in and redraw")
    selected = int(labels[row, col])
    if not selected:
        raise ValueError("click inside the asphalt mask on the side you want to measure")
    return labels == selected


def _ring_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))) / 2


def _outline(region: np.ndarray, tolerance: float, min_hole: float) -> list[np.ndarray]:
    """Simplified rings ``(x, y)`` of one connected region, in pixels: the outer edge, then the larger holes."""
    from skimage.measure import approximate_polygon, find_contours

    rows, cols = np.nonzero(region)
    top, left = rows.min(), cols.min()
    crop = np.pad(region[top:rows.max() + 1, left:cols.max() + 1], 1)
    contours = find_contours(crop.astype(np.uint8), 0.5, fully_connected="high")
    contours.sort(key=_ring_area, reverse=True)
    rings = []
    for k, contour in enumerate(contours):
        if k and _ring_area(contour) < min_hole:
            continue
        simple = approximate_polygon(contour, tolerance)[:-1]        # the last point repeats the first
        if len(simple) < 3:
            simple = contour[:-1]
        # (row, column) of pixel centres in the padded crop -> (x, y) of pixel corners in the region
        rings.append(simple[:, ::-1] + (left - 0.5, top - 0.5))
    return rings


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

    def _selection(self, cuts, side, view, model, threshold):
        """Validate what the user drew; return ``(model, cut lines, side point, view)``."""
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
        return model, lines, side, view

    def outline(self, cuts, side, view, model: str | None = None, threshold: int = 50) -> dict:
        """Measure the road between the cuts as a simple polygon around the mask already on the map.

        Nothing is segmented: only the latest survey's cached chips are read. Polygons are in its raster pixels.
        """
        from rasterio.features import rasterize

        model, lines, side, view = self._selection(cuts, side, view, model, threshold)
        results = self.analyzer.cached_results(model)
        shown = {chip: png for chip, png in results.items() if png is not None
                 and chip.core[0] < view[2] and chip.core[2] > view[0]
                 and chip.core[1] < view[3] and chip.core[3] > view[1]}
        if not shown:
            raise ValueError("there is no road mask here yet; wait for it to appear, then redraw")
        i0, j0 = min(c.i for c in shown), min(c.j for c in shown)
        columns, rows = max(c.i for c in shown) - i0 + 1, max(c.j for c in shown) - j0 + 1
        if columns * rows > MAX_OUTLINE_CHIPS:
            raise ValueError("the visible road mask is too large to outline; zoom in and redraw")

        road = np.zeros((rows * CORE, columns * CORE), dtype=bool)
        for chip, png in shown.items():
            top, left = (chip.j - j0) * CORE, (chip.i - i0) * CORE
            road[top:top + CORE, left:left + CORE] = np.asarray(Image.open(io.BytesIO(png))) >= threshold

        level = ANALYSIS_LEVEL
        origin = np.array((i0, j0)) * CORE * level
        def to_mask(point):
            return (np.asarray(point, float) - origin) / level

        cut_masks = [rasterize([({"type": "LineString", "coordinates": [tuple(to_mask(p)) for p in cut]}, 1)],
                               out_shape=road.shape, transform=Affine.identity(), fill=0,
                               all_touched=True, dtype="uint8").astype(bool)
                     for cut in (lines[0], lines[-1])]
        region = _between_cuts(road, cut_masks, tuple(int(v) for v in np.floor(to_mask(side))))

        # A region running into a chip that was never segmented would be measured too small.
        for chip in shown:
            top, left = (chip.j - j0) * CORE, (chip.i - i0) * CORE
            part = region[top:top + CORE, left:left + CORE]
            for di, dj, edge in ((-1, 0, part[:, 0]), (1, 0, part[:, -1]), (0, -1, part[0]), (0, 1, part[-1])):
                neighbour = Chip(level, chip.i + di, chip.j + dj)
                known_empty = neighbour in results and results[neighbour] is None
                if edge.any() and neighbour not in shown and not known_empty and self.analyzer.needs(neighbour):
                    raise ValueError("the road between the cuts runs into an area without a mask yet; wait for "
                                     "the mask to finish, or clear the region, show the whole section and redraw")

        _, to_metres = self.latest.crs.linear_units_factor
        pixel_m2 = abs(self.latest.transform.determinant) * (level * to_metres) ** 2
        pixel_m = math.sqrt(pixel_m2)
        rings = _outline(region, OUTLINE_TOLERANCE_M / pixel_m, MIN_HOLE_M2 / pixel_m2)
        area = (_ring_area(rings[0]) - sum(map(_ring_area, rings[1:]))) * pixel_m2
        return {"area_m2": area, "mask_area_m2": int(region.sum()) * pixel_m2,
                "corners": sum(map(len, rings)),
                "rings": [(ring * level + origin).round(1).tolist() for ring in rings]}

    def start(self, cuts, side, view, model: str | None = None, threshold: int = 50) -> dict:
        model, lines, side, view = self._selection(cuts, side, view, model, threshold)
        chip_size = CORE * ANALYSIS_LEVEL
        columns = math.ceil((view[2] - view[0]) / chip_size) + 1
        rows = math.ceil((view[3] - view[1]) / chip_size) + 1
        if columns * rows > MAX_AREA_CHIPS:
            raise ValueError(f"to compare surveys the visible map must fit within {MAX_AREA_CHIPS} analysis chips; "
                             "clear the region, zoom in and redraw")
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
        from rasterio.features import rasterize

        with rasterio.open(latest_mask) as source:
            def in_source(points):
                eastings, northings = zip(*[self.latest.transform * point for point in points])
                if source.crs != self.latest.crs:
                    eastings, northings = transform_points(self.latest.crs, source.crs, eastings, northings)
                return list(zip(eastings, northings))

            road = source.read(1) > 0
            cut_masks = [rasterize(
                [({"type": "LineString", "coordinates": in_source(cut)}, 1)],
                out_shape=(source.height, source.width), transform=source.transform,
                fill=0, all_touched=True, dtype="uint8",
            ).astype(bool) for cut in (self._cuts[0], self._cuts[-1])]
            col, row = (~source.transform) * in_source([self._side])[0]
            selected = _between_cuts(road, cut_masks, (int(math.floor(col)), int(math.floor(row))))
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
                self._status = {"state": "done", "message": "Road-area comparison complete"}
        except Exception as exc:
            with self._lock:
                self._status = {"state": "error", "message": str(exc)}
