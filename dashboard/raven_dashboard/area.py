"""On-demand SAM 3 road-area comparison for an earlier/latest survey pair."""
from __future__ import annotations

import threading
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.warp import transform as transform_points

from .road_tracking.analyzer import SCORE_FLOOR
from .road_tracking.detector import RoadSegmentation
from .road_tracking.grid import Coverage
from .roadgraph.mosaic import build_mosaic
from .roadgraph.raster import Frame


class RoadOnlySegmenter:
    """Use the dashboard's SAM 3 model while removing detected vehicle pixels."""

    def __init__(self, segmenter):
        self.segmenter = segmenter
        self.model_id = segmenter.model_id
        self.prompt = segmenter.prompt

    def segment(self, rgb, floor):
        result = self.segmenter.segment(rgb, floor)
        if isinstance(result, RoadSegmentation) and result.occlusions is not None:
            confidence = result.confidence.copy()
            confidence[result.occlusions] = 0
            return RoadSegmentation(confidence, result.instances, result.occlusions)
        return result


class RoadAreaCalculation:
    """Run matching SAM 3 mosaics for both surveys and compare their road pixels."""

    def __init__(self, comparison, earlier, latest, analyzer):
        self.comparison = comparison
        self.earlier = earlier
        self.latest = latest
        self.analyzer = analyzer
        self._lock = threading.Lock()
        self._thread = None
        self._region = None
        self._status = {"state": "idle", "message": "Ready to calculate road area"}

    def start(self, region) -> dict:
        if not isinstance(region, list) or not 3 <= len(region) <= 500:
            raise ValueError("draw a region with 3 to 500 points first")
        points = []
        for point in region:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError("region points must be [x, y] pairs")
            x, y = map(float, point)
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("region points must be finite")
            if not (0 <= x <= self.latest.width and 0 <= y <= self.latest.height):
                raise ValueError("region must stay inside the latest survey")
            points.append((x, y))
        polygon_area = abs(sum(
            x * points[(index + 1) % len(points)][1] - points[(index + 1) % len(points)][0] * y
            for index, (x, y) in enumerate(points)
        )) / 2
        if polygon_area < 1:
            raise ValueError("draw a larger region")
        with self._lock:
            if self._status["state"] == "running":
                return dict(self._status)
            self._region = points
            self._status = {"state": "running", "message": "Waiting for SAM 3 to load"}
            self._thread = threading.Thread(target=self._run, name="road-area", daemon=True)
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
    def _road_mask(confidence_path: Path, mask_path: Path):
        with rasterio.open(confidence_path) as source:
            profile = source.profile.copy()
            profile.update(count=1, dtype="uint8", compress="deflate", predictor=1)
            with rasterio.open(mask_path, "w", **profile) as destination:
                for _, window in source.block_windows(1):
                    confidence = source.read(1, window=window)
                    destination.write((confidence >= 50).astype("uint8"), 1, window=window)

    def _region_pixels(self, source):
        world = [self.latest.transform * point for point in self._region]
        eastings, northings = zip(*world)
        if source.crs != self.latest.crs:
            eastings, northings = transform_points(self.latest.crs, source.crs, eastings, northings)
        pixels = [(~source.transform) * point for point in zip(eastings, northings)]
        return pixels

    def _build(self, source, label: str, output: Path, segmenter):
        self._message(f"Preparing {label} survey coverage")
        coverage = Coverage.from_source(source)
        pixels = self._region_pixels(source)
        bounds = (min(p[0] for p in pixels), min(p[1] for p in pixels),
                  max(p[0] for p in pixels), max(p[1] for p in pixels))
        frame = Frame.covering(source.width, source.height, 4, bounds=bounds, align=4)
        build_mosaic(
            source, coverage, segmenter, level=4, out_path=output,
            floor=SCORE_FLOOR, frame=frame,
            progress=lambda message: self._message(f"{label} survey · {message}"),
        )
        mask = output.with_name(f"{output.stem}-road.tif")
        self._road_mask(output, mask)
        output.unlink(missing_ok=True)
        return mask

    def _run(self):
        try:
            model = self.analyzer.wait_for_model("sam3")
            if model["state"] != "ready":
                raise RuntimeError(model["message"])
            segmenter = RoadOnlySegmenter(self.analyzer.segmenters["sam3"])
            with TemporaryDirectory(prefix="raven-area-") as directory:
                root = Path(directory)
                earlier_mask = self._build(self.earlier, "Earlier", root / "earlier-confidence.tif", segmenter)
                latest_mask = self._build(self.latest, "Latest", root / "latest-confidence.tif", segmenter)
                self._message("Comparing road pixels on the shared image coverage")
                region = [self.latest.transform * point for point in self._region]
                self.comparison.measure_roads(earlier_mask, latest_mask, region)
            with self._lock:
                self._status = {"state": "done", "message": "Road-area comparison complete"}
        except Exception as exc:
            with self._lock:
                self._status = {"state": "error", "message": str(exc)}
