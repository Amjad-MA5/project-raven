"""Background segmentation: one worker thread, newest view first, masks kept in memory.

The unit of work is one chip, so a new view takes over after at most one
inference. Nothing is written to disk.
"""
from __future__ import annotations

import io
import threading
import time
import traceback
from collections import OrderedDict

import numpy as np
from PIL import Image

from . import grid
from .tracker import RoadTracker
from .turns import TurnConfig, split_at_turns

SCORE_FLOOR = 0.3            # kept in the masks; the page's slider filters above this
MIN_VALID = 0.002            # a chip with less valid data than this is not segmented
RETRY_SECONDS = 30.0


def read_chip(source, chip) -> tuple[np.ndarray, np.ndarray]:
    """``(rgb, valid)`` of a chip's window at model size; pixels outside the raster or without data are black."""
    x0, y0, x1, y1 = chip.window
    rgb = np.zeros((grid.CHIP, grid.CHIP, 3), dtype=np.uint8)
    valid = np.zeros((grid.CHIP, grid.CHIP), dtype=bool)
    cx0, cy0 = max(x0, 0), max(y0, 0)
    cx1, cy1 = min(x1, source.width), min(y1, source.height)
    if cx0 >= cx1 or cy0 >= cy1:
        return rgb, valid
    left, top = (cx0 - x0) // chip.level, (cy0 - y0) // chip.level
    width = max(1, min(grid.CHIP - left, round((cx1 - cx0) / chip.level)))
    height = max(1, min(grid.CHIP - top, round((cy1 - cy0) / chip.level)))
    batch = source.pixel_window(cy0, cx0, cy1 - cy0, cx1 - cx0, out_shape=(height, width))
    bands = batch.array[:3] if batch.count >= 3 else np.repeat(batch.array[:1], 3, axis=0)
    part = np.where(batch.mask[None], bands, 0)
    rgb[top:top + height, left:left + width] = np.moveaxis(part, 0, -1)
    valid[top:top + height, left:left + width] = batch.mask
    return rgb, valid


class Analyzer:
    def __init__(self, source, coverage, segmenter, *, segmenters=None, cache_entries: int = 5000,
                 split_turns: bool = True, turn_config: TurnConfig | None = None, osm_guide=None,
                 preload: str = "sam3"):
        self.source, self.coverage = source, coverage
        self.osm_guide = osm_guide
        self.split_turns, self.turn_config = split_turns, turn_config or TurnConfig()
        info = getattr(source, "info", None) or {}
        self.resolution = float((info.get("resolution") or [0.025])[0])
        self._transform = info.get("transform")
        self._trackers: dict[str, RoadTracker] = {}
        self.segmenters = {"sam3": segmenter}
        self.segmenters.update(segmenters or {})
        if preload not in self.segmenters:
            raise ValueError(f"unknown segmenter to preload: {preload}")
        self.preload = preload                          # loaded at start; the others when first chosen
        self.cache_entries = cache_entries
        self.active_model = preload
        self._states = {name: {"state": "loading", "message": f"loading {name}"}
                        for name in self.segmenters}
        self._errors = {name: None for name in self.segmenters}
        self.model_state, self.model_message = "loading", "loading SAM 3" if preload == "sam3" else f"loading {preload}"
        self.last_error: str | None = None
        self._results: OrderedDict = OrderedDict()      # (model, chip) -> (confidence PNG, instance PNG[, {layer: PNG}])
        self._failed: dict = {}                         # (model, chip) -> time of failure
        self._queue: list = []
        self._cond = threading.Condition()
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="analyzer", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=10)

    # ---- called by request threads -------------------------------------------------
    def request(self, view, level: int | None = None, model: str = "sam3") -> dict:
        """Make this provider's view the work to do and report its cached results."""
        if model not in self.segmenters:
            raise ValueError(f"unknown segmenter: {model}")
        osm_guided = model == "sam3" and self.osm_guide is not None
        if osm_guided and (level is None or level == 4):
            chips = grid.chips_in_view(view, 4, self.coverage, grid.MAX_CHIPS)
            used = 4 if chips is not None else None
            chips = chips or []
        elif osm_guided:
            used, chips = level, []
        else:
            used, chips = grid.plan_view(view, self.coverage, level)
        with self._cond:
            self.active_model = model
            self.model_state = self._states[model]["state"]
            self.model_message = self._states[model]["message"]
            if osm_guided and used != 4:
                self._queue = []
                return {"mode": "zoom-in", "level": used, "chips": [], "pending": 0,
                        "masks": self._cached_in(view, model), "segmenter": model,
                        "summary": self.tracker(model).summary(), **self._status(model)}

            if used is None:
                self._queue = []
                return {"mode": "overview", "level": None, "chips": [], "pending": 0,
                        "masks": self._cached_in(view, model), "segmenter": model,
                        "summary": self.tracker(model).summary(), **self._status(model)}

            if osm_guided:
                chips = [chip for chip in chips if self.osm_guide.has_roads(chip)]
                if not chips:
                    self._queue = []
                    return {"mode": "empty", "level": used, "chips": [], "pending": 0,
                            "masks": [], "segmenter": model,
                            "summary": self.tracker(model).summary(), **self._status(model)}

            wanted = [c for c in chips if self._todo(c, model)]
            ahead = [] if osm_guided else [c for c in grid.ring(chips, self.coverage) if self._todo(c, model)]
            self._queue = [(model, c) for c in (wanted + ahead)] if self.model_state != "error" else []
            self._cond.notify_all()

            states, masks = [], []
            for chip in chips:
                key = (model, chip)
                if key in self._results:
                    state = "done"
                    self._results.move_to_end(key)
                    if self._results[key] is not None:
                        masks.append(self._describe(chip, model))
                else:
                    state = "failed" if key in self._failed else "pending"
                states.append({"id": chip.id, "core": chip.core, "state": state})
            return {"mode": "detail", "level": used, "chips": states,
                    "pending": len(wanted) if self.model_state != "error" else 0,
                    "masks": masks, "segmenter": model,
                    "summary": self.tracker(model).summary(), "extra": self._extra(model, used),
                    **self._status(model)}

    def _extra(self, model: str, level: int | None):
        """A model's own running totals for this level (``summary(level)``), if it keeps any."""
        summary = getattr(self.segmenters[model], "summary", None)
        try:
            return summary(level) if callable(summary) else None
        except Exception:
            traceback.print_exc()
            return None

    def _todo(self, chip, model: str) -> bool:
        """Not segmented yet, and not failed a moment ago. The caller holds the lock."""
        key = (model, chip)
        failed = self._failed.get(key)
        return key not in self._results and (failed is None or time.monotonic() - failed >= RETRY_SECONDS)

    def mask(self, chip, model: str = "sam3", instances: bool = False) -> bytes | None:
        """Return the confidence or instance-label PNG for one cached chip."""
        with self._cond:
            value = self._results.get((model, chip))
            return None if value is None else value[1 if instances else 0]

    def layer(self, chip, model: str, name: str) -> bytes | None:
        """The PNG of a model's extra per-pixel layer (e.g. ``state``) for one cached chip."""
        with self._cond:
            value = self._results.get((model, chip))
            return None if value is None or len(value) < 3 else value[2].get(name)

    def tracker(self, model: str) -> RoadTracker:
        with self._cond:
            if model not in self._trackers:
                self._trackers[model] = RoadTracker(grid.CORE, self.resolution, self._transform,
                                                    self.turn_config.turn_deg)
            return self._trackers[model]

    def tracks(self, model: str = "sam3") -> list[dict]:
        tracks = self.tracker(model).tracks()
        if self.osm_guide is not None:
            for track in tracks:
                edge_ids = track.get("osm_edge_ids", [])
                if edge_ids:
                    track["osm_edges"] = self.osm_guide.describe(edge_ids)
        return tracks

    def geojson(self, model: str = "sam3") -> dict:
        info = getattr(self.source, "info", None) or {}
        document = self.tracker(model).geojson(str(info.get("crs") or "") or None)
        if self.osm_guide is not None:
            for feature in document["features"]:
                edge_ids = feature["properties"].get("osm_edge_ids", [])
                if edge_ids:
                    feature["properties"]["osm_edges"] = self.osm_guide.describe(edge_ids)
        return document

    def _describe(self, chip, model: str = "sam3") -> dict:
        return {"id": chip.id, "level": chip.level, "core": chip.core, "segmenter": model,
                "tracks": self.tracker(model).track_map(chip)}

    def _cached_in(self, view, model: str) -> list[dict]:
        x0, y0, x1, y1 = view
        found = [chip for (name, chip), png in self._results.items() if name == model and png is not None
                 and chip.core[0] < x1 and chip.core[2] > x0 and chip.core[1] < y1 and chip.core[3] > y0]
        return [self._describe(c, model) for c in sorted(found, key=lambda c: -c.level)]

    def _status(self, model: str | None = None) -> dict:
        name = model or self.active_model
        return {"model": dict(self._states[name]), "error": self._errors[name]}

    # ---- worker thread --------------------------------------------------------------
    def _run(self):
        loaded = set()
        first = self.preload
        try:
            message = self.segmenters[first].load()
        except Exception as exc:
            traceback.print_exc()
            message = str(exc) if isinstance(exc, RuntimeError) else \
                f"{first} failed to load ({type(exc).__name__}); see the server log"
            with self._cond:
                self._states[first] = {"state": "error", "message": message}
                self._errors[first] = message
                if self.active_model == first:
                    self.model_state, self.model_message = "error", message
                self.last_error = message
            loaded.add(first)
        else:
            with self._cond:
                self._states[first] = {"state": "ready", "message": message}
                if self.active_model == first:
                    self.model_state, self.model_message = "ready", message
            loaded.add(first)
        while True:
            with self._cond:
                while not self._stop and not self._queue:
                    self._cond.wait()
                if self._stop:
                    return
                model, chip = self._queue.pop(0)
                if not self._todo(chip, model):
                    continue
                segmenter = self.segmenters[model]
                state = self._states[model]["state"]
            if model not in loaded:
                try:
                    message = segmenter.load()
                except Exception as exc:
                    traceback.print_exc()
                    state = "error"
                    message = str(exc) if isinstance(exc, RuntimeError) else \
                        f"{model} failed to load ({type(exc).__name__}); see the server log"
                    with self._cond:
                        self._states[model] = {"state": state, "message": message}
                        self._errors[model] = message
                        self.model_state, self.model_message = state, message
                        self.last_error = message
                        self._queue = [item for item in self._queue if item[0] != model]
                    continue
                loaded.add(model)
                with self._cond:
                    self._states[model] = {"state": "ready", "message": message}
                    if self.active_model == model:
                        self.model_state, self.model_message = "ready", message
            try:
                png = self._segment(chip, segmenter, model)
            except Exception as exc:
                traceback.print_exc()
                with self._cond:
                    self._failed[(model, chip)] = time.monotonic()
                    self._errors[model] = f"segmentation failed ({type(exc).__name__}); see the server log"
                    self.last_error = self._errors[model]
                continue
            with self._cond:
                self._failed.pop((model, chip), None)
                self._errors[model] = None
                self.last_error = None
                self._results[(model, chip)] = png
                while len(self._results) > self.cache_entries:
                    self._results.popitem(last=False)

    def read_chip(self, chip) -> tuple[np.ndarray, np.ndarray]:
        """``(rgb, valid)`` at model size; pixels outside the raster or without data are black."""
        return read_chip(self.source, chip)

    def _segment(self, chip, segmenter=None, model: str | None = None) -> tuple[bytes, bytes] | None:
        rgb, valid = self.read_chip(chip)
        if valid.mean() < MIN_VALID:
            return None
        from .detector import RoadSegmentation
        segmenter = segmenter or self.segmenters[self.active_model]
        segment_window = getattr(segmenter, "segment_window", None)
        if callable(segment_window):                      # geo-aware models also get the source and the chip
            result = segment_window(self.source, chip, rgb, valid, SCORE_FLOOR)
        else:
            result = segmenter.segment(rgb, SCORE_FLOOR)
        occlusions, layers = None, {}
        if isinstance(result, RoadSegmentation):
            confidence, instances, occlusions = result.confidence, result.instances, result.occlusions
            layers = result.layers or {}
        else:                                             # simple stand-ins may return confidence only
            confidence = np.asarray(result, dtype=np.uint8)
            instances = (confidence > 0).astype(np.uint8)
        core = slice(grid.MARGIN, grid.MARGIN + grid.CORE)
        kept = np.where(valid[core, core], confidence[core, core], 0).astype(np.uint8)
        labels = np.where(kept > 0, instances[core, core], 0).astype(np.uint8)
        vehicles = np.zeros(kept.shape, dtype=bool)
        if occlusions is not None:
            vehicles = np.asarray(occlusions[core, core], dtype=bool) & valid[core, core]
            kept[vehicles] = 0
            labels[vehicles] = 0
        extra = {}
        for name, values in layers.items():               # extra layers: core only, nothing outside the data
            cropped = np.where(valid[core, core], np.asarray(values)[core, core], 0).astype(np.uint8)
            if cropped.any():
                buffer = io.BytesIO()
                Image.fromarray(cropped).save(buffer, format="PNG")
                extra[name] = buffer.getvalue()
        if not kept.any() and not extra:
            return None
        if self.split_turns and kept.any():                              # every turn and junction starts a new instance
            split = split_at_turns(labels, kept, self.resolution * chip.level, self.turn_config)
            labels = split.labels
            osm_edges = {}
            if self.osm_guide is not None:
                osm_edges = self.osm_guide.match(chip, split.stretches)
                painted = self.osm_guide.paint_over_vehicles(
                    chip, kept, labels, vehicles, valid[core, core], set(osm_edges.values()), self.resolution)
                if painted:
                    representatives = {}
                    remap = np.arange(256, dtype=np.uint8)
                    for label, edge_id in osm_edges.items():
                        representative = representatives.setdefault(edge_id, label)
                        remap[label] = representative
                    labels = remap[labels]
                    split = split_at_turns(labels, kept, self.resolution * chip.level, self.turn_config)
                    labels = split.labels
                    osm_edges = self.osm_guide.match(chip, split.stretches)
            self.tracker(model or self.active_model).ingest(chip, split, osm_edges=osm_edges)
        out, instance_out = io.BytesIO(), io.BytesIO()
        Image.fromarray(kept).save(out, format="PNG")
        Image.fromarray(labels).save(instance_out, format="PNG")
        if extra:
            return out.getvalue(), instance_out.getvalue(), extra
        return out.getvalue(), instance_out.getvalue()
