"""Background segmentation: one worker thread, newest view first, masks kept in memory.

The unit of work is one chip, so a new view takes over after at most one
inference. Providers may persist their inference results.
"""
from __future__ import annotations

import io
import re
import threading
import time
import traceback
from collections import OrderedDict

import numpy as np
from PIL import Image

from . import grid
from .harness import RoadModel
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
    def __init__(self, source, coverage, segmenter=None, *, segmenters: dict[str, RoadModel] | None = None,
                 default_model: str | None = None,
                 cache_entries: int = 5000, split_turns: bool = True,
                 turn_config: TurnConfig | None = None, osm_guide=None):
        self.source, self.coverage = source, coverage
        self.osm_guide = osm_guide
        self.split_turns, self.turn_config = split_turns, turn_config or TurnConfig()
        info = getattr(source, "info", None) or {}
        self.resolution = float((info.get("resolution") or [0.025])[0])
        self._transform = info.get("transform")
        self._trackers: dict[str, RoadTracker] = {}
        self.segmenters = dict(segmenters or {})
        if segmenter is not None:             # compatibility for existing Analyzer(source, coverage, model) callers
            self.segmenters.setdefault("sam3", segmenter)
        if not self.segmenters:
            raise ValueError("register at least one road segmenter")
        invalid_methods = [name for name, method in self.segmenters.items()
                           if not isinstance(method, RoadModel)]
        if invalid_methods:
            raise TypeError(f"segmenters must implement load() and segment(rgb, floor): {invalid_methods}")
        invalid_ids = [name for name in self.segmenters
                       if name == "graph" or not re.fullmatch(r"[a-z0-9-]+", name)]
        if invalid_ids:
            raise ValueError(f"segmenter ids must be lowercase slugs and cannot use 'graph': {invalid_ids}")
        self.default_model = default_model or next(iter(self.segmenters))
        if self.default_model not in self.segmenters:
            raise ValueError(f"unknown default segmenter: {self.default_model}")
        self.cache_entries = cache_entries
        self.active_model = self.default_model
        self._states = {name: {"state": "idle", "message": "ready when selected"}
                        for name in self.segmenters}
        self._errors = {name: None for name in self.segmenters}
        self.model_state, self.model_message = "idle", "ready when selected"
        self.last_error: str | None = None
        self._results: OrderedDict = OrderedDict()      # (model, chip) -> (confidence PNG, labels PNG, markings)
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

    def clear_queue(self):
        with self._cond:
            self._queue.clear()

    def wait_for_model(self, model: str | None = None) -> dict:
        """Load a segmenter once and wait for its ready or error state."""
        model = model or self.default_model
        if model not in self.segmenters:
            raise ValueError(f"unknown segmenter: {model}")
        with self._cond:
            while self._states[model]["state"] == "loading" and not self._stop:
                self._cond.wait()
            if self._states[model]["state"] in {"ready", "error"}:
                return dict(self._states[model])
            self._states[model] = {"state": "loading", "message": f"loading {self._display_name(model)}"}
            if self.active_model == model:
                self.model_state, self.model_message = "loading", self._states[model]["message"]
        try:
            message = self.segmenters[model].load()
            state = {"state": "ready", "message": str(message)}
        except Exception as exc:
            traceback.print_exc()
            message = str(exc) if isinstance(exc, RuntimeError) else \
                f"{self._display_name(model)} failed to load ({type(exc).__name__}); see the server log"
            state = {"state": "error", "message": message}
        with self._cond:
            self._states[model] = state
            self._errors[model] = message if state["state"] == "error" else None
            if self.active_model == model:
                self.model_state, self.model_message = state["state"], state["message"]
            if state["state"] == "error":
                self.last_error = message
            self._cond.notify_all()
            return dict(state)

    def _display_name(self, model: str) -> str:
        segmenter = self.segmenters[model]
        return getattr(segmenter, "display_name", None) or model

    # ---- called by request threads -------------------------------------------------
    def request(self, view, level: int | None = None, model: str | None = None) -> dict:
        """Make this provider's view the work to do and report its cached results."""
        model = model or self.default_model
        if model not in self.segmenters:
            raise ValueError(f"unknown segmenter: {model}")
        osm_guided = self.osm_guide is not None
        used = grid.ANALYSIS_LEVEL
        with self._cond:
            now = time.monotonic()
            skip = {chip for (name, chip), _ in self._results.items() if name == model}
            skip.update(chip for (name, chip), failed in self._failed.items()
                        if name == model and now - failed < RETRY_SECONDS)
        include = self.osm_guide.has_roads if osm_guided else None
        chips, more = grid.next_chips_in_view(
            view, used, self.coverage, grid.MAX_CHIPS, skip, include)
        with self._cond:
            self.active_model = model
            self.model_state = self._states[model]["state"]
            self.model_message = self._states[model]["message"]
            cached_masks = self._cached_in(view, model)
            if osm_guided and not chips and not more and not cached_masks:
                self._queue = []
                return {"mode": "empty", "level": used, "fixedLevel": used, "chips": [],
                        "pending": 0, "masks": [], "segmenter": model,
                        "summary": self.tracker(model).summary(), **self._status(model)}

            wanted = [c for c in chips if self._todo(c, model)]
            self._queue = [(model, c) for c in wanted] if self.model_state != "error" else []
            self._cond.notify_all()

            states = []
            for chip in chips:
                key = (model, chip)
                if key in self._results:
                    state = "done"
                    self._results.move_to_end(key)
                else:
                    state = "failed" if key in self._failed else "pending"
                states.append({"id": chip.id, "core": chip.core, "state": state})
            response = {"mode": "detail", "level": used, "chips": states,
                    "pending": (len(wanted) + int(more)) if self.model_state != "error" else 0,
                    "masks": cached_masks, "segmenter": model,
                    "summary": self.tracker(model).summary(), **self._status(model)}
            response["fixedLevel"] = used
            response["more"] = more
            if osm_guided:
                response["osmGuided"] = True
            return response

    def _todo(self, chip, model: str) -> bool:
        """Not segmented yet, and not failed a moment ago. The caller holds the lock."""
        key = (model, chip)
        failed = self._failed.get(key)
        return key not in self._results and (failed is None or time.monotonic() - failed >= RETRY_SECONDS)

    def mask(self, chip, model: str | None = None, instances: bool = False) -> bytes | None:
        """Return the confidence or binary road-mask PNG for one cached chip."""
        model = model or self.default_model
        with self._cond:
            value = self._results.get((model, chip))
            return None if value is None else value[1 if instances else 0]

    def cached_results(self, model: str) -> dict:
        """``chip -> confidence PNG`` of a provider's segmented chips; None where a chip holds no road."""
        with self._cond:
            return {chip: None if value is None else value[0]
                    for (name, chip), value in self._results.items() if name == model}

    def needs(self, chip) -> bool:
        """Whether the map would segment this chip: it has image data and, if guided, a mapped road."""
        return self.coverage.has_data(*chip.core) and (self.osm_guide is None or self.osm_guide.has_roads(chip))

    def tracker(self, model: str | None = None) -> RoadTracker:
        model = model or self.default_model
        with self._cond:
            if model not in self._trackers:
                self._trackers[model] = RoadTracker(grid.CORE, self.resolution, self._transform,
                                                    self.turn_config.turn_deg)
            return self._trackers[model]

    def tracks(self, model: str | None = None) -> list[dict]:
        model = model or self.default_model
        tracks = self.tracker(model).tracks()
        if self.osm_guide is not None:
            for track in tracks:
                edge_ids = track.get("osm_edge_ids", [])
                if edge_ids:
                    track["osm_edges"] = self.osm_guide.describe(edge_ids)
        return tracks

    def geojson(self, model: str | None = None) -> dict:
        model = model or self.default_model
        info = getattr(self.source, "info", None) or {}
        document = self.tracker(model).geojson(str(info.get("crs") or "") or None)
        if self.osm_guide is not None:
            for feature in document["features"]:
                edge_ids = feature["properties"].get("osm_edge_ids", [])
                if edge_ids:
                    feature["properties"]["osm_edges"] = self.osm_guide.describe(edge_ids)
        return document

    def _describe(self, chip, model: str | None = None) -> dict:
        model = model or self.default_model
        info = {"id": chip.id, "level": chip.level, "core": chip.core, "segmenter": model,
                "tracks": self.tracker(model).track_map(chip)}
        result = self._results.get((model, chip))
        if result is not None and result[2] is not None:
            info["markings"] = result[2]
        return info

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
        self.wait_for_model(self.default_model)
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
            state = self.wait_for_model(model)
            if state["state"] != "ready":
                with self._cond:
                    self._queue = [item for item in self._queue if item[0] != model]
                    self._cond.notify_all()
                continue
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

    def _segment(self, chip, segmenter=None, model: str | None = None) -> tuple[bytes, bytes, str | None] | None:
        rgb, valid = self.read_chip(chip)
        if valid.mean() < MIN_VALID:
            return None
        from .harness import normalize_result
        result = normalize_result((segmenter or self.segmenters[self.active_model]).segment(rgb, SCORE_FLOOR),
                                  rgb.shape[:2])
        confidence, instances, occlusions = result.confidence, result.instances, result.occlusions
        core = slice(grid.MARGIN, grid.MARGIN + grid.CORE)
        kept = np.where(valid[core, core], confidence[core, core], 0).astype(np.uint8)
        labels = np.where(kept > 0, instances[core, core], 0).astype(np.uint8)
        vehicles = np.zeros(kept.shape, dtype=bool)
        if occlusions is not None:
            vehicles = np.asarray(occlusions[core, core], dtype=bool) & valid[core, core]
            kept[vehicles] = 0
            labels[vehicles] = 0
        if not kept.any():
            return None
        if self.osm_guide is not None and not self.split_turns:
            self.osm_guide.fill_semantic_mask_gaps(chip, kept, vehicles, valid[core, core], self.resolution)
            labels = (kept > 0).astype(np.uint8)
        elif self.split_turns:                            # retained for callers that need instance tracks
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
        else:
            labels = (kept > 0).astype(np.uint8)
        out, instance_out = io.BytesIO(), io.BytesIO()
        Image.fromarray(kept).save(out, format="PNG")
        Image.fromarray(labels).save(instance_out, format="PNG")
        return out.getvalue(), instance_out.getvalue(), result.markings
