"""Background detection over the road maps of all surveys, with the method the viewer selected.

One daemon thread works through the tiles of each survey, a chunk at a time, alternating between surveys: tiles
under the view last asked for first, then the nearest ones, until each road map is done. Tiling and
de-duplication come from ``roadmarks``; the tiles' size and resolution come from the method.

Only the method asked for last runs. Each method is loaded once, when first asked for, and keeps its own tiles and
boxes, so switching back resumes where it stopped. Boxes are kept in world coordinates (the rasters' common CRS),
so an earlier survey's boxes land on the latest map grid in the right place. Everything stays in memory; nothing is
written to disk.
"""
from __future__ import annotations

import math
import threading
import traceback
from pathlib import Path
from typing import NamedTuple

import rasterio
from roadmarks import OrthoTiler, Roi, scan, suppress

from .harness import FLOOR, detect_checked, input_spec

CHUNK = 16                      # tiles per model batch
BUFFER_M = 1.5                  # the road map is grown by this much
MIN_ROI = 0.005                 # tiles with less road than this fraction are skipped
MAX_BOXES = 2000                # boxes returned for one view


class Survey(NamedTuple):
    ortho: Path
    roi: Path | None            # road map: where to detect
    label: str


class _Checked:
    """A dashboard method in the shape ``roadmarks.scan`` calls, with its output validated."""

    def __init__(self, model, floor: float):
        self.model, self.floor, self.classes = model, floor, list(model.classes)

        self.class_conditions = getattr(model, "class_conditions", None)

    def predict(self, images):
        return detect_checked(self.model, images, self.floor)


class SurveyScan:
    """Tiles, progress and boxes of one survey for one method."""

    def __init__(self, survey: Survey):
        self.survey = survey
        self.state, self.message = "loading", "waiting for the model"
        self.tiler = None
        self.tiles: list = []
        self.bounds: list = []           # world bounds of each tile
        self.todo: set[int] = set()
        self.raw: list = []              # every box found so far (native pixels), before de-duplication
        self.boxes: list[dict] = []      # de-duplicated, world coordinates
        self.version = 0
        self.scale = None

    def open(self, roi: Roi, spec, min_roi: float):
        with rasterio.open(self.survey.ortho) as src:
            self.scale = spec.gsd / abs(src.res[0])          # rasters of different pixel size: same model resolution
        self.tiler = OrthoTiler(self.survey.ortho, roi, scale=self.scale, tile=spec.tile, overlap=spec.overlap,
                                min_roi_fraction=min_roi)
        self.tiles = self.tiler.tiles()
        self.bounds = [self.tiler.tile_bounds(t) for t in self.tiles]
        self.todo = set(range(len(self.tiles)))

    def next_chunk(self, size: int, focus=None) -> list[int]:
        """Undone tiles under the world view ``focus`` first, then the nearest to it (row order without one)."""
        if focus is None:
            return sorted(self.todo)[:size]
        left, bottom, right, top = focus
        cx, cy = (left + right) / 2, (bottom + top) / 2

        def key(i):
            x0, y0, x1, y1 = self.bounds[i]
            outside = not (x0 < right and x1 > left and y0 < top and y1 > bottom)
            return outside, math.hypot((x0 + x1) / 2 - cx, (y0 + y1) / 2 - cy)
        return sorted(self.todo, key=key)[:size]

    def view_done(self, view) -> bool:
        left, bottom, right, top = view
        return not any(self.bounds[i][0] < right and self.bounds[i][2] > left and self.bounds[i][1] < top
                       and self.bounds[i][3] > bottom for i in self.todo)


class Analyzer:
    """``surveys``: ``{key: Survey}``; ``detectors``: ``{method id: model}``, the first being the default."""

    def __init__(self, surveys: dict, detectors: dict, default_model: str | None = None, *,
                 floor: float = FLOOR, buffer_m: float = BUFFER_M, min_roi: float = MIN_ROI, chunk: int = CHUNK):
        if not detectors:
            raise ValueError("no detection methods are registered")
        self.surveys = {key: Survey(*survey) for key, survey in surveys.items()}
        self.detectors = dict(detectors)
        self.default_model = default_model or next(iter(self.detectors))
        if self.default_model not in self.detectors:
            raise ValueError(f"unknown detection method: {self.default_model}")
        self.floor, self.buffer_m, self.min_roi, self.chunk = floor, buffer_m, min_roi, chunk
        self.scans = {model: {key: SurveyScan(s) for key, s in self.surveys.items()} for model in self.detectors}
        self.models = {model: {"state": "idle", "message": "not loaded yet"} for model in self.detectors}
        self._active = self.default_model
        self._focus: dict = {}               # survey key -> world view asked for last
        self._rois: dict = {}                # (road map, CRS) -> Roi, shared by the methods
        self._turn = 0
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="detection", daemon=True)

    # ---- control -----------------------------------------------------------------------------------
    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop = True
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=10)
        if not self._thread.is_alive():
            for scans in self.scans.values():
                for s in scans.values():
                    if s.tiler is not None:
                        s.tiler.close()

    # ---- called by request threads -----------------------------------------------------------------
    def request(self, view, date: str = "latest", min_score: float = 0.0, model: str | None = None) -> dict:
        """Status, counts and boxes of one survey for a world view ``(left, bottom, right, top)``.

        The method becomes the one that runs, and the view the place this survey is scanned next.
        """
        model = model or self.default_model
        if model not in self.detectors or date not in self.surveys:
            raise KeyError(model if model not in self.detectors else date)
        left, bottom, right, top = view
        with self._lock:
            self._active = model
            self._focus[date] = tuple(view)
            s, status = self.scans[model][date], dict(self.models[model])
            boxes = [b for b in s.boxes if b["score"] >= min_score]
            inside = [b for b in boxes if b["left"] < right and b["right"] > left
                      and b["bottom"] < top and b["top"] > bottom]
            counts: dict = {}
            for b in boxes:
                counts[b["cls"]] = counts.get(b["cls"], 0) + 1
            in_view: dict = {}
            for b in inside:
                in_view[b["cls"]] = in_view.get(b["cls"], 0) + 1
            failed = status["state"] == "error"
            result = {"detector": model, "model": status, "survey": date, "label": s.survey.label,
                      "state": "error" if failed else s.state, "message": status["message"] if failed else s.message,
                      "tiles_done": len(s.tiles) - len(s.todo), "tiles_total": len(s.tiles),
                      "view_done": bool(s.tiles) and s.view_done(view),
                      "classes": list(dict.fromkeys(self.detectors[model].classes)) if status["state"] == "ready" else [],
                      "counts": counts, "counts_in_view": in_view, "boxes": inside[:MAX_BOXES],
                      "truncated": len(inside) > MAX_BOXES, "version": s.version}
        self._wake.set()
        return result

    def snapshot(self, model: str) -> dict:
        """Every survey's progress and all its boxes (world coordinates) for one method, at one moment.

        Unlike ``request`` this does not select the method or move the scan.
        """
        if model not in self.detectors:
            raise KeyError(model)
        with self._lock:
            return {date: {"state": "error" if self.models[model]["state"] == "error" else s.state,
                           "tiles_done": len(s.tiles) - len(s.todo), "tiles_total": len(s.tiles),
                           "label": s.survey.label, "ortho": s.survey.ortho, "boxes": [dict(b) for b in s.boxes]}
                    for date, s in self.scans[model].items()}

    # ---- worker thread -----------------------------------------------------------------------------
    def _set(self, target, state: str, message: str):
        with self._lock:
            if isinstance(target, SurveyScan):
                target.state, target.message = state, message
            else:
                self.models[target].update(state=state, message=message)

    def _load(self, key: str):
        model = self.detectors[key]
        self._set(key, "loading", "loading the model")
        try:
            spec = input_spec(model)
            message = model.load()
            if not list(model.classes):
                raise RuntimeError("the model lists no classes")
        except Exception as exc:
            traceback.print_exc()
            self._set(key, "error", str(exc) if isinstance(exc, RuntimeError)
                      else f"the model failed to load ({type(exc).__name__}); see the server log")
            return
        for s in self.scans[key].values():
            if self._stop:
                return
            self._set(s, "loading", "reading the road map")
            try:
                s.open(self._road_map(s.survey, getattr(model, "roi_buffer_m", self.buffer_m)), spec, self.min_roi)
            except Exception as exc:
                traceback.print_exc()
                self._set(s, "error", str(exc) if isinstance(exc, (RuntimeError, ValueError, OSError))
                          else f"could not open ({type(exc).__name__}); see the server log")
                continue
            self._set(s, "scanning" if s.tiles else "done",
                      f"{len(s.tiles)} areas on the road map at {spec.gsd * 100:g} cm/px" if s.tiles
                      else "no road in the road map")
        self._set(key, "ready", message)

    def _road_map(self, survey: Survey, buffer_m: float) -> Roi:
        if survey.roi is None or not Path(survey.roi).exists():
            raise RuntimeError(f"no road map for {survey.label}: {survey.roi or 'pass --roi'}")
        with rasterio.open(survey.ortho) as src:
            crs = src.crs
        key = (str(survey.roi), str(crs), buffer_m)
        if key not in self._rois:
            self._rois[key] = Roi.from_file(survey.roi, crs=crs, buffer_m=buffer_m)
        return self._rois[key]

    def _step(self) -> bool:
        """Load the selected method or scan one chunk with it; False if there is nothing to do."""
        with self._lock:
            key = self._active
            state = self.models[key]["state"]
        if state == "idle":
            self._load(key)
            return True
        with self._lock:
            pending = [(date, s) for date, s in self.scans[key].items() if s.state == "scanning" and s.todo]
            if state != "ready" or not pending:
                return False
            date, s = pending[self._turn % len(pending)]
            self._turn += 1
            model = self.detectors[key]
            batch = min(self.chunk, getattr(model, "batch_size", self.chunk))
            chunk = s.next_chunk(batch, self._focus.get(date))
        try:
            found = scan(s.tiler, _Checked(model, self.floor), tiles=[s.tiles[i] for i in chunk],
                         batch=batch)
        except Exception as exc:
            traceback.print_exc()
            self._set(s, "error", str(exc) if isinstance(exc, RuntimeError)
                      else f"detection failed ({type(exc).__name__}); see the server log")
            return True
        raw = s.raw + found
        transform = s.tiler.transform
        boxes = []
        for b in suppress(raw):
            left, bottom, right, top = b.world(transform)
            boxes.append({"cls": b.cls, "score": round(float(b.score), 4), "left": left, "bottom": bottom,
                          "right": right, "top": top})
            if b.condition is not None:
                boxes[-1]["condition"] = b.condition
        with self._lock:
            s.raw, s.boxes = raw, boxes
            s.todo.difference_update(chunk)
            s.version += 1
            if not s.todo:
                s.state, s.message = "done", f"all {len(s.tiles)} areas scanned"
        return True

    def _run(self):
        while not self._stop:
            if not self._step():
                self._wake.wait(1.0)
                self._wake.clear()
