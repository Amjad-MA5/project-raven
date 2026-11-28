"""Background analysis: one worker thread, newest view first, results kept in memory.

The unit of work is one prompt on one chip, so a new view takes over after at
most one inference. Nothing is written to disk.
"""
from __future__ import annotations

import threading
import time
import traceback
from collections import OrderedDict

import numpy as np

from . import grid
from .geometry import mask_rings

SCORE_FLOOR = 0.3            # kept results; the page's slider filters above this
MIN_VALID = 0.002            # a chip with less valid data than this is not analysed
RETRY_SECONDS = 30.0


class Analyzer:
    def __init__(self, source, coverage, detector, *, cache_entries: int = 20_000, embeddings: int = 6):
        self.source, self.coverage, self.detector = source, coverage, detector
        self.cache_entries, self.embedding_entries = cache_entries, embeddings
        self.pixel_area = abs(source.transform.a * source.transform.e - source.transform.b * source.transform.d)
        self.model_state, self.model_message = "loading", "loading SAM 3"
        self.last_error: str | None = None
        self._results: OrderedDict[tuple, list] = OrderedDict()     # (chip, prompt) -> detections
        self._failed: dict[tuple, float] = {}                       # (chip, prompt) -> time of failure
        self._embeddings: OrderedDict = OrderedDict()               # chip -> (embedding, valid) ; worker only
        self._queue: list[tuple] = []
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
    def request(self, view, prompts: list[str], level: int | None = None) -> dict:
        """Make this view the work to do and return what is already known about it."""
        used, chips = grid.plan_view(view, self.coverage, level)
        now = time.monotonic()
        with self._cond:
            if used is None:
                self._queue = []
                return {"mode": "overview", "level": None, "chips": [], "pending": 0,
                        "detections": self._cached_in(view, prompts), **self._status()}

            def todo(key):
                return key not in self._results and now - self._failed.get(key, -RETRY_SECONDS) >= RETRY_SECONDS

            wanted = [(c, p) for c in chips for p in prompts if todo((c, p))]
            ahead = [(c, p) for c in grid.ring(chips, self.coverage) for p in prompts if todo((c, p))]
            self._queue = wanted + ahead if self.model_state != "error" else []
            self._cond.notify_all()

            states, detections = [], []
            for chip in chips:
                done = sum((chip, p) in self._results for p in prompts)
                failed = any((chip, p) in self._failed for p in prompts)
                state = "done" if done == len(prompts) else "failed" if failed else "pending"
                states.append({"id": chip.id, "core": chip.core, "state": state, "done": done, "of": len(prompts)})
                for p in prompts:
                    found = self._results.get((chip, p))
                    if found is not None:
                        self._results.move_to_end((chip, p))
                        detections += found
            return {"mode": "detail", "level": used, "chips": states,
                    "pending": len(wanted) if self.model_state != "error" else 0,
                    "detections": detections, **self._status()}

    def _cached_in(self, view, prompts, limit: int = 3000) -> list[dict]:
        x0, y0, x1, y1 = view
        wanted = set(prompts)
        found = [d for (_, p), dets in self._results.items() if p in wanted for d in dets
                 if d["box"][0] < x1 and d["box"][2] > x0 and d["box"][1] < y1 and d["box"][3] > y0]
        found.sort(key=lambda d: -d["score"])
        return found[:limit]

    def _status(self) -> dict:
        return {"model": {"state": self.model_state, "message": self.model_message}, "error": self.last_error}

    # ---- worker thread --------------------------------------------------------------
    def _run(self):
        try:
            message = self.detector.load()
        except Exception as exc:
            traceback.print_exc()
            with self._cond:
                self.model_state = "error"
                self.model_message = str(exc) if isinstance(exc, RuntimeError) else \
                    f"SAM 3 failed to load ({type(exc).__name__}); see the server log"
                self._queue = []
            return
        with self._cond:
            self.model_state, self.model_message = "ready", message
        while True:
            with self._cond:
                while not self._stop and not self._queue:
                    self._cond.wait()
                if self._stop:
                    return
                key = self._queue.pop(0)
                if key in self._results:
                    continue
            try:
                found = self._analyse(*key)
            except Exception as exc:
                traceback.print_exc()
                self._embeddings.clear()                     # frees GPU memory after an out-of-memory error
                with self._cond:
                    self._failed[key] = time.monotonic()
                    self.last_error = f"analysis failed for '{key[1]}' ({type(exc).__name__}); see the server log"
                continue
            with self._cond:
                self._failed.pop(key, None)
                self.last_error = None
                self._results[key] = found
                while len(self._results) > self.cache_entries:
                    self._results.popitem(last=False)

    def read_chip(self, chip) -> tuple[np.ndarray, np.ndarray]:
        """``(rgb, valid)`` at model size; pixels outside the raster or without data are black."""
        x0, y0, x1, y1 = chip.window
        rgb = np.zeros((grid.CHIP, grid.CHIP, 3), dtype=np.uint8)
        valid = np.zeros((grid.CHIP, grid.CHIP), dtype=bool)
        cx0, cy0 = max(x0, 0), max(y0, 0)
        cx1, cy1 = min(x1, self.source.width), min(y1, self.source.height)
        if cx0 >= cx1 or cy0 >= cy1:
            return rgb, valid
        left, top = (cx0 - x0) // chip.level, (cy0 - y0) // chip.level
        width = max(1, min(grid.CHIP - left, round((cx1 - cx0) / chip.level)))
        height = max(1, min(grid.CHIP - top, round((cy1 - cy0) / chip.level)))
        batch = self.source.pixel_window(cy0, cx0, cy1 - cy0, cx1 - cx0, out_shape=(height, width))
        bands = batch.array[:3] if batch.count >= 3 else np.repeat(batch.array[:1], 3, axis=0)
        part = np.where(batch.mask[None], bands, 0)
        rgb[top:top + height, left:left + width] = np.moveaxis(part, 0, -1)
        valid[top:top + height, left:left + width] = batch.mask
        return rgb, valid

    def _analyse(self, chip, prompt: str) -> list[dict]:
        entry = self._embeddings.get(chip)
        if entry is None:
            rgb, valid = self.read_chip(chip)
            entry = (self.detector.embed(rgb) if valid.mean() >= MIN_VALID else None), valid
            self._embeddings[chip] = entry
            while len(self._embeddings) > self.embedding_entries:
                self._embeddings.popitem(last=False)
        self._embeddings.move_to_end(chip)
        embedding, valid = entry
        if embedding is None:
            return []
        wx0, wy0 = chip.window[:2]
        out = []
        for n, (score, mask) in enumerate(self.detector.detect(embedding, prompt, SCORE_FLOOR)):
            mask = mask & valid
            cols, rows = np.flatnonzero(mask.any(axis=0)), np.flatnonzero(mask.any(axis=1))
            if not len(cols):
                continue
            left, top, right, bottom = int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1
            box = [wx0 + left * chip.level, wy0 + top * chip.level,
                   wx0 + right * chip.level, wy0 + bottom * chip.level]
            if not chip.owns((box[0] + box[2]) / 2, (box[1] + box[3]) / 2):
                continue
            crop = mask[top:bottom, left:right]
            rings = mask_rings(crop)
            if not rings:
                continue
            out.append({
                "id": f"{chip.id}/{prompt}/{n}", "prompt": prompt, "score": round(score, 3), "box": box,
                "area_m2": round(int(crop.sum()) * chip.level ** 2 * self.pixel_area, 2),
                "polygons": [np.round(r * chip.level + box[:2]).astype(int).tolist() for r in rings],
            })
        return out
