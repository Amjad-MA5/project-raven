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

SCORE_FLOOR = 0.3            # kept in the masks; the page's slider filters above this
MIN_VALID = 0.002            # a chip with less valid data than this is not segmented
RETRY_SECONDS = 30.0


class Analyzer:
    def __init__(self, source, coverage, segmenter, *, cache_entries: int = 5000,
                 disabled_message: str | None = None):
        self.source, self.coverage, self.segmenter = source, coverage, segmenter
        self.cache_entries = cache_entries
        self.model_state = "disabled" if disabled_message else "loading"
        self.model_message = disabled_message or "loading SAM 3"
        self.last_error: str | None = None
        self._results: OrderedDict = OrderedDict()      # chip -> PNG bytes of its core mask, or None: no road
        self._failed: dict = {}                         # chip -> time of failure
        self._queue: list = []
        self._cond = threading.Condition()
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="analyzer", daemon=True)

    def start(self):
        if self.model_state != "disabled":
            self._thread.start()
        return self

    def stop(self):
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=10)

    # ---- called by request threads -------------------------------------------------
    def request(self, view, level: int | None = None) -> dict:
        """Make this view the work to do and return what is already known about it."""
        used, chips = grid.plan_view(view, self.coverage, level)
        with self._cond:
            if used is None:
                self._queue = []
                return {"mode": "overview", "level": None, "chips": [], "pending": 0,
                        "masks": self._cached_in(view), **self._status()}

            wanted = [c for c in chips if self._todo(c)]
            ahead = [c for c in grid.ring(chips, self.coverage) if self._todo(c)]
            enabled = self.model_state not in {"error", "disabled"}
            self._queue = wanted + ahead if enabled else []
            self._cond.notify_all()

            states, masks = [], []
            for chip in chips:
                if chip in self._results:
                    state = "done"
                    self._results.move_to_end(chip)
                    if self._results[chip] is not None:
                        masks.append(self._describe(chip))
                else:
                    state = "failed" if chip in self._failed else "pending"
                states.append({"id": chip.id, "core": chip.core, "state": state})
            return {"mode": "detail", "level": used, "chips": states,
                    "pending": len(wanted) if enabled else 0,
                    "masks": masks, **self._status()}

    def _todo(self, chip) -> bool:
        """Not segmented yet, and not failed a moment ago. The caller holds the lock."""
        failed = self._failed.get(chip)
        return chip not in self._results and (failed is None or time.monotonic() - failed >= RETRY_SECONDS)

    def mask(self, chip) -> bytes | None:
        """The PNG of a segmented chip, or None if there is none (not segmented, or no road)."""
        with self._cond:
            return self._results.get(chip)

    @staticmethod
    def _describe(chip) -> dict:
        return {"id": chip.id, "level": chip.level, "core": chip.core}

    def _cached_in(self, view) -> list[dict]:
        x0, y0, x1, y1 = view
        found = [c for c, png in self._results.items() if png is not None
                 and c.core[0] < x1 and c.core[2] > x0 and c.core[1] < y1 and c.core[3] > y0]
        return [self._describe(c) for c in sorted(found, key=lambda c: -c.level)]

    def _status(self) -> dict:
        return {"model": {"state": self.model_state, "message": self.model_message}, "error": self.last_error}

    # ---- worker thread --------------------------------------------------------------
    def _run(self):
        try:
            message = self.segmenter.load()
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
                chip = self._queue.pop(0)
                if not self._todo(chip):                     # queued again while it was being worked on
                    continue
            try:
                png = self._segment(chip)
            except Exception as exc:
                traceback.print_exc()
                with self._cond:
                    self._failed[chip] = time.monotonic()
                    self.last_error = f"segmentation failed ({type(exc).__name__}); see the server log"
                continue
            with self._cond:
                self._failed.pop(chip, None)
                self.last_error = None
                self._results[chip] = png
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

    def _segment(self, chip) -> bytes | None:
        rgb, valid = self.read_chip(chip)
        if valid.mean() < MIN_VALID:
            return None
        confidence = self.segmenter.segment(rgb, SCORE_FLOOR)
        core = slice(grid.MARGIN, grid.MARGIN + grid.CORE)
        kept = np.where(valid[core, core], confidence[core, core], 0).astype(np.uint8)
        if not kept.any():
            return None
        out = io.BytesIO()
        Image.fromarray(kept).save(out, format="PNG")
        return out.getvalue()
