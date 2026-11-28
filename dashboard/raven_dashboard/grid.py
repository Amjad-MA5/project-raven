"""The fixed analysis grid: which chips of the raster SAM 3 looks at.

All coordinates are full-resolution raster pixels (x = column, y = row). A chip
at ``level`` L covers ``CHIP * L`` raster pixels and is resampled to ``CHIP``
model pixels. Neighbouring chips overlap by ``2 * MARGIN`` model pixels. Each
chip *owns* its core square; the cores tile the raster without gaps or overlap,
and a chip only reports objects whose box centre lies in its core. That removes
duplicates from the overlap while an object up to ``2 * MARGIN`` model pixels
wide is always seen whole by the chip that owns it.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

CHIP = 1008                  # SAM 3's input size
MARGIN = 126
CORE = CHIP - 2 * MARGIN     # 756
LEVELS = (1, 2, 4)           # raster pixels per model pixel, finest first
AUTO_MAX_CHIPS = 12          # "auto" detail: the finest level whose typical chip count for the view size is at most this
MAX_CHIPS = 48               # never queue more than this for one view


class Chip(NamedTuple):
    level: int
    i: int                   # column index
    j: int                   # row index

    @property
    def id(self) -> str:
        return f"{self.level}/{self.i}/{self.j}"

    @property
    def window(self) -> tuple[int, int, int, int]:
        """(x0, y0, x1, y1) the model sees; may reach outside the raster."""
        x0, y0 = (self.i * CORE - MARGIN) * self.level, (self.j * CORE - MARGIN) * self.level
        return x0, y0, x0 + CHIP * self.level, y0 + CHIP * self.level

    @property
    def core(self) -> tuple[int, int, int, int]:
        x0, y0 = self.i * CORE * self.level, self.j * CORE * self.level
        return x0, y0, x0 + CORE * self.level, y0 + CORE * self.level

    def owns(self, x: float, y: float) -> bool:
        x0, y0, x1, y1 = self.core
        return x0 <= x < x1 and y0 <= y < y1


class Coverage:
    """A coarse valid-data map, so that empty parts of the raster are never analysed."""

    def __init__(self, mask: np.ndarray, width: int, height: int):
        self.mask = np.asarray(mask, dtype=bool)
        self.width, self.height = int(width), int(height)

    @classmethod
    def from_source(cls, source, factor: int = 64) -> "Coverage":
        shape = (max(1, math.ceil(source.height / factor)), max(1, math.ceil(source.width / factor)))
        batch = source.pixel_window(0, 0, source.height, source.width, out_shape=shape)
        return cls(batch.mask, source.width, source.height)

    def has_data(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        sy, sx = self.mask.shape[0] / self.height, self.mask.shape[1] / self.width
        c0, c1 = max(0, math.floor(x0 * sx)), min(self.mask.shape[1], math.ceil(x1 * sx))
        r0, r1 = max(0, math.floor(y0 * sy)), min(self.mask.shape[0], math.ceil(y1 * sy))
        return c0 < c1 and r0 < r1 and bool(self.mask[r0:r1, c0:c1].any())


def _index_range(view, level: int, width: int, height: int):
    x0, y0, x1, y1 = view
    x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(width), x1), min(float(height), y1)
    if x0 >= x1 or y0 >= y1:
        return range(0), range(0)
    step = CORE * level
    return (range(int(x0 // step), int(math.ceil(x1 / step))),
            range(int(y0 // step), int(math.ceil(y1 / step))))


def chips_in_view(view, level: int, coverage: Coverage, limit: int) -> list[Chip] | None:
    """Chips with data whose core meets the view, nearest to its centre first; None if more than ``limit``."""
    cols, rows = _index_range(view, level, coverage.width, coverage.height)
    if len(cols) * len(rows) > 16 * limit:       # far too large to be worth enumerating
        return None
    chips = [c for c in (Chip(level, i, j) for j in rows for i in cols) if coverage.has_data(*c.core)]
    if len(chips) > limit:
        return None
    cx, cy = (view[0] + view[2]) / 2, (view[1] + view[3]) / 2

    def distance(chip):
        x0, y0, x1, y1 = chip.core
        return ((x0 + x1) / 2 - cx) ** 2 + ((y0 + y1) / 2 - cy) ** 2

    return sorted(chips, key=distance)


def plan_view(view, coverage: Coverage, level: int | None = None) -> tuple[int | None, list[Chip]]:
    """Choose the level and chips for a view. ``(None, [])`` means: too far out to analyse.

    The automatic level depends only on the size of the view, so panning at one zoom never changes it.
    """
    candidates = LEVELS if level is None else (level,)
    for candidate in candidates:
        step = CORE * candidate
        typical = ((view[2] - view[0]) / step + 1) * ((view[3] - view[1]) / step + 1)
        if level is None and typical > AUTO_MAX_CHIPS:
            continue
        chips = chips_in_view(view, candidate, coverage, MAX_CHIPS)
        if chips is not None:
            return candidate, chips
    return None, []


def ring(chips: list[Chip], coverage: Coverage) -> list[Chip]:
    """The chips surrounding a set of chips (analysed ahead of time, once the view itself is done)."""
    have = set(chips)
    out = {}
    for c in chips:
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                n = Chip(c.level, c.i + di, c.j + dj)
                if n not in have and n.i >= 0 and n.j >= 0 and coverage.has_data(*n.core):
                    out[n] = None
    return list(out)
