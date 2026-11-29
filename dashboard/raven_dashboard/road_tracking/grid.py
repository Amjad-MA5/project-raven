"""The fixed analysis grid: which chips a segmentation provider processes.

All coordinates are full-resolution raster pixels (x = column, y = row). A chip
at ``level`` L covers ``CHIP * L`` raster pixels and is resampled to ``CHIP``
model pixels. Neighbouring chips overlap by ``2 * MARGIN`` model pixels. Only
the *core* square of a chip's mask is kept; the cores tile the raster without
gaps or overlap, so the masks stitch together, and the margin gives the model
context around every pixel it reports.
"""
from __future__ import annotations

import math
import heapq
from typing import NamedTuple

import numpy as np

CHIP = 1008                  # common provider input size
MARGIN = 126
CORE = CHIP - 2 * MARGIN     # 756
LEVELS = (2, 4, 8, 16)       # raster pixels per model pixel, finest first
ANALYSIS_LEVEL = 4           # fixed dashboard segmentation scale; map zoom only selects visible chips
AUTO_MAX_CHIPS = 12          # "auto" detail: the finest level whose typical chip count for the view size is at most this
MAX_CHIPS = 64               # never queue more than this for one view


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


class ShiftedChip(NamedTuple):
    """A chip off the fixed grid: its core starts ``(shift_x, shift_y)`` model pixels before cell ``(i, j)``."""
    level: int
    i: int
    j: int
    shift_x: int
    shift_y: int

    @property
    def id(self) -> str:
        return f"{self.level}/{self.i}/{self.j}+{self.shift_x},{self.shift_y}"

    @property
    def core(self) -> tuple[int, int, int, int]:
        x0, y0 = (self.i * CORE - self.shift_x) * self.level, (self.j * CORE - self.shift_y) * self.level
        return x0, y0, x0 + CORE * self.level, y0 + CORE * self.level

    @property
    def window(self) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = self.core
        pad = MARGIN * self.level
        return x0 - pad, y0 - pad, x1 + pad, y1 + pad


def window_at(x: float, y: float, level: int, origin: tuple[int, int] = (0, 0)) -> ShiftedChip:
    """A chip centred on raster pixel ``(x, y)``, its pixels aligned to the level grid through ``origin``."""
    shifts = []
    for centre, start in zip((x, y), origin):
        core_start = start + round((centre - start) / level - CORE / 2) * level
        shifts.append(-(core_start // level))
    return ShiftedChip(level, 0, 0, shifts[0], shifts[1])


def shifted_chips(level: int, offset: tuple[float, float], coverage, bounds=None) -> list:
    """All chips with data of a grid shifted by ``offset`` (fractions of a core), in row-major order.

    Offset (0, 0) is the fixed grid; (0.5, 0.5) puts each of its seams in the middle of a core.
    ``bounds`` (raster pixels) limits the chips to those whose core meets it.
    """
    shift_x, shift_y = (round(v * CORE) % CORE for v in offset)
    x0, y0, x1, y1 = bounds or (0, 0, coverage.width, coverage.height)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(coverage.width, x1), min(coverage.height, y1)
    if x0 >= x1 or y0 >= y1:
        return []
    step = CORE * level
    cols = range(int((x0 + shift_x * level) // step), int(math.ceil((x1 + shift_x * level) / step)))
    rows = range(int((y0 + shift_y * level) // step), int(math.ceil((y1 + shift_y * level) / step)))
    chips = (ShiftedChip(level, i, j, shift_x, shift_y) for j in rows for i in cols)
    return [c for c in chips if coverage.has_data(*c.core)]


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


def next_chips_in_view(view, level: int, coverage: Coverage, limit: int,
                       skip: set[Chip] | None = None, include=None) -> tuple[list[Chip], bool]:
    """Find the nearest uncached, eligible chips without enumerating the full viewport."""
    cols, rows = _index_range(view, level, coverage.width, coverage.height)
    if not cols or not rows or limit <= 0:
        return [], False
    cx, cy = (view[0] + view[2]) / 2, (view[1] + view[3]) / 2
    step = CORE * level
    col_order = sorted(cols, key=lambda i: (abs((i + 0.5) * step - cx), i))
    row_order = sorted(rows, key=lambda j: (abs((j + 0.5) * step - cy), j))
    skipped = skip or set()
    queue, visited, selected = [(0.0, 0, 0)], {(0, 0)}, []
    while queue:
        _, ci, ri = heapq.heappop(queue)
        chip = Chip(level, col_order[ci], row_order[ri])
        if chip not in skipped and coverage.has_data(*chip.core) and (include is None or include(chip)):
            if len(selected) == limit:
                return selected, True
            selected.append(chip)
        for ni, nr in ((ci + 1, ri), (ci, ri + 1)):
            if ni < len(col_order) and nr < len(row_order) and (ni, nr) not in visited:
                visited.add((ni, nr))
                x = (col_order[ni] + 0.5) * step - cx
                y = (row_order[nr] + 0.5) * step - cy
                heapq.heappush(queue, (x * x + y * y, ni, nr))
    return selected, False


def plan_view(view, coverage: Coverage, level: int | None = None) -> tuple[int | None, list[Chip]]:
    """Choose the level and chips for a view. ``(None, [])`` means: too far out to analyse.

    The automatic level depends only on the size of the view, so panning at one zoom never changes it.
    The coarsest level is used for any larger view that still fits ``MAX_CHIPS``.
    """
    candidates = LEVELS if level is None else (level,)
    for candidate in candidates:
        step = CORE * candidate
        typical = ((view[2] - view[0]) / step + 1) * ((view[3] - view[1]) / step + 1)
        if level is None and candidate != LEVELS[-1] and typical > AUTO_MAX_CHIPS:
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
