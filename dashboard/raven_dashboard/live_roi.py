"""The road the dashboard has segmented so far, as the marking detector's road map (``--marks-roi live``).

The analyzer keeps a confidence PNG per segmented chip and model (score x 100). Every chip of the model selected
in the page is painted, at ``score >= threshold``, onto a coarse grid over the latest raster (``CELL`` raster
pixels per cell, 0.4 m at 2.5 cm), and the grid becomes a ``roadmarks.Roi`` in world coordinates, grown by
``buffer_m``. The map grows while you look around; switching the model switches the map. Once painted, a chip
stays on the map even after the analyzer drops it from its cache.
"""
from __future__ import annotations

import io

import numpy as np
from affine import Affine
from PIL import Image

CELL = 16                     # raster pixels per road-map cell


class LiveRoadMap:
    def __init__(self, analyzer, transform, crs, width: int, height: int, *, threshold: float = 0.5,
                 buffer_m: float = 1.5, cell: int = CELL):
        self.analyzer, self.crs = analyzer, crs
        self.transform = Affine(*transform[:6]) if not isinstance(transform, Affine) else transform
        self.cell, self.buffer_m = cell, buffer_m
        self.level = round(threshold * 100)       # confidence PNGs hold score x 100
        self.shape = (-(-height // cell), -(-width // cell))
        self.grids: dict[str, np.ndarray] = {}
        self.chips: dict[str, set] = {}

    @property
    def model(self) -> str:
        return self.analyzer.active_model

    def update(self) -> tuple[str, int]:
        """Paint the selected model's new chips; ``(model, chips painted)`` changes whenever the map does."""
        model = self.model
        grid = self.grids.setdefault(model, None)
        seen = self.chips.setdefault(model, set())
        for chip, png in self.analyzer.segmented(model, seen):
            if grid is None:
                grid = self.grids[model] = np.zeros(self.shape, dtype=bool)
            self._paint(grid, chip, png)
            seen.add(chip)
        return model, len(seen)

    def _paint(self, grid: np.ndarray, chip, png: bytes):
        road = np.asarray(Image.open(io.BytesIO(png))) >= self.level
        if not road.any():
            return
        x0, y0, x1, y1 = chip.core                               # raster pixels
        c0, r0 = int(np.floor(x0 / self.cell)), int(np.floor(y0 / self.cell))
        c1, r1 = int(np.ceil(x1 / self.cell)), int(np.ceil(y1 / self.cell))
        # any road in a cell makes it road: box-average the 0/255 mask, keep every non-zero cell
        small = np.asarray(Image.fromarray(road.astype(np.uint8) * 255).resize((c1 - c0, r1 - r0), Image.BOX)) > 0
        rows, cols = grid.shape
        rs, cs = max(0, r0), max(0, c0)
        re, ce = min(rows, r1), min(cols, c1)
        if re > rs and ce > cs:
            grid[rs:re, cs:ce] |= small[rs - r0:re - r0, cs - c0:ce - c0]

    def roi(self, roadmarks, model: str | None = None):
        """The map as a ``roadmarks.Roi`` (cropped to the road, grown by ``buffer_m``), or None without road."""
        grid = self.grids.get(model or self.model)
        if grid is None or not grid.any():
            return None
        rows, cols = np.nonzero(grid.any(axis=1))[0], np.nonzero(grid.any(axis=0))[0]
        r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        transform = self.transform * Affine.translation(c0 * self.cell, r0 * self.cell) * Affine.scale(self.cell)
        return roadmarks.Roi(grid[r0:r1, c0:c1], transform, self.crs).buffered(self.buffer_m)

    def problem(self) -> str | None:
        """Why the selected model gives no road (it failed to load, say), or None."""
        state = getattr(self.analyzer, "_states", {}).get(self.model, {})
        return state.get("message") if state.get("state") == "error" else None

    def describe(self, model: str | None = None) -> str:
        model = model or self.model
        grid = self.grids.get(model)
        area = 0.0 if grid is None else float(grid.sum()) * (abs(self.transform.a) * self.cell) ** 2
        return f"live: {model}, {len(self.chips.get(model, ()))} chips, {area / 1e4:.2f} ha of road"
