"""Where a raster has imagery, so that empty parts are never read for the map."""
from __future__ import annotations

import math

import numpy as np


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
