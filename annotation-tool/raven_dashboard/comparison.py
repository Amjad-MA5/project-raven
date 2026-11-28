"""Compare two surveys on the pixel grid of the latest orthophoto."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import ColorInterp, Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as project_points

from .server import _jpeg


class SurveyComparison:
    def __init__(self, latest, earlier, tile_size):
        for source in (latest, earlier):
            if not source.crs:
                raise ValueError(f"{source.path.name} needs a CRS for survey comparison")
            if any(dtype != "uint8" for dtype in source.dtypes):
                raise ValueError("survey comparison requires 8-bit imagery")
        self.latest, self.earlier = latest, earlier
        self.tile_size = tile_size
        self.max_level = max(0, math.ceil(math.log2(max(latest.width, latest.height) / tile_size)))
        y, x = np.indices((tile_size, tile_size))
        self.missing = np.where((x + y) % 12 < 3, 69, 43).astype("uint8")
        self.get = lru_cache(maxsize=512)(self._tile)

    def _rgba(self, source, grid):
        # Open the closest sufficiently detailed source overview. A zoomed-out tile
        # can cover billions of source pixels, but its warp only needs a small overview.
        mid = self.tile_size / 2
        points = [grid @ p for p in ((mid, mid), (mid + 1, mid), (mid, mid + 1))]
        if source.crs != self.latest.crs:
            points = list(zip(*project_points(self.latest.crs, source.crs, *zip(*points))))
        a, b, c = [(~source.transform) @ point for point in points]
        scale = min(math.dist(a, b), math.dist(a, c))
        levels = source.overviews[1]
        overview = max((i for i, factor in enumerate(levels) if factor <= scale), default=None)
        options = {} if overview is None else {"overview_level": overview}
        with rasterio.open(source.path, **options) as ds:
            alpha = ColorInterp.alpha in ds.colorinterp
            with WarpedVRT(ds, crs=self.latest.crs, transform=grid, width=self.tile_size, height=self.tile_size,
                           resampling=Resampling.bilinear, add_alpha=not alpha) as warped:
                rgb = [ds.colorinterp.index(ch) + 1 for ch in
                       (ColorInterp.red, ColorInterp.green, ColorInterp.blue) if ch in ds.colorinterp]
                if len(rgb) != 3:
                    rgb = [1, 2, 3] if ds.count >= 3 else [1, 1, 1]
                bands = warped.read([*rgb, warped.colorinterp.index(ColorInterp.alpha) + 1])
        return bands[:3].transpose(1, 2, 0), bands[3] > 0

    def _tile(self, mode, z, x, y):
        if not 0 <= z <= self.max_level:
            return None
        step = 1 << z
        col, row = x * self.tile_size * step, y * self.tile_size * step
        if not (0 <= col < self.latest.width and 0 <= row < self.latest.height):
            return None
        grid = self.latest.transform @ Affine.translation(col, row) @ Affine.scale(step)
        rgb, valid = self._rgba(self.earlier, grid)
        if mode == "difference":
            latest, latest_valid = self._rgba(self.latest, grid)
            valid &= latest_valid
            # Absolute RGB change, averaged across channels. Retain dim terrain
            # detail for orientation and blend greater changes toward amber.
            magnitude = np.abs(latest.astype(np.int16) - rgb).mean(axis=2)
            strength = np.clip(magnitude / 96, 0, 1)[:, :, None]
            gray = latest.mean(axis=2)[:, :, None] * .40
            rgb = ((1 - strength) * gray + strength * [255, 165, 46]).astype("uint8")
        rgb[~valid] = self.missing[~valid, None]
        return _jpeg(rgb)
