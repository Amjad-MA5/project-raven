"""The analysis frame (which part of the raster, at which level) and small GeoTIFF helpers.

A *frame* pixel at level L covers L x L raster pixels. Frame coordinates are continuous:
x = column, y = row, and the centre of pixel (row, col) is at (col + 0.5, row + 0.5).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.windows import Window

BLOCK = 512


@dataclass(frozen=True)
class Frame:
    x0: int                  # raster pixel of the frame's left edge (a multiple of ``level``)
    y0: int
    width: int               # frame pixels
    height: int
    level: int               # raster pixels per frame pixel

    @classmethod
    def covering(cls, source_width: int, source_height: int, level: int, bounds=None, align: int | None = None) -> "Frame":
        """The frame over ``bounds`` (raster pixels; default: the whole raster), its origin aligned to ``align``."""
        align = max(align or level, level)
        x0, y0, x1, y1 = bounds or (0, 0, source_width, source_height)
        x0, y0 = max(0, int(x0)) // align * align, max(0, int(y0)) // align * align
        x1, y1 = min(source_width, int(math.ceil(x1))), min(source_height, int(math.ceil(y1)))
        if x0 >= x1 or y0 >= y1:
            raise ValueError("the window does not intersect the raster")
        return cls(x0, y0, -(-(x1 - x0) // level), -(-(y1 - y0) // level), level)

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        return self.x0, self.y0, self.x0 + self.width * self.level, self.y0 + self.height * self.level

    def to_raster(self, xy: np.ndarray) -> np.ndarray:
        return np.asarray(xy, float) * self.level + (self.x0, self.y0)

    def transform(self, source_transform) -> Affine:
        return Affine(*tuple(source_transform)[:6]) @ Affine.translation(self.x0, self.y0) @ Affine.scale(self.level)


def write_tif(path, array: np.ndarray, transform, crs, dtype: str | None = None, nodata=None) -> None:
    """A tiled, compressed single-band GeoTIFF, written block by block; empty blocks take no space."""
    path = Path(path)
    dtype = dtype or str(array.dtype)
    partial = path.with_name(path.name + ".part")
    height, width = array.shape
    profile = dict(driver="GTiff", width=width, height=height, count=1, dtype=dtype, crs=crs, transform=transform,
                   tiled=True, blockxsize=BLOCK, blockysize=BLOCK, compress="deflate", predictor=2,
                   sparse_ok=True, BIGTIFF="IF_SAFER", nodata=nodata)
    with rasterio.open(partial, "w", **profile) as dst:
        for row in range(0, height, BLOCK):
            for col in range(0, width, BLOCK):
                block = array[row:row + BLOCK, col:col + BLOCK]
                if block.any():
                    dst.write(block.astype(dtype, copy=False), 1, window=Window(col, row, block.shape[1], block.shape[0]))
    os.replace(partial, path)


def read_tif(path) -> tuple[np.ndarray, Affine, object]:
    """``(array, transform, crs)`` of a single-band raster; blocks without data stay untouched zero pages."""
    with rasterio.open(path) as src:
        out = np.zeros((src.height, src.width), src.dtypes[0])
        for _, window in src.block_windows(1):
            block = src.read(1, window=window)
            if block.any():
                out[window.row_off:window.row_off + window.height, window.col_off:window.col_off + window.width] = block
        return out, src.transform, src.crs


class Validity:
    """Where the source raster has data, read window by window at frame resolution."""

    def __init__(self, path, frame: Frame):
        self.frame = frame
        self._src = rasterio.open(path)

    def __call__(self, row: int, col: int, height: int, width: int) -> np.ndarray:
        """Bool array for a frame-pixel window (which may reach outside the raster)."""
        level, src = self.frame.level, self._src
        out = np.zeros((height, width), bool)
        x0, y0 = self.frame.x0 + col * level, self.frame.y0 + row * level
        cx0, cy0 = max(x0, 0), max(y0, 0)
        cx1, cy1 = min(x0 + width * level, src.width), min(y0 + height * level, src.height)
        if cx0 >= cx1 or cy0 >= cy1:
            return out
        left, top = (cx0 - x0) // level, (cy0 - y0) // level
        w, h = min(width - left, -(-(cx1 - cx0) // level)), min(height - top, -(-(cy1 - cy0) // level))
        mask = src.dataset_mask(window=Window(cx0, cy0, cx1 - cx0, cy1 - cy0), out_shape=(h, w),
                                resampling=Resampling.nearest)
        out[top:top + h, left:left + w] = mask > 0
        return out

    def close(self):
        self._src.close()
