"""Common raster grid shared by every flight and the design surfaces."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin


@dataclass(frozen=True)
class Grid:
    xmin: float
    ymax: float
    res: float
    width: int   # columns
    height: int  # rows
    crs: str

    @classmethod
    def from_config(cls, cfg) -> "Grid":
        g = cfg["grid"]
        res = float(g["res"])
        return cls(float(g["xmin"]), float(g["ymax"]), res,
                   int(round(g["width_m"] / res)), int(round(g["height_m"] / res)), cfg["crs"])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def transform(self):
        return from_origin(self.xmin, self.ymax, self.res, self.res)

    @property
    def cell_area(self) -> float:
        return self.res * self.res

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (self.xmin, self.ymax - self.height * self.res, self.xmin + self.width * self.res, self.ymax)

    def index(self, x: np.ndarray, y: np.ndarray):
        """world -> (row, col, inside-mask)"""
        col = np.floor((x - self.xmin) / self.res).astype(np.int64)
        row = np.floor((self.ymax - y) / self.res).astype(np.int64)
        ok = (col >= 0) & (col < self.width) & (row >= 0) & (row < self.height)
        return row, col, ok

    def xy(self, row, col):
        """cell centre coordinates"""
        return self.xmin + (np.asarray(col) + 0.5) * self.res, self.ymax - (np.asarray(row) + 0.5) * self.res

    def cells(self, metres: float) -> int:
        return max(1, int(round(metres / self.res)))

    # --- GeoTIFF helpers -------------------------------------------------
    def write(self, path: Path, arr: np.ndarray, nodata=None, **tags):
        arr = np.asarray(arr)
        count = 1 if arr.ndim == 2 else arr.shape[0]
        if nodata is None and np.issubdtype(arr.dtype, np.floating):
            nodata = np.nan
        prof = dict(driver="GTiff", width=self.width, height=self.height, count=count, dtype=arr.dtype.name,
                    crs=self.crs, transform=self.transform, compress="deflate", tiled=True, nodata=nodata)
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", **prof) as dst:
            dst.write(arr if arr.ndim == 3 else arr[None])
            if tags:
                dst.update_tags(**{k: str(v) for k, v in tags.items()})

    def read(self, path: Path) -> np.ndarray:
        with rasterio.open(path) as src:
            if src.shape != self.shape or not np.allclose(src.transform[:6], self.transform[:6]):
                raise ValueError(f"{path} is not on the common grid")
            a = src.read()
        return a[0] if a.shape[0] == 1 else a
