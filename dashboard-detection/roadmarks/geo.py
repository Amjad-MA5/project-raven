"""Road region of interest (ROI) and orthophoto tiling.

Coordinates: *native* pixels are full-resolution orthophoto pixels (col = x, row = y, origin top-left).
A tile covers ``size`` native pixels square and is read as ``out`` output pixels (``scale = size / out``),
so downsampling uses the GeoTIFF overviews when present.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_origin
from rasterio.warp import reproject
from rasterio.windows import Window
from scipy.ndimage import binary_dilation

RASTER_SUFFIXES = {".tif", ".tiff", ".vrt", ".img"}
BLOCK = 1024                  # cells per side of the blocks a road map is read and grown in


def _read_road(src, res: float, values=None) -> tuple[np.ndarray, Affine]:
    """``(road mask, transform)`` of a road map raster, ``k`` x ``k`` pixels per cell so cells are about ``res``."""
    size = abs(src.transform.a)
    k = max(1, round(res / size)) if src.crs and src.crs.is_projected else 1
    height, width = -(-src.height // k), -(-src.width // k)
    mask = np.zeros((height, width), bool)
    for row in range(0, height, BLOCK):
        for col in range(0, width, BLOCK):
            window = Window(col * k, row * k, min(BLOCK * k, src.width - col * k),
                            min(BLOCK * k, src.height - row * k))
            data = src.read(1, window=window)
            road = np.isin(data, list(values)) if values is not None else data > 0
            if src.nodata is not None:
                road &= data != src.nodata
            if not road.any():
                continue
            road = np.pad(road, ((0, -road.shape[0] % k), (0, -road.shape[1] % k)))
            cells = road.reshape(road.shape[0] // k, k, road.shape[1] // k, k).any(axis=(1, 3))
            mask[row:row + cells.shape[0], col:col + cells.shape[1]] = cells
    return mask, src.transform * Affine.scale(k)


class Roi:
    """Boolean road mask on its own north-up grid, in the orthophoto's CRS."""

    def __init__(self, mask: np.ndarray, transform: Affine, crs):
        self.mask = mask.astype(bool)
        self.transform = transform
        self.crs = rasterio.crs.CRS.from_user_input(crs)
        self.res = abs(transform.a)

    @classmethod
    def from_file(cls, path, crs=None, buffer_m: float = 0.0, res: float = 0.25, values=None) -> "Roi":
        """Raster: pixels > 0 (or in ``values``) excluding nodata are road. Vector: polygons are road.

        ``res`` is the road map's cell size in metres. A finer raster is reduced to about that size while it is
        read: a cell is road if any of its pixels is.
        """
        path = Path(path)
        if path.suffix.lower() in RASTER_SUFFIXES:
            with rasterio.open(path) as src:
                roi = cls(*_read_road(src, res, values), src.crs)
            if crs is not None and roi.crs != rasterio.crs.CRS.from_user_input(crs):
                raise ValueError(f"ROI CRS {roi.crs} differs from the orthophoto CRS {crs}; reproject it first")
        else:
            import geopandas as gpd
            from rasterio.features import rasterize
            shapes = gpd.read_file(path)
            if crs is not None:
                shapes = shapes.to_crs(crs)
            x0, y0, x1, y1 = shapes.total_bounds
            pad = buffer_m + res
            width, height = math.ceil((x1 - x0 + 2 * pad) / res), math.ceil((y1 - y0 + 2 * pad) / res)
            transform = from_origin(x0 - pad, y1 + pad, res, res)
            road = rasterize(((g, 1) for g in shapes.geometry if g is not None and not g.is_empty),
                             out_shape=(height, width), transform=transform, dtype="uint8") > 0
            roi = cls(road, transform, shapes.crs)
        return roi.buffered(buffer_m)

    def buffered(self, metres: float) -> "Roi":
        if metres <= 0:
            return self
        r = int(math.ceil(metres / self.res))
        pad = np.pad(self.mask, r)
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        disk = (xx ** 2 + yy ** 2) <= (metres / self.res) ** 2
        grown = np.zeros_like(pad)
        # block by block: road covers little of a site, and blocks without road cost nothing
        height, width = pad.shape
        for row in range(0, height, BLOCK):
            for col in range(0, width, BLOCK):
                top, left = max(0, row - r), max(0, col - r)
                part = pad[top:row + BLOCK + r, left:col + BLOCK + r]
                if part.any():
                    out = binary_dilation(part, structure=disk)[row - top:, col - left:]
                    target = grown[row:row + BLOCK, col:col + BLOCK]
                    target[...] = out[:target.shape[0], :target.shape[1]]
        return Roi(grown, self.transform * Affine.translation(-r, -r), self.crs)

    def bounds(self):
        """World bounds (left, bottom, right, top) of the road pixels."""
        rows, cols = np.nonzero(self.mask)
        if not len(rows):
            raise ValueError("the ROI contains no road pixels")
        x0, y0 = self.transform @ (cols.min(), rows.min())
        x1, y1 = self.transform @ (cols.max() + 1, rows.max() + 1)
        return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)

    def fraction(self, left, bottom, right, top) -> float:
        """Share of a world rectangle covered by road (on the ROI grid)."""
        inv = ~self.transform
        c0, r0 = inv @ (left, top)
        c1, r1 = inv @ (right, bottom)
        c0, c1 = sorted((c0, c1))
        r0, r1 = sorted((r0, r1))
        h, w = self.mask.shape
        cs, ce = max(0, int(math.floor(c0))), min(w, int(math.ceil(c1)))
        rs, re = max(0, int(math.floor(r0))), min(h, int(math.ceil(r1)))
        if ce <= cs or re <= rs:
            return 0.0
        area = max(1.0, (c1 - c0) * (r1 - r0))
        return float(self.mask[rs:re, cs:ce].sum()) / area

    def to_grid(self, transform: Affine, shape) -> np.ndarray:
        """ROI resampled (nearest) onto another grid in the same CRS."""
        out = np.zeros(shape, dtype="uint8")
        # hand over only the part of the road map under the target grid
        inverse = ~self.transform
        corners = [inverse @ (transform @ (x, y)) for x in (0, shape[1]) for y in (0, shape[0])]
        cols, rows = zip(*corners)
        c0, r0 = max(0, math.floor(min(cols)) - 1), max(0, math.floor(min(rows)) - 1)
        c1, r1 = min(self.mask.shape[1], math.ceil(max(cols)) + 1), min(self.mask.shape[0], math.ceil(max(rows)) + 1)
        if c1 <= c0 or r1 <= r0:
            return out.astype(bool)
        reproject(self.mask[r0:r1, c0:c1].astype("uint8"), out,
                  src_transform=self.transform * Affine.translation(c0, r0), src_crs=self.crs,
                  dst_transform=transform, dst_crs=self.crs, resampling=Resampling.nearest)
        return out.astype(bool)

    def contains(self, x: float, y: float) -> bool:
        c, r = ~self.transform @ (x, y)
        r, c = int(math.floor(r)), int(math.floor(c))
        return 0 <= r < self.mask.shape[0] and 0 <= c < self.mask.shape[1] and bool(self.mask[r, c])


@dataclass(frozen=True)
class Tile:
    col: int      # native pixel column of the top-left corner
    row: int      # native pixel row of the top-left corner
    size: int     # native pixels per side
    out: int      # output pixels per side

    @property
    def scale(self) -> float:
        return self.size / self.out

    @property
    def name(self) -> str:
        return f"r{self.row}_c{self.col}_s{self.size}"

    def to_native(self, u, v):
        """Output-pixel coordinates -> native orthophoto pixel coordinates."""
        return self.col + np.asarray(u) * self.scale, self.row + np.asarray(v) * self.scale

    def from_native(self, x, y):
        return (np.asarray(x) - self.col) / self.scale, (np.asarray(y) - self.row) / self.scale

    def intersects(self, other: "Tile") -> bool:
        return (self.col < other.col + other.size and other.col < self.col + self.size
                and self.row < other.row + other.size and other.row < self.row + self.size)


class OrthoTiler:
    """Square tiles over the ROI, read downsampled with everything outside the ROI blanked."""

    def __init__(self, ortho, roi: Roi, scale: float = 2.0, tile: int = 640, overlap: int = 128,
                 min_roi_fraction: float = 0.005, fill: int = 0):
        if not 0 <= overlap < tile:
            raise ValueError("overlap must be in [0, tile)")
        self.path = Path(ortho)
        self.src = rasterio.open(self.path)
        if roi.crs != self.src.crs:
            raise ValueError(f"ROI CRS {roi.crs} differs from the orthophoto CRS {self.src.crs}")
        self.roi, self.out, self.fill = roi, int(tile), int(fill)
        self.size = int(round(tile * scale))
        self.stride = int(round((tile - overlap) * scale))
        self.min_roi_fraction = min_roi_fraction
        interp = self.src.colorinterp
        self.alpha = (interp.index(rasterio.enums.ColorInterp.alpha) + 1
                      if rasterio.enums.ColorInterp.alpha in interp else None)

    def close(self):
        self.src.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def transform(self) -> Affine:
        return self.src.transform

    def tile_bounds(self, t: Tile):
        x0, y0 = self.src.transform @ (t.col, t.row)
        x1, y1 = self.src.transform @ (t.col + t.size, t.row + t.size)
        return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)

    def tile_transform(self, t: Tile) -> Affine:
        return self.src.transform * Affine.translation(t.col, t.row) * Affine.scale(t.scale)

    def tiles(self) -> list[Tile]:
        inv = ~self.src.transform
        left, bottom, right, top = self.roi.bounds()
        c0, r0 = inv @ (left, top)
        c1, r1 = inv @ (right, bottom)
        c0, c1 = sorted((max(0, c0), min(self.src.width, c1)))
        r0, r1 = sorted((max(0, r0), min(self.src.height, r1)))
        cols = range(int(c0 // self.stride) * self.stride, int(math.ceil(c1)), self.stride)
        rows = range(int(r0 // self.stride) * self.stride, int(math.ceil(r1)), self.stride)
        out = []
        for row in rows:
            for col in cols:
                t = Tile(col, row, self.size, self.out)
                if self.roi.fraction(*self.tile_bounds(t)) >= self.min_roi_fraction:
                    out.append(t)
        return out

    def read(self, t: Tile):
        """RGB uint8 (out, out, 3) with non-road and no-data pixels set to ``fill``, and the valid mask."""
        rgb = np.full((self.out, self.out, 3), self.fill, dtype="uint8")
        valid = np.zeros((self.out, self.out), dtype=bool)
        cs, rs = max(0, t.col), max(0, t.row)
        ce, re = min(self.src.width, t.col + t.size), min(self.src.height, t.row + t.size)
        if ce > cs and re > rs:
            u0, v0 = int(round((cs - t.col) / t.scale)), int(round((rs - t.row) / t.scale))
            u1, v1 = int(round((ce - t.col) / t.scale)), int(round((re - t.row) / t.scale))
            if u1 > u0 and v1 > v0:
                bands = [1, 2, 3] + ([self.alpha] if self.alpha else [])
                data = self.src.read(bands, window=Window(cs, rs, ce - cs, re - rs),
                                     out_shape=(len(bands), v1 - v0, u1 - u0), resampling=Resampling.average)
                rgb[v0:v1, u0:u1] = np.moveaxis(data[:3], 0, -1)
                valid[v0:v1, u0:u1] = data[3] > 0 if self.alpha else True
        valid &= self.roi.to_grid(self.tile_transform(t), valid.shape)
        rgb[~valid] = self.fill
        return rgb, valid
