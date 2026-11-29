"""Compare orthophotos and measure road footprint gains on a common grid."""
from __future__ import annotations

import io
import math
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import rasterio
from affine import Affine
from PIL import Image
from rasterio.enums import ColorInterp, Resampling
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as project_points


def _jpeg(rgb: np.ndarray) -> bytes:
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, format="JPEG", quality=85)
    return out.getvalue()


class SurveyComparison:
    """Warp survey tiles to the latest TIFF so both dates share a map grid."""

    def __init__(self, latest, earlier, tile_size: int):
        for source in (latest, earlier):
            if not source.crs:
                raise ValueError(f"{source.path.name} needs a CRS for survey comparison")
            if any(dtype != "uint8" for dtype in source.dtypes):
                raise ValueError("survey comparison requires 8-bit imagery")
        self.latest, self.earlier = latest, earlier
        self.road_change = None
        self.tile_size = tile_size
        self.max_level = max(0, math.ceil(math.log2(max(latest.width, latest.height) / tile_size)))
        y, x = np.indices((tile_size, tile_size))
        self.missing = np.where((x + y) % 12 < 3, 69, 43).astype("uint8")
        self.get = lru_cache(maxsize=512)(self._tile)

    def measure_roads(self, earlier_mask, latest_mask, region=None, region_mask=None):
        """Measure road gain inside an optional polygon or same-grid region mask."""
        region_context = rasterio.open(region_mask) if region_mask is not None else nullcontext(None)
        with (region_context as roi, rasterio.open(latest_mask) as new, rasterio.open(earlier_mask) as old,
              rasterio.open(self.latest.path) as latest, rasterio.open(self.earlier.path) as earlier):
            if not new.crs or not new.crs.is_projected or not old.crs:
                raise ValueError("road comparison requires georeferenced masks and a projected latest mask")
            if any(mask.count != 1 or mask.dtypes[0] != "uint8" for mask in (old, new)):
                raise ValueError("road comparison requires single-band uint8 road masks")
            _, to_metres = new.crs.linear_units_factor
            pixel_area = abs(new.transform.determinant) * to_metres ** 2
            grid = dict(crs=new.crs, transform=new.transform, width=new.width, height=new.height)
            if roi is not None and (roi.crs != new.crs or roi.width != new.width or roi.height != new.height
                                    or not np.allclose(tuple(roi.transform)[:6], tuple(new.transform)[:6])):
                raise ValueError("road comparison region mask must share the latest road-mask grid")
            self._road_dir = TemporaryDirectory(prefix="raven-road-change-")
            self._road_path = Path(self._road_dir.name) / "gain.tif"
            counts = {"earlier": 0, "latest": 0, "added": 0, "removed": 0, "compared": 0}
            with (WarpedVRT(old, **grid, dtype="uint8", nodata=255) as previous,
                  WarpedVRT(latest, **grid, add_alpha=ColorInterp.alpha not in latest.colorinterp) as after,
                  WarpedVRT(earlier, **grid, add_alpha=ColorInterp.alpha not in earlier.colorinterp) as before,
                  rasterio.open(self._road_path, "w", driver="GTiff", **grid, count=1, dtype="uint8",
                                nodata=3, tiled=True, compress="deflate", BIGTIFF="IF_SAFER") as result):
                after_alpha = after.colorinterp.index(ColorInterp.alpha) + 1
                before_alpha = before.colorinterp.index(ColorInterp.alpha) + 1
                for _, window in result.block_windows(1):
                    current = new.read(1, window=window, masked=True).filled(255)
                    prior = previous.read(1, window=window)
                    if roi is not None:
                        inside = roi.read(1, window=window) > 0
                    elif region is None:
                        inside = np.ones(current.shape, dtype=bool)
                    else:
                        ring = [*region, region[0]]
                        geometry = {"type": "Polygon", "coordinates": [ring]}
                        inside = rasterize(
                            [(geometry, 1)], out_shape=current.shape,
                            transform=new.window_transform(window), fill=0, dtype="uint8",
                        ).astype(bool)
                    known = ((after.read(after_alpha, window=window) > 0)
                             & (before.read(before_alpha, window=window) > 0)
                             & (current <= 1) & (prior <= 1) & inside)
                    gain = known & (current == 1) & (prior == 0)
                    loss = known & (current == 0) & (prior == 1)
                    codes = np.full(current.shape, 3, dtype="uint8")
                    codes[inside] = 0
                    codes[known] = 1
                    codes[gain] = 2
                    result.write(codes, 1, window=window)
                    counts["earlier"] += np.count_nonzero(known & (prior == 1))
                    counts["latest"] += np.count_nonzero(known & (current == 1))
                    counts["added"] += np.count_nonzero(gain)
                    counts["removed"] += np.count_nonzero(loss)
                    counts["compared"] += np.count_nonzero(known)
        self.road_change = {
            "earlier_area_m2": counts["earlier"] * pixel_area,
            "latest_area_m2": counts["latest"] * pixel_area,
            "added_area_m2": counts["added"] * pixel_area,
            "removed_area_m2": counts["removed"] * pixel_area,
            "net_change_m2": (counts["latest"] - counts["earlier"]) * pixel_area,
            "compared_area_m2": counts["compared"] * pixel_area,
        }

    def _rgba(self, source, target_grid, shape=None):
        # Choose a suitable overview so a zoomed-out tile never reads the full raster.
        height, width = shape or (self.tile_size, self.tile_size)
        x, y = width / 2, height / 2
        points = [target_grid @ p for p in ((x, y), (x + 1, y), (x, y + 1))]
        if source.crs != self.latest.crs:
            points = list(zip(*project_points(self.latest.crs, source.crs, *zip(*points))))
        a, b, c = [(~source.transform) @ point for point in points]
        scale = min(math.dist(a, b), math.dist(a, c))
        levels = source.overviews[1]
        overview = max((i for i, factor in enumerate(levels) if factor <= scale), default=None)
        options = {} if overview is None else {"overview_level": overview}
        with rasterio.open(source.path, **options) as ds:
            has_alpha = ColorInterp.alpha in ds.colorinterp
            with WarpedVRT(ds, crs=self.latest.crs, transform=target_grid,
                           width=width, height=height,
                           resampling=Resampling.bilinear, add_alpha=not has_alpha) as warped:
                rgb = [ds.colorinterp.index(channel) + 1 for channel in
                       (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
                       if channel in ds.colorinterp]
                if len(rgb) != 3:
                    rgb = [1, 2, 3] if ds.count >= 3 else [1, 1, 1]
                alpha = warped.colorinterp.index(ColorInterp.alpha) + 1
                bands = warped.read([*rgb, alpha])
        return bands[:3].transpose(1, 2, 0), bands[3] > 0

    def _tile(self, mode: str, z: int, x: int, y: int) -> bytes | None:
        if mode not in {"earlier", "difference", "new-road"} or not 0 <= z <= self.max_level:
            return None
        step = 1 << z
        col, row = x * self.tile_size * step, y * self.tile_size * step
        if not (0 <= col < self.latest.width and 0 <= row < self.latest.height):
            return None
        target_grid = self.latest.transform * Affine.translation(col, row) * Affine.scale(step)
        if mode == "new-road":
            if self.road_change is None:
                return None
            latest, _ = self._rgba(self.latest, target_grid)
            with rasterio.open(self._road_path) as ds, WarpedVRT(
                ds, crs=self.latest.crs, transform=target_grid,
                width=self.tile_size, height=self.tile_size, src_nodata=3, nodata=3
            ) as warped:
                codes = warped.read(1)
            latest[codes == 1] //= 2
            latest[codes == 2] = [54, 241, 164]
            latest[codes == 0] = self.missing[codes == 0, None]
            return _jpeg(latest)
        earlier, valid = self._rgba(self.earlier, target_grid)
        if mode == "difference":
            latest, latest_valid = self._rgba(self.latest, target_grid)
            valid &= latest_valid
            magnitude = np.abs(latest.astype(np.int16) - earlier).mean(axis=2)
            strength = np.clip(magnitude / 96, 0, 1)[:, :, None]
            gray = latest.mean(axis=2)[:, :, None] * 0.40
            earlier = ((1 - strength) * gray + strength * [255, 165, 46]).astype("uint8")
        earlier[~valid] = self.missing[~valid, None]
        return _jpeg(earlier)


class AlignedEarlierSource:
    """Read earlier imagery in the latest survey's pixel coordinates."""

    def __init__(self, comparison):
        self.comparison = comparison
        latest = comparison.latest
        self.width, self.height = latest.width, latest.height
        self.info = latest.info

    def pixel_window(self, row, col, height, width, *, out_shape):
        target = (self.comparison.latest.transform @ Affine.translation(col, row)
                  @ Affine.scale(width / out_shape[1], height / out_shape[0]))
        rgb, valid = self.comparison._rgba(self.comparison.earlier, target, out_shape)
        return SimpleNamespace(array=rgb.transpose(2, 0, 1), mask=valid, count=3)
