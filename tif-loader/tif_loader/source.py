"""Read requested windows from possibly very large GeoTIFFs."""
from __future__ import annotations

import math
import threading
from contextlib import contextmanager
from pathlib import Path

import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.windows import Window

from .batch import TifBatch


class TifSource:
    """A GeoTIFF source which reads windows on demand.

    Coordinate windows are ``(xmin, ymin, xmax, ymax)`` in the raster's CRS.
    Tile sizes are pixels as ``(rows, columns)``; iteration is top row first.

    ``keep_open`` keeps up to that many read handles open between window reads
    (for servers that read many small windows); the default opens the file for
    each read. Call ``close()`` to release them.
    """

    def __init__(self, path, *, keep_open: int = 0):
        self.path = Path(path).expanduser().resolve()
        self._keep_open = int(keep_open)
        self._idle: list = []
        self._idle_lock = threading.Lock()
        with rasterio.open(self.path) as ds:
            self.width, self.height, self.count = ds.width, ds.height, ds.count
            self.crs, self.transform, self.nodata = ds.crs, ds.transform, ds.nodata
            self.bounds = tuple(ds.bounds)
            self.profile = ds.profile.copy()
            self.dtypes = tuple(ds.dtypes)
            self.block_shapes = tuple(tuple(map(int, shape)) for shape in ds.block_shapes)
            self.overviews = {i: tuple(ds.overviews(i)) for i in range(1, ds.count + 1)}
            self.descriptions = ds.descriptions
            self.colorinterp = ds.colorinterp
            self.tags = ds.tags()
        self.info = self._make_info()

    def __repr__(self) -> str:
        return f"TifSource({self.path.name}, {self.width:,}x{self.height:,}, {self.count} bands)"

    def _make_info(self) -> dict:
        """JSON-friendly raster facts; opening the file reads metadata only."""
        return {
            "path": str(self.path), "driver": self.profile.get("driver"),
            "width": self.width, "height": self.height, "count": self.count,
            "dtypes": list(self.dtypes), "crs": str(self.crs) if self.crs else None,
            "bounds": list(self.bounds), "transform": list(self.transform)[:6],
            "resolution": [math.hypot(self.transform.a, self.transform.d), math.hypot(self.transform.b, self.transform.e)],
            "nodata": self.nodata, "block_shapes": [list(s) for s in self.block_shapes],
            "overviews": {str(k): list(v) for k, v in self.overviews.items()},
            "compression": str(self.profile.get("compress")) if self.profile.get("compress") else None,
            "tiled": bool(self.profile.get("tiled", False)),
        }

    def _pixel_window(self, bounds) -> Window:
        if len(bounds) != 4:
            raise ValueError("bounds must be (xmin, ymin, xmax, ymax)")
        x0, y0, x1, y1 = map(float, bounds)
        if not all(map(math.isfinite, (x0, y0, x1, y1))) or x0 >= x1 or y0 >= y1:
            raise ValueError("bounds must be finite and ordered: xmin < xmax and ymin < ymax")
        inverse = ~self.transform
        # Transform all corners so rotated and sheared rasters are handled too.
        pixels = [inverse * p for p in ((x0, y0), (x0, y1), (x1, y0), (x1, y1))]
        # Affine inversion at projected coordinates can land a few ulps either
        # side of a pixel edge. Snap that floating-point noise to the edge.
        eps = 1e-9
        col0 = max(0, math.floor(min(p[0] for p in pixels) + eps))
        row0 = max(0, math.floor(min(p[1] for p in pixels) + eps))
        col1 = min(self.width, math.ceil(max(p[0] for p in pixels) - eps))
        row1 = min(self.height, math.ceil(max(p[1] for p in pixels) - eps))
        if col0 >= col1 or row0 >= row1:
            raise ValueError("requested bounds do not intersect the raster")
        return Window(col0, row0, col1 - col0, row1 - row0)

    @staticmethod
    def _window_info(window: Window) -> dict:
        return {"pixel_window": [int(window.col_off), int(window.row_off), int(window.width), int(window.height)]}

    @contextmanager
    def _handle(self):
        """A read handle used by one thread at a time; returned to the pool if ``keep_open`` allows."""
        with self._idle_lock:
            ds = self._idle.pop() if self._idle else None
        if ds is None:
            ds = rasterio.open(self.path)
        try:
            yield ds
        except BaseException:
            ds.close()
            raise
        with self._idle_lock:
            if len(self._idle) < self._keep_open:
                self._idle.append(ds)
                return
        ds.close()

    def close(self) -> None:
        """Close the handles kept open by ``keep_open``."""
        with self._idle_lock:
            idle, self._idle = self._idle, []
        for ds in idle:
            ds.close()

    def _batch_from(self, ds, window: Window, out_shape=None, resampling=Resampling.average) -> TifBatch:
        transform = ds.window_transform(window)
        if out_shape is None:
            data = ds.read(window=window)
            mask = ds.dataset_mask(window=window) > 0
        else:
            rows, cols = (int(v) for v in out_shape)
            if rows <= 0 or cols <= 0:
                raise ValueError("out_shape must be two positive integers (rows, columns)")
            # GDAL serves decimated reads from the file's overviews when it has them.
            data = ds.read(window=window, out_shape=(ds.count, rows, cols), resampling=resampling)
            mask = ds.dataset_mask(window=window, out_shape=(rows, cols), resampling=Resampling.nearest) > 0
            sx, sy, t = window.width / cols, window.height / rows, transform
            transform = Affine(t.a * sx, t.b * sy, t.c, t.d * sx, t.e * sy, t.f)
        return TifBatch(
            data, mask, transform=transform, crs=ds.crs, nodata=ds.nodata,
            profile=ds.profile.copy(), tags=ds.tags(),
            band_tags=[ds.tags(i) for i in range(1, ds.count + 1)],
            descriptions=ds.descriptions, colorinterp=ds.colorinterp,
            info={"source": str(self.path), **self._window_info(window)},
        )

    def _read(self, window: Window, out_shape=None, resampling=Resampling.average) -> TifBatch:
        with self._handle() as ds:
            return self._batch_from(ds, window, out_shape, resampling)

    def window(self, bounds, *, out_shape=None, resampling=Resampling.average) -> TifBatch:
        """Read pixels intersecting ``(xmin, ymin, xmax, ymax)`` in the source CRS."""
        return self._read(self._pixel_window(bounds), out_shape, resampling)

    def pixel_window(self, row: int, col: int, height: int, width: int, *,
                     out_shape=None, resampling=Resampling.average) -> TifBatch:
        """Read a pixel-space window, clipped to the image bounds.

        ``out_shape=(rows, columns)`` resamples the clipped window to that size;
        the batch's transform describes the resampled pixels.
        """
        row, col, height, width = map(int, (row, col, height, width))
        if row < 0 or col < 0 or height <= 0 or width <= 0 or row >= self.height or col >= self.width:
            raise ValueError("pixel window must start inside the raster and have positive dimensions")
        win = Window(col, row, min(width, self.width - col), min(height, self.height - row))
        return self._read(win, out_shape, resampling)

    def tiles(self, size=2048, *, limit: int | None = None):
        """Yield ``(tile_id, TifBatch)`` in row-major order. ``size`` is pixels (int or rows, columns)."""
        rows, cols = (size, size) if isinstance(size, int) else size
        rows, cols = int(rows), int(cols)
        if rows <= 0 or cols <= 0:
            raise ValueError("tile dimensions must be positive")
        if limit is not None and limit < 0:
            raise ValueError("limit must be nonnegative")
        emitted = 0
        with rasterio.open(self.path) as ds:
            for row in range(0, self.height, rows):
                for col in range(0, self.width, cols):
                    if limit is not None and emitted >= limit:
                        return
                    window = Window(col, row, min(cols, self.width - col), min(rows, self.height - row))
                    batch = self._batch_from(ds, window)
                    tile_id = f"r{row // rows:04d}_c{col // cols:04d}"
                    yield tile_id, batch
                    emitted += 1

    def tile_count(self, size=2048) -> int:
        rows, cols = (size, size) if isinstance(size, int) else size
        rows, cols = int(rows), int(cols)
        if rows <= 0 or cols <= 0:
            raise ValueError("tile dimensions must be positive")
        return math.ceil(self.height / rows) * math.ceil(self.width / cols)
