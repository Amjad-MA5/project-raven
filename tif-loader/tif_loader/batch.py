"""A raster window and the geospatial metadata needed to write it back."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from affine import Affine


class TifBatch:
    """Raster data read from one window.

    ``array`` uses Rasterio's band-first layout: ``(bands, rows, columns)``.
    ``mask`` is a 2-D boolean array where True means the pixel is valid.
    """

    __slots__ = (
        "array", "mask", "transform", "crs", "nodata", "profile", "tags",
        "band_tags", "descriptions", "colorinterp", "info",
    )

    def __init__(
        self,
        array: np.ndarray,
        mask: np.ndarray,
        *,
        transform: Affine,
        crs,
        nodata,
        profile: dict,
        tags: dict | None = None,
        band_tags: list[dict] | None = None,
        descriptions: tuple | None = None,
        colorinterp: tuple | None = None,
        info: dict | None = None,
    ):
        self.array = np.asarray(array)
        self.mask = np.asarray(mask, dtype=bool)
        if self.array.ndim != 3 or self.mask.shape != self.array.shape[1:]:
            raise ValueError("array must be (bands, rows, columns) and mask must match its last two dimensions")
        self.transform = transform
        self.crs = crs
        self.nodata = nodata
        self.profile = dict(profile)
        self.tags = dict(tags or {})
        self.band_tags = [dict(t) for t in (band_tags or [{} for _ in range(self.array.shape[0])])]
        self.descriptions = tuple(descriptions or (None,) * self.array.shape[0])
        self.colorinterp = tuple(colorinterp or ())
        self.info = dict(info or {})

    @property
    def height(self) -> int:
        return int(self.array.shape[1])

    @property
    def width(self) -> int:
        return int(self.array.shape[2])

    @property
    def count(self) -> int:
        return int(self.array.shape[0])

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.array.shape

    def band(self, index: int) -> np.ndarray:
        """Return one 1-based band as a 2-D view."""
        if not 1 <= index <= self.count:
            raise IndexError(f"band {index} outside 1..{self.count}")
        return self.array[index - 1]

    def save(self, path, *, driver: str = "GTiff", overwrite: bool = False) -> Path:
        """Write this window as a georeferenced raster; creates a file only when called."""
        out = Path(path).expanduser().resolve()
        if out.exists() and not overwrite:
            raise FileExistsError(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        profile = dict(self.profile)
        profile.update(driver=driver, height=self.height, width=self.width, count=self.count,
                       dtype=self.array.dtype.name, transform=self.transform, crs=self.crs, nodata=self.nodata)
        with rasterio.open(out, "w", **profile) as dst:
            dst.write(self.array)
            dst.write_mask(self.mask.astype("uint8") * 255)
            if self.tags:
                dst.update_tags(**self.tags)
            for i, tags in enumerate(self.band_tags, start=1):
                if tags:
                    dst.update_tags(i, **tags)
            if self.descriptions and len(self.descriptions) == self.count:
                dst.descriptions = self.descriptions
            if self.colorinterp and len(self.colorinterp) == self.count:
                try:
                    dst.colorinterp = self.colorinterp
                except (ValueError, rasterio.errors.RasterioError):
                    # Some output drivers cannot represent the source color interpretation.
                    pass
        return out
