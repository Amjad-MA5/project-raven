"""The GeoTIFFs on this machine that a job can use, found by their fingerprint.

The catalog scans the data folders for ``.tif``/``.tiff`` files and describes each with the facts Raven shows
for a file the user picks (kind, size, pixel size, area, coordinate system, date). Paths stay on the server:
the API shows a file's name and its place under a data folder, never an absolute path.
"""
from __future__ import annotations

import fnmatch
import math
import re
import threading
from dataclasses import dataclass
from pathlib import Path

from .fingerprint import fingerprint

SUFFIXES = (".tif", ".tiff")
# Rasters the backend derives from the surveys (road masks, caches): not survey inputs.
DEFAULT_EXCLUDE = ("*/roadgraph/*", "*/raven-api/*", "*/detection/*", "*/asphalt-vision/*", "*/.cache/*")
COMPRESSION = {"LZW": "LZW", "DEFLATE": "Deflate", "ADOBE_DEFLATE": "Deflate", "JPEG": "JPEG", "WEBP": "WebP",
               "ZSTD": "ZSTD", "LERC": "LERC", "PACKBITS": "PackBits", "LZMA": "LZMA", "JPEG2000": "JPEG 2000"}


def _date(name: str, tag: str) -> str:
    """From the file name (2026-11-05, 20261105 or the K158 style 261105), else the TIFF DateTime tag."""
    m = re.search(r"(20\d{2})[-_.]?(\d{2})[-_.]?(\d{2})", name)
    if m and 1 <= int(m[2]) <= 12 and 1 <= int(m[3]) <= 31:
        return f"{m[1]}-{m[2]}-{m[3]}"
    m = re.search(r"(?<!\d)(2\d)(\d{2})(\d{2})(?!\d)", name)
    if m and 1 <= int(m[2]) <= 12 and 1 <= int(m[3]) <= 31:
        return f"20{m[1]}-{m[2]}-{m[3]}"
    m = re.match(r"(\d{4}):(\d{2}):(\d{2})", tag or "")
    return f"{m[1]}-{m[2]}-{m[3]}" if m else ""


def date_from_name(name: str) -> str:
    """The survey date a file name states, as YYYY-MM-DD, or ""."""
    return _date(name, "")


def describe(path: Path) -> dict:
    """Header facts in the API's raster shape; only ``kind: null`` when rasterio is not installed."""
    with path.open("rb") as f:
        head = f.read(4)
    facts = {"big_tiff": head[2:4] in (b"+\x00", b"\x00+")}
    try:
        import rasterio
    except ImportError:
        return {**facts, "kind": None}
    with rasterio.open(path) as src:
        dtype = src.dtypes[0]
        count = src.count
        crs = src.crs
        tags = src.tags()
        colour = count >= 3
        kind = "orthophoto" if colour or dtype == "uint8" else "elevation"
        georeferenced = not src.transform.is_identity
        pixel = 0.0
        area = 0.0
        if georeferenced and crs is not None and crs.is_projected:
            factor = crs.linear_units_factor[1] if hasattr(crs, "linear_units_factor") else 1.0
            if crs.to_epsg() == 3857:   # Web Mercator stretches the map by 1 / cos(latitude)
                centre_y = (src.bounds.top + src.bounds.bottom) / 2
                factor *= math.cos(math.atan(math.sinh(centre_y / 6_378_137)))
            sx, sy = abs(src.transform.a) * factor, abs(src.transform.e) * factor
            pixel, area = (sx + sy) / 2, src.width * sx * src.height * sy / 1e6
        name = ""
        if crs is not None:
            name = re.match(r'^\w+\["([^"]+)"', crs.to_wkt() or "")
            name = name[1] if name and name[1].lower() != "unknown" else ""
        compression = src.compression.value.upper() if src.compression else "NONE"
        return {
            **facts,
            "kind": kind,
            "width": src.width,
            "height": src.height,
            "bands": count,
            "bits": {"uint8": 8, "int8": 8, "uint16": 16, "int16": 16, "uint32": 32, "int32": 32,
                     "float32": 32, "float64": 64}.get(dtype, 0),
            "sample_format": "float" if dtype.startswith("float") else "int" if dtype.startswith("int") else "uint",
            "compression": "none" if compression == "NONE" else COMPRESSION.get(compression, compression),
            "georeferenced": georeferenced,
            "pixel_size_m": round(pixel, 6),
            "area_km2": round(area, 6),
            "crs_name": name,
            "epsg": (crs.to_epsg() or 0) if crs is not None else 0,
            "software": tags.get("TIFFTAG_SOFTWARE", ""),
            "date": _date(path.name, tags.get("TIFFTAG_DATETIME", "")),
        }


@dataclass(frozen=True)
class Raster:
    path: Path
    location: str   # place under its data folder, e.g. "bunte-geotiff/k158_261105.tiff"
    fingerprint: str
    facts: dict

    def api(self) -> dict:
        size = self.path.stat().st_size
        return {"fingerprint": self.fingerprint, "file_name": self.path.name, "location": self.location,
                "size_bytes": size, **self.facts}


class Catalog:
    def __init__(self, roots: list[Path], exclude: tuple[str, ...] = DEFAULT_EXCLUDE):
        self.roots = [Path(r).resolve() for r in roots]
        self.exclude = exclude
        self._lock = threading.Lock()
        self._known: dict[tuple, Raster] = {}   # (path, size, mtime) -> Raster
        self._rasters: list[Raster] = []
        self.errors: list[str] = []

    def _files(self):
        for root in self.roots:
            if not root.is_dir():
                continue
            for path in sorted(root.rglob("*")):
                rel = path.relative_to(root).as_posix()
                if path.suffix.lower() in SUFFIXES and path.is_file() and not any(
                        fnmatch.fnmatch(f"/{rel}", p) for p in self.exclude):
                    yield root, path

    def refresh(self) -> list[Raster]:
        found, errors, known = [], [], {}
        for root, path in self._files():
            stat = path.stat()
            key = (str(path), stat.st_size, stat.st_mtime_ns)
            raster = self._known.get(key)
            if raster is None:
                try:
                    raster = Raster(path, f"{root.name}/{path.relative_to(root).as_posix()}", fingerprint(path),
                                    describe(path))
                except Exception as e:   # one unreadable file must not hide the others
                    errors.append(f"{path.name}: {e}")
                    continue
            known[key] = raster
            found.append(raster)
        with self._lock:
            self._known, self._rasters, self.errors = known, found, errors
        return found

    def list(self) -> list[Raster]:
        with self._lock:
            return list(self._rasters)

    def matches(self, fp: str) -> list[Raster]:
        """Every file with this fingerprint: one is a match, two or more cannot be told apart."""
        return [r for r in self.list() if r.fingerprint == fp]

    def find(self, fp: str) -> Raster | None:
        found = self.matches(fp)
        return found[0] if len(found) == 1 else None

    def api(self) -> list[dict]:
        rasters = self.list()
        counts = {}
        for r in rasters:
            counts[r.fingerprint] = counts.get(r.fingerprint, 0) + 1
        return [{**r.api(), "ambiguous": counts[r.fingerprint] > 1} for r in rasters]
