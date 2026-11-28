"""Reading LAS/LAZ: header facts, streaming chunks, hashing. Independent of the viz/ package on purpose."""
from __future__ import annotations

import hashlib
from pathlib import Path

import laspy
import numpy as np

from .config import AXIS_FIELD


class LasError(Exception):
    """The input is not a usable LAS/LAZ file."""


def inspect(path) -> dict:
    """Header facts (everything here is declared by the file; none of it is trusted for exact extents)."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise LasError(f"{path}: no such file")
    with open(path, "rb") as fh:
        if fh.read(4) != b"LASF":
            raise LasError(f"{path}: not a LAS/LAZ file (missing LASF signature)")
    try:
        with laspy.open(str(path)) as f:
            h = f.header
            crs = None
            try:
                parsed = h.parse_crs()
                if parsed is not None:
                    epsg = parsed.to_epsg()
                    crs = f"EPSG:{epsg}" if epsg else (parsed.name or None)
            except Exception:
                crs = None
            info = {"path": str(path), "name": path.name, "bytes": path.stat().st_size, "points": int(h.point_count),
                    "las_version": str(h.version), "point_format": int(h.point_format.id),
                    "scale": [float(v) for v in h.scales], "offset": [float(v) for v in h.offsets], "crs": crs}
    except laspy.errors.LaspyException as e:
        raise LasError(f"{path}: cannot read header ({e})") from e
    if info["points"] <= 0:
        raise LasError(f"{path}: header declares 0 points")
    return info


def sha256_file(path, block: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(block), b""):
            h.update(b)
    return h.hexdigest()


def axis_ints(pts, axis: int) -> np.ndarray:
    """Stored integer coordinates of the split axis for a chunk of points."""
    return np.asarray(getattr(pts, AXIS_FIELD[axis])).astype(np.int64)


def chunks(path, size: int = 4_000_000):
    with laspy.open(str(path)) as f:
        for pts in f.chunk_iterator(size):
            yield pts
