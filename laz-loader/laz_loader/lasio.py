"""Reading LAS/LAZ: header facts, streaming chunks, hashing. Independent of the viz/ package on purpose."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import laspy
import numpy as np

from .config import AXIS_FIELD

# lazrs decodes several chunks at once on a rayon thread pool that does not exist in a forked child: a process forked after the parent used it
# (the default for torch DataLoader workers and multiprocessing on Linux) hangs for good in its first multi-chunk read. Forked children therefore
# use the single-threaded decoder; they already run side by side. The main process keeps the parallel one.
_IN_FORKED_CHILD = False


def _mark_forked() -> None:
    global _IN_FORKED_CHILD
    _IN_FORKED_CHILD = True


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_mark_forked)


def open_laz(path, **kw):
    """laspy.open for reading, safe to call in a process that was forked after the parent had read a .laz (see above)."""
    if _IN_FORKED_CHILD and "laz_backend" not in kw:
        kw["laz_backend"] = laspy.LazBackend.Lazrs
    return laspy.open(str(path), **kw)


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
        with open_laz(path) as f:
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


def header_template(sh) -> "laspy.LasHeader":
    """A header for output files: same version, point format (extra dimensions included), scale, offset, encoding and CRS records as `sh`."""
    h = laspy.LasHeader(point_format=sh.point_format, version=sh.version)
    h.scales, h.offsets = np.array(sh.scales), np.array(sh.offsets)
    h.global_encoding = sh.global_encoding
    h.system_identifier = sh.system_identifier
    h.generating_software = "laz_loader"
    h.file_source_id = sh.file_source_id
    for v in sh.vlrs:
        if not _structural(v):
            h.vlrs.append(v)
    keep = [v for v in (getattr(sh, "evlrs", None) or []) if not _structural(v)]
    if keep:
        h.evlrs = keep
    return h


def _structural(v) -> bool:
    """Records that describe how *the source file* is laid out (extra bytes, LASzip, COPC octree) and must not be copied into other files.

    laspy regenerates the extra-bytes and LASzip records from the point format and the writer; a COPC info / hierarchy record in a file that is not
    COPC would make it claim to be something it is not.
    """
    name = type(v).__name__
    return name in ("ExtraBytesVlr", "LasZipVlr", "CopcInfoVlr", "CopcHierarchyVlr") or getattr(v, "user_id", "") == "copc"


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
    with open_laz(path) as f:
        for pts in f.chunk_iterator(size):
            yield pts
