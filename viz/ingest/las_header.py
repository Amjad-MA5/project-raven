"""Reading LAS/LAZ headers, scanning true extents, and writing a header-normalised temporary copy.

The source file is never modified. See viz/README.md ("Header normalisation") for why the copy is always made.
"""
from __future__ import annotations

import shutil
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import laspy
import numpy as np

BBOX_OFFSET = 179  # LAS 1.0-1.4 public header block: Max X, Min X, Max Y, Min Y, Max Z, Min Z (6 x float64)
Progress = Callable[[int, int], None]


class LasError(Exception):
    """The input is not a usable LAS/LAZ file."""


@dataclass
class LasInfo:
    version: str
    point_format: int
    point_count: int
    scale: list
    offset: list
    header_min: list
    header_max: list
    crs: str | None
    bytes: int

    def as_dict(self) -> dict:
        return asdict(self)


def inspect(path: str | Path) -> LasInfo:
    path = Path(path)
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
            info = LasInfo(version=str(h.version), point_format=int(h.point_format.id), point_count=int(h.point_count),
                           scale=[float(v) for v in h.scales], offset=[float(v) for v in h.offsets],
                           header_min=[float(v) for v in h.mins], header_max=[float(v) for v in h.maxs],
                           crs=crs, bytes=path.stat().st_size)
    except laspy.errors.LaspyException as e:
        raise LasError(f"{path}: cannot read header ({e})") from e
    if info.point_count <= 0:
        raise LasError(f"{path}: header declares 0 points")
    if info.point_format < 0 or info.point_format > 10:
        raise LasError(f"{path}: unsupported point format {info.point_format}")
    return info


def scan_extents(path: str | Path, on_progress: Progress | None = None, chunk: int = 4_000_000):
    """Stream every point once. Returns (lo, hi, count): per-axis min/max of the stored INTEGER coordinates."""
    lo = np.full(3, np.iinfo(np.int64).max, dtype=np.int64)
    hi = np.full(3, np.iinfo(np.int64).min, dtype=np.int64)
    n = 0
    with laspy.open(str(path)) as f:
        total = int(f.header.point_count)
        for pts in f.chunk_iterator(chunk):
            for k, name in enumerate("XYZ"):
                a = np.asarray(getattr(pts, name))
                lo[k] = min(lo[k], int(a.min()))
                hi[k] = max(hi[k], int(a.max()))
            n += len(pts)
            if on_progress:
                on_progress(n, total)
    if n != total:
        raise LasError(f"{path}: read {n:,} points but the header declares {total:,}")
    return lo, hi, n


def true_extent(info: LasInfo, lo, hi):
    """Real-world min/max (metres) of the stored points."""
    sc, off = np.array(info.scale), np.array(info.offset)
    return lo * sc + off, hi * sc + off


def header_error_m(info: LasInfo, lo, hi) -> float:
    """How far the points stick out of the header box, in metres (largest over axes/sides). <= 0 means the box contains every point."""
    tmin, tmax = true_extent(info, lo, hi)
    hmin, hmax = np.array(info.header_min), np.array(info.header_max)
    return float(max(np.max(hmin - tmin), np.max(tmax - hmax)))


def write_normalized_copy(src: str | Path, dst: str | Path, info: LasInfo, lo, hi) -> dict:
    """Copy src to dst and set the header box to the true extent padded by HALF a scale step on every side.

    Half a step makes the converter's rounding deterministic (every point sits exactly halfway between two grid lines).
    Only the six header doubles change; point data is byte-identical.
    """
    sc, off = np.array(info.scale), np.array(info.offset)
    bmin = (lo.astype(np.float64) - 0.5) * sc + off
    bmax = (hi.astype(np.float64) + 0.5) * sc + off
    shutil.copyfile(src, dst)
    with open(dst, "r+b") as fh:
        fh.seek(BBOX_OFFSET)
        fh.write(struct.pack("<6d", bmax[0], bmin[0], bmax[1], bmin[1], bmax[2], bmin[2]))
    with laspy.open(str(dst)) as g:  # read back through laspy: proves the offsets above are the right header fields
        h2 = g.header
        ok = (int(h2.point_count) == info.point_count
              and np.allclose(h2.mins, bmin, rtol=0, atol=1e-9) and np.allclose(h2.maxs, bmax, rtol=0, atol=1e-9)
              and np.allclose(h2.scales, sc, rtol=0, atol=0) and np.allclose(h2.offsets, off, rtol=0, atol=0))
    if not ok:
        raise LasError("header copy verification failed: the rewritten header does not read back as intended")
    return {"min": bmin.tolist(), "max": bmax.tolist(), "pad_scale_steps": 0.5}
