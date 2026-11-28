"""Synthetic .laz files for tests: LAS 1.4, point format 7, with every attribute the real data has and a controllable distribution along Y."""
from __future__ import annotations

import struct
from pathlib import Path

import laspy
import numpy as np

BBOX_OFFSET = 179  # LAS public header: Max X, Min X, Max Y, Min Y, Max Z, Min Z


def make_laz(path, n: int = 100_000, seed: int = 0, scale: float = 1e-3, offset=(389000.0, 5881000.0, -10.0),
             y_segments=((0, 1000, 1.0),), x_range=(0, 3000), z_range=(-500, 4000), tight_header: bool = False, crs: bool = False) -> Path:
    """y_segments: (y_lo_int, y_hi_int, weight) rows; points are drawn uniformly inside each, in proportion to weight.
    tight_header=True moves the header box inward by ~25 micrometres on every side so that some points lie outside it."""
    rng = np.random.default_rng(seed)
    w = np.array([s[2] for s in y_segments], dtype=float)
    counts = np.floor(w / w.sum() * n).astype(int)
    counts[0] += n - counts.sum()
    ys = np.concatenate([rng.integers(a, b, c) for (a, b, _), c in zip(y_segments, counts)])
    rng.shuffle(ys)
    hdr = laspy.LasHeader(point_format=7, version="1.4")
    hdr.scales = np.array([scale] * 3)
    hdr.offsets = np.array(offset, dtype=np.float64)
    if crs:
        import pyproj
        hdr.add_crs(pyproj.CRS.from_epsg(25832))
    las = laspy.LasData(hdr)
    las.X = rng.integers(x_range[0], x_range[1], n).astype(np.int32)
    las.Y = ys.astype(np.int32)
    las.Z = rng.integers(z_range[0], z_range[1], n).astype(np.int32)
    las.intensity = rng.integers(0, 65536, n).astype(np.uint16)
    las.return_number = rng.integers(1, 4, n).astype(np.uint8)
    las.number_of_returns = np.full(n, 3, dtype=np.uint8)
    las.classification = rng.choice(np.array([2, 3, 5, 6], dtype=np.uint8), n)
    las.user_data = rng.integers(0, 256, n).astype(np.uint8)
    las.scan_angle = rng.integers(-3000, 3000, n).astype(np.int16)
    las.point_source_id = rng.integers(0, 65536, n).astype(np.uint16)
    las.gps_time = np.sort(rng.uniform(3.0e8, 3.1e8, n))
    las.red, las.green, las.blue = (rng.integers(0, 65536, n).astype(np.uint16) for _ in range(3))
    las.scan_direction_flag = np.ones(n, dtype=np.uint8)
    path = Path(path)
    las.write(str(path))
    if tight_header:
        with laspy.open(str(path)) as f:
            mx, mn = np.array(f.header.maxs), np.array(f.header.mins)
        mx, mn = mx - 2.5e-5, mn + 2.5e-5
        with open(path, "r+b") as fh:
            fh.seek(BBOX_OFFSET)
            fh.write(struct.pack("<6d", mx[0], mn[0], mx[1], mn[1], mx[2], mn[2]))
    return path
