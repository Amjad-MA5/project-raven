"""Synthetic .laz files for tests: LAS 1.4, point format 7, scale 0.0001, UTM-like offsets, with every attribute the real data has."""
from __future__ import annotations

import struct
from pathlib import Path

import laspy
import numpy as np

BBOX_OFFSET = 179  # same header fields as viz.ingest.las_header.BBOX_OFFSET (kept separate so the tests do not depend on the code under test)


def make_laz(path, n: int = 200_000, tight_header: bool = True, seed: int = 0, scale: float = 1e-4,
             offset=(389000.0, 5881000.0, -10.0), int_min=(0, 0, -50_000)) -> Path:
    """Write a LAZ with n random points. tight_header=True moves the header box inward by 25-75 micrometres on the max/min sides (the real K158 file is off by up to 24 micrometres)."""
    rng = np.random.default_rng(seed)
    hdr = laspy.LasHeader(point_format=7, version="1.4")
    hdr.scales = np.array([scale] * 3)
    hdr.offsets = np.array(offset, dtype=np.float64)
    las = laspy.LasData(hdr)
    x0, y0, z0 = int_min
    las.X = rng.integers(x0, x0 + 3_000_000, n).astype(np.int32)    # 300 m
    las.Y = rng.integers(y0, y0 + 2_000_000, n).astype(np.int32)    # 200 m
    las.Z = rng.integers(z0, z0 + 450_000, n).astype(np.int32)      # 45 m (negative integers by default)
    las.X[:2], las.Y[:2], las.Z[:2] = [x0, x0 + 2_999_999], [y0, y0 + 1_999_999], [z0, z0 + 449_999]  # points on the extremes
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
        mx = mx - np.array([2.4e-5, 7.4e-5, 5.0e-5])
        mn = mn + np.array([4.9e-5, 2.6e-5, 5.0e-5])
        with open(path, "r+b") as fh:
            fh.seek(BBOX_OFFSET)
            fh.write(struct.pack("<6d", mx[0], mn[0], mx[1], mn[1], mx[2], mn[2]))
    return path
