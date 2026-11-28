"""Synthetic .las/.laz files of any point format, with every attribute that format has and a chosen spatial order (for chunk-index tests).

Chunk logic needs more points than one 50,000-point LAZ chunk, so the defaults are a few hundred thousand points.
"""
from __future__ import annotations

from pathlib import Path

import laspy
import numpy as np

X_RANGE, Y_RANGE, Z_RANGE = (0, 300_000), (0, 400_000), (-500, 40_000)      # stored integers; with scale 1e-3 this is 300 m x 400 m


def make_any(path, n: int = 230_000, point_format: int = 7, version: str = "1.4", compress: bool = True, order: str = "y", seed: int = 0,
             scale: float = 1e-3, offset=(389_000.0, 5_881_000.0, -10.0), crs: bool = True) -> Path:
    """order: 'y' sorted by Y (blocks are horizontal stripes), 'tiles' sorted by 50 m tiles (blocks are squares), 'random' unsorted (every block spans the scene)."""
    rng = np.random.default_rng(seed)
    hdr = laspy.LasHeader(point_format=point_format, version=version)
    hdr.scales = np.array([scale] * 3)
    hdr.offsets = np.array(offset, dtype=np.float64)
    if crs:
        import pyproj
        hdr.add_crs(pyproj.CRS.from_epsg(25832))
    X = rng.integers(*X_RANGE, n)
    Y = rng.integers(*Y_RANGE, n)
    Z = rng.integers(*Z_RANGE, n)
    if order == "y":
        o = np.argsort(Y, kind="stable")
    elif order == "tiles":
        o = np.lexsort((X, Y // 50_000 * 100 + X // 50_000))
    elif order == "random":
        o = np.arange(n)
    else:
        raise ValueError(order)
    las = laspy.LasData(hdr)
    las.X, las.Y, las.Z = X[o].astype(np.int32), Y[o].astype(np.int32), Z[o].astype(np.int32)
    dims = set(hdr.point_format.dimension_names)
    new = pf7 = point_format >= 6

    def put(name, values):
        if name in dims:
            setattr(las, name, values)
    put("intensity", rng.integers(0, 65536, n).astype(np.uint16))
    put("return_number", rng.integers(1, 4, n).astype(np.uint8))
    put("number_of_returns", np.full(n, 3, dtype=np.uint8))
    put("scan_direction_flag", rng.integers(0, 2, n).astype(np.uint8))
    put("edge_of_flight_line", rng.integers(0, 2, n).astype(np.uint8))
    put("classification", rng.choice(np.array([1, 2, 3, 5, 6], dtype=np.uint8), n))
    put("user_data", rng.integers(0, 256, n).astype(np.uint8))
    put("point_source_id", rng.integers(0, 65536, n).astype(np.uint16))
    put("scan_angle", rng.integers(-3000, 3000, n).astype(np.int16)) if new else put("scan_angle_rank", rng.integers(-90, 90, n).astype(np.int8))
    put("scanner_channel", rng.integers(0, 4, n).astype(np.uint8))
    put("gps_time", np.sort(rng.uniform(3.0e8, 3.1e8, n))[np.argsort(o)] if False else rng.uniform(3.0e8, 3.1e8, n))
    for c in ("red", "green", "blue", "nir"):
        put(c, rng.integers(0, 65536, n).astype(np.uint16))
    path = Path(path)
    las.write(str(path), do_compress=compress)
    return path


FORMATS = [(0, "1.2"), (1, "1.2"), (2, "1.2"), (3, "1.2"), (6, "1.4"), (7, "1.4"), (8, "1.4")]
