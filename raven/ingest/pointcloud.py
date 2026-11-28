"""Point cloud (LAZ) -> per-cell statistics on the common grid, in one chunked pass.

Outputs (cached in derived/flights/<date>/): zmean, zmin, zmax, zstd, count, rgb.
Points are a photogrammetric top surface (A1); classification is ignored.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import laspy
import numpy as np

from raven.grid import Grid

log = logging.getLogger(__name__)
LAYERS = ("zmean", "zmin", "zmax", "zstd", "count", "rgb")


def flight_dir(cfg, date: str) -> Path:
    return cfg.derived_dir / "flights" / date


def is_cached(cfg, date: str) -> bool:
    d = flight_dir(cfg, date)
    return all((d / f"{n}.tif").exists() for n in LAYERS)


def grid_pointcloud(cfg, grid: Grid, date: str, chunk: int = 10_000_000) -> dict:
    src = cfg.raw_dir / cfg.flight(date)["pointcloud"]
    n = grid.width * grid.height
    zmax = np.full(n, -np.inf, np.float32)
    zmin = np.full(n, np.inf, np.float32)
    zsum = np.zeros(n, np.float64)
    zsq = np.zeros(n, np.float64)
    cnt = np.zeros(n, np.uint32)
    rgbsum = np.zeros((3, n), np.float64)
    rgb_max = 0
    total = outside = 0
    t0 = time.time()
    with laspy.open(src, laz_backend=laspy.LazBackend.LazrsParallel) as f:
        for ch in f.chunk_iterator(chunk):
            x, y = np.asarray(ch.x), np.asarray(ch.y)
            z = np.asarray(ch.z)
            row, col, ok = grid.index(x, y)
            idx = row[ok] * grid.width + col[ok]
            zz = z[ok]
            np.maximum.at(zmax, idx, zz.astype(np.float32))
            np.minimum.at(zmin, idx, zz.astype(np.float32))
            zsum += np.bincount(idx, weights=zz, minlength=n)
            zsq += np.bincount(idx, weights=zz * zz, minlength=n)
            cnt += np.bincount(idx, minlength=n).astype(np.uint32)
            for k, name in enumerate(("red", "green", "blue")):
                c = np.asarray(getattr(ch, name))[ok]
                rgb_max = max(rgb_max, int(c.max()) if c.size else 0)
                rgbsum[k] += np.bincount(idx, weights=c, minlength=n)
            total += len(x); outside += int((~ok).sum())
    valid = cnt > 0
    mean = np.full(n, np.nan, np.float32)
    mean[valid] = zsum[valid] / cnt[valid]
    std = np.full(n, np.nan, np.float32)
    std[valid] = np.sqrt(np.maximum(zsq[valid] / cnt[valid] - (zsum[valid] / cnt[valid]) ** 2, 0))
    zmax[~valid] = np.nan; zmin[~valid] = np.nan
    scale = 257.0 if rgb_max > 255 else 1.0
    rgb = np.zeros((3, n), np.uint8)
    rgb[:, valid] = np.clip(rgbsum[:, valid] / cnt[valid] / scale, 0, 255)

    out = flight_dir(cfg, date)
    shp = grid.shape
    grid.write(out / "zmean.tif", mean.reshape(shp))
    grid.write(out / "zmin.tif", zmin.reshape(shp))
    grid.write(out / "zmax.tif", zmax.reshape(shp))
    grid.write(out / "zstd.tif", std.reshape(shp))
    grid.write(out / "count.tif", cnt.reshape(shp), nodata=0)
    grid.write(out / "rgb.tif", rgb.reshape((3,) + shp), nodata=0)
    meta = dict(date=date, source=str(src.name), points=int(total), points_outside_grid=int(outside),
                covered_m2=float(valid.sum() * grid.cell_area), seconds=round(time.time() - t0, 1),
                rgb_bits=16 if scale > 1 else 8, grid_res=grid.res)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("gridded %s: %s", date, meta)
    return meta


def load_flight(cfg, grid: Grid, date: str, layers=("zmean", "zmin", "zmax")) -> dict:
    d = flight_dir(cfg, date)
    return {n: grid.read(d / f"{n}.tif") for n in layers}
