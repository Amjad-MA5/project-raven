"""Read point and image observations for a half-cell road inspection grid."""
from dataclasses import dataclass, replace
from pathlib import Path

import laspy
import numpy as np
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

from raven.grid import Grid
from raven.ingest.design import parse_landxml, rasterize_tin


@dataclass
class RoadGrid:
    grid: Grid
    parent_grid: Grid
    parents: np.ndarray
    row: np.ndarray
    col: np.ndarray
    top: np.ndarray
    neighbours: list[np.ndarray]
    gx: np.ndarray | None
    gy: np.ndarray | None

    def ids(self, r, c):
        inside = (r >= 0) & (c >= 0) & (r < self.grid.height) & (c < self.grid.width)
        p = self.parents[np.clip(r // 2, 0, self.parent_grid.height-1),
                         np.clip(c // 2, 0, self.parent_grid.width-1)]
        return np.where(inside & (p >= 0), p*4 + 2*(r % 2) + c % 2, -1)


def road_grid(ctx):
    cfg, base = ctx.cfg, ctx.grid
    grid = replace(base, res=base.res/2, width=base.width*2, height=base.height*2)
    r, c = np.nonzero(ctx.model.road & ~ctx.bridge)
    if not len(r):
        raise ValueError("The design has no unmasked road footprint.")
    parents = np.full(base.shape, -1, np.int32)
    parents[r, c] = np.arange(len(r), dtype=np.int32)
    row = (np.repeat(r.astype(np.int32)*2, 4) + np.tile([0,0,1,1], len(r))).astype(np.int32)
    col = (np.repeat(c.astype(np.int32)*2, 4) + np.tile([0,1,0,1], len(c))).astype(np.int32)
    # Evaluate the actual TIN at fine cell centres, including both footprint voids.
    def sample(name):
        tin = parse_landxml(cfg.raw_dir / cfg["design"][name])
        return rasterize_tin(tin, grid)[row, col]
    top = sample("finished")
    top[~np.isfinite(sample("subgrade"))] = np.nan
    road = RoadGrid(grid, base, parents, row, col, top, [], None, None)
    offsets = [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]
    road.neighbours = [road.ids(row+dr,col+dc).astype(np.int32) for dr,dc in offsets]
    def slope(lo, hi):
        values = (top[hi] - top[lo]) / (2*grid.res)
        return np.where((lo >= 0) & (hi >= 0) & np.isfinite(values) & (np.abs(values) < 0.5), values, 0.)
    north,south,west,east = road.neighbours[:4]
    road.gx, road.gy = slope(west,east), slope(south,north)
    return road


def split_points(path, road, seeds):
    """Disjoint point halves. Accumulate raw elevation and design slope times XY displacement."""
    n = len(road.top)
    count = np.zeros((len(seeds),2*n), np.int32)
    zsum = np.zeros_like(count,dtype=np.float64)
    shifts = np.zeros_like(zsum)
    generators = [np.random.default_rng(seed) for seed in seeds]
    with laspy.open(path, laz_backend=laspy.LazBackend.LazrsParallel) as src:
        for chunk in src.chunk_iterator(2_000_000):
            x, y = np.asarray(chunk.x), np.asarray(chunk.y)
            r,c,_ = road.grid.index(x,y)
            ids = road.ids(r,c)
            keep = ids >= 0
            ids, r, c = ids[keep], r[keep], c[keep]
            cx,cy = road.grid.xy(r,c)
            dz = road.gx[ids]*(x[keep]-cx) + road.gy[ids]*(y[keep]-cy)
            z = np.asarray(chunk.z)[keep]
            for i,rng in enumerate(generators):
                indices = ids + rng.integers(0, 2, len(ids), dtype=np.int32)*n
                np.add.at(count[i], indices, 1)
                np.add.at(zsum[i], indices, z)
                np.add.at(shifts[i], indices, dz)
    count = count.reshape(len(seeds),2,n)
    def averages(sums):
        return np.divide(sums.reshape(count.shape), count, out=np.full(count.shape, np.nan), where=count>0).astype(np.float32)
    return list(zip(count, averages(zsum), averages(shifts)))


def road_colours(path: Path, road):
    """Read only occupied windows, using a source overview finer than the inspection grid."""
    colours = np.full((len(road.row),3), np.nan, np.float32)
    with rasterio.Env(GDAL_PAM_ENABLED="NO"):
        with rasterio.open(path) as src:
            levels = src.overviews(1)
            eligible = [i for i,factor in enumerate(levels) if src.crs == road.grid.crs and
                        factor*max(src.res) <= road.grid.res]
        options = {"overview_level": eligible[-1]} if eligible else {}
        with rasterio.open(path, **options) as src, WarpedVRT(
                src, crs=road.grid.crs, transform=road.grid.transform,
                width=road.grid.width, height=road.grid.height,
                add_alpha=ColorInterp.alpha not in src.colorinterp, resampling=Resampling.average) as vrt:
            channels = [vrt.colorinterp.index(b)+1 for b in (ColorInterp.red, ColorInterp.green, ColorInterp.blue)]
            alpha = vrt.colorinterp.index(ColorInterp.alpha)+1
            tiles = (road.row//256)*((road.grid.width+255)//256) + road.col//256
            order = np.argsort(tiles, kind="stable")
            for ix in np.split(order, np.flatnonzero(np.diff(tiles[order]))+1):
                r,c = road.row[ix],road.col[ix]
                window = Window(int(c.min()),int(r.min()),int(c.max()-c.min()+1),int(r.max()-r.min()+1))
                image = vrt.read([*channels,alpha], window=window)
                samples = image[:,r-r.min(),c-c.min()].T
                valid = samples[:,3] > 0
                colours[ix[valid]] = samples[valid,:3] / float(np.iinfo(image.dtype).max)
    return colours
