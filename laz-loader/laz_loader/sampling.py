"""Ways to walk through a giant file in small batches: tiles, random crops, consecutive blocks, bands. Mixed into LazSource.

All of them are exact windows on the stored integer coordinates (see LazSource.window); a point budget (`max_points`, optionally voxel thinning) is applied after.
Randomness is a pure function of (seed, index): batch k is the same whatever order, process or worker asks for it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .batch import Batch
from .index import ChunkIndexError


class NoBatch(ValueError):
    """No batch satisfying the request (min_points) could be found."""


class WindowTooLarge(ValueError):
    """The index says a window would decode more points than the caller allows (nothing has been decoded yet)."""

    def __init__(self, need: int, limit: int):
        super().__init__(f"the window would decode about {need:,} points (limit {limit:,}); ask for a smaller window")
        self.need, self.limit = int(need), int(limit)


class SamplingMixin:
    def _need_index(self):
        idx = self.index
        if idx is None:
            raise ChunkIndexError("batches need an index: LazSource.build_index() or `pixi run ll index <file>`")
        return idx

    def _budget(self, b: Batch, max_points, subsample, voxel, voxel_mode, seed_seq, pdal=None) -> Batch:
        b.info["points_in_window"] = len(b)         # before any PDAL filter or point budget
        if pdal:
            b = b.pdal(pdal)                       # PDAL cleaning first (outliers, voxel thinning, ...), then the point budget
        if max_points is None and subsample != "voxel":
            return b
        return b.limit(max_points, subsample, voxel, voxel_mode, np.random.default_rng(seed_seq))

    # ---- tiles -------------------------------------------------------------------------------------------------------------
    def tile_grid(self, size: float, stride: float | None = None, bounds=None):
        """Integer boxes of a regular grid over the data, top row first, west to east: [(row, col, (xlo, ylo), (xhi, yhi)), ...].

        With stride == size (default) the tiles partition the extent exactly (half-open boxes on the stored integers). Smaller stride overlaps them.
        """
        if size <= 0 or (stride is not None and stride <= 0):
            raise ValueError("size and stride must be positive")
        idx = self._need_index()
        sx, sy = (max(1, int(round(size / self.scale[k]))) for k in (0, 1))
        tx, ty = (max(1, int(round((stride if stride else size) / self.scale[k]))) for k in (0, 1))
        if bounds is None:
            x_lo, y_lo = int(idx.lo[:, 0].min()), int(idx.lo[:, 1].min())
            x_hi, y_hi = int(idx.hi[:, 0].max()) + 1, int(idx.hi[:, 1].max()) + 1
        else:
            (x_lo, y_lo), (x_hi, y_hi), _ = self.int_box(bounds)
        ncol = max(1, -(-(x_hi - x_lo - sx) // tx) + 1) if x_hi - x_lo > sx else 1
        nrow = max(1, -(-(y_hi - y_lo - sy) // ty) + 1) if y_hi - y_lo > sy else 1
        grid = []
        for r in range(nrow):
            top = y_hi - r * ty
            for c in range(ncol):
                x = x_lo + c * tx
                grid.append((r, c, (x, top - sy), (x + sx, top)))
        return grid

    def tiles(self, size: float, stride: float | None = None, *, bounds=None, min_points: int = 1, max_points: int | None = None,
              subsample: str | None = "random", voxel: float | None = None, voxel_mode: str = "first", seed: int = 0, cache_points: int = 6_000_000, pdal=None):
        """Iterate over the tiles of `tile_grid` that hold at least `min_points` points; each is a Batch with info['tile'] = (row, col).

        Neighbouring tiles share blocks, so decoded blocks are kept in an LRU cache of at most `cache_points` points (about 36 bytes each; 0 disables it).
        """
        from .source import BlockCache
        idx = self._need_index()
        cache = BlockCache(cache_points) if cache_points else None
        for n, (r, c, lo, hi) in enumerate(self.tile_grid(size, stride, bounds)):
            if len(idx.select(lo, hi)) == 0:
                continue
            b = self.window(int_bounds=(lo, hi), _cache=cache)
            if len(b) < min_points:
                continue
            b = self._budget(b, max_points, subsample, voxel, voxel_mode, np.random.SeedSequence([int(seed), n]), pdal)
            b.info.update(tile=(r, c), tile_number=n)
            yield b

    # ---- random crops ------------------------------------------------------------------------------------------------------
    def random_batch(self, index: int, *, size: float = 100.0, seed: int = 0, bounds=None, min_points: int = 1, max_points: int | None = None,
                     subsample: str | None = "random", voxel: float | None = None, voxel_mode: str = "first", max_tries: int = 25, pdal=None,
                     max_decode: int | None = None) -> Batch:
        """Crop number `index`: a square of `size` metres centred on a real point. Pure function of (seed, index): any order or worker gives the same crop.

        The block is drawn with probability proportional to its points (so dense places are drawn more often, as a uniform draw over points would),
        then a point of that block is drawn as the centre. `bounds` restricts the centres to a region; crops with fewer than `min_points` are redrawn.
        """
        if size <= 0:
            raise ValueError("size must be positive")
        idx = self._need_index()
        if bounds is None:
            cand = np.flatnonzero(idx.count > 0)
            region = None
        else:
            lo, hi, _ = self.int_box(bounds)
            cand, region = idx.select(lo, hi), (lo, hi)
        if len(cand) == 0:
            raise NoBatch("no data inside bounds")
        p = idx.count[cand].astype(np.float64)
        p /= p.sum()
        half = np.maximum(1, np.rint(size / 2.0 / self.scale[:2])).astype(np.int64)
        children = np.random.SeedSequence([int(seed), int(index)]).spawn(max_tries + 1)
        for t in range(max_tries):
            rng = np.random.default_rng(children[t])
            blk = int(rng.choice(cand, p=p))
            a = self.read_blocks([blk]).array
            if region is not None:
                m = (a["X"] >= region[0][0]) & (a["X"] < region[1][0]) & (a["Y"] >= region[0][1]) & (a["Y"] < region[1][1])
                a = a[m]
            if len(a) == 0:
                continue
            k = int(rng.integers(len(a)))
            cx, cy = int(a["X"][k]), int(a["Y"][k])
            b = self.window(int_bounds=((cx - half[0], cy - half[1]), (cx + half[0] + 1, cy + half[1] + 1)), max_decode=max_decode)
            if len(b) < min_points:
                continue
            b = self._budget(b, max_points, subsample, voxel, voxel_mode, children[max_tries], pdal)
            b.info.update(index=int(index), seed=int(seed), center_int=[cx, cy], center_block=blk, tries=t + 1)
            return b
        raise NoBatch(f"no crop with at least {min_points} points in {max_tries} tries (size {size} m)")

    def random(self, n: int | None = None, **kw):
        """Iterate over random crops 0..n-1 (endless when n is None); see random_batch for the options."""
        k = 0
        while n is None or k < n:
            yield self.random_batch(k, **kw)
            k += 1

    # ---- consecutive blocks ------------------------------------------------------------------------------------------------
    def sequential(self, blocks: int = 1, *, max_points: int | None = None, subsample: str | None = "random", voxel: float | None = None,
                   voxel_mode: str = "first", seed: int = 0, pdal=None):
        """Iterate over the file in storage order, `blocks` consecutive blocks per batch (cheapest way to stream everything once)."""
        idx = self._need_index()
        if blocks < 1:
            raise ValueError("blocks must be >= 1")
        for n, a in enumerate(range(0, idx.n, blocks)):
            ids = np.arange(a, min(a + blocks, idx.n))
            b = self.read_blocks(ids)
            b = self._budget(b, max_points, subsample, voxel, voxel_mode, np.random.SeedSequence([int(seed), n]), pdal)
            b.info.update(blocks=[int(ids[0]), int(ids[-1])])
            yield b

    # ---- bands -------------------------------------------------------------------------------------------------------------
    def bands(self, height: float | None = None, plan=None, *, max_points: int | None = None, subsample: str | None = "random",
              voxel: float | None = None, voxel_mode: str = "first", seed: int = 0, pdal=None):
        """Horizontal bands from the top (highest Y) down. `plan` is a plan.json (path or dict) as written by `pixi run ll plan`: then the bands are exactly
        its pieces (same integer edges) without writing any file; otherwise bands of `height` metres from the top of the data."""
        idx = self._need_index()
        if plan is not None:
            if not isinstance(plan, dict):
                plan = json.loads(Path(plan).read_text())
            axis = {"x": 0, "y": 1}[plan["split"]["axis"]]
            edges = [(p["id"], p["lo_int"], p["hi_int"]) for p in plan["pieces"]]
        else:
            if not height or height <= 0:
                raise ValueError("give height=<metres> or plan=")
            axis, step = 1, max(1, int(round(height / self.scale[1])))
            top, bottom = int(idx.hi[:, 1].max()) + 1, int(idx.lo[:, 1].min())
            edges, k = [], 0
            while top > bottom:
                edges.append((f"b{k + 1:03d}", max(bottom, top - step), top))
                top -= step
                k += 1
        full = (int(idx.lo[:, 1 - axis].min()), int(idx.hi[:, 1 - axis].max()) + 1)
        for n, (name, lo, hi) in enumerate(edges):
            box = ((full[0], lo), (full[1], hi)) if axis == 1 else ((lo, full[0]), (hi, full[1]))
            if len(idx.select(*box)) == 0:
                continue
            b = self.window(int_bounds=box)
            if len(b) == 0:
                continue
            b = self._budget(b, max_points, subsample, voxel, voxel_mode, np.random.SeedSequence([int(seed), n]), pdal)
            b.info.update(band=name)
            yield b
