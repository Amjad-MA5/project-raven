"""LazSource: open a (possibly giant) .laz/.las and read only the part you ask for."""
from __future__ import annotations

import math
from pathlib import Path

import laspy
import numpy as np

from . import index as index_mod
from . import lasio
from .batch import Batch
from .index import ChunkIndex, ChunkIndexError
from .sampling import NoBatch, SamplingMixin, WindowTooLarge

MAX_READ_BLOCKS = 40          # at most this many blocks are decoded at once (bounds memory for large windows)


def _silent(message) -> None:
    """The default log: says nothing (a module-level function, so a LazSource can be pickled into spawned workers)."""


class _LaspyReader:
    """Decodes runs of points with laspy (seek to the point number, read)."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.f = lasio.open_laz(self.path)
        return self

    def __exit__(self, *exc):
        self.f.close()

    def read(self, pos: int, n: int) -> np.ndarray:
        self.f.seek(pos)
        return self.f.read_points(n).array


class _PdalReader:
    """Decodes runs of points with PDAL's readers.las (start + count) and maps them onto the same LAS records."""

    def __init__(self, path, header):
        self.path, self.header = path, header

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def read(self, pos: int, n: int) -> np.ndarray:
        from . import pdal_tools
        return pdal_tools.read_run(self.path, pos, n, self.header)


class BlockCache:
    """LRU cache of decoded blocks, bounded by a number of points. Used while walking tiles, where neighbouring tiles share blocks."""

    def __init__(self, max_points: int):
        from collections import OrderedDict
        self.max_points, self.points, self.d = int(max_points), 0, OrderedDict()
        self.hits = self.misses = 0

    def get(self, i):
        a = self.d.get(i)
        if a is not None:
            self.d.move_to_end(i)
            self.hits += 1
        return a

    def put(self, i, arr):
        if i in self.d or len(arr) > self.max_points:
            return
        self.d[i] = arr
        self.points += len(arr)
        while self.points > self.max_points:
            _, old = self.d.popitem(last=False)
            self.points -= len(old)


def to_int(v: float, scale: float, offset: float) -> int:
    """Smallest stored integer whose scaled value is >= v. The rounding removes float noise when v lies exactly on the file's grid."""
    return int(math.ceil(round((v - offset) / scale, 4)))


class LazSource(SamplingMixin):
    """A .laz/.las file plus its chunk index.

    >>> src = LazSource("scene.laz")            # reads the header; uses the sidecar index when one exists
    >>> src.build_index()                       # once per file: one streaming pass, writes about 100 KB
    >>> b = src.window((x0, y0, x1, y1))        # exactly the points with x0 <= x < x1 and y0 <= y < y1, only the needed blocks are decoded

    index: "auto" (use the sidecar if it exists and matches the file, else scan), "build" (build when missing), "none", or a path to an index file.
    A window without an index is still correct; it scans the whole file.
    """

    def __init__(self, path, *, index="auto", cache_dir=None, log=None, backend="laspy"):
        if backend not in ("laspy", "pdal"):
            raise ValueError("backend must be 'laspy' or 'pdal'")
        self.backend = backend
        self.path = Path(path).expanduser().resolve()
        self.log = log or _silent
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._mode = index
        self._index: ChunkIndex | None = None
        self._loaded = False
        info = lasio.inspect(self.path)
        info.update(index_mod.layout(self.path))
        self.info = info
        with lasio.open_laz(self.path) as f:
            self.header = lasio.header_template(f.header)
            self.header_extent = (tuple(f.header.mins), tuple(f.header.maxs))
        self.scale = np.array(info["scale"], dtype=np.float64)
        self.offset = np.array(info["offset"], dtype=np.float64)

    # ---- index -------------------------------------------------------------------------------------------------------------
    @property
    def index_file(self) -> Path:
        if isinstance(self._mode, (str, Path)) and self._mode not in ("auto", "build", "none"):
            return Path(self._mode)
        return index_mod.index_path(self.path, self.cache_dir)

    @property
    def index(self) -> ChunkIndex | None:
        if not self._loaded:
            if self._mode == "none":
                self._index = None
            else:
                p = self.index_file
                if p.is_file():
                    idx = ChunkIndex.load(p)
                    idx.check_against(self.path)
                    self._index = idx
                elif self._mode == "build":
                    self.build_index()
            self._loaded = True
        return self._index

    def build_index(self, force: bool = False, log=None, sha256: bool = True) -> ChunkIndex:
        p = self.index_file
        if p.is_file() and not force:
            try:
                idx = ChunkIndex.load(p)
                idx.check_against(self.path)
                self._index, self._loaded = idx, True
                return idx
            except ChunkIndexError:
                pass
        idx = index_mod.build(self.path, log=log or self.log, sha256=sha256)
        idx.save(p)
        self._index, self._loaded = idx, True
        return idx

    def verify_index(self) -> dict:
        """Full check of the sidecar against the file: content fingerprint, full SHA-256 (when stored) and the total point count."""
        idx = self.index
        if idx is None:
            raise ChunkIndexError("no index to verify")
        out = {"fingerprint": idx.meta.get("fingerprint") == index_mod.fingerprint(self.path), "points": idx.points == self.info["points"],
               "size": idx.meta.get("size") == self.path.stat().st_size}
        if "sha256" in idx.meta:
            out["sha256"] = idx.meta["sha256"] == lasio.sha256_file(self.path)
        out["ok"] = all(out.values())
        return out

    def _reader(self):
        return _PdalReader(self.path, self.header) if self.backend == "pdal" else _LaspyReader(self.path)

    # ---- facts -------------------------------------------------------------------------------------------------------------
    def __len__(self) -> int:
        return self.info["points"]

    def __repr__(self) -> str:
        i = self._index
        return f"LazSource({self.path.name}, {self.info['points']:,} points, {'indexed: %d blocks' % i.n if i is not None else 'no index loaded'})"

    def extent_m(self):
        """(xmin, ymin, xmax, ymax) of the data: exact from the index when there is one, else the (possibly slightly loose) header box."""
        idx = self.index
        if idx is not None:
            return idx.bounds_m()
        (x0, y0, _), (x1, y1, _) = self.header_extent
        return float(x0), float(y0), float(x1), float(y1)

    def int_box(self, bounds, z=None):
        """Metre bounds -> half-open stored-integer box: ((xlo, ylo), (xhi, yhi), (zlo, zhi) or None)."""
        x0, y0, x1, y1 = bounds
        lo = (to_int(x0, self.scale[0], self.offset[0]), to_int(y0, self.scale[1], self.offset[1]))
        hi = (to_int(x1, self.scale[0], self.offset[0]), to_int(y1, self.scale[1], self.offset[1]))
        zi = None if z is None else (to_int(z[0], self.scale[2], self.offset[2]), to_int(z[1], self.scale[2], self.offset[2]))
        return lo, hi, zi

    # ---- reading -----------------------------------------------------------------------------------------------------------
    def window(self, bounds=None, *, z=None, int_bounds=None, int_z=None, max_decode: int | None = None, _cache: BlockCache | None = None) -> Batch:
        """The points with  x0 <= x < x1  and  y0 <= y < y1  (metres in the file's CRS; optional z=(z0, z1) the same way).

        The box is half-open on the stored integer coordinates (like the pieces of `plan`/`crop`), so neighbouring windows never share a point.
        Pass `int_bounds=((xlo, ylo), (xhi, yhi))` to give stored integers directly. `max_decode` refuses (WindowTooLarge) a window whose
        blocks hold more points than that, judged from the index before anything is decoded.
        """
        if int_bounds is None:
            if bounds is None:
                raise ValueError("give bounds=(xmin, ymin, xmax, ymax) in metres, or int_bounds")
            lo, hi, zi = self.int_box(bounds, z)
        else:
            lo, hi = int_bounds
            zi = int_z
        idx = self.index
        if idx is None:
            self.log("no index: scanning the whole file (build_index() makes windows fast)")
            return self._scan(lo, hi, zi)
        ids = idx.select(lo, hi, zi)
        if max_decode is not None and int(idx.count[ids].sum()) > max_decode:
            raise WindowTooLarge(int(idx.count[ids].sum()), max_decode)
        b = self.read_blocks(ids, lo, hi, zi, cache=_cache)
        b.info.update(window_int=[list(map(int, lo)), list(map(int, hi))], blocks_read=int(len(ids)), blocks_total=int(idx.n))
        return b

    def read_blocks(self, ids, lo=None, hi=None, z=None, cache: BlockCache | None = None) -> Batch:
        """Points of the given block ids (file order); with lo/hi only those inside the half-open integer box are kept."""
        idx = self.index
        if idx is None:
            raise ChunkIndexError("read_blocks needs an index: build_index() first")
        ids = np.unique(np.asarray(ids, dtype=np.int64))
        parts, decoded = [], 0
        if cache is not None and 0 < len(ids) * int(idx.meta["block"]) <= cache.max_points:
            return self._read_cached(ids, lo, hi, z, cache)
        if len(ids):
            breaks = np.flatnonzero(np.diff(ids) != 1) + 1
            runs = [(int(r[0]), int(r[-1])) for r in np.split(ids, breaks)]
            with self._reader() as f:
                for a, b in runs:
                    pos, end = int(idx.first[a]), int(idx.first[b] + idx.count[b])
                    step = MAX_READ_BLOCKS * int(idx.meta["block"])
                    while pos < end:
                        n = min(step, end - pos)
                        arr = f.read(pos, n)
                        decoded += len(arr)
                        if lo is not None:
                            m = (arr["X"] >= lo[0]) & (arr["X"] < hi[0]) & (arr["Y"] >= lo[1]) & (arr["Y"] < hi[1])
                            if z is not None:
                                m &= (arr["Z"] >= z[0]) & (arr["Z"] < z[1])
                            arr = arr[m]
                        else:
                            arr = np.array(arr, copy=True)
                        if len(arr):
                            parts.append(arr)
                        pos += n
        array = np.concatenate(parts) if parts else np.zeros(0, dtype=self.header.point_format.dtype())
        return Batch(array, self.header, {"source": self.path.name, "points_decoded": decoded})

    def _read_cached(self, ids, lo, hi, z, cache: BlockCache) -> Batch:
        """read_blocks through a BlockCache: decode only the blocks that are not cached yet (runs of neighbours in one call), then filter."""
        idx = self.index
        local, missing = {}, []
        for i in ids.tolist():
            a = cache.get(i)
            if a is None:
                missing.append(i)
                cache.misses += 1
            else:
                local[i] = a
        decoded = 0
        if missing:
            m = np.array(missing)
            runs = [(int(r[0]), int(r[-1])) for r in np.split(m, np.flatnonzero(np.diff(m) != 1) + 1)]
            with self._reader() as f:
                for a, b in runs:
                    arr = f.read(int(idx.first[a]), int(idx.first[b] + idx.count[b] - idx.first[a]))
                    decoded += len(arr)
                    for j in range(a, b + 1):
                        s = int(idx.first[j] - idx.first[a])
                        blk = np.array(arr[s:s + int(idx.count[j])], copy=True)
                        local[j] = blk
                        cache.put(j, blk)
        parts = []
        for i in ids.tolist():
            arr = local[i]
            if lo is not None:
                msk = (arr["X"] >= lo[0]) & (arr["X"] < hi[0]) & (arr["Y"] >= lo[1]) & (arr["Y"] < hi[1])
                if z is not None:
                    msk &= (arr["Z"] >= z[0]) & (arr["Z"] < z[1])
                arr = arr[msk]
            else:
                arr = np.array(arr, copy=True)
            if len(arr):
                parts.append(arr)
        array = np.concatenate(parts) if parts else np.zeros(0, dtype=self.header.point_format.dtype())
        return Batch(array, self.header, {"source": self.path.name, "points_decoded": decoded})

    def _scan(self, lo, hi, z) -> Batch:
        parts, decoded = [], 0
        with lasio.open_laz(self.path) as f:
            for pts in f.chunk_iterator(2_000_000):
                arr = pts.array
                decoded += len(arr)
                m = (arr["X"] >= lo[0]) & (arr["X"] < hi[0]) & (arr["Y"] >= lo[1]) & (arr["Y"] < hi[1])
                if z is not None:
                    m &= (arr["Z"] >= z[0]) & (arr["Z"] < z[1])
                if m.any():
                    parts.append(np.array(arr[m], copy=True))
        array = np.concatenate(parts) if parts else np.zeros(0, dtype=self.header.point_format.dtype())
        return Batch(array, self.header, {"source": self.path.name, "points_decoded": decoded, "scan": True,
                                          "window_int": [list(map(int, lo)), list(map(int, hi))]})
