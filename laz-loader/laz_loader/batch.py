"""Batch: a set of points taken from a source, kept exactly as stored (the full LAS point record) so nothing is lost or re-rounded."""
from __future__ import annotations

import copy
import io
from pathlib import Path

import laspy
import numpy as np

from .lasio import header_template


class Batch:
    """Points + the header facts needed to write them out again (version, point format with extra dimensions, scale, offset, CRS records).

    `array` is the structured numpy record array laspy uses internally (one row per point, integer X Y Z, bit-packed flags as stored).
    `info` is free-form provenance (source name, window, block ids, ...); it never changes the points.
    """

    __slots__ = ("array", "header", "info")

    def __init__(self, array: np.ndarray, header: laspy.LasHeader, info: dict | None = None):
        self.array = array
        self.header = header
        self.info = dict(info or {})

    # ---- construction ------------------------------------------------------------------------------------------------------
    @classmethod
    def from_laspy(cls, las: laspy.LasData, info: dict | None = None) -> "Batch":
        return cls(np.array(las.points.array, copy=True), header_template(las.header), info)

    @classmethod
    def empty(cls, header: laspy.LasHeader, info: dict | None = None) -> "Batch":
        return cls(np.zeros(0, dtype=header.point_format.dtype()), header, info)

    @classmethod
    def concat(cls, batches: list["Batch"], info: dict | None = None) -> "Batch":
        if not batches:
            raise ValueError("nothing to concatenate")
        h0 = batches[0].header
        for b in batches[1:]:
            if b.array.dtype != batches[0].array.dtype or not np.array_equal(b.header.scales, h0.scales) or not np.array_equal(b.header.offsets, h0.offsets):
                raise ValueError("batches differ in point format, scale or offset and cannot be joined without re-quantising")
        return cls(np.concatenate([b.array for b in batches]), h0, info)

    # ---- basic facts -------------------------------------------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.array)

    def __repr__(self) -> str:
        return f"Batch({len(self):,} points, point format {self.point_format.id}, {self.info.get('source', '?')})"

    @property
    def point_format(self) -> laspy.PointFormat:
        return self.header.point_format

    @property
    def scales(self) -> np.ndarray:
        return np.asarray(self.header.scales, dtype=np.float64)

    @property
    def offsets(self) -> np.ndarray:
        return np.asarray(self.header.offsets, dtype=np.float64)

    @property
    def record(self) -> laspy.ScaleAwarePointRecord:
        """laspy's view of the points: record['intensity'], record.x (scaled), record.X (stored integers), ..."""
        return laspy.ScaleAwarePointRecord(self.array, self.point_format, self.header.scales, self.header.offsets)

    @property
    def dimensions(self) -> list[str]:
        return list(self.point_format.dimension_names)

    def field(self, name: str) -> np.ndarray:
        """One dimension by laspy's name ('intensity', 'return_number', 'classification', 'red', 'gps_time', extra dimensions ...)."""
        return np.asarray(self.record[name])

    # ---- coordinates -------------------------------------------------------------------------------------------------------
    @property
    def ints(self) -> np.ndarray:
        """(N, 3) int64 stored coordinates X, Y, Z (exact)."""
        a = self.array
        return np.stack([a["X"], a["Y"], a["Z"]], axis=1).astype(np.int64)

    def extent_int(self):
        i = self.ints
        if not len(i):
            raise ValueError("empty batch has no extent")
        return i.min(axis=0), i.max(axis=0)

    def bounds(self):
        """(xmin, ymin, zmin, xmax, ymax, zmax) in metres."""
        lo, hi = self.extent_int()
        return tuple(lo * self.scales + self.offsets) + tuple(hi * self.scales + self.offsets)

    def xyz(self) -> np.ndarray:
        """(N, 3) float64 absolute coordinates in the source CRS. Exact to the file's resolution (float64 has about 1e-9 m at northing 5.9e6)."""
        return self.ints * self.scales + self.offsets

    def xyz_local(self, origin_int=None, dtype=np.float32):
        """(coords, origin): coordinates relative to `origin` (default: centre of the extent), cast to `dtype`; `origin` is absolute float64 metres.

        float32 holds only about 0.5 m at northing 5.9 million, so absolute coordinates must never be cast to float32 directly.
        """
        i = self.ints
        if origin_int is None:
            origin_int = (i.min(axis=0) + i.max(axis=0)) // 2 if len(i) else np.zeros(3, dtype=np.int64)
        origin_int = np.asarray(origin_int, dtype=np.int64)
        coords = ((i - origin_int) * self.scales).astype(dtype)
        return coords, origin_int * self.scales + self.offsets

    # ---- selection ---------------------------------------------------------------------------------------------------------
    def take(self, index) -> "Batch":
        """New batch with the selected rows (boolean mask, integer indices or slice); the points are copied."""
        return Batch(np.array(self.array[index], copy=True), self.header, self.info)

    __getitem__ = take

    def in_int_box(self, lo, hi, z=None) -> np.ndarray:
        """Boolean mask of points with lo[:2] <= (X, Y) < hi[:2] (stored integers), optionally z[0] <= Z < z[1]."""
        a = self.array
        m = (a["X"] >= lo[0]) & (a["X"] < hi[0]) & (a["Y"] >= lo[1]) & (a["Y"] < hi[1])
        if z is not None:
            m &= (a["Z"] >= z[0]) & (a["Z"] < z[1])
        return m

    def canonical(self) -> "Batch":
        """Same points in a canonical order (lexicographic over every field): two batches hold the same points iff their canonical arrays are equal."""
        keys = [self.array[n] for n in self.array.dtype.names[::-1]]
        return Batch(self.array[np.lexsort(keys)], self.header, self.info)

    def checksum(self) -> tuple:
        """Order-independent 64-bit checksum over every field of every point (same function `verify` uses against the source)."""
        from .verify import Acc
        acc = Acc()
        acc.add(self.record, self.dimensions)
        return acc.key()

    # ---- PDAL ---------------------------------------------------------------------------------------------------------------
    def to_pdal_array(self, row_ids: bool = False) -> np.ndarray:
        """numpy structured array with PDAL's dimension names and float64 X, Y, Z (what python-pdal pipelines take as input)."""
        from .pdal_tools import pdal_array
        return pdal_array(self, row_ids)

    def pdal(self, stages, extras=(), copy_back=()) -> "Batch":
        """Run PDAL stages on this batch in memory (a preset such as 'outlier', 'voxel:0.5', 'ground', 'hag', 'normals', PDAL stage dicts, or a list of them).

        Returns the original LAS records of the points PDAL kept; `extras` attach PDAL dimensions as extra-bytes dimensions, `copy_back` updates LAS fields.
        See laz_loader.pdal_tools.resolve for the presets.
        """
        from .pdal_tools import run_stages
        return run_stages(self, stages, extras, copy_back)

    # ---- point budgets -----------------------------------------------------------------------------------------------------
    def sample(self, n: int, seed=0) -> "Batch":
        """At most `n` points chosen uniformly without replacement (reproducible for a seed); file order is kept."""
        if n < 0:
            raise ValueError("n must be >= 0")
        if len(self) <= n:
            return self
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(self), size=n, replace=False))
        out = self.take(keep)
        out.info.update(subsampled="random", points_before=len(self))
        return out

    def voxel_downsample(self, size_m: float, mode: str = "first") -> "Batch":
        """One point per cubic voxel of `size_m` metres (voxel grid anchored at the batch's minimum corner, edges on the stored integer grid).

        mode 'first': the voxel's first point in file order (fast). mode 'center': the point nearest to the voxel centre (deterministic, geometry-friendly).
        """
        if size_m <= 0:
            raise ValueError("voxel size must be positive")
        if mode not in ("first", "center"):
            raise ValueError("mode must be 'first' or 'center'")
        if len(self) == 0:
            return self
        i = self.ints
        vint = np.maximum(1, np.rint(size_m / self.scales)).astype(np.int64)
        lo = i.min(axis=0)
        v = (i - lo) // vint
        dims = v.max(axis=0) + 1
        key = (v[:, 0] * dims[1] + v[:, 1]) * dims[2] + v[:, 2]
        if mode == "first":
            _, first = np.unique(key, return_index=True)
            keep = np.sort(first)
        else:
            centre = (v * vint + vint / 2.0) + lo
            d2 = (((i - centre) * self.scales) ** 2).sum(axis=1)
            order = np.lexsort((np.arange(len(i)), d2, key))
            ks = key[order]
            keep = np.sort(order[np.r_[True, ks[1:] != ks[:-1]]])
        out = self.take(keep)
        out.info.update(subsampled=f"voxel:{size_m}:{mode}", points_before=len(self))
        return out

    def limit(self, max_points: int | None = None, mode: str | None = "random", voxel: float | None = None, voxel_mode: str = "first", seed=0) -> "Batch":
        """Apply a point budget. mode 'random': sample down to max_points. mode 'voxel': thin to one point per voxel first (needs `voxel`), then sample
        down to max_points if still above it. mode None: no change."""
        if mode is None:
            return self
        if mode not in ("random", "voxel"):
            raise ValueError("mode must be 'random', 'voxel' or None")
        b = self
        if mode == "voxel":
            if voxel is None:
                raise ValueError("mode 'voxel' needs voxel=<size in metres>")
            b = b.voxel_downsample(voxel, voxel_mode)
        if max_points is not None and len(b) > max_points:
            b = b.sample(max_points, seed)
        return b

    # ---- output ------------------------------------------------------------------------------------------------------------
    def with_dimension(self, name: str, values) -> "Batch":
        """Copy of the batch with one dimension replaced, e.g. `classification` from a model's predictions; every other field is untouched.

        `values` must have one entry per point and fit the dimension (a class above 31 does not fit the 5 bits of point formats 0-5):
        a value that would be cut off raises ValueError instead of being stored wrongly.
        """
        values = np.asarray(values)
        if values.shape != (len(self),):
            raise ValueError(f"need one value per point ({len(self)}), got shape {values.shape}")
        if name not in self.dimensions:
            raise KeyError(f"{name!r} is not a dimension of this point format; it has {self.dimensions}")
        new = self.take(slice(None))
        rec = laspy.PackedPointRecord(new.array, new.point_format)
        want = np.asarray(rec[name]).dtype
        if values.dtype.kind in "fc" and not np.array_equal(values, np.rint(values)):
            raise ValueError(f"{name} holds integers; got non-integer values")
        try:
            rec[name] = values.astype(want)
        except OverflowError as e:                                           # laspy checks the bit width of packed fields such as the 5-bit classification
            raise ValueError(f"values do not fit dimension {name!r} of this point format: {e}") from e
        if not np.array_equal(np.asarray(rec[name]).astype(np.int64), values.astype(np.int64)):
            raise ValueError(f"values do not fit dimension {name!r} of this point format (range exceeded)")
        return new

    def to_torch(self, **kw):
        """Tensors for a model: see laz_loader.torch_data.batch_to_torch (imports PyTorch only when called)."""
        from .torch_data import batch_to_torch
        return batch_to_torch(self, **kw)

    def to_laspy(self) -> laspy.LasData:
        las = laspy.LasData(header=copy.deepcopy(self.header))
        las.points = laspy.ScaleAwarePointRecord(np.array(self.array, copy=True), self.point_format, self.header.scales, self.header.offsets)
        return las

    def to_las_bytes(self) -> bytes:
        """Uncompressed LAS, built in memory (fast to make and to open; about 36 bytes per point for format 7)."""
        buf = io.BytesIO()
        self.to_laspy().write(buf, do_compress=False)
        return buf.getvalue()

    def to_laz_bytes(self) -> bytes:
        """LAZ, built in memory (about 9 bytes per point for photogrammetry data; costs compression time)."""
        buf = io.BytesIO()
        self.to_laspy().write(buf, do_compress=True)
        return buf.getvalue()

    def save(self, path) -> Path:
        """Explicit save to disk; the suffix picks .laz or .las. Nothing else in the library writes batches to files."""
        path = Path(path)
        path.write_bytes(self.to_laz_bytes() if path.suffix.lower() == ".laz" else self.to_las_bytes())
        return path
