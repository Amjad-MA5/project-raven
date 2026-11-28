"""PyTorch side of laz-loader: Batch -> tensors, collation, and datasets that read straight from a big .laz. Needs PyTorch (`pixi run -e torch ...`);
the rest of the package never imports it.

A sample is a dict of tensors in the layout used by point-based models such as Pointcept (Point Transformer V3, Sonata):

    coord        (N, 3) float32   metres relative to `origin` (never absolute: float32 holds only ~0.5 m at northing 5.9 million)
    feat         (N, F) float32   the columns named in `features` (colour and intensity scaled to 0..1)
    grid_coord   (N, 3) int32     voxel index of each point for `voxel_size` (only with voxel_size=...)
    label        (N,)   int64     a LAS dimension such as classification, mapped through `label_map` (only with labels=...)
    offset       (1,)   int64     cumulative point counts: [N] for one sample, [N1, N1+N2, ...] after collate_batches
    origin       (3,)   float64   absolute position of coord (0, 0, 0) in the source CRS; (B, 3) after collation
    scale        (3,)   float64   the LAS scale factors (metres per stored integer)
    feat_names   list[str]        what the columns of `feat` are;   info   the Batch's info dict

`tensor_to_world(coord, origin)` gives back absolute float64 coordinates (error below 1e-3 m for tiles up to 1 km).
"""
from __future__ import annotations

import functools
from typing import Iterable, Sequence

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
except ImportError as e:                                              # pragma: no cover
    raise ImportError("laz_loader.torch_data needs PyTorch. Run it in the torch environment: `pixi run -e torch python ...`") from e

from .batch import Batch

UNIT = 65535.0                                                         # LAS colour and intensity are 16 bit
_SCALED = {"intensity", "red", "green", "blue", "nir"}
TENSOR_KEYS = ("coord", "feat", "grid_coord", "label")


# ----------------------------------------------------------------------------------------------------------------------------------
def _origin_int(batch: Batch, origin) -> np.ndarray:
    i = batch.ints
    if isinstance(origin, str):
        if not len(i):
            return np.zeros(3, dtype=np.int64)
        lo, hi = i.min(axis=0), i.max(axis=0)
        if origin == "extent":
            return (lo + hi) // 2
        if origin == "xy":
            return np.array([(lo[0] + hi[0]) // 2, (lo[1] + hi[1]) // 2, lo[2]], dtype=np.int64)
        if origin == "min":
            return lo.astype(np.int64)
        raise ValueError(f"origin must be 'extent', 'xy', 'min' or an absolute (x, y, z) in metres, not {origin!r}")
    o = np.asarray(origin, dtype=np.float64)
    if o.shape != (3,):
        raise ValueError("an explicit origin is three absolute coordinates in metres")
    return np.rint((o - batch.offsets) / batch.scales).astype(np.int64)


def _feature_columns(batch: Batch, names: Sequence[str], coord: np.ndarray) -> tuple[np.ndarray, list[str]]:
    cols, used = [], []
    dims = batch.dimensions
    for n in names:
        if n == "xyz":
            cols += [coord[:, 0], coord[:, 1], coord[:, 2]]; used += ["x", "y", "z"]
        elif n == "z":
            cols.append(coord[:, 2]); used.append("z")
        elif n == "ones":
            cols.append(np.ones(len(batch), np.float32)); used.append("ones")
        elif n == "rgb":
            if not {"red", "green", "blue"} <= set(dims):
                raise ValueError(f"point format {batch.point_format.id} has no colour; use features=('intensity',) or another dimension (available: {dims})")
            cols += [batch.field(c).astype(np.float32) / UNIT for c in ("red", "green", "blue")]; used += ["red", "green", "blue"]
        elif n == "gps_time":
            t = batch.field("gps_time").astype(np.float64)
            cols.append((t - t.min() if len(t) else t).astype(np.float32)); used.append("gps_time")
        elif n in dims:
            v = batch.field(n).astype(np.float32)
            cols.append(v / UNIT if n in _SCALED else v); used.append(n)
        else:
            raise ValueError(f"unknown feature {n!r}; use 'rgb', 'xyz', 'z', 'ones', 'gps_time' or one of the dimensions {dims}")
    if not cols:
        return np.zeros((len(batch), 0), np.float32), used
    return np.stack(cols, axis=1).astype(np.float32, copy=False), used


def batch_to_torch(batch: Batch, *, features: Sequence[str] = ("rgb",), origin="extent", voxel_size: float | None = None,
                   labels: str | None = None, label_map: dict | None = None, ignore_index: int = -1,
                   dtype=None, device=None) -> dict:
    """Tensors for one Batch (layout in the module docstring).

    origin: 'extent' (centre of the bounding box), 'xy' (centre in x and y, z at the lowest point, so heights are >= 0), 'min', or absolute (x, y, z).
    features: 'rgb', 'intensity', 'xyz', 'z', 'ones', 'gps_time' or any dimension name (extra dimensions from PDAL included).
    labels: a dimension to return as int64 `label`; label_map {source value: training id} sends unlisted values to `ignore_index`.
    """
    dtype = dtype or torch.float32
    oi = _origin_int(batch, origin)
    coord, org = batch.xyz_local(oi, dtype=np.float32)
    feat, used = _feature_columns(batch, features, coord)
    out = {"coord": torch.from_numpy(coord), "feat": torch.from_numpy(feat)}
    if voxel_size:
        if voxel_size <= 0:
            raise ValueError("voxel_size must be positive")
        i = batch.ints
        g = np.floor(((i - i.min(axis=0)) * batch.scales) / voxel_size) if len(i) else np.zeros((0, 3))
        out["grid_coord"] = torch.from_numpy(g.astype(np.int32))
    if labels is not None:
        v = batch.field(labels).astype(np.int64)
        if label_map is not None:
            m = np.full(len(v), ignore_index, dtype=np.int64)
            for src, dst in label_map.items():
                m[v == src] = dst
            v = m
        out["label"] = torch.from_numpy(v)
    out["offset"] = torch.tensor([len(batch)], dtype=torch.int64)
    out["origin"] = torch.from_numpy(np.asarray(org, dtype=np.float64))
    out["scale"] = torch.from_numpy(np.asarray(batch.scales, dtype=np.float64))
    for k in ("coord", "feat"):
        out[k] = out[k].to(dtype)
    out["feat_names"] = used
    out["info"] = dict(batch.info)
    return to_device(out, device) if device is not None else out


def iter_torch(batches: Iterable[Batch], **kw):
    """Tensors for each Batch of an iterator, e.g. iter_torch(source.tiles(100.0), features=('rgb',)) to run a model over a whole file."""
    for b in batches:
        yield batch_to_torch(b, **kw)


def to_device(sample: dict, device, non_blocking: bool = True) -> dict:
    """Move the tensors of a sample or collated batch to `device`; lists and dicts stay where they are."""
    return {k: (v.to(device, non_blocking=non_blocking) if torch.is_tensor(v) else v) for k, v in sample.items()}


# ---------------------------------------------------------------------------------------------------------------- back to the world
def tensor_to_world(coord: "torch.Tensor", origin: "torch.Tensor", offset: "torch.Tensor | None" = None) -> "torch.Tensor":
    """Absolute float64 coordinates. `origin` is (3,) for one sample, or (B, 3) with the collated `offset` that says which rows belong to which sample."""
    origin = origin.to(torch.float64)
    if origin.ndim == 1:
        return coord.to(torch.float64) + origin
    if offset is None:
        raise ValueError("a collated batch has one origin per sample: pass its `offset` too")
    counts = torch.diff(offset.to(torch.int64), prepend=torch.zeros(1, dtype=torch.int64, device=offset.device))
    return coord.to(torch.float64) + origin.repeat_interleave(counts.to(origin.device), dim=0)


def apply_predictions(batch: Batch, values, dimension: str = "classification", inverse_map: dict | None = None) -> Batch:
    """A copy of `batch` whose `dimension` holds a model's per-point predictions (tensor or array, same row order as the sample was built from).

    inverse_map {training id: LAS value} undoes `label_map`; values it does not list raise KeyError. Everything else in the batch is untouched,
    so the result can go straight to batch.save('...laz') or the viewer.
    """
    v = values.detach().cpu().numpy() if torch.is_tensor(values) else np.asarray(values)
    if inverse_map is not None:
        missing = set(np.unique(v).tolist()) - set(inverse_map)
        if missing:
            raise KeyError(f"no inverse_map entry for {sorted(missing)}")
        lut = np.array([inverse_map[k] for k in sorted(inverse_map)], dtype=np.int64)
        v = lut[np.searchsorted(np.array(sorted(inverse_map)), v)]
    return batch.with_dimension(dimension, v)


# ------------------------------------------------------------------------------------------------------------------------ collation
def collate_batches(samples: Sequence[dict | None]) -> dict | None:
    """Concatenate samples along the point axis (Pointcept style): rows of all samples one after another, `offset` marks where each one ends.

    None entries (tiles that turned out too sparse) are dropped; returns None when nothing is left. `origin` and `scale` become (B, 3).
    """
    samples = [s for s in samples if s is not None]
    if not samples:
        return None
    names = samples[0]["feat_names"]
    keys = [k for k in TENSOR_KEYS if k in samples[0]]
    for s in samples[1:]:
        if s["feat_names"] != names or [k for k in TENSOR_KEYS if k in s] != keys:
            raise ValueError("samples differ in features or tensors; build them with the same options")
    out = {k: torch.cat([s[k] for s in samples], dim=0) for k in keys}
    out["offset"] = torch.cumsum(torch.cat([s["offset"] for s in samples]), dim=0)
    out["origin"] = torch.stack([s["origin"] for s in samples])
    out["scale"] = torch.stack([s["scale"] for s in samples])
    out["feat_names"] = names
    out["info"] = [s["info"] for s in samples]
    return out


def uncollate(batch: dict) -> list[dict]:
    """Inverse of collate_batches: one sample dict per tile (to write each tile's predictions back, for instance)."""
    ends = batch["offset"].tolist()
    starts = [0] + ends[:-1]
    out = []
    for n, (a, b) in enumerate(zip(starts, ends)):
        s = {k: batch[k][a:b] for k in TENSOR_KEYS if k in batch}
        s.update(offset=torch.tensor([b - a], dtype=torch.int64), origin=batch["origin"][n], scale=batch["scale"][n],
                 feat_names=batch["feat_names"], info=batch["info"][n] if isinstance(batch["info"], list) else batch["info"])
        out.append(s)
    return out


def collate_padded(samples: Sequence[dict | None], num_points: int, ignore_index: int = -1) -> dict | None:
    """(B, P, ...) tensors for models that want a fixed number of points (PointNet): longer samples are cut to a random `num_points`, shorter are
    zero-padded; `mask` (B, P) is True for real points and padded `label` entries are `ignore_index`. Use functools.partial(collate_padded, num_points=4096).
    """
    samples = [s for s in samples if s is not None]
    if not samples:
        return None
    keys = [k for k in ("coord", "feat", "label") if k in samples[0]]
    B = len(samples)
    out = {}
    for k in keys:
        shape = (B, num_points) + tuple(samples[0][k].shape[1:])
        out[k] = torch.full(shape, ignore_index, dtype=samples[0][k].dtype) if k == "label" else torch.zeros(shape, dtype=samples[0][k].dtype)
    mask = torch.zeros(B, num_points, dtype=torch.bool)
    for j, s in enumerate(samples):
        n = len(s["coord"])
        pick = torch.randperm(n)[:num_points] if n > num_points else torch.arange(n)
        m = len(pick)
        for k in keys:
            out[k][j, :m] = s[k][pick]
        mask[j, :m] = True
    out["mask"] = mask
    out["origin"] = torch.stack([s["origin"] for s in samples])
    out["feat_names"] = samples[0]["feat_names"]
    return out


# ------------------------------------------------------------------------------------------------------------------------- datasets
class _LazDataset(Dataset):
    def __init__(self, source, *, features=("rgb",), origin="extent", voxel_size=None, labels=None, label_map=None, ignore_index=-1,
                 max_points=None, subsample="random", voxel=None, voxel_mode="first", pdal=None, seed=0, transform=None, dtype=None):
        self.source = source
        self.convert = dict(features=tuple(features), origin=origin, voxel_size=voxel_size, labels=labels, label_map=label_map,
                            ignore_index=ignore_index, dtype=dtype)
        self.budget = dict(max_points=max_points, subsample=subsample, voxel=voxel, voxel_mode=voxel_mode, pdal=pdal)
        self.seed, self.transform = int(seed), transform

    def _finish(self, b: Batch):
        s = batch_to_torch(b, **self.convert)
        return self.transform(s) if self.transform else s


class LazTileDataset(_LazDataset):
    """Map-style dataset over a regular grid of tiles of a big .laz: dataset[i] reads tile i (only the blocks it touches) and converts it.

    Use DataLoader(ds, batch_size=..., num_workers=..., collate_fn=collate_batches). A tile that has fewer than `min_points` points
    after reading returns None, which collate_batches drops (the index gives an upper bound, so most sparse tiles are skipped up front).
    """

    def __init__(self, source, size: float, stride: float | None = None, *, bounds=None, min_points: int = 1, **kw):
        super().__init__(source, **kw)
        self.min_points = int(min_points)
        idx = source._need_index()
        self.grid = []
        for n, (r, c, lo, hi) in enumerate(source.tile_grid(size, stride, bounds)):
            cand = idx.select(lo, hi)
            if len(cand) and int(idx.count[cand].sum()) >= self.min_points:
                self.grid.append((n, r, c, lo, hi))

    def __len__(self) -> int:
        return len(self.grid)

    def __getitem__(self, i: int):
        n, r, c, lo, hi = self.grid[i]
        b = self.source.window(int_bounds=(lo, hi))
        if len(b) < self.min_points:
            return None
        b = self.source._budget(b, seed_seq=np.random.SeedSequence([self.seed, n]), **self.budget)
        b.info.update(tile=(r, c), tile_number=n)
        return self._finish(b)


class LazRandomCropDataset(_LazDataset):
    """Map-style dataset of random crops: dataset[i] is `source.random_batch(epoch * length + i)`, a pure function of (seed, index).

    Any sampler, order or number of DataLoader workers therefore yields the same crops, and workers never repeat one another. Call set_epoch(e)
    between epochs for fresh crops. `size` is the crop edge in metres; `min_points`, `bounds` as in LazSource.random_batch.
    """

    def __init__(self, source, length: int, *, size: float = 100.0, bounds=None, min_points: int = 1, max_tries: int = 25, epoch: int = 0, **kw):
        super().__init__(source, **kw)
        self.length, self.size, self.bounds, self.min_points, self.max_tries, self.epoch = int(length), float(size), bounds, int(min_points), int(max_tries), int(epoch)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int):
        if not 0 <= i < self.length:
            raise IndexError(i)
        b = self.source.random_batch(self.epoch * self.length + int(i), size=self.size, seed=self.seed, bounds=self.bounds, min_points=self.min_points,
                                     max_tries=self.max_tries, **self.budget)
        return self._finish(b)


def padded_collate(num_points: int, ignore_index: int = -1):
    """A picklable collate_fn for DataLoader workers: collate_padded with a fixed number of points."""
    return functools.partial(collate_padded, num_points=num_points, ignore_index=ignore_index)
