"""Bridge between laz-loader tiles and SNAP (neu-3dvi/SNAP) Aerial inference (snap/snapweb/bridge.py).

Two halves, so the two environments never have to be merged:

  loader side  (needs laspy + laz_loader, numpy only)   export_tile(batch)            -> dict of arrays, or .npz
  SNAP side    (needs numpy, torch, scipy and the SNAP repo on disk)
                                                         prepare_tile(...)            -> SnapTile (model input + the maps back to the points)
                                                         grid_seed_prompts(...)       -> click prompts for model.segment()
                                                         masks_to_point_ids(...)      -> one instance id per ORIGINAL point

Why it is written this way (all read from the SNAP source, see README of this folder):
  * SNAP's Aerial pipeline is CenterShift(z) -> GridSample(0.33 m, keeps ONE random point per voxel) -> CenterShift(xy) -> NormalizeColor(c/127.5-1)
    -> Collect(coord, grid_coord, color, condition, domain) + an `offset` it adds itself. Colour must arrive in 0..255.
  * GridSample can return `inverse` (original point -> voxel row). SNAP's own demo drops it; we keep it, so masks computed on the ~10x thinner voxel
    cloud are written back to every original point without a nearest-neighbour search.
  * SNAP trains and evaluates one scene per forward pass (batch size 1), so tiles go through one at a time. No collate_batches here.
"""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

AERIAL_GRID = 0.33          # SNAP's Aerial grid size (DemoDatset default; DALES/STPLS3D training configs)


# ======================================================================================================================= loader side
def export_tile(batch, *, rgb_scale: str = "auto") -> dict:
    """laz_loader.Batch -> plain arrays for SNAP.

    coord  (N,3) float32  metres, x/y relative to the tile centre, z relative to the tile's lowest point (never absolute UTM: float32 would hold ~0.5 m)
    color  (N,3) float32  0..255, the range SNAP's NormalizeColor expects
    origin (3,)  float64  absolute position of coord (0,0,0) in the source CRS, so results can be put back in the world frame
    Row order is the Batch's row order: whatever SNAP-side code returns per point lines up with batch.take(...) / apply_predictions.
    rgb_scale: 'auto' = divide 16-bit LAS colour by 257 unless the file only uses 0..255 (writers that store 8-bit values in the 16-bit field);
               'u16' / 'u8' force one or the other.
    """
    i = batch.ints
    lo, hi = i.min(axis=0), i.max(axis=0)
    origin_int = np.array([(lo[0] + hi[0]) // 2, (lo[1] + hi[1]) // 2, lo[2]], dtype=np.int64)       # same as laz_loader origin='xy'
    coord, origin = batch.xyz_local(origin_int, dtype=np.float32)
    rgb = np.stack([batch.field(c) for c in ("red", "green", "blue")], axis=1).astype(np.float32)
    top = float(rgb.max()) if len(rgb) else 0.0
    mode = rgb_scale if rgb_scale != "auto" else ("u8" if top <= 255.0 else "u16")
    color = rgb if mode == "u8" else rgb / 257.0
    return dict(coord=coord, color=color.astype(np.float32), origin=np.asarray(origin, dtype=np.float64),
                rgb_scale=mode, rgb_raw_max=top, tile=np.asarray(batch.info.get("tile", (-1, -1))))


def save_tile(path, tile: dict) -> None:
    np.savez(path, **{k: v for k, v in tile.items() if k != "rgb_scale"}, rgb_scale=np.array(tile["rgb_scale"]))


# ======================================================================================================================= SNAP side
def _snap_transforms(snap_root):
    """Import SNAP's datasets/transforms.py without running datasets/__init__.py (which pulls in nuScenes, Waymo ... loaders)."""
    key = "snap_transforms"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, Path(snap_root) / "datasets" / "transforms.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass
class SnapTile:
    model_input: dict          # tensors for SegmentationModel.extract_backbone_features / .segment: coord, grid_coord, color, condition, domain, offset
    inverse: np.ndarray        # (n_points,) int64: row of model_input['coord'] that each ORIGINAL point belongs to
    shift: np.ndarray          # (3,) float64: model-frame coord = tile-local coord - shift  (prompts and masks live in the model frame)
    n_points: int
    n_voxels: int

    def to_local(self, model_xyz):
        """model-frame coordinates -> tile-local coordinates (add the origin from export_tile to get the world frame)."""
        return np.asarray(model_xyz, dtype=np.float64) + self.shift


def prepare_tile(tile: dict, snap_root, *, grid_size: float = AERIAL_GRID, seed: int | None = 0,
                 condition: str = "STPLS3D", domain: str = "Aerial") -> SnapTile:
    """Run SNAP's own Aerial transforms on one exported tile, keeping the point -> voxel map.

    The sequence and its parameters are copied from datasets/demo.py (DemoDatset, domain 'Aerial'); the only additions are
    return_inverse=True and an 'orig' key that rides through GridSample so the frame shift can be recovered exactly.
    'condition' is carried along like in the demo; the backbone's PDNorm switches on `domain`, not on `condition`.
    """
    T = _snap_transforms(snap_root)
    coord = np.ascontiguousarray(tile["coord"], dtype=np.float32)
    color = np.ascontiguousarray(tile["color"], dtype=np.float32)
    if coord.ndim != 2 or coord.shape[1] != 3 or color.shape != coord.shape:
        raise ValueError(f"coord and color must both be (N, 3); got {coord.shape} and {color.shape}")
    if color.size and (color.min() < 0 or color.max() > 255.0 + 1e-3):
        raise ValueError("colour must be in 0..255 (SNAP divides by 127.5 and subtracts 1); got range "
                         f"{color.min():.3g}..{color.max():.3g}. Did you pass 16-bit values?")
    if len(color) >= 1000 and color.max() <= 1.0:
        raise ValueError("colour looks like 0..1 (maximum <= 1 over >= 1000 points); SNAP needs 0..255, otherwise every point turns almost black "
                         "after c/127.5-1. Multiply by 255, or use export_tile, which does the conversion.")
    cfg = [
        dict(type="CenterShift", apply_z=True),
        dict(type="GridSample", grid_size=grid_size, hash_type="fnv", mode="train", keys=("coord", "color", "orig"),
             return_grid_coord=True, return_inverse=True),
        dict(type="CenterShift", apply_z=False),
        dict(type="NormalizeColor"),
        dict(type="Add", keys_dict={"condition": condition}),
        dict(type="Add", keys_dict={"domain": domain}),
        dict(type="ToTensor"),
        dict(type="Collect", keys=("coord", "grid_coord", "color", "condition", "domain", "inverse", "orig")),
    ]
    if seed is not None:
        np.random.seed(seed)                       # GridSample picks a random point per voxel with np.random
    out = T.Compose(cfg)(dict(coord=coord.copy(), color=color.copy(), orig=coord.copy()))
    inverse = out.pop("inverse").numpy().astype(np.int64)
    orig = out.pop("orig").numpy().astype(np.float64)
    d = orig - out["coord"].numpy().astype(np.float64)
    if len(d) and float(np.abs(d - d.mean(0)).max()) > 1e-3:
        raise RuntimeError("model frame is not a pure shift of the tile frame; the transforms changed")
    return SnapTile(model_input=out, inverse=inverse, shift=d.mean(0), n_points=len(coord), n_voxels=len(out["coord"]))


def grid_seed_prompts(model_coord, spacing: float = 4.0, min_height_range: float = 0.5, max_seeds: int | None = None):
    """Automatic single-click prompts (SNAP's released demo has no 'segment everything' mode for the Aerial domain).

    One seed per spacing x spacing cell: the highest voxel point, kept only if the cell's height range is at least `min_height_range` m
    (flat ground and road surface have a small range; vehicles, machines, walls, trees a large one). A heuristic starting point, not part of SNAP.
    Returns prompt_points shaped (M, 1, 3) in the model frame, the layout SegmentationModel.segment expects ([object][click][xyz]).
    """
    c = np.asarray(model_coord, dtype=np.float64)
    cell = np.floor((c[:, :2] - c[:, :2].min(0)) / spacing).astype(np.int64)
    key = cell[:, 0] * (cell[:, 1].max() + 1) + cell[:, 1]
    order = np.lexsort((c[:, 2], key))                       # by cell, then by height
    key_s = key[order]
    first = np.r_[0, np.flatnonzero(np.diff(key_s)) + 1]
    last = np.r_[first[1:] - 1, len(order) - 1]
    rng_z = c[order[last], 2] - c[order[first], 2]
    top = order[last][rng_z >= min_height_range]
    if max_seeds is not None and len(top) > max_seeds:
        top = top[np.argsort(-c[top, 2])[:max_seeds]]
    return c[top].astype(np.float32)[:, None, :]


def masks_to_point_ids(masks, scores, inverse, n_voxels: int | None = None) -> np.ndarray:
    """Voxel-level boolean masks -> one instance id per ORIGINAL point (0 = no mask, 1..M = mask index + 1).

    Where masks overlap, the one with the higher predicted IoU wins. masks: list of (n_voxels,) bool arrays, scores: (M,) floats.
    """
    n_vox = int(n_voxels if n_voxels is not None else (inverse.max() + 1 if len(inverse) else 0))
    best = np.zeros(n_vox, dtype=np.int32)
    best_score = np.full(n_vox, -np.inf)
    for m, (mask, s) in enumerate(zip(masks, scores), start=1):
        mask = np.asarray(mask, dtype=bool).reshape(-1)
        if mask.shape[0] != n_vox:
            raise ValueError(f"mask {m} has {mask.shape[0]} entries, expected {n_vox} (one per voxel)")
        win = mask & (float(s) > best_score)
        best[win] = m
        best_score[win] = float(s)
    return best[inverse]


def nms_masks(masks, scores, iou_threshold: float = 0.6):
    """Greedy mask NMS: keep the highest-scoring masks, drop any mask whose IoU with a kept one exceeds `iou_threshold`.
    Grid seeds land several times on the same object, so the raw output has many near-duplicates. Returns the kept indices."""
    order = np.argsort(-np.asarray(scores, dtype=np.float64))
    kept: list[int] = []
    for i in order:
        a = np.asarray(masks[i], dtype=bool)
        if a.sum() == 0:
            continue
        dup = False
        for j in kept:
            b = np.asarray(masks[j], dtype=bool)
            inter = np.logical_and(a, b).sum()
            if inter and inter / float(np.logical_or(a, b).sum()) > iou_threshold:
                dup = True
                break
        if not dup:
            kept.append(int(i))
    return kept
