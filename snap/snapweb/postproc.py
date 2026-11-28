"""Numpy-only post-processing ported from SNAP's iterative_gui_demo.py (MIT, (c) 2025 neu-vi): voxel_downsample, mask NMS, and the
'segment everything' coverage loop. The loop takes a `decode` callable, so it runs (and is tested) without torch or a GPU."""
from __future__ import annotations

from typing import Callable

import numpy as np

# per-domain starting voxel size of the prompt grid, exactly as in the GUI's SegmentationModel.segment_everything
INIT_VOXEL = {"Outdoor": 10.0, "Indoor": 2.0, "Aerial": 20.0}
EVERYTHING_DEFAULTS = dict(max_iter=3, min_pts=50, nms_iou=0.02, iou_thresh=0.5)      # GUI values


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """One point per voxel: the one closest to the voxel's centroid (GUI function of the same name, same result)."""
    points = np.asarray(points, dtype=np.float64)
    vox = np.floor(points / voxel_size).astype(np.int64)
    uniq, inv = np.unique(vox, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    sums = np.zeros((len(uniq), 3)); np.add.at(sums, inv, points)
    cent = sums / np.bincount(inv)[:, None]
    d2 = ((points - cent[inv]) ** 2).sum(axis=1)
    order = np.lexsort((d2, inv))
    _, first = np.unique(inv[order], return_index=True)
    return points[order[first]]


def nms(masks: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy mask NMS in score order (GUI's non_maximum_suppression_masks, vectorised): a mask is dropped when its IoU with an already kept mask
    is above the threshold. masks (K, N) bool, scores (K,). Returns kept indices, best first."""
    masks = np.asarray(masks, dtype=bool)
    if masks.shape[0] == 0:
        return []
    f = masks.astype(np.float32)
    inter = f @ f.T
    size = f.sum(axis=1)
    union = size[:, None] + size[None, :] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    suppressed = np.zeros(len(order), dtype=bool)
    keep: list[int] = []
    for pos, i in enumerate(order):
        if suppressed[i]:
            continue
        keep.append(int(i))
        later = order[pos + 1:]
        suppressed[later[iou[i, later] > iou_threshold]] = True
    return keep


def segment_everything(coord: np.ndarray, decode: Callable[[np.ndarray], tuple], domain: str = "Aerial", *, init_voxel: float | None = None,
                       max_iter: int | None = None, min_pts: int | None = None, nms_iou: float | None = None, iou_thresh: float | None = None,
                       log: Callable[[str], None] = lambda s: None):
    """Automatic proposals, as the GUI does it: round i prompts one point per (init_voxel / 2**i) voxel of the points no mask covers yet; masks with
    predicted IoU >= iou_thresh and more than min_pts points are kept and mark their points covered; finally NMS.

    coord (N,3) model-frame voxel coordinates. decode(prompts (M,3) float32) -> (masks (M,N) bool, tokens (M,D), iou (M,)).
    Returns masks (K,N) bool, tokens (K,D), iou (K,), prompts (K,3), all after NMS, best first.
    """
    d = EVERYTHING_DEFAULTS
    max_iter = d["max_iter"] if max_iter is None else max_iter
    min_pts = d["min_pts"] if min_pts is None else min_pts
    nms_iou = d["nms_iou"] if nms_iou is None else nms_iou
    iou_thresh = d["iou_thresh"] if iou_thresh is None else iou_thresh
    init_voxel = INIT_VOXEL.get(domain, 10.0) if init_voxel is None else init_voxel
    coord = np.asarray(coord, dtype=np.float32)
    n = len(coord)
    covered = np.zeros(n, dtype=bool)
    keep_m, keep_t, keep_i, keep_p = [], [], [], []
    for it in range(max_iter):
        unc = coord[~covered]
        if len(unc) < min_pts:
            break
        prompts = voxel_downsample(unc, init_voxel / (2 ** it)).astype(np.float32)
        masks, tokens, iou = decode(prompts)
        newly = np.zeros(n, dtype=bool)
        kept = 0
        for k in range(len(prompts)):
            if float(iou[k]) >= iou_thresh and int(masks[k].sum()) > min_pts:
                keep_m.append(masks[k]); keep_t.append(tokens[k]); keep_i.append(float(iou[k])); keep_p.append(prompts[k])
                newly |= masks[k]; kept += 1
        covered |= newly
        log(f"round {it + 1}: {len(prompts)} prompts (voxel {init_voxel / 2 ** it:g} m) -> {kept} masks kept, {covered.mean() * 100:.0f}% of voxels covered")
    if not keep_m:
        return np.zeros((0, n), bool), np.zeros((0, 0), np.float32), np.zeros(0, np.float32), np.zeros((0, 3), np.float32)
    M = np.stack(keep_m); T = np.stack(keep_t); I = np.asarray(keep_i, dtype=np.float32); P = np.stack(keep_p)
    k = nms(M, I, nms_iou)
    log(f"NMS (IoU > {nms_iou:g}): {len(M)} -> {len(k)} masks")
    return M[k], T[k], I[k], P[k]


def rank_by_text(tokens: np.ndarray, text_vec: np.ndarray, topk: int = 5):
    """Cosine similarity of each mask's text token with a text embedding; returns (indices best first, similarities)."""
    t = np.asarray(tokens, dtype=np.float64); q = np.asarray(text_vec, dtype=np.float64).reshape(-1)
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12); q = q / max(np.linalg.norm(q), 1e-12)
    sim = t @ q
    order = np.argsort(-sim)[:topk]
    return order, sim[order]
