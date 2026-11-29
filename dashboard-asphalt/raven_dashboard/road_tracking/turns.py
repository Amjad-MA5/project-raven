"""Split model road instances at turns and junctions.

A model instance is cut into *stretches*: the centre line of each connected piece
is traced on its skeleton, and a new stretch starts where the heading has moved
more than ``turn_deg`` away from the heading at the start of the current stretch
(sharp corners and long gradual bends alike), and at every junction where three or
more branches meet. The split is geometric, so it holds for any model (SAM 3, a VLM,
a stand-in) and does not depend on how the prompt was understood.

Only the label image changes; confidence is untouched. Works in chip-core model
pixels; ``metres_per_pixel`` is the size of one of them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from ..roadgraph.skeleton import analyse, arc_length as _arc

MAX_LABELS = 255                         # labels are stored as uint8 PNGs


@dataclass
class TurnConfig:
    turn_deg: float = 30.0               # heading change that starts a new stretch
    step_m: float = 2.0                  # centre-line resampling step
    min_len_m: float = 8.0               # shorter stretches are absorbed by a neighbour
    spur_factor: float = 2.0             # skeleton spurs shorter than this many road half-widths are pruned
    spur_min_m: float = 3.0


@dataclass
class Stretch:
    """One output instance: its centre line (x, y in the split image's pixels), length and area."""
    label: int
    parent: int                          # label in the input image
    path: np.ndarray                     # (n, 2) float, x then y
    length_px: float
    area_px: int
    score: float = 0.0


@dataclass
class SplitResult:
    labels: np.ndarray
    stretches: dict[int, Stretch] = field(default_factory=dict)


def angle_diff(a: float, b: float) -> float:
    """Smallest signed difference a - b of two directions in radians, in (-pi, pi]."""
    return (a - b + math.pi) % (2 * math.pi) - math.pi


def cut_path(path_xy: np.ndarray, step_px: float, min_len_px: float, turn: float) -> list[float]:
    """Arc lengths (px) at which a centre line is cut because it has turned."""
    s = _arc(path_xy)
    total = s[-1]
    if total < 2 * min_len_px:
        return []
    n = int(total // step_px) + 1
    grid = np.linspace(0, total, n)
    pts = np.stack([np.interp(grid, s, path_xy[:, 0]), np.interp(grid, s, path_xy[:, 1])], axis=1)
    if n >= 5:                                                    # light smoothing against pixel staircase
        padded = np.vstack([pts[:1], pts, pts[-1:]])
        pts = (padded[:-2] + padded[1:-1] + padded[2:]) / 3
        pts[0], pts[-1] = path_xy[0], path_xy[-1]
    span = 2
    if n <= 2 * span:
        return []
    head = np.arctan2(pts[span:, 1] - pts[:-span, 1], pts[span:, 0] - pts[:-span, 0])   # head[k]: k -> k+span
    m = len(head)

    def mean_dir(lo, hi):
        return math.atan2(np.sin(head[lo:hi]).sum(), np.cos(head[lo:hi]).sum())

    def local_turn(j):                                            # heading change at sample j
        lo, hi = max(0, j - 3), min(m, j + 3)
        if j - lo < 1 or hi - j < 1:
            return 0.0
        return abs(angle_diff(mean_dir(j, hi), mean_dir(lo, j)))

    min_steps = max(2, int(math.ceil(min_len_px / step_px)))
    cuts, a, k = [], 0, 0
    while True:
        k = max(k, a + min_steps)
        trigger = None
        while k < m:
            base = mean_dir(a, min(m, a + 3))
            if abs(angle_diff(head[k], base)) > turn:
                trigger = k
                break
            k += 1
        if trigger is None:
            break
        window = range(max(a + min_steps, trigger - 6), trigger + 1)
        c = max(reversed(window), key=local_turn)                 # the sharpest point just behind the trigger
        cuts.append(float(grid[min(c + 1, n - 1)]))
        a, k = c, c + 1
    while cuts and total - cuts[-1] < min_len_px:                 # a short tail belongs to the previous stretch
        cuts.pop()
    return cuts


def _split_component(mask: np.ndarray, cfg: TurnConfig, mpp: float):
    """Return a list of boolean masks and centre lines (x, y) for one connected piece."""
    dt = ndi.distance_transform_edt(mask)
    skel = skeletonize(mask)
    paths = [b.pixels for b in analyse(skel, lambda ys, xs: dt[ys, xs], cfg.spur_factor, cfg.spur_min_m / mpp).branches]
    step_px, min_px = cfg.step_m / mpp, cfg.min_len_m / mpp
    turn = math.radians(cfg.turn_deg)
    seeds = []                                                      # (list of (y, x) pixels, centre line xy)
    for path in paths:
        yx = np.array(path, float)
        if len(yx) < 2:
            seeds.append((yx, yx[:, ::-1]))
            continue
        s = _arc(yx)
        edges = [0.0] + cut_path(yx[:, ::-1], step_px, min_px, turn) + [s[-1] + 1e-9]
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (s >= lo) & (s < hi) if hi <= s[-1] else (s >= lo)
            if sel.sum():
                seeds.append((yx[sel], yx[sel][:, ::-1]))
    if not seeds:
        return [(mask, np.zeros((0, 2)))]
    long_seeds = [sd for sd in seeds if len(sd[0]) >= min_px * 0.9 or len(seeds) == 1]
    seeds = long_seeds or [max(seeds, key=lambda sd: len(sd[0]))]
    seed_img = np.zeros(mask.shape, np.int32)
    for k, (yx, _) in enumerate(seeds, 1):
        seed_img[yx[:, 0].astype(int), yx[:, 1].astype(int)] = k
    _, (iy, ix) = ndi.distance_transform_edt(seed_img == 0, return_indices=True)
    assigned = np.where(mask, seed_img[iy, ix], 0)
    return [(assigned == k, xy) for k, (_, xy) in enumerate(seeds, 1)]


def split_at_turns(labels: np.ndarray, confidence: np.ndarray, metres_per_pixel: float,
                   cfg: TurnConfig | None = None) -> SplitResult:
    """Relabel ``labels`` so that every turn and junction starts a new instance."""
    cfg = cfg or TurnConfig()
    out = np.zeros(labels.shape, np.uint8)
    found: list[tuple[np.ndarray, np.ndarray, int]] = []
    for parent in (int(v) for v in np.unique(labels) if v):
        comps, n = ndi.label(labels == parent, structure=np.ones((3, 3)))
        for c, box in enumerate(ndi.find_objects(comps), 1):
            sub = comps[box] == c
            y0, x0 = box[0].start, box[1].start
            pad = np.pad(sub, 1)
            for mask, xy in _split_component(pad, cfg, metres_per_pixel):
                mask = mask[1:-1, 1:-1]
                if mask.any():
                    found.append((mask, xy + [x0 - 1, y0 - 1] if len(xy) else xy, parent, (y0, x0)))
    result = SplitResult(out)
    placed = []
    for mask, xy, parent, (y0, x0) in found:
        placed.append((int(mask.sum()), mask, xy, parent, y0, x0))
    placed.sort(key=lambda t: -t[0])
    for label, (area, mask, xy, parent, y0, x0) in enumerate(placed[:MAX_LABELS], 1):
        h, w = mask.shape
        view = out[y0:y0 + h, x0:x0 + w]
        view[mask] = label
        length = float(_arc(xy)[-1]) if len(xy) > 1 else 0.0
        sel = confidence[y0:y0 + h, x0:x0 + w][mask]
        result.stretches[label] = Stretch(label, parent, xy, length, area, float(sel.mean()) if sel.size else 0.0)
    return result
