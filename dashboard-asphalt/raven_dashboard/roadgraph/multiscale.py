"""Combine detail levels: a coarse pass says where roads are, a fine pass says where their edges are.

The coarse mosaic gives a high-recall candidate area; fine chips run only where their core
meets that area plus a buffer. A pixel is road when the fine confidence reaches ``t_fine``
*and* the coarse confidence reaches ``t_coarse_low``, so fine detections without any coarse
support are vetoed. That "pixel" veto also cuts real road the coarse level cannot see (a lane
in shadow); the "component" veto instead keeps or drops each connected fine piece as a whole,
and "none" trusts the fine level wherever it ran. There are no labels: the figures here are agreement between
levels, not accuracy.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .clean import EIGHT, clean_mask
from .raster import Frame

BLOCK = 1024
VETOES = ("pixel", "component", "none")


def candidate_area(coarse: np.ndarray, resolution: float, *, t_coarse_low: float = 0.25,
                   buffer_m: float = 30.0, min_area_m2: float = 50) -> np.ndarray:
    """Coarse-frame bool array: the high-recall road candidates, grown by ``buffer_m``."""
    candidates = clean_mask(coarse >= round(t_coarse_low * 100), resolution, min_area_m2=min_area_m2,
                            min_width_m=0, close_m=1.0, hole_m2=0)
    if not candidates.any() or buffer_m <= 0:
        return candidates
    return ndi.distance_transform_edt(~candidates) <= buffer_m / resolution


def chip_selector(area: np.ndarray, frame: Frame):
    """``select(chip)``: whether a chip's core meets the candidate area."""
    def select(chip) -> bool:
        x0, y0, x1, y1 = chip.core
        level = frame.level
        c0, c1 = max(0, (x0 - frame.x0) // level), min(frame.width, -(-(x1 - frame.x0) // level))
        r0, r1 = max(0, (y0 - frame.y0) // level), min(frame.height, -(-(y1 - frame.y0) // level))
        return c0 < c1 and r0 < r1 and bool(area[r0:r1, c0:c1].any())
    return select


def _ratio(coarse: Frame, fine: Frame) -> float:
    if (coarse.x0, coarse.y0) != (fine.x0, fine.y0):
        raise ValueError("the frames of the levels must share their origin")
    return coarse.level / fine.level


def sample(coarse: np.ndarray, ratio: float, rows: slice, cols: slice) -> np.ndarray:
    """Bilinear values of a coarse array at the pixel centres of a fine-frame window."""
    def axis(window: slice, size: int):
        at = np.clip((np.arange(window.start, window.stop) + 0.5) / ratio - 0.5, 0, size - 1)
        low = np.floor(at).astype(int)
        return low, np.minimum(low + 1, size - 1), (at - low).astype(np.float32)

    r0, r1, wr = axis(rows, coarse.shape[0])
    c0, c1, wc = axis(cols, coarse.shape[1])
    top, bottom = coarse[r0].astype(np.float32), coarse[r1].astype(np.float32)
    rows_mixed = top + (bottom - top) * wr[:, None]
    return rows_mixed[:, c0] + (rows_mixed[:, c1] - rows_mixed[:, c0]) * wc


def _blocks(shape):
    for r in range(0, shape[0], BLOCK):
        for c in range(0, shape[1], BLOCK):
            yield slice(r, min(shape[0], r + BLOCK)), slice(c, min(shape[1], c + BLOCK))


def fuse(fine: np.ndarray, fine_frame: Frame, coarse: np.ndarray, coarse_frame: Frame, *,
         t_fine: float = 0.5, t_coarse_low: float = 0.25, veto: str = "pixel",
         min_support: float = 0.25) -> tuple[np.ndarray, dict]:
    """The road pixels left after the veto (bool, fine frame) and how well the two levels agree.

    ``min_support`` is the share of a fine piece that needs coarse support to survive the
    "component" veto.
    """
    if veto not in VETOES:
        raise ValueError(f"veto must be one of {', '.join(VETOES)}")
    ratio = _ratio(coarse_frame, fine_frame)
    out = np.zeros(fine.shape, bool)
    fine_road = supported = coarse_road = confirmed = 0
    for rows, cols in _blocks(fine.shape):
        values = fine[rows, cols]
        coarse_rows = slice(int(rows.start / ratio), int(np.ceil(rows.stop / ratio)) + 1)
        coarse_cols = slice(int(cols.start / ratio), int(np.ceil(cols.stop / ratio)) + 1)
        road = values >= round(t_fine * 100)
        if not road.any() and not (coarse[coarse_rows, coarse_cols] >= round(t_fine * 100)).any():
            continue
        support = sample(coarse, ratio, rows, cols)
        keep = road & (support >= t_coarse_low * 100)
        out[rows, cols] = keep
        strong = support >= t_fine * 100
        fine_road += int(road.sum())
        supported += int(keep.sum())
        coarse_road += int(strong.sum())
        confirmed += int((strong & road).sum())
    if veto != "pixel":
        road = fine >= round(t_fine * 100)
        if veto == "component":
            labels, n = ndi.label(road, structure=EIGHT, output=np.int32)
            size = np.bincount(labels[road], minlength=n + 1)
            backed = np.bincount(labels[out], minlength=n + 1)
            keep = backed >= min_support * np.maximum(size, 1)
            keep[0] = False
            road[road] = keep[labels[road]]
        out = road
    return out, {"veto": veto, "kept_pixels": int(out.sum()), "fine_road_pixels": fine_road, "fine_with_coarse_support": _share(supported, fine_road),
                 "coarse_road_pixels": coarse_road, "coarse_confirmed_by_fine": _share(confirmed, coarse_road)}


def _share(part: int, whole: int):
    return round(part / whole, 4) if whole else None


def agreement(levels: list, fine_frame: Frame, threshold: float = 0.5) -> np.ndarray:
    """Per fine pixel, the number of levels with confidence above ``threshold``.

    ``levels`` is ``[(confidence array, frame), ...]``; a level that did not run somewhere counts zero there.
    """
    out = np.zeros(fine_frame.shape, np.uint8)
    for confidence, frame in levels:
        ratio = _ratio(frame, fine_frame)
        for rows, cols in _blocks(out.shape):
            if frame.level == fine_frame.level:
                out[rows, cols] += confidence[rows, cols] > round(threshold * 100)
                continue
            near = confidence[int(rows.start / ratio):int(np.ceil(rows.stop / ratio)) + 1,
                              int(cols.start / ratio):int(np.ceil(cols.stop / ratio)) + 1]
            if near.any():
                out[rows, cols] += sample(confidence, ratio, rows, cols) > threshold * 100
    return out


def single_level_components(mask: np.ndarray, other: np.ndarray, frame: Frame, transform, resolution: float,
                            limit: int = 200) -> dict:
    """Road pieces of ``mask`` that ``other`` (same grid) does not touch at all, largest first."""
    labels, n = ndi.label(mask, structure=EIGHT, output=np.int32)
    if not n:
        return {"count": 0, "components": []}
    size = np.bincount(labels.ravel(), minlength=n + 1)
    met = np.bincount(labels[other & mask], minlength=n + 1)
    alone = [k for k in range(1, n + 1) if not met[k]]
    alone.sort(key=lambda k: (-size[k], k))
    boxes = ndi.find_objects(labels)
    listed = []
    for k in alone[:limit]:
        rows, cols = np.nonzero(labels[boxes[k - 1]] == k)
        E, north = transform @ (cols.mean() + boxes[k - 1][1].start + 0.5, rows.mean() + boxes[k - 1][0].start + 0.5)
        listed.append({"E": round(E, 1), "N": round(north, 1), "area_m2": round(float(size[k]) * resolution ** 2, 1)})
    return {"count": len(alone), "components": listed}
