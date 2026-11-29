"""Scene-level scoring: detections vs labels in native pixels, inside a region (e.g. the test tiles)."""
from __future__ import annotations

import numpy as np

from .boxes import Box, iou


def match(preds: list[Box], truth: list[Box], iou_thr: float = 0.3):
    """Greedy one-to-one matching by score. Returns (is_true_positive per prediction in score order, n_truth)."""
    order = sorted(preds, key=lambda b: -b.score)
    used, tp = set(), []
    for p in order:
        best, j = 0.0, None
        for i, t in enumerate(truth):
            if i in used or t.cls != p.cls:
                continue
            v = iou(p, t)
            if v > best:
                best, j = v, i
        if j is not None and best >= iou_thr:
            used.add(j)
            tp.append(True)
        else:
            tp.append(False)
    return order, np.array(tp, dtype=bool), len(truth)


def average_precision(tp: np.ndarray, n_truth: int) -> float:
    if n_truth == 0 or not len(tp):
        return float("nan") if n_truth == 0 else 0.0
    ctp = np.cumsum(tp)
    recall = ctp / n_truth
    precision = ctp / np.arange(1, len(tp) + 1)
    # All-point interpolation (VOC 2010+ / COCO style).
    mrec = np.concatenate([[0], recall, [1]])
    mpre = np.concatenate([[1], precision, [0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def score(preds: list[Box], truth: list[Box], iou_thr: float = 0.3, thresholds=(0.1, 0.25, 0.4, 0.5, 0.6, 0.75)):
    order, tp, n = match(preds, truth, iou_thr)
    scores = np.array([p.score for p in order])
    table = []
    for c in thresholds:
        sel = scores >= c
        k, ok = int(sel.sum()), int(tp[sel].sum())
        prec = ok / k if k else float("nan")
        rec = ok / n if n else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if k and n and (prec + rec) else 0.0
        table.append({"conf": c, "predicted": k, "true_pos": ok, "false_pos": k - ok, "missed": n - ok,
                      "precision": prec, "recall": rec, "f1": f1})
    return {"iou": iou_thr, "truth": n, "predictions": len(order), "ap": average_precision(tp, n), "by_conf": table}


def inside(box: Box, regions) -> bool:
    """True if the box centre lies in any (col, row, size) native-pixel square."""
    cx, cy = box.centre
    return any(c <= cx < c + s and r <= cy < r + s for c, r, s in regions)
