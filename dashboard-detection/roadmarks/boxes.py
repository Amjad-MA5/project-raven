"""Boxes in native orthophoto pixels, label loading and duplicate suppression."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Box:
    """Axis-aligned box in native orthophoto pixels: x = column, y = row (top-left origin)."""
    x0: float
    y0: float
    x1: float
    y1: float
    cls: str
    score: float = 1.0
    polygon: list = field(default_factory=list)   # optional outline [[x, y], …] (e.g. a rotated label)
    id: str = ""
    condition: str | None = None

    @property
    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)

    @property
    def centre(self):
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2

    def world(self, transform):
        """(left, bottom, right, top) in the orthophoto CRS."""
        xa, ya = transform @ (self.x0, self.y0)
        xb, yb = transform @ (self.x1, self.y1)
        return min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb)


def _overlap(a: Box, b: Box) -> float:
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return max(0.0, w) * max(0.0, h)


def iou(a: Box, b: Box) -> float:
    inter = _overlap(a, b)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def suppress(boxes: list[Box], iou_thr: float = 0.5, ios_thr: float = 0.7) -> list[Box]:
    """Greedy per-class NMS that also removes boxes mostly inside a higher-scoring one.

    The intersection-over-smaller test removes fragments of an object cut by a tile edge, which
    plain IoU keeps because the fragment is much smaller than the full box from the next tile.
    """
    kept: list[Box] = []
    for box in sorted(boxes, key=lambda b: (-b.score, -b.area)):
        dup = False
        for k in kept:
            if k.cls != box.cls:
                continue
            inter = _overlap(k, box)
            small = min(k.area, box.area)
            if (inter / (k.area + box.area - inter) if inter else 0) > iou_thr or (small and inter / small > ios_thr):
                dup = True
                break
        if not dup:
            kept.append(box)
    return kept


def _extents(b: dict):
    """Native-pixel corners of an annotator box, rotated clockwise by ``angle`` degrees about its centre."""
    cx, cy = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
    a = math.radians(b.get("angle", 0) or 0)
    c, s = math.cos(a), math.sin(a)
    pts = []
    for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        u, v = dx * b["width"] / 2, dy * b["height"] / 2
        pts.append([cx + c * u - s * v, cy + s * u + c * v])
    return pts


def load_annotator(path, classes=None) -> list[Box]:
    """Boxes from a TIFF-annotator JSON file (``boxes`` with x, y, width, height[, angle, class])."""
    data = json.loads(Path(path).read_text())
    out = []
    for b in data["boxes"]:
        name = b.get("class")
        if not name or (classes and name not in classes):
            continue
        pts = _extents(b)
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        out.append(Box(min(xs), min(ys), max(xs), max(ys), name, 1.0, pts, b.get("id", "")))
    return out


def as_array(boxes: list[Box]) -> np.ndarray:
    return np.array([[b.x0, b.y0, b.x1, b.y1, b.score] for b in boxes], dtype=float).reshape(-1, 5)
