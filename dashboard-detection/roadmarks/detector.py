"""Detector plugin interface and the tiled scan over an orthophoto.

Any object with ``classes`` and ``predict(images) -> list[(N, 6) arrays]`` can be scanned. Each row is
``x0, y0, x1, y1, score, class_index`` in the tile's output pixels. Images are RGB uint8 (H, W, 3).
"""
from __future__ import annotations

from typing import Callable, Iterable, Protocol

import numpy as np

from .boxes import Box, suppress
from .geo import OrthoTiler, Tile


class Detector(Protocol):
    classes: list[str]

    def predict(self, images: list[np.ndarray]) -> list[np.ndarray]: ...


def disable_ultralytics_telemetry():
    """Ultralytics sends anonymous usage events by default; this project keeps everything local."""
    from ultralytics import settings
    if settings.get("sync", False):
        settings.update({"sync": False})


class YoloDetector:
    """Ultralytics YOLO backend (any YOLOv8/11 detection weights)."""

    def __init__(self, weights, conf: float = 0.25, iou: float = 0.5, device=None, imgsz: int = 640):
        disable_ultralytics_telemetry()
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.conf, self.iou, self.device, self.imgsz = conf, iou, device, imgsz
        self.classes = [self.model.names[i] for i in sorted(self.model.names)]

    def predict(self, images):
        # Ultralytics treats numpy input as BGR (OpenCV order), so flip RGB -> BGR.
        results = self.model.predict([im[..., ::-1] for im in images], conf=self.conf, iou=self.iou,
                                     imgsz=self.imgsz, device=self.device, verbose=False)
        out = []
        for r in results:
            b = r.boxes
            out.append(np.column_stack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()])
                       if len(b) else np.zeros((0, 6)))
        return out


def _cut_by_edge(t: Tile, box, width: int, height: int, edge_px: float) -> bool:
    """True if the box touches a tile edge that lies inside the raster (the object continues there).

    Tiles overlap by more than the largest object, so the neighbouring tile sees it whole.
    """
    x0, y0, x1, y1 = box
    return ((x0 <= edge_px and t.col > 0) or (y0 <= edge_px and t.row > 0)
            or (x1 >= t.out - edge_px and t.col + t.size < width)
            or (y1 >= t.out - edge_px and t.row + t.size < height))


def scan(tiler: OrthoTiler, detector: Detector, tiles: Iterable[Tile] | None = None, batch: int = 16,
         iou_thr: float = 0.5, ios_thr: float = 0.7, edge_px: float = 2.0,
         progress: Callable[[int, int], None] | None = None) -> list[Box]:
    """Run ``detector`` over ROI tiles; return de-duplicated boxes in native orthophoto pixels.

    Boxes touching an inner tile edge are dropped (``edge_px`` tolerance); the overlap between tiles
    must exceed the largest object for this to be lossless.
    """
    tiles = list(tiler.tiles() if tiles is None else tiles)
    found: list[Box] = []
    conditions = getattr(detector, "class_conditions", None)
    for start in range(0, len(tiles), batch):
        chunk = tiles[start:start + batch]
        images = [tiler.read(t)[0] for t in chunk]
        for t, rows in zip(chunk, detector.predict(images)):
            for x0, y0, x1, y1, score, k in np.asarray(rows).reshape(-1, 6):
                if _cut_by_edge(t, (x0, y0, x1, y1), tiler.src.width, tiler.src.height, edge_px):
                    continue
                (a, c), (b, d) = t.to_native([x0, x1], [y0, y1])
                box = Box(float(a), float(b), float(c), float(d), detector.classes[int(k)], float(score),
                          condition=conditions[int(k)] if conditions is not None else None)
                cx, cy = tiler.transform @ box.centre
                if tiler.roi.contains(cx, cy):
                    found.append(box)
        if progress:
            progress(min(start + batch, len(tiles)), len(tiles))
    return suppress(found, iou_thr, ios_thr)
