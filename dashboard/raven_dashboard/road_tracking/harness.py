"""Model-agnostic harness: plug any road segmenter (SAM 3, a VLM, a stand-in) into the dashboard.

A road model is anything with ``load() -> str`` and ``segment(rgb, floor) -> RoadSegmentation``
(``rgb``: 1008 x 1008 x 3 uint8; ``floor``: lowest score worth keeping, 0..1). The analyzer then
does the rest for every model alike: crop to the chip core, split instances at turns and junctions
(``turns.py``), give each a stable global track id across chips (``tracker.py``), and expose them.

Two ways to add a model:

* a pixel model (returns masks): implement ``segment`` yourself and return ``RoadSegmentation``;
* a polygon model (VLMs that answer with outlines): subclass :class:`PolygonRoadModel` and
  implement ``propose(rgb, floor)`` returning ``[(points, score), ...]`` with points as
  ``[(x, y), ...]`` in chip pixels and score in 0..1.
* a geo-aware model (it needs the chip's position, e.g. SegFly + 3D, which samples flight heights):
  implement ``segment_window(source, chip, rgb, valid, floor)``; the analyzer calls it instead of
  ``segment``. It may return extra per-pixel uint8 maps in ``RoadSegmentation.layers`` and offer
  running totals through ``summary(level)``.

Pass models to ``Analyzer(..., segmenters={"name": model})``; give a model a ``display_name``
attribute to control its label in the page. :func:`check_model` runs a model on one image and
validates its output, so a new adapter can be tried before it goes into the server.
"""
from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

import numpy as np
from PIL import Image, ImageDraw

from .detector import RoadSegmentation, _segmentation

MAX_INSTANCES = 255


@runtime_checkable
class RoadModel(Protocol):
    def load(self) -> str: ...
    def segment(self, rgb: np.ndarray, floor: float) -> RoadSegmentation: ...


def rasterize_polygons(shape: tuple[int, int], proposals: Sequence[tuple[Sequence[Sequence[float]], float]],
                       floor: float = 0.0) -> RoadSegmentation:
    """Turn ``[(polygon, score 0..1), ...]`` into a confidence image and an instance-label image."""
    confidence = np.zeros(shape, np.uint8)
    instances = np.zeros(shape, np.uint8)
    for label, (polygon, score) in enumerate(list(proposals)[:MAX_INSTANCES], 1):
        try:
            points = [(max(0, min(shape[1] - 1, round(float(x)))), max(0, min(shape[0] - 1, round(float(y)))))
                      for x, y in list(polygon)[:300]]
            value = max(1, min(100, round(float(score) * 100)))
        except (TypeError, ValueError):
            continue
        if len(points) < 3 or value < floor * 100:
            continue
        canvas = Image.new("1", (shape[1], shape[0]))
        ImageDraw.Draw(canvas).polygon(points, fill=1)
        selected = np.asarray(canvas, bool)
        better = selected & (value > confidence)
        confidence[better] = value
        instances[better] = label
    return _segmentation(confidence, instances)


class PolygonRoadModel:
    """Base class for models that return road outlines instead of masks."""
    display_name: str | None = None

    def load(self) -> str:
        return self.display_name or type(self).__name__

    def propose(self, rgb: np.ndarray, floor: float):
        raise NotImplementedError

    def segment(self, rgb: np.ndarray, floor: float) -> RoadSegmentation:
        return rasterize_polygons(rgb.shape[:2], self.propose(rgb, floor), floor)


def check_model(model, rgb: np.ndarray | None = None, floor: float = 0.3) -> RoadSegmentation:
    """Load ``model``, run it on one image and validate the output contract; returns the result."""
    if rgb is None:
        rgb = np.zeros((1008, 1008, 3), np.uint8)
    if not isinstance(model, RoadModel):
        raise TypeError("a road model needs load() and segment(rgb, floor)")
    model.load()
    result = model.segment(rgb, floor)
    if isinstance(result, RoadSegmentation):
        confidence, instances = result.confidence, result.instances
    else:                                                       # confidence-only stand-ins are accepted by the analyzer
        confidence = np.asarray(result)
        instances = (confidence > 0).astype(np.uint8)
    if confidence.shape != rgb.shape[:2] or instances.shape != rgb.shape[:2]:
        raise ValueError(f"output must be {rgb.shape[:2]}, got {confidence.shape} / {instances.shape}")
    if confidence.dtype != np.uint8 or instances.dtype != np.uint8:
        raise ValueError("confidence and instances must be uint8")
    if (confidence.max(initial=0) > 100):
        raise ValueError("confidence is a percentage, 0..100")
    return RoadSegmentation(confidence, instances) if not isinstance(result, RoadSegmentation) else result
