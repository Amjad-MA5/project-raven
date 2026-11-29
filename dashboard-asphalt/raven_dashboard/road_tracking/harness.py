"""Provider contract and adapters for dashboard road-segmentation methods.

A method implements ``load() -> str`` and ``segment(rgb, floor)``. Inputs are RGB uint8 chips
with shape 1008 x 1008 x 3, and ``floor`` is a score threshold from 0 to 1. Return either a
``RoadSegmentation`` or a uint8 confidence image. The analyzer validates shapes and caches the
same fixed-scale chips and semantic masks for every provider.

For a pixel method, implement ``segment`` and return ``RoadSegmentation``. For a polygon method,
subclass :class:`PolygonRoadModel` and implement ``propose(rgb, floor)`` returning
``[(points, score), ...]`` with points in chip-pixel coordinates and score in 0..1.

Register methods with ``Analyzer(..., segmenters={"name": method})`` and the built-in
``register_segmenters`` function in ``raven_dashboard.__main__``. Optional ``display_name``,
``description``, and ``image_handling`` attributes populate the method menu and help text.
:func:`check_model` validates a method on one sample chip before dashboard registration.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

import numpy as np
from PIL import Image, ImageDraw

MAX_INSTANCES = 255


@dataclass
class RoadSegmentation:
    """Common semantic-mask output, with optional instance labels and occlusions."""

    confidence: np.ndarray
    instances: np.ndarray
    occlusions: np.ndarray | None = None
    markings: str | None = None


def _segmentation(confidence: np.ndarray, instances: np.ndarray | None = None,
                  occlusions: np.ndarray | None = None) -> RoadSegmentation:
    confidence = np.asarray(confidence, dtype=np.uint8)
    if instances is None:
        instances = (confidence > 0).astype(np.uint8)
    if occlusions is not None:
        occlusions = np.asarray(occlusions, dtype=bool)
    return RoadSegmentation(confidence, np.asarray(instances, dtype=np.uint8), occlusions)


RoadOutput = RoadSegmentation | np.ndarray


@runtime_checkable
class RoadModel(Protocol):
    def load(self) -> str: ...
    def segment(self, rgb: np.ndarray, floor: float) -> RoadOutput: ...


def normalize_result(result, shape: tuple[int, int]) -> RoadSegmentation:
    """Validate the shared result contract; also adapt confidence-only array methods."""
    if isinstance(result, RoadSegmentation):
        confidence = np.asarray(result.confidence)
        instances = np.asarray(result.instances)
        occlusions = None if result.occlusions is None else np.asarray(result.occlusions, dtype=bool)
    else:
        confidence = np.asarray(result)
        instances = (confidence > 0).astype(np.uint8)
        occlusions = None
    if confidence.shape != shape or confidence.dtype != np.uint8:
        raise ValueError(f"confidence must be uint8 with shape {shape}, got {confidence.dtype} {confidence.shape}")
    if confidence.max(initial=0) > 100:
        raise ValueError("confidence values must be percentages from 0 to 100")
    if instances.shape != shape or instances.dtype != np.uint8:
        raise ValueError(f"instances must be uint8 with shape {shape}, got {instances.dtype} {instances.shape}")
    if occlusions is not None and occlusions.shape != shape:
        raise ValueError(f"occlusions must have shape {shape}, got {occlusions.shape}")
    return RoadSegmentation(confidence, instances, occlusions,
                            result.markings if isinstance(result, RoadSegmentation) else None)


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
    return normalize_result(model.segment(rgb, floor), rgb.shape[:2])
