"""Provider contract and checks for dashboard object-detection methods.

A method implements ``load() -> str`` and ``detect(images, floor)`` and, once loaded, lists its ``classes``.
``images`` is a list of RGB uint8 tiles with shape ``tile x tile x 3`` at ``gsd`` metres per pixel, with everything
outside the road map black; ``floor`` is the lowest score worth returning, from 0 to 1. ``detect`` returns one
result per image: a :class:`Detections` or an ``(N, 6)`` array ``[x0, y0, x1, y1, score, class index]`` in tile
pixels.

Optional attributes set how the orthophoto is cut for the method: ``gsd``, ``tile`` and ``overlap`` (see
:func:`input_spec`). ``display_name``, ``description`` and ``image_handling`` populate the method menu and help
text.

Register methods in ``register_detectors`` of ``dashboard_detection.__main__``. :func:`check_model` validates a
method on one sample tile before registration.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Protocol, Sequence, runtime_checkable

import numpy as np

FLOOR = 0.25                 # lowest score the dashboard keeps
GSD = 0.05                   # default metres per input pixel
TILE = 640                   # default input side, pixels
OVERLAP = 128                # default overlap of neighbouring tiles, pixels; must exceed the largest object


@dataclass
class Detections:
    """Boxes of one tile: ``boxes`` (N, 4) as x0, y0, x1, y1 in tile pixels, ``scores`` (N,), ``labels`` (N,)
    as indices into the method's ``classes``."""

    boxes: np.ndarray
    scores: np.ndarray
    labels: np.ndarray


DetectionOutput = Detections | np.ndarray


@runtime_checkable
class DetectionModel(Protocol):
    classes: Sequence[str]

    def load(self) -> str: ...
    def detect(self, images: list[np.ndarray], floor: float) -> Sequence[DetectionOutput]: ...


class InputSpec(NamedTuple):
    gsd: float
    tile: int
    overlap: int


def input_spec(model) -> InputSpec:
    """The tiles a method wants: its ``gsd``, ``tile`` and ``overlap`` attributes, or the defaults."""
    spec = InputSpec(float(getattr(model, "gsd", GSD)), int(getattr(model, "tile", TILE)),
                     int(getattr(model, "overlap", OVERLAP)))
    if not (np.isfinite(spec.gsd) and spec.gsd > 0):
        raise ValueError("gsd must be a positive number of metres per pixel")
    if spec.tile <= 0 or not 0 <= spec.overlap < spec.tile:
        raise ValueError("tile must be positive and overlap in [0, tile)")
    return spec


def normalize_result(result: DetectionOutput, classes: int, side: int) -> np.ndarray:
    """Validate one tile's result; returns ``(N, 6)`` with boxes clipped to the tile and empty boxes removed."""
    if isinstance(result, Detections):
        boxes = np.asarray(result.boxes, float).reshape(-1, 4)
        scores, labels = np.asarray(result.scores, float).ravel(), np.asarray(result.labels, float).ravel()
        if not len(boxes) == len(scores) == len(labels):
            raise ValueError("boxes, scores and labels must have the same length")
        rows = np.column_stack([boxes, scores, labels])
    else:
        rows = np.array(result, float)
        if rows.size == 0:
            rows = rows.reshape(0, 6)
        if rows.ndim != 2 or rows.shape[1] != 6:
            raise ValueError(f"detections must have shape (N, 6), got {rows.shape}")
    if not np.isfinite(rows).all():
        raise ValueError("detections must be finite numbers")
    if ((rows[:, 4] < 0) | (rows[:, 4] > 1)).any():
        raise ValueError("scores must be from 0 to 1")
    if ((rows[:, 5] != np.round(rows[:, 5])) | (rows[:, 5] < 0) | (rows[:, 5] >= classes)).any():
        raise ValueError(f"class indices must be whole numbers from 0 to {classes - 1}")
    if ((rows[:, 2] < rows[:, 0]) | (rows[:, 3] < rows[:, 1])).any():
        raise ValueError("boxes must be x0, y0, x1, y1 with x0 <= x1 and y0 <= y1")
    rows[:, :4] = rows[:, :4].clip(0, side)
    return rows[(rows[:, 2] > rows[:, 0]) & (rows[:, 3] > rows[:, 1])]


def detect_checked(model, images: list[np.ndarray], floor: float) -> list[np.ndarray]:
    """``model.detect`` with its output validated: one ``(N, 6)`` array per image, scores at or above ``floor``."""
    results = list(model.detect(images, floor))
    if len(results) != len(images):
        raise ValueError(f"detect returned {len(results)} results for {len(images)} images")
    checked = [normalize_result(result, len(model.classes), image.shape[0]) for result, image in zip(results, images)]
    return [rows[rows[:, 4] >= floor] for rows in checked]


def check_model(model, image: np.ndarray | None = None, floor: float = FLOOR) -> np.ndarray:
    """Load ``model``, run it on one tile and validate the output contract; returns the tile's ``(N, 6)`` result."""
    if not (callable(getattr(model, "load", None)) and callable(getattr(model, "detect", None))):
        raise TypeError("a detection model needs load(), detect(images, floor) and classes")
    spec = input_spec(model)
    model.load()
    if not list(getattr(model, "classes", [])):
        raise ValueError("a detection model must list its classes once loaded")
    if image is None:
        image = np.zeros((spec.tile, spec.tile, 3), np.uint8)
    return detect_checked(model, [image], floor)[0]
