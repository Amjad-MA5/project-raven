"""Read SAM-sized chips from large GeoTIFFs without loading the whole image."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from raven_dashboard.road_tracking.grid import CHIP, CORE, Chip, Coverage


@dataclass
class ChipPixels:
    chip: Chip
    rgb: np.ndarray
    valid: np.ndarray


def chip_for_pixel(x: float, y: float, level: int) -> Chip:
    """Return the fixed-grid chip whose core contains the raster point."""
    step = CORE * int(level)
    return Chip(int(level), math.floor(x / step), math.floor(y / step))


def chips_for_labels(labels, level: int) -> list[Chip]:
    chips = {chip_for_pixel(*label.center_px, level) for label in labels}
    return sorted(chips, key=lambda chip: (chip.j, chip.i, chip.level))


def chips_for_bbox(bbox: tuple[float, float, float, float], level: int,
                   width: int, height: int, coverage=None) -> list[Chip]:
    """Enumerate fixed-grid chips whose cores meet a raster-pixel bbox."""
    x0, y0, x1, y1 = bbox
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
    if x0 >= x1 or y0 >= y1:
        return []
    step = CORE * int(level)
    i0, j0 = math.floor(x0 / step), math.floor(y0 / step)
    i1, j1 = math.ceil(x1 / step), math.ceil(y1 / step)
    chips = [Chip(int(level), i, j) for j in range(j0, j1) for i in range(i0, i1)]
    if coverage is not None:
        chips = [chip for chip in chips if coverage.has_data(*chip.core)]
    return chips


def read_chip(source, chip: Chip) -> ChipPixels:
    """Return an RGB chip and data mask, padding outside-raster pixels with 0."""
    x0, y0, x1, y1 = chip.window
    level = chip.level
    rgb = np.zeros((CHIP, CHIP, 3), dtype=np.uint8)
    valid = np.zeros((CHIP, CHIP), dtype=bool)
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(source.width, x1), min(source.height, y1)
    if cx0 >= cx1 or cy0 >= cy1:
        return ChipPixels(chip, rgb, valid)

    dx0, dy0 = math.ceil((cx0 - x0) / level), math.ceil((cy0 - y0) / level)
    dx1 = min(CHIP, math.ceil((cx1 - x0) / level))
    dy1 = min(CHIP, math.ceil((cy1 - y0) / level))
    out_w, out_h = dx1 - dx0, dy1 - dy0
    batch = source.pixel_window(cy0, cx0, cy1 - cy0, cx1 - cx0,
                                out_shape=(out_h, out_w))
    if batch.array.shape[0] < 3:
        raise ValueError("the orthophoto must have at least three color bands")
    pixels = np.moveaxis(batch.array[:3], 0, -1)
    if pixels.dtype != np.uint8:
        raise TypeError(f"expected 8-bit RGB TIFF data, received {pixels.dtype}")
    mask = np.asarray(batch.mask, dtype=bool)
    pixels[~mask] = 0
    rgb[dy0:dy1, dx0:dx1] = pixels
    valid[dy0:dy1, dx0:dx1] = mask
    return ChipPixels(chip, rgb, valid)


def label_box_in_chip(label, chip: Chip) -> tuple[float, float, float, float]:
    """Convert a rotated label's enclosing box to SAM's chip-pixel xyxy format."""
    x0, y0, _, _ = chip.window
    level = chip.level
    ax0, ay0, ax1, ay1 = label.bbox_xyxy
    return (max(0.0, (ax0 - x0) / level), max(0.0, (ay0 - y0) / level),
            min(float(CHIP), (ax1 - x0) / level), min(float(CHIP), (ay1 - y0) / level))


def labels_in_chip_core(labels, chip: Chip) -> list:
    """Labels centred in this chip's core; used once as positive exemplars."""
    x0, y0, x1, y1 = chip.core
    return [label for label in labels if x0 <= label.center_px[0] < x1 and y0 <= label.center_px[1] < y1]


__all__ = ["CHIP", "CORE", "Chip", "Coverage", "ChipPixels", "chip_for_pixel",
           "chips_for_labels", "chips_for_bbox", "read_chip", "label_box_in_chip",
           "labels_in_chip_core"]

