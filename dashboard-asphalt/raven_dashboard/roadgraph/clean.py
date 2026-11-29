"""From road confidence to a clean semantic road mask.

Order: threshold, fill small holes, close small gaps (seams, vehicles), open away slivers,
drop small components, and never keep road where the raster has no data. All sizes are in
metres. Morphology runs tile by tile with a halo, skipping empty tiles, so a corridor-sized
mask costs roughly its occupied area.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from .raster import read_tif

TILE = 2048
EIGHT = np.ones((3, 3), bool)


def _close(sub: np.ndarray, radius: float) -> np.ndarray:
    """Closing with a disc: dilation then erosion, both from Euclidean distances."""
    pad = int(math.ceil(radius)) + 1
    wide = np.pad(sub, pad)                                  # outside the array is background
    grown = ndi.distance_transform_edt(~wide) <= radius
    if grown.all():
        return np.ones_like(sub)
    return (ndi.distance_transform_edt(grown) > radius)[pad:-pad, pad:-pad]


def _open(sub: np.ndarray, radius: float) -> np.ndarray:
    """Opening with a disc: removes what is narrower than about twice the radius."""
    pad = int(math.ceil(radius)) + 1
    wide = np.pad(sub, pad, mode="edge")                     # a road leaving the frame is not worn away
    if wide.all():
        return sub.copy()
    core = ndi.distance_transform_edt(wide) > radius
    if not core.any():
        return np.zeros_like(sub)
    return (ndi.distance_transform_edt(~core) <= radius)[pad:-pad, pad:-pad] & sub


def _tiled(mask: np.ndarray, operation, halo: int, tile: int = TILE) -> np.ndarray:
    """Apply a local operation tile by tile; exact wherever it only looks ``halo`` pixels away."""
    out = np.zeros_like(mask)
    height, width = mask.shape
    for r in range(0, height, tile):
        for c in range(0, width, tile):
            r0, c0 = max(0, r - halo), max(0, c - halo)
            sub = mask[r0:min(height, r + tile + halo), c0:min(width, c + tile + halo)]
            if not sub.any():
                continue
            done = operation(sub)
            out[r:r + tile, c:c + tile] = done[r - r0:r - r0 + tile, c - c0:c - c0 + tile]
    return out


def occupied_box(mask: np.ndarray, pad: int = 1):
    """Slices around the True pixels (padded), or None for an empty mask."""
    rows, cols = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
    if not len(rows):
        return None
    return (slice(max(0, rows[0] - pad), min(mask.shape[0], rows[-1] + 1 + pad)),
            slice(max(0, cols[0] - pad), min(mask.shape[1], cols[-1] + 1 + pad)))


def fill_small_holes(mask: np.ndarray, max_px: float) -> None:
    """Fill, in place, enclosed background regions smaller than ``max_px`` pixels."""
    box = occupied_box(mask)
    if box is None or max_px <= 0:
        return
    sub = mask[box]
    labels, n = ndi.label(~sub)
    if not n:
        return
    small = np.bincount(labels.ravel(), minlength=n + 1) < max_px
    small[0] = False
    for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
        small[edge] = False                                  # open to the outside: not a hole
    sub |= small[labels]


def drop_small_components(mask: np.ndarray, min_px: float) -> None:
    """Remove, in place, road pieces smaller than ``min_px`` pixels."""
    box = occupied_box(mask)
    if box is None or min_px <= 1:
        return
    sub = mask[box]
    labels, n = ndi.label(sub, structure=EIGHT)
    keep = np.bincount(labels.ravel(), minlength=n + 1) >= min_px
    keep[0] = False
    sub &= keep[labels]


def clean_mask(raw: np.ndarray, resolution: float, *, min_area_m2: float = 50, min_width_m: float = 1.5,
               close_m: float = 1.0, hole_m2: float = 200, valid=None, tile: int = TILE) -> np.ndarray:
    """Clean a boolean road mask; ``resolution`` is metres per pixel.

    ``valid`` is a bool array of the same shape or a function ``(row, col, height, width) -> bool array``.
    """
    mask = np.asarray(raw, bool).copy()
    pixel = resolution * resolution
    fill_small_holes(mask, hole_m2 / pixel)
    for operation, radius in ((_close, close_m / resolution), (_open, min_width_m / 2 / resolution)):
        if radius >= 1:
            halo = 2 * int(math.ceil(radius)) + 2
            mask = _tiled(mask, lambda sub: operation(sub, radius), halo, tile)
    if valid is not None:
        if callable(valid):
            for r in range(0, mask.shape[0], tile):
                for c in range(0, mask.shape[1], tile):
                    sub = mask[r:r + tile, c:c + tile]
                    if sub.any():
                        sub &= valid(r, c, *sub.shape)
        else:
            mask &= np.asarray(valid, bool)
    drop_small_components(mask, min_area_m2 / pixel)         # last, so that trimmed leftovers go too
    return mask


def road_mask(conf_tif, threshold: float = 0.5, min_area_m2: float = 50, min_width_m: float = 1.5,
              close_m: float = 1.0, hole_m2: float = 200, valid=None):
    """``(bool mask, transform)`` from a confidence GeoTIFF (uint8, percent) in a projected CRS."""
    confidence, transform, _ = read_tif(conf_tif)
    resolution = math.hypot(transform.a, transform.d)
    mask = clean_mask(confidence >= round(threshold * 100), resolution, min_area_m2=min_area_m2,
                      min_width_m=min_width_m, close_m=close_m, hole_m2=hole_m2, valid=valid)
    return mask, transform
