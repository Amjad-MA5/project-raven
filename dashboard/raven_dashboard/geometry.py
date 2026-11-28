"""Turn model masks into small polygons in raster pixel coordinates."""
from __future__ import annotations

import numpy as np
from rasterio.features import shapes
from affine import Affine


def simplify(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Douglas-Peucker simplification of an open polyline ``(N, 2)``."""
    if len(points) < 3:
        return points
    keep = np.zeros(len(points), dtype=bool)
    keep[[0, -1]] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        start, chord = points[a], points[b] - points[a]
        rel = points[a + 1:b] - start
        length = float(np.hypot(*chord))
        if length == 0:
            dist = np.hypot(rel[:, 0], rel[:, 1])
        else:
            dist = np.abs(chord[0] * rel[:, 1] - chord[1] * rel[:, 0]) / length
        k = int(np.argmax(dist))
        if dist[k] > tolerance:
            mid = a + 1 + k
            keep[mid] = True
            stack += [(a, mid), (mid, b)]
    return points[keep]


def mask_rings(mask: np.ndarray, tolerance: float = 1.2, min_pixels: int = 6) -> list[np.ndarray]:
    """Outer rings ``(N, 2)`` as (x, y) mask pixels, largest first. Holes and specks are dropped."""
    mask = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(mask)
    if len(xs) < min_pixels:
        return []
    x0, y0 = int(xs.min()), int(ys.min())
    crop = mask[y0:int(ys.max()) + 1, x0:int(xs.max()) + 1].astype(np.uint8)
    found = []
    for geometry, _ in shapes(crop, mask=crop.astype(bool), connectivity=8, transform=Affine.translation(x0, y0)):
        ring = np.asarray(geometry["coordinates"][0], dtype=float)
        x, y = ring[:, 0], ring[:, 1]
        area = abs(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1])) / 2
        if area < min_pixels:
            continue
        # A closed ring is simplified as two halves, so its end point cannot collapse it.
        half = len(ring) // 2
        slim = np.vstack((simplify(ring[:half + 1], tolerance)[:-1], simplify(ring[half:], tolerance)[:-1]))
        if len(slim) >= 3:
            found.append((area, slim))
    found.sort(key=lambda item: -item[0])
    return [ring for _, ring in found]
