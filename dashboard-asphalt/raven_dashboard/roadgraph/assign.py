"""Which stretch every road pixel belongs to, what each stretch measures, and its outline.

A road pixel goes to the stretch with the nearest skeleton pixel in the same connected
component, so dropped stubs and junction areas are shared out among the kept stretches.
All quantities are measured on the segmented mask; they are not surveyed quantities.
"""
from __future__ import annotations

import numpy as np
from affine import Affine
from rasterio import features
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.measure import approximate_polygon

CHUNK = 2_000_000


def assign_labels(graph, stretches) -> np.ndarray:
    """int32 stretch ids over the frame (0 = no road)."""
    labels = np.zeros(graph.labels.shape, np.int32)
    by_component: dict[int, list] = {}
    for stretch in stretches:
        by_component.setdefault(stretch.component, []).append(stretch)
    for component, members in by_component.items():
        box = graph.boxes[component]
        seeded = [s for s in members if len(s.seeds)]
        if not seeded:
            continue
        seeds = np.vstack([s.seeds for s in seeded])
        owner = np.concatenate([np.full(len(s.seeds), s.id, np.int32) for s in seeded])
        tree = cKDTree(seeds)
        view, own = labels[box], graph.labels[box]
        for r in range(0, view.shape[0], 1024):
            rows, cols = np.nonzero(own[r:r + 1024] == component)
            rows = rows + r
            for at in range(0, len(rows), CHUNK):
                y, x = rows[at:at + CHUNK], cols[at:at + CHUNK]
                centres = np.stack([x + box[1].start + 0.5, y + box[0].start + 0.5], axis=1)
                view[y, x] = owner[tree.query(centres, workers=-1)[1]]
    return labels


def quantify(stretches, labels: np.ndarray, resolution: float, confidence: np.ndarray | None = None,
             bridged: np.ndarray | None = None) -> None:
    """Fill in pixel count, area, mean score and the bridged share of every stretch."""
    n = len(stretches) + 1
    count, inside, total = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n)
    for r in range(0, len(labels), 1024):
        band = labels[r:r + 1024]
        road = band > 0
        if not road.any():
            continue
        ids = band[road]
        count += np.bincount(ids, minlength=n)
        gap = bridged[r:r + 1024][road] if bridged is not None else np.zeros(len(ids), bool)
        inside += np.bincount(ids[gap], minlength=n)
        if confidence is not None:
            total += np.bincount(ids[~gap], weights=confidence[r:r + 1024][road][~gap], minlength=n)
    pixel = resolution * resolution
    for s in stretches:
        s.pixel_count = int(count[s.id])
        observed = int(count[s.id] - inside[s.id])
        s.area_m2 = observed * pixel
        s.bridged_area_m2 = int(inside[s.id]) * pixel
        s.score = float(total[s.id] / observed) / 100 if observed and confidence is not None else 0.0
        if bridged is not None and len(s.path) > 1:
            s.bridged_length_m = _length_inside(s.path, bridged) * resolution


def _length_inside(path: np.ndarray, mask: np.ndarray, step: float = 0.5) -> float:
    """Length (pixels) of a polyline that runs over True pixels of ``mask``."""
    total = 0.0
    for a, b in zip(path[:-1], path[1:]):
        length = float(np.hypot(*(b - a)))
        if length == 0:
            continue
        n = max(1, int(np.ceil(length / step)))
        points = a + (b - a) * ((np.arange(n) + 0.5) / n)[:, None]
        cols = np.clip(points[:, 0].astype(int), 0, mask.shape[1] - 1)
        rows = np.clip(points[:, 1].astype(int), 0, mask.shape[0] - 1)
        total += length * float(mask[rows, cols].mean())
    return total


def outlines(labels: np.ndarray, transform: Affine, count: int) -> dict[int, list]:
    """``{id: [polygon, ...]}`` in map coordinates; a polygon is ``[ring, hole, ...]``, simplified to one pixel."""
    tolerance = abs(transform.a)
    out = {}
    for stretch_id, box in enumerate(ndi.find_objects(labels, max_label=count), 1):
        if box is None:
            continue
        mine = (labels[box] == stretch_id).astype(np.uint8)
        local = Affine.translation(*(transform @ (box[1].start, box[0].start))) @ \
            Affine(transform.a, transform.b, 0, transform.d, transform.e, 0)
        polygons = []
        for shape, _ in features.shapes(mine, mask=mine.astype(bool), connectivity=4, transform=local):
            rings = []
            for ring in shape["coordinates"]:
                ring = np.asarray(ring, float)
                thin = approximate_polygon(ring - ring[0], tolerance) + ring[0]
                rings.append((thin if len(thin) >= 4 else ring).round(3).tolist())
            polygons.append(rings)
        out[stretch_id] = polygons
    return out
