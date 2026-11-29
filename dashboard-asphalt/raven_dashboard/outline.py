"""The road region between cuts, followed chip by chip so that it can be any length and shape.

The road mask is a sparse grid of square chips. All coordinates here are mask
pixels (x = column, y = row); chip ``(i, j)`` holds the pixels from
``(i * size, j * size)``. The chips are never assembled into one image: the
region grows from the clicked pixel into neighbouring chips, and its outline is
traced one chip at a time and joined up, so memory and time grow with the road
found, not with the box around it.
"""
from __future__ import annotations

import numpy as np
from affine import Affine

EIGHT = np.ones((3, 3), dtype=bool)
NEIGHBOURS = tuple((di, dj) for dj in (-1, 0, 1) for di in (-1, 0, 1) if di or dj)


def _strip(array: np.ndarray, di: int, dj: int) -> np.ndarray:
    """The pixels of a chip facing the neighbour at ``(di, dj)``: an edge, or one corner pixel."""
    columns = {-1: slice(0, 1), 0: slice(None), 1: slice(-1, None)}
    return array[columns[dj], columns[di]].ravel()


class Region:
    """The connected road holding ``pixel`` once every cut has severed the road.

    ``load(i, j)`` gives a chip's boolean road mask, or None if it has no road;
    ``unknown(i, j)`` says a chip without a mask may still hold road (it was
    never segmented). ``missing`` lists such chips that the region, a cut or the
    clicked pixel runs into: while there are any, the region is incomplete.
    """

    def __init__(self, load, unknown, cuts, pixel, size: int):
        self.load, self.unknown, self.size = load, unknown, size
        self.cuts = [np.asarray(cut, float) for cut in cuts]
        self.missing: set = set()
        self.chosen: dict = {}                      # chip -> labels of its road components in the region
        self._edges: dict = {}                      # chip -> the labels along each side and corner, or None
        for cut in self.cuts:
            self._check_cut(cut)
        self._grow(pixel)

    def _cut_mask(self, key, cuts) -> np.ndarray | None:
        from rasterio.features import rasterize

        x0, y0 = key[0] * self.size, key[1] * self.size
        near = [cut for cut in cuts
                if (cut.max(0) >= (x0 - 1, y0 - 1)).all() and (cut.min(0) <= (x0 + self.size + 1, y0 + self.size + 1)).all()]
        if not near:
            return None
        shapes = [({"type": "LineString", "coordinates": cut.tolist()}, 1) for cut in near]
        return rasterize(shapes, out_shape=(self.size, self.size), transform=Affine.translation(x0, y0),
                         fill=0, all_touched=True, dtype="uint8").astype(bool)

    def _check_cut(self, cut: np.ndarray):
        """A cut must cross the road: end off the asphalt on both sides and pass over it in between."""
        for x, y in (cut[0], cut[-1]):
            key = int(x // self.size), int(y // self.size)
            road = self.load(*key)
            if road is not None and road[int(y) - key[1] * self.size, int(x) - key[0] * self.size]:
                raise ValueError("start and end each cut outside the asphalt, so that it crosses the whole road")
        low, high = (cut.min(0) // self.size).astype(int), (cut.max(0) // self.size).astype(int)
        crosses, unseen = False, set()
        for j in range(low[1], high[1] + 1):
            for i in range(low[0], high[0] + 1):
                line = self._cut_mask((i, j), [cut])
                if line is None or not line.any():
                    continue
                road = self.load(i, j)
                if road is not None:
                    crosses |= bool((road & line).any())
                elif self.unknown(i, j):
                    unseen.add((i, j))
        if not crosses and not unseen:
            raise ValueError("a cut missed the asphalt mask; redraw it across the road")
        self.missing |= unseen

    def _labels(self, key) -> np.ndarray | None:
        """The road components of a chip after cutting."""
        from scipy import ndimage as ndi

        road = self.load(*key)
        if road is None:
            return None
        line = self._cut_mask(key, self.cuts)
        return ndi.label(road if line is None else road & ~line, structure=EIGHT)[0]

    def _chip_edges(self, key, labels=None):
        if key not in self._edges:
            labels = self._labels(key) if labels is None else labels
            self._edges[key] = None if labels is None else {
                step: _strip(labels, *step).copy() for step in NEIGHBOURS}
        return self._edges[key]

    def _grow(self, pixel):
        col, row = int(pixel[0]), int(pixel[1])
        start = col // self.size, row // self.size
        labels = self._labels(start)
        if labels is None and self.unknown(*start):
            self.missing.add(start)
            return
        first = 0 if labels is None else int(labels[row - start[1] * self.size, col - start[0] * self.size])
        if not first:
            raise ValueError("click inside the asphalt mask on the side you want to measure")
        self._chip_edges(start, labels)
        self.chosen[start] = {first}
        queue = [(start, first)]
        while queue:
            key, label = queue.pop()
            for di, dj in NEIGHBOURS:
                touching = self._edges[key][di, dj] == label
                if not touching.any():
                    continue
                other = key[0] + di, key[1] + dj
                edges = self._chip_edges(other)
                if edges is None:
                    if self.unknown(*other):
                        self.missing.add(other)
                    continue
                if touching.size > 1:                       # road pixels also meet diagonally
                    touching = np.convolve(touching, (1, 1, 1), mode="same") > 0
                for found in np.unique(edges[-di, -dj][touching]):
                    chosen = self.chosen.setdefault(other, set())
                    if found and int(found) not in chosen:
                        chosen.add(int(found))
                        queue.append((other, int(found)))
        self.chosen = {key: labels for key, labels in self.chosen.items() if labels}

    def masks(self) -> dict:
        """``chip -> bit-packed boolean mask`` of the region."""
        return {key: np.packbits(np.isin(self._labels(key), list(labels)))
                for key, labels in self.chosen.items()}

    def mask(self, packed: dict, key) -> np.ndarray:
        if key not in packed:
            return np.zeros((self.size, self.size), dtype=bool)
        return np.unpackbits(packed[key], count=self.size ** 2).reshape(self.size, self.size).astype(bool)


def ring_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0] - ring[0, 0], ring[:, 1] - ring[0, 1]
    return abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))) / 2


def trace(region: Region, packed: dict) -> list[np.ndarray]:
    """Closed rings ``(x, y)`` along the edge of the region, largest (the outer edge) first.

    Each chip traces the cells between its own pixels and the first row and column
    of the chips after it, so every cell is traced once and the pieces meet exactly.
    """
    from skimage.measure import find_contours

    size = region.size
    tiles = {(i - di, j - dj) for i, j in packed for di in (0, 1) for dj in (0, 1)}
    rings, pieces = [], {}
    for i, j in sorted(tiles):
        window = np.zeros((size + 1, size + 1), dtype=np.uint8)
        window[:size, :size] = region.mask(packed, (i, j))
        window[:size, size] = region.mask(packed, (i + 1, j))[:, 0]
        window[size, :size] = region.mask(packed, (i, j + 1))[0]
        window[size, size] = region.mask(packed, (i + 1, j + 1))[0, 0]
        if window.min() == window.max():
            continue
        for contour in find_contours(window, 0.5, fully_connected="high"):
            # (row, column) of pixel centres in the window -> (x, y) of pixel corners in the mask
            points = contour[:, ::-1] + (i * size + 0.5, j * size + 0.5)
            if np.array_equal(points[0], points[-1]):
                rings.append(points)
            else:
                pieces[tuple(points[0])] = points
    while pieces:
        start, piece = pieces.popitem()
        chain = [piece]
        while tuple(chain[-1][-1]) != start:
            chain.append(pieces.pop(tuple(chain[-1][-1])))
        rings.append(np.concatenate([chain[0], *(part[1:] for part in chain[1:])]))
    return sorted(rings, key=ring_area, reverse=True)


def polygon(rings: list, tolerance: float, min_hole: float) -> list[np.ndarray]:
    """Simplify the outer ring and the holes of at least ``min_hole`` square pixels."""
    from skimage.measure import approximate_polygon

    kept = []
    for k, ring in enumerate(rings):
        if k and ring_area(ring) < min_hole:
            continue
        simple = approximate_polygon(ring, tolerance)[:-1]              # the last point repeats the first
        kept.append(simple if len(simple) >= 3 else ring[:-1])
    return kept
