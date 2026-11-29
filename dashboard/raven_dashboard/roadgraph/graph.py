"""The road graph of a clean mask: nodes (junctions, ends) and edges (centre lines between them).

Coordinates are frame pixels (x = column, y = row; pixel centres at +0.5). Everything is
ordered by map position, easting first and then northing, so that two runs on one mask give
identical ids: components by their centroid, edges from the end with the smaller (E, N).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .skeleton import analyse, arc_length

EIGHT = np.ones((3, 3), bool)


@dataclass
class Node:
    id: int
    x: float
    y: float
    kind: str                    # "junction", "end", "loop" (an arbitrary point of a ring) or "turn"
    component: int = 0


@dataclass
class Edge:
    id: int
    a: int
    b: int
    path: np.ndarray             # (n, 2) x, y
    half: np.ndarray             # (n,) road half width in pixels; NaN where the point is a node, not a skeleton pixel
    component: int
    length_m: float = 0.0
    width_m: float = 0.0
    max_width_m: float = 0.0
    score: float = 0.0


@dataclass
class Graph:
    nodes: dict
    edges: list
    labels: np.ndarray                               # int32 component ids over the frame, 0 = no road
    boxes: dict = field(default_factory=dict)        # component id -> (row slice, column slice)


def map_key(point) -> tuple[float, float]:
    """Sort key (E, N) of a frame point; rows grow southwards."""
    return round(float(point[0]), 3), round(-float(point[1]), 3)


def label_components(mask: np.ndarray):
    """Connected components numbered in map order; returns ``(labels, {id: box})``."""
    labels, n = ndi.label(mask, structure=EIGHT, output=np.int32)
    boxes = ndi.find_objects(labels)
    keys = []
    for k, box in enumerate(boxes, 1):
        rows, cols = np.nonzero(labels[box] == k)
        keys.append((map_key((cols.mean() + box[1].start, rows.mean() + box[0].start)), k))
    rename = np.zeros(n + 1, np.int32)
    ordered = {}
    for new, (_, old) in enumerate(sorted(keys), 1):
        rename[old] = new
        ordered[new] = boxes[old - 1]
    for r in range(0, len(labels), 1024):
        band = labels[r:r + 1024]
        road = band > 0
        band[road] = rename[band[road]]
    return labels, ordered


def half_widths(component: np.ndarray):
    """``f(ys, xs)``: distance from road pixels to the nearest background pixel of this component."""
    wide = np.pad(component, 1)
    rim = ndi.binary_dilation(wide, structure=EIGHT) & ~wide
    tree = cKDTree(np.argwhere(rim) - 1)

    def at(ys, xs):
        return tree.query(np.stack([ys, xs], axis=1))[0]

    return at


def orient(path: np.ndarray, closed: bool) -> bool:
    """Whether a centre line should be reversed to start at its end with the smaller (E, N)."""
    if closed:
        return map_key(path[-2]) < map_key(path[1])
    return map_key(path[-1]) < map_key(path[0])


def build_graph(mask: np.ndarray, resolution: float, confidence: np.ndarray | None = None, *,
                spur_factor: float = 2.0, spur_min_m: float = 3.0) -> Graph:
    """The graph of a boolean road mask; ``resolution`` is metres per frame pixel."""
    labels, boxes = label_components(np.asarray(mask, bool))
    graph = Graph({}, [], labels, boxes)
    next_node, next_edge = 1, 1
    for component, box in boxes.items():
        sub = labels[box] == component
        offset = np.array((box[1].start, box[0].start), float)           # x, y
        half_at = half_widths(sub)
        skeleton = analyse(skeletonize(np.pad(sub, 1))[1:-1, 1:-1], half_at, spur_factor, spur_min_m / resolution)
        centres = [pts[:, ::-1].mean(axis=0) + 0.5 + offset for pts in skeleton.junctions]
        junction_ids: dict[int, int] = {}

        def junction(k):
            nonlocal next_node
            if k not in junction_ids:
                junction_ids[k] = next_node
                graph.nodes[next_node] = Node(next_node, *centres[k], "junction", component)
                next_node += 1
            return junction_ids[k]

        pending = []
        for branch in skeleton.branches:
            ys, xs = branch.pixels[:, 0], branch.pixels[:, 1]
            path = branch.pixels[:, ::-1] + 0.5 + offset
            half = half_at(ys, xs)
            start, end = branch.start, branch.end
            if branch.closed:
                ring, widths = path[:-1], half[:-1]
                first = min(range(len(ring)), key=lambda i: map_key(ring[i]))
                path = np.roll(ring, -first, axis=0)
                path = np.vstack([path, path[:1]])
                half = np.roll(widths, -first)
                half = np.append(half, half[0])
            else:
                if start >= 0:
                    path, half = np.vstack([centres[start], path]), np.concatenate([[np.nan], half])
                if end >= 0:
                    path, half = np.vstack([path, centres[end]]), np.concatenate([half, [np.nan]])
            if orient(path, branch.closed):
                path, half, start, end = path[::-1], half[::-1], end, start
            pending.append((map_key(path[0]), map_key(path[-1]), map_key(path[len(path) // 2]), len(pending),
                            path, half, start, end, branch.closed))
        for *_, path, half, start, end, closed in sorted(pending, key=lambda p: p[:4]):
            ends = []
            for k, point in ((start, path[0]), (end, path[-1])):
                if k >= 0:
                    ends.append(junction(k))
                elif closed and ends:
                    ends.append(ends[0])
                else:
                    graph.nodes[next_node] = Node(next_node, *point, "loop" if closed else "end", component)
                    ends.append(next_node)
                    next_node += 1
            edge = Edge(next_edge, ends[0], ends[1], path, half, component)
            measure(edge, resolution, confidence)
            graph.edges.append(edge)
            next_edge += 1
    return graph


def measure(edge: Edge, resolution: float, confidence: np.ndarray | None = None) -> None:
    """Length, widths (twice the half width) and mean confidence along an edge's centre line."""
    edge.length_m = float(arc_length(edge.path)[-1]) * resolution
    on = ~np.isnan(edge.half)
    if on.any():
        edge.width_m = float(2 * edge.half[on].mean()) * resolution
        edge.max_width_m = float(2 * edge.half[on].max()) * resolution
        if confidence is not None:
            cells = np.floor(edge.path[on]).astype(int)
            edge.score = float(confidence[cells[:, 1], cells[:, 0]].mean()) / 100
