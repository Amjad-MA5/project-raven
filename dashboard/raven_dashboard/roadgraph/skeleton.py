"""Centre-line skeletons as sparse pixel graphs, shared by the chip splitter and the road graph.

All work after thinning is done on the skeleton's pixel list, never by repeated passes
over the whole image, so a corridor-sized mask costs no more per branch than a chip.

A skeleton is described as *branches* (ordered pixel paths) between *junctions* (clusters
of pixels where three or more branches meet). Spurs shorter than a few road half-widths are
pruned, and a pixel cluster with at most two branches is a staircase artefact, not a junction.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.morphology import skeletonize

NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
LOOP_ARM = 4                 # a branch must be this many pixels long to count twice at one junction


@dataclass
class Branch:
    pixels: np.ndarray       # (k, 2) int, (y, x), in order along the branch
    start: int = -1          # index into Skeleton.junctions at pixels[0], or -1 for a free end
    end: int = -1            # the same at pixels[-1]
    closed: bool = False     # a ring without any junction; pixels[-1] == pixels[0]


@dataclass
class Skeleton:
    branches: list
    junctions: list          # list of (m, 2) int arrays (y, x), one per junction cluster


def arc_length(path: np.ndarray) -> np.ndarray:
    """Cumulative length along a polyline; the first value is 0."""
    path = np.asarray(path, float)
    if len(path) <= 1:
        return np.zeros(1)
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])


def pixel_graph(skel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(pts, nb)``: skeleton pixels (y, x) in raster order and, per pixel, its 8 neighbour indices (-1 = none)."""
    ys, xs = np.nonzero(skel)
    pts = np.stack([ys, xs], axis=1).astype(np.int64)
    nb = np.full((len(pts), 8), -1, np.int64)
    if not len(pts):
        return pts, nb
    height, width = skel.shape
    code = ys.astype(np.int64) * (width + 2) + xs + 1           # sorted, because nonzero is in raster order
    for k, (dy, dx) in enumerate(NEIGHBOURS):
        ny, nx = ys + dy, xs + dx
        inside = (ny >= 0) & (ny < height) & (nx >= 0) & (nx < width)
        wanted = ny * (width + 2) + nx + 1
        at = np.minimum(np.searchsorted(code, wanted), len(code) - 1)
        hit = inside & (code[at] == wanted)
        nb[hit, k] = at[hit]
    return pts, nb


def _components(members: np.ndarray, nb: np.ndarray) -> list[np.ndarray]:
    """Connected groups of the pixels selected by ``members`` (bool), ordered by their first pixel."""
    index = np.nonzero(members)[0]
    if not len(index):
        return []
    local = np.full(len(members), -1, np.int64)
    local[index] = np.arange(len(index))
    to = nb[index]
    rows = np.repeat(np.arange(len(index)), 8)
    cols = np.where(to >= 0, local[to], -1).ravel()
    keep = cols >= 0
    graph = coo_matrix((np.ones(keep.sum(), np.int8), (rows[keep], cols[keep])), shape=(len(index), len(index)))
    _, label = connected_components(graph, directed=False)
    order = np.argsort(label, kind="stable")
    groups = np.split(index[order], np.nonzero(np.diff(label[order]))[0] + 1)
    return sorted(groups, key=lambda g: g[0])


def _bfs(start: int, members: set, nb, pts, banned: int = -1):
    """Breadth-first search; returns ``(order, previous, distance)`` with true step lengths."""
    dist, prev, queue = {start: 0.0}, {start: -1}, deque([start])
    while queue:
        u = queue.popleft()
        for v in nb[u]:
            v = int(v)
            if v >= 0 and v != banned and v in members and v not in dist:
                dist[v] = dist[u] + math.hypot(pts[u, 0] - pts[v, 0], pts[u, 1] - pts[v, 1])
                prev[v] = u
                queue.append(v)
    return dist, prev


def _trace(prev: dict, end: int) -> list[int]:
    path = []
    while end != -1:
        path.append(end)
        end = prev[end]
    return path[::-1]


def longest_path(group: np.ndarray, nb, pts) -> list[int]:
    members = set(group.tolist())
    dist, _ = _bfs(int(group[0]), members, nb, pts)
    a = max(dist, key=dist.get)
    dist, prev = _bfs(a, members, nb, pts)
    return _trace(prev, max(dist, key=dist.get))


def _ring(group: np.ndarray, nb, pts) -> list[int] | None:
    """The closed walk around a ring-shaped group, or None if it is not one."""
    members = set(group.tolist())
    around = {u: [int(v) for v in nb[u] if v >= 0 and int(v) in members] for u in members}
    if len(members) < 8 or any(len(n) < 2 for n in around.values()):
        return None
    for start in sorted(members):
        near = around[start]
        if len(near) != 2:
            continue
        a, b = near
        if max(abs(pts[a, 0] - pts[b, 0]), abs(pts[a, 1] - pts[b, 1])) <= 1:
            continue
        _, prev = _bfs(a, members, nb, pts, banned=start)
        if b not in prev:
            return None                                      # not a ring: cutting here separates it
        path = [start] + _trace(prev, b) + [start]
        return path if len(path) > 0.6 * len(members) else None
    return None


def _junction_clusters(nb):
    degree = (nb >= 0).sum(axis=1)
    return degree, degree >= 3


def _prune(skel: np.ndarray, half_width: Callable, spur_factor: float, spur_min_px: float) -> np.ndarray:
    """Remove short branches that hang from exactly one junction (ragged mask edges)."""
    skel = skel.copy()
    for _ in range(3):
        pts, nb = pixel_graph(skel)
        if not len(pts):
            break
        degree, junction = _junction_clusters(nb)
        cluster = np.full(len(pts), -1, np.int64)
        for k, group in enumerate(_components(junction, nb)):
            cluster[group] = k
        removed = False
        for group in _components(~junction, nb):
            to = nb[group]
            touching = np.unique(cluster[to[to >= 0]])
            touching = touching[touching >= 0]
            if len(touching) != 1 or not (degree[group] == 1).any():
                continue
            half = float(np.mean(half_width(pts[group, 0], pts[group, 1])))
            if len(group) < max(spur_factor * half, spur_min_px):
                skel[pts[group, 0], pts[group, 1]] = False
                removed = True
        if not removed:
            break
        skel = skeletonize(skel)
    return skel


def analyse(skel: np.ndarray, half_width: Callable, spur_factor: float, spur_min_px: float) -> Skeleton:
    """Prune spurs and describe a skeleton image as branches and junctions.

    ``half_width(ys, xs)`` gives the road's half width in pixels at skeleton pixels.
    """
    skel = _prune(np.asarray(skel, bool), half_width, spur_factor, spur_min_px)
    pts, nb = pixel_graph(skel)
    if not len(pts):
        return Skeleton([], [])
    degree, junction = _junction_clusters(nb)
    residual = ~junction
    arms = _components(residual, nb)
    arm_of = np.full(len(pts), -1, np.int64)
    for k, group in enumerate(arms):
        arm_of[group] = k
    kept = []
    for cluster in _components(junction, nb):
        inside = set(cluster.tolist())
        to = nb[cluster]
        attached = np.unique(to[to >= 0])
        attached = attached[residual[attached]]
        count = 0
        for arm in np.unique(arm_of[attached]):
            group = arms[arm]
            own = nb[group]
            tips = group[((own >= 0) & (arm_of[own] == arm) & residual[own]).sum(axis=1) <= 1]
            touching = sum(any(int(v) in inside for v in nb[t] if v >= 0) for t in tips)
            count += max(1, touching) if len(group) >= LOOP_ARM else 1       # a loop meets its junction twice
        if count <= 2:                                       # only two ways in and out: join it back into the path
            residual[cluster] = True
        else:
            kept.append(cluster)
    cluster_of = np.full(len(pts), -1, np.int64)
    for k, group in enumerate(kept):
        cluster_of[group] = k

    def touching_clusters(u):
        return sorted({int(cluster_of[v]) for v in nb[u] if v >= 0 and cluster_of[v] >= 0})

    branches = []
    for group in _components(residual, nb):
        if len(group) == 1:
            near = touching_clusters(group[0])
            branches.append(Branch(pts[group], near[0] if near else -1, near[1] if len(near) > 1 else -1))
            continue
        to = nb[group]
        free = not ((to >= 0) & (cluster_of[to] >= 0)).any() and not (degree[group] == 1).any()
        if free:
            walk = _ring(group, nb, pts)
            if walk is not None:
                branches.append(Branch(pts[walk], closed=True))
                continue
        path = longest_path(group, nb, pts)
        first, last = touching_clusters(path[0]), touching_clusters(path[-1])
        start = first[0] if first else -1
        end = next((c for c in last if c != start), last[0] if last else -1)
        branches.append(Branch(pts[path], start, end))
    return Skeleton(branches, [pts[group] for group in kept])
