"""Graph edges cut at turns into *stretches*, the road instances of the graph.

Short dangling edges (a stub shorter than the minimum stretch) are dropped first, and a
node left with only two edges is dissolved, so a stub does not break a road in two; its
pixels go to the nearest kept stretch. Each remaining edge is then cut with the same turn
rule the live chip view uses, tried from both ends: the direction with fewer cuts wins, so a
bend that sits on the threshold does not depend on which end it is read from. Ids follow components in map order and, inside a component,
the edges from their end with the smaller (E, N), so they are stable for one mask. They
change if the mask changes materially.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from skimage.measure import approximate_polygon

from ..road_tracking.turns import TurnConfig, cut_path
from .graph import Edge, Graph, Node, map_key, measure, orient
from .skeleton import arc_length

SIMPLIFY_PX = 1.0


@dataclass
class Stretch:
    id: int
    edge_id: int
    index: int                   # position along the edge
    component: int
    from_node: int
    to_node: int
    path: np.ndarray             # (n, 2) centre line in frame pixels, simplified to one pixel
    seeds: np.ndarray            # (m, 2) skeleton pixel centres that claim the road pixels around them
    length_m: float = 0.0
    width_m: float = 0.0
    score: float = 0.0
    pixel_count: int = 0
    area_m2: float = 0.0
    bridged_length_m: float = 0.0
    bridged_area_m2: float = 0.0
    design_share: float | None = None       # of the observed area, the part on the planned pavement
    design_area_m2: float | None = None


def _degrees(edges) -> dict[int, list]:
    at: dict[int, list] = {}
    for edge in edges:
        at.setdefault(edge.a, []).append(edge)
        at.setdefault(edge.b, []).append(edge)
    return at


def drop_dangling(graph: Graph, min_len_m: float) -> list[Edge]:
    """The edges worth keeping: short stubs, short loops on a junction and nothing else are removed."""
    at = _degrees(graph.edges)
    keep, dropped = [], {}
    for edge in graph.edges:
        ends = sorted((len(at[edge.a]), len(at[edge.b])))
        stub = ends[0] == 1 and ends[1] >= 3
        knot = edge.a == edge.b and graph.nodes[edge.a].kind == "junction"
        if edge.length_m < min_len_m and (stub or knot):
            dropped.setdefault(edge.component, []).append(edge)
        else:
            keep.append(edge)
    kept = {edge.component for edge in keep}
    for component, edges in dropped.items():                  # a small star: keep its longest arm
        if component not in kept:
            keep.append(max(edges, key=lambda e: (e.length_m, -e.id)))
    return sorted(keep, key=lambda e: e.id)


def dissolve(edges: list[Edge], nodes: dict, resolution: float, confidence=None) -> list[Edge]:
    """Join the two edges at every node that has exactly two."""
    alive = {edge.id: edge for edge in edges}
    at = _degrees(edges)
    for node in sorted(at):
        here = at[node]
        if len(here) != 2:
            continue
        first, second = here
        if first is second:                                   # a ring closed on this node
            nodes[node].kind = "loop"
            continue
        one = (first.path, first.half) if first.b == node else (first.path[::-1], first.half[::-1])
        two = (second.path, second.half) if second.a == node else (second.path[::-1], second.half[::-1])
        start = first.a if first.b == node else first.b
        end = second.b if second.a == node else second.a
        merged = Edge(min(first.id, second.id), start, end, np.vstack([one[0], two[0][1:]]),
                      np.concatenate([one[1], two[1][1:]]), first.component)
        measure(merged, resolution, confidence)
        del alive[first.id], alive[second.id]
        alive[merged.id] = merged
        for far in (start, end):
            at[far] = [merged if e is first or e is second else e for e in at[far]]
        at[node] = []
    return sorted(alive.values(), key=lambda e: e.id)


def simplified(path: np.ndarray, tolerance: float = SIMPLIFY_PX) -> np.ndarray:
    if len(path) < 3:
        return path
    if np.array_equal(path[0], path[-1]):                    # a ring: simplify its halves separately
        half = len(path) // 2
        return np.vstack([approximate_polygon(path[:half + 1], tolerance),
                          approximate_polygon(path[half:], tolerance)[1:]])
    return approximate_polygon(path, tolerance)


def turn_cuts(path: np.ndarray, resolution: float, cfg: TurnConfig) -> list[float]:
    """Arc lengths (pixels) of the cuts of a centre line, whichever reading direction needs fewer."""
    if len(path) < 2:
        return []
    settings = (cfg.step_m / resolution, cfg.min_len_m / resolution, math.radians(cfg.turn_deg))
    forward = cut_path(path, *settings)
    backward = cut_path(path[::-1], *settings)
    if len(backward) < len(forward):
        total = float(arc_length(path)[-1])
        return sorted(total - c for c in backward)
    return forward


def split_graph(graph: Graph, resolution: float, cfg: TurnConfig | None = None,
                confidence: np.ndarray | None = None) -> tuple[list[Stretch], dict]:
    """``(stretches, nodes)``; ``nodes`` holds the graph nodes in use plus a "turn" node at every cut."""
    cfg = cfg or TurnConfig()
    nodes = {k: Node(n.id, n.x, n.y, n.kind, n.component) for k, n in graph.nodes.items()}
    edges = dissolve(drop_dangling(graph, cfg.min_len_m), nodes, resolution, confidence)
    ordered = []
    for edge in edges:
        closed = edge.a == edge.b and nodes[edge.a].kind == "loop"
        a, b, path, half = edge.a, edge.b, edge.path, edge.half
        if orient(path, closed):
            a, b, path, half = b, a, path[::-1], half[::-1]
        key = (edge.component, map_key(path[0]), map_key(path[-1]), map_key(path[len(path) // 2]), edge.id)
        ordered.append((key, edge, a, b, path, half))
    ordered.sort(key=lambda item: item[0])

    used = {}
    next_node = max(nodes, default=0) + 1
    stretches: list[Stretch] = []
    for _, edge, a, b, path, half in ordered:
        s = arc_length(path)
        cuts = turn_cuts(path, resolution, cfg)
        starts = [0] + [int(np.searchsorted(s, c)) for c in cuts]
        starts = sorted({k for k in starts if k < len(path) - 1} | {0})
        used[a], used[b] = nodes[a], nodes[b]
        previous = a
        for index, lo in enumerate(starts):
            last = index == len(starts) - 1
            hi = len(path) if last else starts[index + 1]
            line = path[lo:hi + (0 if last else 1)]               # neighbouring lines share the cut point
            widths = half[lo:hi]
            on = ~np.isnan(widths)
            if last:
                end = b
            else:
                nodes[next_node] = used[next_node] = Node(next_node, *path[hi], "turn", edge.component)
                end, next_node = next_node, next_node + 1
            line = simplified(line)
            stretch = Stretch(len(stretches) + 1, edge.id, index, edge.component, previous, end, line,
                              path[lo:hi][on], float(arc_length(line)[-1]) * resolution,
                              float(2 * widths[on].mean()) * resolution if on.any() else 0.0)
            stretches.append(stretch)
            previous = end
    return stretches, used
