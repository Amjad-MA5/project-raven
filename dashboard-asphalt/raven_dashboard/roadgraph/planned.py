"""The design surface against the road graph: what was planned, and what is seen as road.

``--design`` takes the mesh of the *finished pavement* (for K158 the OKD surface). It does
not change the graph; it records per stretch how much lies on the planned pavement and
writes where planned pavement is, or is not, seen as road. ``--clip-to`` restricts a build
to the footprint of a design mesh, for quantities of the project alone.

"Seen as road" is the model's opinion of one orthophoto: it does not mean paved or
accepted, gravel and earth tracks can count, and a bridge deck counts for a road below it.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from rasterio import features
from scipy import ndimage as ndi

from ..design import load_triangles
from .assign import outlines
from .clean import _tiled
from .export import write_gpkg, write_graph_json, write_stats
from .raster import Validity, read_tif, write_tif
from .roads import RoadGraph

ON_DESIGN = 0.5              # a stretch with at least this share on the planned pavement counts as "on the design"
MIN_GAP_M2 = 20.0            # smaller unseen patches are edge noise and are not listed
SEEN, NOT_SEEN, OUTSIDE = 1, 2, 3


def footprint(path, source, frame, buffer_m: float = 0.0) -> np.ndarray:
    """Bool frame array: pixels covered by the design mesh, optionally grown by ``buffer_m``."""
    mesh = load_triangles(path, source)[..., :2]
    shapes = (({"type": "Polygon", "coordinates": [[*t.tolist(), t[0].tolist()]]}, 1) for t in mesh)
    area = features.rasterize(shapes, out_shape=frame.shape, transform=frame.transform(source.transform),
                              dtype="uint8").astype(bool)
    radius = buffer_m / (source.info["resolution"][0] * frame.level)
    if radius >= 1:
        halo = int(math.ceil(radius)) + 2
        area = _tiled(area, lambda sub: ndi.distance_transform_edt(~sub) <= radius, halo)
    return area


def compare(labels: np.ndarray, mask_codes: np.ndarray, planned: np.ndarray, valid, stretches, resolution: float):
    """``(codes, totals)``; fills ``design_share`` and ``design_area_m2`` of every stretch.

    ``mask_codes`` is the road mask (1 observed, 2 bridged); bridged pixels do not count as seen.
    """
    pixel = resolution * resolution
    n = max((s.id for s in stretches), default=0) + 1
    count, on = np.zeros(n, np.int64), np.zeros(n, np.int64)
    codes = np.zeros(planned.shape, np.uint8)
    with_imagery = 0
    for r in range(0, planned.shape[0], 1024):
        for c in range(0, planned.shape[1], 2048):
            window = slice(r, r + 1024), slice(c, c + 2048)
            plan, ids, road = planned[window], labels[window], mask_codes[window] == 1
            if not (plan.any() or road.any() or ids.any()):
                continue
            data = valid(r, c, *plan.shape) if plan.any() else np.zeros(plan.shape, bool)
            with_imagery += int((plan & data).sum())
            codes[window] = np.select([plan & road, plan & data, road], [SEEN, NOT_SEEN, OUTSIDE], 0)
            seen = road & (ids > 0)
            count += np.bincount(ids[seen], minlength=n)
            on += np.bincount(ids[seen & plan], minlength=n)
    for s in stretches:
        s.design_share = round(float(on[s.id] / count[s.id]), 4) if count[s.id] else 0.0
        s.design_area_m2 = round(float(on[s.id]) * pixel, 2)
    area = lambda code: round(float(np.count_nonzero(codes == code)) * pixel, 1)
    mine = [s for s in stretches if s.design_share >= ON_DESIGN]
    totals = {
        "planned_pavement_m2": round(float(np.count_nonzero(planned)) * pixel, 1),
        "planned_with_imagery_m2": round(with_imagery * pixel, 1),
        "planned_seen_as_road_m2": area(SEEN), "planned_not_seen_m2": area(NOT_SEEN),
        "share_seen": round(float(np.count_nonzero(codes == SEEN)) / with_imagery, 4) if with_imagery else None,
        "road_outside_design_m2": area(OUTSIDE), "stretches_on_design": len(mine),
        "stretches_elsewhere": len(stretches) - len(mine),
        "centre_line_on_design_m": round(sum(s.length_m for s in mine), 1)}
    return codes, totals


def unseen_patches(codes: np.ndarray, transform, resolution: float, min_area_m2: float = MIN_GAP_M2) -> list:
    """``[(polygon rings in map coordinates, area_m2), ...]`` of planned pavement not seen as road, largest first."""
    gaps = codes == NOT_SEEN
    labels, n = ndi.label(gaps, output=np.int32)
    if not n:
        return []
    size = np.bincount(labels.ravel(), minlength=n + 1)
    big = size * resolution ** 2 >= min_area_m2
    big[0] = False
    if not big.any():
        return []
    keep = big[labels]
    found = [(shape["coordinates"], round(float(size[int(value)]) * resolution ** 2, 1))
             for shape, value in features.shapes(labels, mask=keep, connectivity=4, transform=transform)]
    return sorted(found, key=lambda item: -item[1])


def annotate(folder, source, design_path, progress=None) -> dict:
    """Compare a finished graph with a design mesh and record it in the folder's files.

    Updates ``graph.json``, ``stats.json`` and ``road_graph.gpkg`` and writes ``design.tif``
    (1 planned and seen, 2 planned and not seen, 3 road outside the planned pavement).
    """
    say = progress or (lambda message: None)
    folder = Path(folder)
    roads = RoadGraph.load(folder)
    roads.close()
    if roads.osm is not None:
        raise ValueError("design comparison requires a road graph with segmented pavement")
    if (roads.source["width"], roads.source["height"]) != (source.width, source.height):
        raise ValueError(f"the road graph was built for {roads.source['name']}, which does not match {source.path.name}")
    frame = roads.frame
    labels = read_tif(folder / "labels.tif")[0].astype(np.int32)
    mask = read_tif(folder / "road_mask.tif")[0]
    planned = footprint(design_path, source, frame)
    valid = Validity(source.path, frame)
    codes, totals = compare(labels, mask, planned, valid, roads.stretches, roads.resolution)
    valid.close()
    totals = {"file": Path(design_path).name, **totals}
    transform = frame.transform(source.transform)
    write_tif(folder / "design.tif", codes, transform, source.crs)
    unseen = unseen_patches(codes, transform, roads.resolution)
    say(f"design: {totals['planned_seen_as_road_m2']} of {totals['planned_with_imagery_m2']} m2 of planned pavement "
        f"with imagery seen as road")
    nodes = {node.id: node for node in roads.nodes}
    write_gpkg(folder, source, frame, roads.stretches, nodes, outlines(labels, transform, len(roads.stretches)), unseen)
    stats_path = folder / "stats.json"
    if stats_path.is_file():
        write_stats(folder, {**json.loads(stats_path.read_text()), "design": totals})
    write_graph_json(folder, source, frame, roads.stretches, nodes, design=totals)
    return totals
