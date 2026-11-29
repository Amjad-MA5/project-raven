"""The road graph on disk: ``graph.json`` for the dashboard, ``road_graph.gpkg`` for GIS tools."""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import numpy as np
import pyogrio

NOTE = ("Lengths, widths and areas are measured on the segmented road mask (model output), not surveyed "
        "quantities. Accuracy has not been measured. Stretch ids change if the mask changes materially.")


def stretch_record(s) -> dict:
    design = {} if s.design_share is None else {"design_share": s.design_share, "design_area_m2": s.design_area_m2}
    return {**design, "id": s.id, "edge_id": s.edge_id, "index": s.index, "component": s.component,
            "from_node": s.from_node, "to_node": s.to_node, "length_m": round(s.length_m, 2),
            "mean_width_m": round(s.width_m, 2), "area_m2": round(s.area_m2, 2), "mean_score": round(s.score, 4),
            "pixel_count": s.pixel_count, "bridged": s.bridged_length_m > 0 or s.bridged_area_m2 > 0,
            "bridged_length_m": round(s.bridged_length_m, 2), "bridged_area_m2": round(s.bridged_area_m2, 2)}


def _write_json(path: Path, document) -> None:
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(document, separators=(",", ":")))
    os.replace(partial, path)


def write_graph_json(out_dir: Path, source, frame, stretches, nodes, design: dict | None = None,
                     *, osm: dict | None = None) -> None:
    """Centre lines and nodes in frame pixels, plus what is needed to place them."""
    records = [{**stretch_record(s), "path": np.round(s.path, 2).tolist()} for s in stretches]
    if osm is not None:
        for record in records:
            for field in ("mean_width_m", "mean_score", "pixel_count", "area_m2"):
                record[field] = None
    _write_json(Path(out_dir) / "graph.json", {
        "version": 1, "note": NOTE if osm is None else "Mapped OpenStreetMap centerlines.",
        **({"osm": osm} if osm is not None else {}), **({"design": design} if design else {}),
        "source": {"name": source.path.name, "width": source.width, "height": source.height,
                   "crs": str(source.crs) if source.crs else None, "transform": list(source.transform)[:6],
                   "resolution": source.info["resolution"][0]},
        "frame": {"x0": frame.x0, "y0": frame.y0, "width": frame.width, "height": frame.height, "level": frame.level},
        "stretches": records,
        "nodes": [{"id": n.id, "kind": n.kind, "x": round(float(n.x), 2), "y": round(float(n.y), 2),
                   "component": n.component} for _, n in sorted(nodes.items())]})


# ---------------------------------------------------------------- well-known binary (little endian)
def _ring(points) -> bytes:
    return struct.pack("<I", len(points)) + np.asarray(points, "<f8").tobytes()


def wkb_point(point) -> bytes:
    return struct.pack("<BIdd", 1, 1, float(point[0]), float(point[1]))


def wkb_line(points) -> bytes:
    return struct.pack("<BI", 1, 2) + _ring(points)


def wkb_multipolygon(polygons) -> bytes:
    parts = [struct.pack("<BII", 1, 3, len(rings)) + b"".join(_ring(r) for r in rings) for rings in polygons]
    return struct.pack("<BII", 1, 6, len(parts)) + b"".join(parts)


def _layer(path, layer: str, geometry_type: str, rows: list[dict], shapes: list[bytes], names, crs):
    geometry = np.empty(len(shapes), object)
    geometry[:] = shapes
    columns = []
    for name, kind in names:
        columns.append(np.array([row[name] for row in rows], dtype=kind))
    pyogrio.raw.write(path, geometry, columns, [name for name, _ in names], layer=layer, driver="GPKG",
                      geometry_type=geometry_type, crs=crs, layer_metadata={"note": NOTE})


def write_gpkg(out_dir: Path, source, frame, stretches, nodes, polygons: dict, unseen: list | None = None) -> Path:
    """Layers ``stretches`` (outlines with quantities), ``centrelines`` and ``nodes``, in the raster's CRS.

    ``unseen`` (from a design comparison) adds the layer ``design_not_seen``.
    """
    path = Path(out_dir) / "road_graph.gpkg"
    partial = path.with_name("road_graph.part.gpkg")
    partial.unlink(missing_ok=True)
    transform = frame.transform(source.transform)
    crs = str(source.crs) if source.crs else None

    def world(xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        return np.stack([transform.a * xy[:, 0] + transform.b * xy[:, 1] + transform.c,
                         transform.d * xy[:, 0] + transform.e * xy[:, 1] + transform.f], axis=1)

    records = [stretch_record(s) for s in stretches]
    numbers = [("id", "int32"), ("edge_id", "int32"), ("index", "int32"), ("from_node", "int32"),
               ("to_node", "int32"), ("length_m", "float64"), ("mean_width_m", "float64"), ("area_m2", "float64"),
               ("mean_score", "float64"), ("pixel_count", "int64"), ("bridged", "bool"),
               ("bridged_length_m", "float64"), ("bridged_area_m2", "float64")]
    if stretches and stretches[0].design_share is not None:
        numbers += [("design_share", "float64"), ("design_area_m2", "float64")]
    _layer(partial, "stretches", "MultiPolygon", records,
           [wkb_multipolygon(polygons.get(s.id, [])) for s in stretches], numbers, crs)
    lines = [(r, s) for r, s in zip(records, stretches) if len(s.path) > 1]
    _layer(partial, "centrelines", "LineString", [r for r, _ in lines], [wkb_line(world(s.path)) for _, s in lines],
           [("id", "int32"), ("length_m", "float64"), ("bridged", "bool"), ("bridged_length_m", "float64")], crs)
    ordered = [n for _, n in sorted(nodes.items())]
    _layer(partial, "nodes", "Point", [{"id": n.id, "kind": n.kind} for n in ordered],
           [wkb_point(world((n.x, n.y))[0]) for n in ordered], [("id", "int32"), ("kind", object)], crs)
    if unseen:
        _layer(partial, "design_not_seen", "MultiPolygon",
               [{"id": k, "area_m2": area} for k, (_, area) in enumerate(unseen, 1)],
               [wkb_multipolygon([rings]) for rings, _ in unseen], [("id", "int32"), ("area_m2", "float64")], crs)
    os.replace(partial, path)
    return path


def write_stats(out_dir: Path, stats: dict) -> None:
    path = Path(out_dir) / "stats.json"
    partial = path.with_name("stats.json.part")
    partial.write_text(json.dumps(stats, indent=2) + "\n")
    os.replace(partial, path)
