"""Core filtering, cross-chip duplicate removal and GeoJSON export."""
from __future__ import annotations

import json
import math
from pathlib import Path

from shapely.geometry import Polygon


def read_raw_detections(root: str | Path) -> list[dict]:
    """Load detections from the immutable per-chip cache below ``root/raw``."""
    root = Path(root)
    detections = []
    for path in sorted((root / "raw").glob("*/*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for detection in payload.get("detections", []):
            row = dict(detection)
            row["chip_id"] = payload["chip_id"]
            row["config_hash"] = payload["config_hash"]
            detections.append(row)
    return detections


def _valid_geometry(points):
    geometry = Polygon(points)
    if not geometry.is_valid:
        geometry = geometry.buffer(0)
    return geometry


def merge_detections(detections: list[dict], *, score_threshold: float,
                     nominal_size_m: float, duplicate_radius_factor: float = 0.5,
                     min_long_m: float | None = None, max_long_m: float | None = None,
                     min_short_m: float | None = None, max_short_m: float | None = None,
                     core_only: bool = True) -> tuple[list[dict], dict]:
    """Filter raw candidates and suppress cross-chip duplicates by map distance."""
    candidates = []
    counts = {"raw": len(detections), "below_score": 0, "outside_core": 0,
              "outside_raster": 0, "size_rejected": 0, "duplicates": 0}
    for original in detections:
        detection = dict(original)
        if float(detection.get("score", 0)) < score_threshold:
            counts["below_score"] += 1
            continue
        if core_only and not detection.get("in_core", False):
            counts["outside_core"] += 1
            continue
        if not detection.get("in_raster", False):
            counts["outside_raster"] += 1
            continue
        long_axis, short_axis = float(detection.get("long_axis_m", 0)), float(detection.get("short_axis_m", 0))
        if ((min_long_m is not None and long_axis < min_long_m) or
                (max_long_m is not None and long_axis > max_long_m) or
                (min_short_m is not None and short_axis < min_short_m) or
                (max_short_m is not None and short_axis > max_short_m)):
            counts["size_rejected"] += 1
            continue
        if len(detection.get("polygon_world", [])) < 4 or len(detection.get("centroid_world", [])) != 2:
            continue
        candidates.append(detection)

    candidates.sort(key=lambda item: float(item.get("score", 0)), reverse=True)
    radius = max(0.0, duplicate_radius_factor * nominal_size_m)
    cell_size = radius if radius else 1.0
    buckets: dict[tuple[int, int], list[int]] = {}
    kept = []
    for detection in candidates:
        x, y = map(float, detection["centroid_world"])
        cell = (math.floor(x / cell_size), math.floor(y / cell_size))
        duplicate = False
        if radius:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for index in buckets.get((cell[0] + dx, cell[1] + dy), []):
                        other = kept[index]
                        ox, oy = other["centroid_world"]
                        if math.hypot(x - ox, y - oy) <= radius:
                            duplicate = True
                            break
                    if duplicate:
                        break
                if duplicate:
                    break
        if duplicate:
            counts["duplicates"] += 1
            continue
        buckets.setdefault(cell, []).append(len(kept))
        kept.append(detection)
    counts["kept"] = len(kept)
    counts["duplicate_radius_m"] = radius
    return kept, counts


def write_geojson(detections: list[dict], path: str | Path, *, crs="EPSG:25832") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    features = []
    for index, detection in enumerate(detections):
        polygon = _valid_geometry(detection["polygon_world"])
        if polygon.geom_type != "Polygon" or polygon.is_empty:
            continue
        properties = {key: detection.get(key) for key in (
            "score", "centroid_world", "long_axis_m", "short_axis_m", "mask_pixels",
            "chip_id", "config_hash")}
        properties["detection_id"] = index
        features.append({"type": "Feature", "geometry": polygon.__geo_interface__, "properties": properties})
    data = {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": crs}},
            "features": features}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path

