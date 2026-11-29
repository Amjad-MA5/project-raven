"""Create region-separated chip manifests from exhaustive-region GeoJSON."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

from shapely.geometry import Polygon
from shapely.ops import transform as transform_geometry

from .evaluation import load_regions
from .tiling import CHIP, CORE, Chip, Coverage


def _pixel_geometry(geometry, transform):
    inverse = ~transform
    return transform_geometry(lambda x, y, z=None: inverse * (x, y), geometry)


def _world_polygon(transform, x0, y0, x1, y1):
    points = [transform * p for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    return Polygon(points)


def _valid_fraction(coverage: Coverage, core) -> float:
    x0, y0, x1, y1 = core
    sy, sx = coverage.mask.shape[0] / coverage.height, coverage.mask.shape[1] / coverage.width
    c0, c1 = max(0, math.floor(x0 * sx)), min(coverage.mask.shape[1], math.ceil(x1 * sx))
    r0, r1 = max(0, math.floor(y0 * sy)), min(coverage.mask.shape[0], math.ceil(y1 * sy))
    return float(coverage.mask[r0:r1, c0:c1].mean()) if c0 < c1 and r0 < r1 else 0.0


def build_manifest(source, labels, regions_path: str | Path, *, levels=(1, 2, 4),
                   coverage: Coverage | None = None) -> tuple[list[dict], dict]:
    """A chip is assigned only when its entire core lies within one region."""
    regions = load_regions(regions_path, target_crs=str(source.crs))
    if not regions:
        raise ValueError("regions GeoJSON has no features; mark exhaustive train/val/test regions first")
    if any(region["split"] not in {"train", "val", "test"} for region in regions):
        raise ValueError("every region needs properties.split = train, val or test")
    coverage = coverage or Coverage.from_source(source)
    assigned: dict[str, dict] = {}
    for region in regions:
        pixel_region = _pixel_geometry(region["geometry"], source.transform)
        min_x, min_y, max_x, max_y = pixel_region.bounds
        for level in levels:
            step = CORE * level
            i0, i1 = max(0, math.floor(min_x / step)), math.ceil(max_x / step)
            j0, j1 = max(0, math.floor(min_y / step)), math.ceil(max_y / step)
            for j in range(j0, j1):
                for i in range(i0, i1):
                    chip = Chip(level, i, j)
                    cx0, cy0, cx1, cy1 = chip.core
                    if not coverage.has_data(cx0, cy0, cx1, cy1):
                        continue
                    core_px = Polygon(((cx0, cy0), (cx1, cy0), (cx1, cy1), (cx0, cy1)))
                    if not pixel_region.covers(core_px):
                        continue
                    chip_id = chip.id
                    row_labels = [label for label in labels
                                  if cx0 <= label.center_px[0] < cx1 and cy0 <= label.center_px[1] < cy1]
                    world_core = _world_polygon(source.transform, cx0, cy0, cx1, cy1)
                    bounds = world_core.bounds
                    entry = {"chip_id": chip_id, "level": level, "i": i, "j": j,
                             "window_px": list(chip.window), "core_px": list(chip.core),
                             "world_bounds": list(map(float, bounds)), "region_id": region["id"],
                             "split": region["split"], "block_id": region["block_id"],
                             "n_gt": len(row_labels), "valid_fraction": _valid_fraction(coverage, chip.core)}
                    previous = assigned.get(chip_id)
                    if previous and (previous["split"] != entry["split"] or previous["region_id"] != entry["region_id"]):
                        raise ValueError(f"chip {chip_id} belongs to overlapping regions {previous['region_id']} and {region['id']}")
                    assigned[chip_id] = entry

    manifest = sorted(assigned.values(), key=lambda row: (row["split"], row["level"], row["j"], row["i"]))
    labels_path_hash = hashlib.sha256(json.dumps(
        [label.to_dict() for label in labels], sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    split_counts = {name: Counter() for name in ("train", "val", "test")}
    region_ids = {name: set() for name in ("train", "val", "test")}
    for row in manifest:
        split_counts[row["split"]]["chips"] += 1
        split_counts[row["split"]]["labelled_instances"] += row["n_gt"]
        region_ids[row["split"]].add(row["region_id"])
    split_data = {name: {"regions": sorted(region_ids[name]), **dict(split_counts[name])}
                  for name in ("train", "val", "test")}
    splits = {"raster": str(source.path), "annotation_image_id": "stat-derived; see labels file",
              "labels_sha256": labels_path_hash, "code_commit": commit, "splits": split_data}
    return manifest, splits


def write_manifest(manifest, splits, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "splits.json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")

