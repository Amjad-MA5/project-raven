"""Training dataset from labelled boxes: ROI tiles, spatial split, YOLO + COCO JSON + Pascal VOC XML.

All three formats describe the same PNG tiles. Boxes cut by a tile edge are kept when at least
``min_visible`` of their area is inside the tile; smaller fragments are blanked out of the image
(an unlabelled half-arrow would otherwise teach the model that arrows are background).
"""
from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from .boxes import Box
from .geo import OrthoTiler, Tile

SPLITS = ("train", "val", "test")


def _tile_boxes(t: Tile, boxes: list[Box], min_visible: float, excluded: np.ndarray | None = None):
    """(kept boxes in tile px with their polygons, fragment rectangles to blank) for one tile.

    ``excluded`` marks tile pixels owned by another split; they count as not visible.
    """
    kept, blank = [], []
    for b in boxes:
        (u0, u1), (v0, v1) = t.from_native([b.x0, b.x1], [b.y0, b.y1])
        cu0, cv0, cu1, cv1 = max(0, u0), max(0, v0), min(t.out, u1), min(t.out, v1)
        if cu1 <= cu0 or cv1 <= cv0:
            continue
        seen = (cu1 - cu0) * (cv1 - cv0)
        if excluded is not None:
            sub = excluded[int(cv0):int(np.ceil(cv1)), int(cu0):int(np.ceil(cu1))]
            seen *= 1 - (sub.mean() if sub.size else 0)
        frac = seen / max(1e-9, (u1 - u0) * (v1 - v0))
        if frac >= min_visible:
            poly = [[float(p) for p in t.from_native(x, y)] for x, y in b.polygon] if b.polygon else []
            kept.append((b.cls, cu0, cv0, cu1, cv1, poly))
        else:
            blank.append((cu0, cv0, cu1, cv1))
    return kept, blank


def spatial_split(tiles: list[Tile], positives: dict, pixel_m: float, block_m: float, fractions, seed: int):
    """Assign tiles to train/val/test by square blocks of labelled boxes (pixel overlap handled later)."""
    block = lambda t: (int((t.col + t.size / 2) * pixel_m // block_m), int((t.row + t.size / 2) * pixel_m // block_m))
    blocks: dict = {}
    for t in tiles:
        blocks.setdefault(block(t), []).append(t)
    rng = random.Random(seed)
    pos_blocks = [k for k, ts in blocks.items() if any(positives.get(t, 0) for t in ts)]
    neg_blocks = [k for k in blocks if k not in pos_blocks]
    rng.shuffle(pos_blocks)
    total = sum(positives.values()) or 1
    want = dict(zip(SPLITS, (f * total for f in fractions)))
    got = Counter()
    assign = {}
    # Largest blocks first, each to the split furthest below its target share of labelled boxes.
    pos_blocks.sort(key=lambda k: -sum(positives.get(t, 0) for t in blocks[k]))
    for k in pos_blocks:
        n = sum(positives.get(t, 0) for t in blocks[k])
        split = max(SPLITS, key=lambda s: (want[s] - got[s]) / max(want[s], 1e-9))
        assign[k] = split
        got[split] += n
    for k in sorted(neg_blocks):
        assign[k] = rng.choices(SPLITS, weights=fractions)[0]
    return {t: assign[block(t)] for t in tiles}


RANK = {"test": 2, "val": 1, "train": 0}


def excluded_pixels(t: Tile, split_of: dict, index) -> np.ndarray:
    """Tile pixels that also lie in a tile of a stricter split; that split owns them (no leakage)."""
    mask = np.zeros((t.out, t.out), dtype=bool)
    for o in index(t):
        if RANK[split_of[o]] > RANK[split_of[t]] and t.intersects(o):
            (u0, u1), (v0, v1) = t.from_native([o.col, o.col + o.size], [o.row, o.row + o.size])
            mask[max(0, int(np.floor(v0))):max(0, int(np.ceil(v1))), max(0, int(np.floor(u0))):max(0, int(np.ceil(u1)))] = True
    return mask


def neighbours(tiles: list[Tile]):
    """Fast lookup of tiles that may intersect a given tile (grid bucketing)."""
    size = max(t.size for t in tiles)
    grid: dict = {}
    for t in tiles:
        grid.setdefault((t.col // size, t.row // size), []).append(t)

    def near(t):
        c, r = t.col // size, t.row // size
        return [o for dc in (-1, 0, 1) for dr in (-1, 0, 1) for o in grid.get((c + dc, r + dr), []) if o != t]
    return near


def _voc(path, name, size, objects, extra):
    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = path.parent.name
    ET.SubElement(root, "filename").text = name + ".png"
    s = ET.SubElement(root, "size")
    for k, v in zip(("width", "height", "depth"), (size, size, 3)):
        ET.SubElement(s, k).text = str(v)
    src = ET.SubElement(root, "source")
    for k, v in extra.items():
        ET.SubElement(src, k).text = str(v)
    for cls, x0, y0, x1, y1, _ in objects:
        o = ET.SubElement(root, "object")
        ET.SubElement(o, "name").text = cls
        ET.SubElement(o, "difficult").text = "0"
        bb = ET.SubElement(o, "bndbox")
        for k, v in zip(("xmin", "ymin", "xmax", "ymax"), (x0, y0, x1, y1)):
            ET.SubElement(bb, k).text = str(int(round(v)))
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def build(tiler: OrthoTiler, boxes: list[Box], out, classes: list[str], block_m: float = 96.0,
          fractions=(0.7, 0.15, 0.15), seed: int = 7, min_visible: float = 0.5, progress=None) -> dict:
    out = Path(out)
    for sub in ("images", "labels", "voc"):
        for s in SPLITS:
            (out / sub / s).mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(exist_ok=True)
    boxes = [b for b in boxes if b.cls in classes]
    tiles = tiler.tiles()
    contents = {t: _tile_boxes(t, boxes, min_visible) for t in tiles}
    positives = {t: len(k) for t, (k, _) in contents.items()}
    pixel_m = abs(tiler.transform.a)
    split_of = spatial_split(tiles, positives, pixel_m, block_m, fractions, seed)
    near = neighbours(tiles)
    cat = {c: i for i, c in enumerate(classes)}
    coco = {s: {"info": {"description": "road markings", "ortho": tiler.path.name, "crs": str(tiler.src.crs)},
                "images": [], "annotations": [],
                "categories": [{"id": i + 1, "name": c} for i, c in enumerate(classes)]} for s in SPLITS}
    rows, ann_id = [], 1
    for n, t in enumerate(tiles):
        split = split_of[t]
        excluded = excluded_pixels(t, split_of, near)
        if excluded.all():
            continue
        kept, blank = _tile_boxes(t, boxes, min_visible, excluded) if excluded.any() else contents[t]
        rgb, _ = tiler.read(t)
        rgb[excluded] = tiler.fill
        for u0, v0, u1, v1 in blank:
            rgb[int(v0):int(np.ceil(v1)), int(u0):int(np.ceil(u1))] = tiler.fill
        Image.fromarray(rgb).save(out / "images" / split / f"{t.name}.png")
        with (out / "labels" / split / f"{t.name}.txt").open("w") as f:
            for cls, x0, y0, x1, y1, _ in kept:
                f.write(f"{cat[cls]} {(x0 + x1) / 2 / t.out:.6f} {(y0 + y1) / 2 / t.out:.6f} "
                        f"{(x1 - x0) / t.out:.6f} {(y1 - y0) / t.out:.6f}\n")
        left, bottom, right, top = tiler.tile_bounds(t)
        window = {"native_col": t.col, "native_row": t.row, "native_size": t.size, "scale": t.scale,
                  "left": round(left, 3), "bottom": round(bottom, 3), "right": round(right, 3), "top": round(top, 3)}
        image_id = len(coco[split]["images"]) + 1
        coco[split]["images"].append({"id": image_id, "file_name": f"images/{split}/{t.name}.png",
                                      "width": t.out, "height": t.out, **window})
        for cls, x0, y0, x1, y1, poly in kept:
            seg = [[round(c, 2) for p in poly for c in p]] if poly else []
            coco[split]["annotations"].append({"id": ann_id, "image_id": image_id, "category_id": cat[cls] + 1,
                                               "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                                               "area": round((x1 - x0) * (y1 - y0), 2), "iscrowd": 0,
                                               "segmentation": seg})
            ann_id += 1
        _voc(out / "voc" / split / f"{t.name}.xml", t.name, t.out, kept, {"database": tiler.path.name, **window})
        rows.append({"name": t.name, "split": split, "boxes": len(kept), "blanked_fragments": len(blank),
                     "excluded_fraction": round(float(excluded.mean()), 3), **window})
        if progress:
            progress(n + 1, len(tiles))
    for s in SPLITS:
        (out / "annotations" / f"instances_{s}.json").write_text(json.dumps(coco[s]))
    with (out / "tiles.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(classes)))
    summary = {s: {"tiles": sum(r["split"] == s for r in rows), "boxes": sum(r["boxes"] for r in rows if r["split"] == s)}
               for s in SPLITS}
    summary["fully_owned_by_stricter_split"] = len(tiles) - len(rows)
    summary["labels_in_classes"] = len(boxes)
    manifest = {"ortho": str(tiler.path), "classes": classes, "tile": t.out if tiles else None,
                "native_size": tiler.size, "stride": tiler.stride, "scale": tiler.size / tiler.out,
                "min_roi_fraction": tiler.min_roi_fraction, "block_m": block_m, "fractions": list(fractions),
                "seed": seed, "min_visible": min_visible, "summary": summary}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest
