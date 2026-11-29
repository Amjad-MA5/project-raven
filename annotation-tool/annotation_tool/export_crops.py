"""Export annotation-tool boxes as image crops with COCO-style labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from tif_loader import TifSource


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TIFF = (REPO_ROOT / "data/bunte-geotiff/24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff")
DEFAULT_LABELS = Path(__file__).resolve().parents[1] / "labels/broken-white-lines.json"
DEFAULT_OUT = REPO_ROOT / "data/broken-white-line-crops"


def _image_id(source) -> str:
    stat = source.path.stat()
    identity = json.dumps([str(source.path.resolve()), stat.st_size, stat.st_mtime_ns]).encode()
    return hashlib.sha256(identity).hexdigest()


def _polygon(box: dict) -> list[list[float]]:
    """Annotation-tool rotated box corners; x/y are the unrotated top-left."""
    x, y = float(box["x"]), float(box["y"])
    width, height = float(box["width"]), float(box["height"])
    angle = math.radians(float(box.get("angle", 0)))
    c, s = math.cos(angle), math.sin(angle)
    cx, cy = x + width / 2, y + height / 2
    corners = ((-width / 2, -height / 2), (width / 2, -height / 2),
               (width / 2, height / 2), (-width / 2, height / 2))
    return [[cx + c * dx - s * dy, cy + s * dx + c * dy] for dx, dy in corners]


def _crop_pixels(source, x0: int, y0: int, side: int, level: int):
    """Read a square raster window and pad out-of-image areas with black."""
    span = side * level
    x1, y1 = x0 + span, y0 + span
    rgb = np.zeros((side, side, 3), dtype=np.uint8)
    valid = np.zeros((side, side), dtype=bool)
    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(source.width, x1), min(source.height, y1)
    if ix0 >= ix1 or iy0 >= iy1:
        return rgb, valid

    dx0, dy0 = math.ceil((ix0 - x0) / level), math.ceil((iy0 - y0) / level)
    dx1, dy1 = min(side, math.ceil((ix1 - x0) / level)), min(side, math.ceil((iy1 - y0) / level))
    batch = source.pixel_window(iy0, ix0, iy1 - iy0, ix1 - ix0,
                                out_shape=(dy1 - dy0, dx1 - dx0))
    if batch.count < 3:
        raise ValueError("the TIFF must have at least three color bands")
    pixels = np.moveaxis(batch.array[:3], 0, -1)
    if pixels.dtype != np.uint8:
        raise ValueError(f"expected 8-bit TIFF data, received {pixels.dtype}")
    mask = np.asarray(batch.mask, dtype=bool)
    pixels[~mask] = 0
    rgb[dy0:dy1, dx0:dx1] = pixels
    valid[dy0:dy1, dx0:dx1] = mask
    return rgb, valid


def _crop_annotation(box: dict, x0: int, y0: int, side: int, level: int) -> dict:
    polygon = [[(x - x0) / level, (y - y0) / level] for x, y in _polygon(box)]
    truncated = any(x < 0 or y < 0 or x > side or y > side for x, y in polygon)
    for axis, bound, keep_greater in ((0, 0.0, True), (0, float(side), False),
                                      (1, 0.0, True), (1, float(side), False)):
        if not polygon:
            break
        clipped = []
        previous = polygon[-1]
        prev_inside = previous[axis] >= bound if keep_greater else previous[axis] <= bound
        for current in polygon:
            cur_inside = current[axis] >= bound if keep_greater else current[axis] <= bound
            if cur_inside != prev_inside:
                delta = current[axis] - previous[axis]
                if delta:
                    t = (bound - previous[axis]) / delta
                    other = 1 - axis
                    cross = [0.0, 0.0]
                    cross[axis] = bound
                    cross[other] = previous[other] + t * (current[other] - previous[other])
                    clipped.append(cross)
            if cur_inside:
                clipped.append(current)
            previous, prev_inside = current, cur_inside
        polygon = clipped
    if len(polygon) < 3:
        polygon = []
    px = [point[0] for point in polygon]
    py = [point[1] for point in polygon]
    bx0, by0 = max(0.0, min(px)), max(0.0, min(py))
    bx1, by1 = min(float(side), max(px)), min(float(side), max(py))
    return {
        "source_annotation_id": box["id"],
        "category": box.get("class", "unassigned"),
        "bbox_xywh": [bx0, by0, max(0.0, bx1 - bx0), max(0.0, by1 - by0)],
        "segmentation": [value for point in polygon for value in point],
        "angle_degrees": float(box.get("angle", 0)),
        "truncated": truncated,
    }


def _box_polygon_area(flat_points) -> float:
    points = list(zip(flat_points[::2], flat_points[1::2]))
    return abs(sum(points[i][0] * points[(i + 1) % len(points)][1] -
                   points[(i + 1) % len(points)][0] * points[i][1]
                   for i in range(len(points))) / 2)


def _draw_preview(rgb: np.ndarray, annotations: list[dict], focus_id: str, path: Path):
    preview = Image.fromarray(rgb).convert("RGB")
    draw = ImageDraw.Draw(preview)
    for annotation in annotations:
        points = list(zip(annotation["segmentation"][::2], annotation["segmentation"][1::2]))
        color = "#ffcc33" if annotation["source_annotation_id"] == focus_id else "#36e377"
        draw.line(points + [points[0]], fill=color, width=3)
        x, y = points[0]
        draw.text((x + 2, y + 2), annotation["category"], fill=color, stroke_width=1, stroke_fill="black")
    preview.save(path, quality=90)


def export_crops(tiff: str | Path, labels_path: str | Path, out_dir: str | Path, *,
                 side: int = 1008, level: int = 1, class_name: str | None = None,
                 overwrite: bool = False) -> Path:
    """Write one model-sized crop per selected box plus a COCO-style manifest."""
    if side <= 0 or level <= 0:
        raise ValueError("side and level must be positive integers")
    labels_path, out_dir = Path(labels_path).resolve(), Path(out_dir).resolve()
    data = json.loads(labels_path.read_text(encoding="utf-8"))
    image_info = data.get("image", {})
    boxes = data.get("boxes")
    if not isinstance(boxes, list):
        raise ValueError("annotation JSON must contain a boxes list")

    source = TifSource(tiff, keep_open=2)
    if image_info.get("name") != source.path.name:
        raise ValueError(f"labels are for {image_info.get('name')!r}, not {source.path.name!r}")
    if (image_info.get("width"), image_info.get("height")) != (source.width, source.height):
        raise ValueError("annotation image dimensions do not match the TIFF")
    actual_id = _image_id(source)
    if image_info.get("id") != actual_id:
        raise ValueError("annotation image ID does not match this TIFF file; check its path or modification time")

    selected = [box for box in boxes if box.get("class") and
                (class_name is None or box.get("class") == class_name)]
    if not selected:
        raise ValueError(f"no labelled boxes found for class {class_name!r}")
    images_dir, previews_dir = out_dir / "images", out_dir / "previews"
    manifest_path = out_dir / "annotations.coco.json"
    images_dir.mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        existing = [images_dir / f"crop-{box['id']}.png" for box in selected]
        if manifest_path.exists() or any(path.exists() for path in existing):
            raise FileExistsError("crop output already exists; pass --overwrite to replace it")

    categories = sorted({box.get("class", "unassigned") for box in selected})
    category_ids = {name: index + 1 for index, name in enumerate(categories)}
    coco_images, coco_annotations = [], []
    next_annotation_id = 1
    for image_id, focus in enumerate(selected, 1):
        cx = float(focus["x"]) + float(focus["width"]) / 2
        cy = float(focus["y"]) + float(focus["height"]) / 2
        span = side * level
        x0, y0 = round(cx - span / 2), round(cy - span / 2)
        x1, y1 = x0 + span, y0 + span
        rgb, _ = _crop_pixels(source, x0, y0, side, level)
        crop_annotations = []
        for box in boxes:
            if not box.get("class") or (class_name and box.get("class") != class_name):
                continue
            polygon = _polygon(box)
            if max(p[0] for p in polygon) < x0 or min(p[0] for p in polygon) > x1 or \
                    max(p[1] for p in polygon) < y0 or min(p[1] for p in polygon) > y1:
                continue
            cropped = _crop_annotation(box, x0, y0, side, level)
            if len(cropped["segmentation"]) < 6:
                continue
            cropped["is_focus"] = box["id"] == focus["id"]
            crop_annotations.append(cropped)

            segmentation = cropped["segmentation"]
            coco_annotations.append({
                "id": next_annotation_id, "image_id": image_id,
                "category_id": category_ids[cropped["category"]],
                "bbox": cropped["bbox_xywh"], "area": _box_polygon_area(segmentation),
                "segmentation": [segmentation], "iscrowd": 0,
                "source_annotation_id": cropped["source_annotation_id"],
                "is_focus": cropped["is_focus"], "truncated": cropped["truncated"],
                "angle_degrees": cropped["angle_degrees"],
            })
            next_annotation_id += 1

        stem = f"crop-{focus['id']}"
        image_path = images_dir / f"{stem}.png"
        preview_path = previews_dir / f"{stem}.jpg"
        Image.fromarray(rgb).save(image_path)
        _draw_preview(rgb, crop_annotations, focus["id"], preview_path)
        coco_images.append({
            "id": image_id, "file_name": str(image_path.relative_to(out_dir)),
            "width": side, "height": side,
            "preview_file": str(preview_path.relative_to(out_dir)),
            "source_tiff": source.path.name, "source_window_px": [x0, y0, x1, y1],
            "raster_pixels_per_crop_pixel": level,
            "focus_annotation_id": focus["id"],
        })

    manifest = {
        "info": {"description": "Annotation-tool TIFF crops", "source_tiff": source.path.name,
                 "source_image_id": actual_id, "source_crs": str(source.crs),
                 "labels_file": labels_path.name, "side": side, "level": level},
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": [{"id": category_ids[name], "name": name} for name in categories],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    source.close()
    return manifest_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiff", type=Path, default=DEFAULT_TIFF, help="source GeoTIFF")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help="annotation-tool JSON")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output dataset directory")
    parser.add_argument("--class", dest="class_name", help="only export crops for this class")
    parser.add_argument("--side", type=int, default=1008, help="square output image edge in pixels")
    parser.add_argument("--level", type=int, default=1,
                        help="source raster pixels per output pixel (1 = native resolution)")
    parser.add_argument("--overwrite", action="store_true", help="replace existing crop images")
    args = parser.parse_args(argv)
    try:
        manifest = export_crops(args.tiff, args.labels, args.out, side=args.side,
                                level=args.level, class_name=args.class_name,
                                overwrite=args.overwrite)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Wrote crop dataset manifest: {manifest}")
    print(f"Images and overlays: {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
