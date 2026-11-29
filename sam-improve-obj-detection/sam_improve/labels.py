"""Read annotation-tool boxes and convert them to image and map geometry."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class LabelBox:
    id: str
    class_name: str
    # Annotation-tool x/y mark the top-left of the unrotated rectangle.
    x: float
    y: float
    width: float
    height: float
    angle: float
    polygon_px: tuple[tuple[float, float], ...]
    polygon_world: tuple[tuple[float, float], ...]
    bbox_xyxy: tuple[float, float, float, float]
    center_px: tuple[float, float]
    center_world: tuple[float, float]
    long_axis_m: float
    short_axis_m: float

    def to_dict(self) -> dict:
        return asdict(self)


def rotated_box_polygon(box: dict) -> tuple[tuple[float, float], ...]:
    """Return the annotation rectangle corners in raster-pixel coordinates.

    The annotator rotates in canvas coordinates (positive y points down), so a
    positive angle appears clockwise. Rotation is about the box centre.
    """
    x, y, width, height = (float(box[k]) for k in ("x", "y", "width", "height"))
    angle = math.radians(float(box.get("angle", 0)))
    c, s = math.cos(angle), math.sin(angle)
    cx, cy = x + width / 2, y + height / 2
    corners = ((-width / 2, -height / 2), (width / 2, -height / 2),
               (width / 2, height / 2), (-width / 2, height / 2))
    return tuple((cx + c * dx - s * dy, cy + s * dx + c * dy) for dx, dy in corners)


def _world(transform, point: tuple[float, float]) -> tuple[float, float]:
    wx, wy = transform * point
    return float(wx), float(wy)


def _distance(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def read_labels(path: str | Path, source, class_name: str | None = None,
                *, annotation_image_name: str | None = None) -> tuple[dict, list[LabelBox]]:
    """Read labels after checking they belong to ``source``'s TIFF.

    Annotation-tool image IDs are stat-derived IDs, not content hashes. The
    stable checks available to downstream jobs are therefore the source name
    and the full raster dimensions; the original ID is retained as provenance.
    """
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    image = data.get("image", {})
    expected_name = annotation_image_name or source.path.name
    if image.get("name") != expected_name:
        raise ValueError(f"labels are for {image.get('name')!r}, expected {expected_name!r}")
    if (image.get("width"), image.get("height")) != (source.width, source.height):
        raise ValueError("label dimensions do not match the TIFF")
    if not isinstance(data.get("boxes"), list):
        raise ValueError("annotation JSON has no boxes list")

    labels = []
    for box in data["boxes"]:
        name = box.get("class")
        if class_name and name != class_name:
            continue
        if not name:
            continue
        polygon = rotated_box_polygon(box)
        world = tuple(_world(source.transform, p) for p in polygon)
        center = (float(box["x"]) + float(box["width"]) / 2,
                  float(box["y"]) + float(box["height"]) / 2)
        # World-axis dimensions follow the actual rotated edges, including any
        # affine scale, rotation or shear in the raster transform.
        side_a = _distance(world[0], world[1])
        side_b = _distance(world[1], world[2])
        labels.append(LabelBox(
            id=box["id"], class_name=name, x=float(box["x"]), y=float(box["y"]),
            width=float(box["width"]), height=float(box["height"]),
            angle=float(box.get("angle", 0)), polygon_px=polygon,
            polygon_world=world,
            bbox_xyxy=(min(p[0] for p in polygon), min(p[1] for p in polygon),
                       max(p[0] for p in polygon), max(p[1] for p in polygon)),
            center_px=center, center_world=_world(source.transform, center),
            long_axis_m=max(side_a, side_b), short_axis_m=min(side_a, side_b),
        ))
    return data, labels

