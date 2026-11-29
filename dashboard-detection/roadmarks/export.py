"""Write detections: JSON (native pixels + world bounds), GeoJSON, CSV, and TIFF-annotator boxes."""
from __future__ import annotations

import csv
import json
import uuid
from pathlib import Path

from .boxes import Box

NAMESPACE = uuid.UUID("0d3c1f52-9a0e-4b7c-8d51-6c2f7e4a1b90")


def records(boxes: list[Box], transform, crs) -> list[dict]:
    out = []
    for b in boxes:
        left, bottom, right, top = b.world(transform)
        out.append({"class": b.cls, "score": round(b.score, 4),
                    "x0": round(b.x0, 2), "y0": round(b.y0, 2), "x1": round(b.x1, 2), "y1": round(b.y1, 2),
                    "left": round(left, 3), "bottom": round(bottom, 3), "right": round(right, 3), "top": round(top, 3),
                    "crs": str(crs)})
    return out


def write_all(boxes: list[Box], prefix, transform, crs, image: dict | None = None) -> list[Path]:
    """Writes ``<prefix>.json``, ``.geojson``, ``.csv`` and (with ``image``) ``.annotator.json``."""
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    rec = records(boxes, transform, crs)
    paths = [prefix.with_suffix(".json"), prefix.with_suffix(".geojson"), prefix.with_suffix(".csv")]
    paths[0].write_text(json.dumps({"crs": str(crs), "pixel_space": "native orthophoto pixels (col, row)",
                                    "detections": rec}, indent=1))
    feats = [{"type": "Feature", "properties": {"class": r["class"], "score": r["score"]},
              "geometry": {"type": "Polygon", "coordinates": [[[r["left"], r["bottom"]], [r["right"], r["bottom"]],
                                                                [r["right"], r["top"]], [r["left"], r["top"]],
                                                                [r["left"], r["bottom"]]]]}} for r in rec]
    paths[1].write_text(json.dumps({"type": "FeatureCollection",
                                    "crs": {"type": "name", "properties": {"name": str(crs)}}, "features": feats}))
    with paths[2].open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rec[0]) if rec else ["class"])
        w.writeheader()
        w.writerows(rec)
    if image is not None:
        paths.append(prefix.with_suffix(".annotator.json"))
        paths[-1].write_text(json.dumps({"image": image, "boxes": annotator_boxes(boxes)}, indent=1))
    return paths


def annotator_boxes(boxes: list[Box]) -> list[dict]:
    """Boxes in the TIFF annotator's schema, tagged ``source: model`` for review."""
    out = []
    for b in boxes:
        x0, y0 = int(round(b.x0)), int(round(b.y0))
        w, h = max(1, int(round(b.x1)) - x0), max(1, int(round(b.y1)) - y0)
        key = f"{b.cls}:{x0}:{y0}:{w}:{h}"
        out.append({"id": str(uuid.uuid5(NAMESPACE, key)), "x": x0, "y": y0, "width": w, "height": h,
                    "class": b.cls, "source": "model"})
    return out
