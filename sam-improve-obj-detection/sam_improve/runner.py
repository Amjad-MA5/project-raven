"""SAM 3 inference with text and same-chip box exemplars."""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .tiling import CHIP, Chip, label_box_in_chip, labels_in_chip_core, read_chip


def _canonical_hash(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()


def _raster_id(source) -> str:
    stat = source.path.stat()
    identity = json.dumps([str(source.path.resolve()), stat.st_size, stat.st_mtime_ns],
                          separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(identity).hexdigest()


def _polygon_from_mask(mask: np.ndarray, chip: Chip) -> list[list[float]]:
    from skimage.measure import approximate_polygon, find_contours

    contours = find_contours(np.pad(mask.astype(np.uint8), 1), 0.5)
    if not contours:
        return []
    contour = max(contours, key=len)
    contour = approximate_polygon(contour, tolerance=0.75) - 1.0
    x0, y0, _, _ = chip.window
    # Contours are (row, col); add half a pixel to convert sample centres to
    # raster-edge coordinates, matching annotation-tool's pixel geometry.
    return [[float(x0 + (col + 0.5) * chip.level),
             float(y0 + (row + 0.5) * chip.level)] for row, col in contour]


def _axis_lengths(points: list[list[float]], transform) -> tuple[float, float]:
    if len(points) < 3:
        return 0.0, 0.0
    xy = np.asarray([transform * (p[0], p[1]) for p in points], dtype=np.float64)
    xy -= xy.mean(axis=0)
    if len(xy) > 5000:
        xy = xy[np.linspace(0, len(xy) - 1, 5000, dtype=int)]
    _, vectors = np.linalg.eigh(np.cov(xy, rowvar=False))
    projections = xy @ vectors
    spans = np.ptp(projections, axis=0)
    return float(spans.max()), float(spans.min())


def _detection(score: float, mask: np.ndarray, chip: Chip, transform: tuple,
               raster_width: int, raster_height: int) -> dict | None:
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return None
    polygon = _polygon_from_mask(mask, chip)
    if len(polygon) < 4:
        return None
    polygon_world = [[float((transform * (point[0], point[1]))[0]),
                      float((transform * (point[0], point[1]))[1])] for point in polygon]
    x0, y0, _, _ = chip.window
    centroid = [float(x0 + (cols.mean() + 0.5) * chip.level),
                float(y0 + (rows.mean() + 0.5) * chip.level)]
    affine = transform
    world = affine * (centroid[0], centroid[1])
    px = [p[0] for p in polygon]
    py = [p[1] for p in polygon]
    cx0, cy0, cx1, cy1 = chip.core
    long_m, short_m = _axis_lengths(polygon, affine)
    return {
        "score": float(score), "centroid_px": centroid,
        "centroid_world": [float(world[0]), float(world[1])],
        "polygon_px": polygon, "polygon_world": polygon_world,
        "bbox_xyxy": [min(px), min(py), max(px), max(py)],
        "long_axis_m": long_m, "short_axis_m": short_m,
        "mask_pixels": int(len(rows)),
        "in_core": cx0 <= centroid[0] < cx1 and cy0 <= centroid[1] < cy1,
        "in_raster": 0 <= centroid[0] < raster_width and 0 <= centroid[1] < raster_height,
    }


class Sam3ObjectDetector:
    """SAM 3 wrapper for the Hugging Face Transformers processor API."""

    def __init__(self, model_id: str = "facebook/sam3", device: str | None = None):
        self.model_id = model_id
        self.device = device

    def load(self) -> str:
        try:
            import torch
            from transformers import Sam3Model, Sam3Processor
        except ImportError as exc:
            raise RuntimeError("SAM 3 needs the `sam3` Pixi environment") from exc
        from huggingface_hub import get_token

        token = get_token()
        try:
            self._model = Sam3Model.from_pretrained(self.model_id, token=token)
            self._processor = Sam3Processor.from_pretrained(self.model_id, token=token)
        except OSError as exc:
            raise RuntimeError(
                f"could not load {self.model_id}; accept its Hugging Face terms and run `pixi run hf auth login` "
                f"({type(exc).__name__})"
            ) from exc
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._torch = torch
        self._model = self._model.to(self.device).eval()
        try:
            from raven_dashboard.road_tracking.detector import use_flash_attention
            use_flash_attention(self._model, self.device)
        except (ImportError, AttributeError, RuntimeError):
            pass
        device_name = torch.cuda.get_device_name() if self.device.startswith("cuda") else "CPU (slow)"
        return f"SAM 3 on {device_name}"

    def predict(self, rgb: np.ndarray, text: str | None, boxes: list, floor: float = 0.05) -> list[tuple[float, np.ndarray]]:
        torch = self._torch
        kwargs = {"images": Image.fromarray(rgb), "return_tensors": "pt"}
        if text:
            kwargs["text"] = text
        if boxes:
            kwargs["input_boxes"] = [[list(box) for box in boxes]]
            kwargs["input_boxes_labels"] = [[1] * len(boxes)]
        inputs = self._processor(**kwargs).to(self.device)
        with torch.inference_mode(), torch.autocast(
            "cuda" if self.device.startswith("cuda") else "cpu",
            dtype=torch.float16, enabled=self.device.startswith("cuda"),
        ):
            output = self._model(**inputs)
        for key in ("pred_masks", "pred_boxes", "pred_logits", "presence_logits"):
            value = getattr(output, key, None)
            if value is not None:
                setattr(output, key, value.float())
        post = self._processor.post_process_instance_segmentation(
            output, threshold=floor, mask_threshold=0.5,
            target_sizes=[[int(rgb.shape[0]), int(rgb.shape[1])]],
        )[0]
        return [(float(score), np.asarray(mask.bool().cpu(), dtype=bool))
                for score, mask in zip(post.get("scores", []), post.get("masks", []))]


def _preview(pixels, labels, detections, path: Path) -> None:
    image = Image.fromarray(pixels.rgb).convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for label in labels:
        x0, y0, _, _ = pixels.chip.window
        pts = [((x - x0) / pixels.chip.level, (y - y0) / pixels.chip.level)
               for x, y in label.polygon_px]
        draw.line(pts + [pts[0]], fill=(30, 230, 90, 255), width=2)
    for detection in detections:
        x0, y0, _, _ = pixels.chip.window
        pts = [((x - x0) / pixels.chip.level, (y - y0) / pixels.chip.level)
               for x, y in detection["polygon_px"]]
        draw.line(pts + [pts[0]], fill=(255, 50, 50, 230), width=2)
    Image.alpha_composite(image, layer).convert("RGB").save(path)


def infer_chips(source, chips: list[Chip], labels, detector: Sam3ObjectDetector,
                out_dir: str | Path, *, mode: str = "text",
                text: str | None = "dashed white road marking", floor: float = 0.05,
                max_detections: int = 100):
    """Run selected chips as a stream, storing resumable raw JSON and previews."""
    if mode not in {"text", "box", "text-box"}:
        raise ValueError("mode must be text, box or text-box")
    out_dir = Path(out_dir)
    raster_id = _raster_id(source)
    for chip in chips:
        pixels = read_chip(source, chip)
        local_labels = labels_in_chip_core(labels, chip)
        boxes = [label_box_in_chip(label, chip) for label in local_labels] if mode in {"box", "text-box"} else []
        prompt_text = text if mode in {"text", "text-box"} else None
        config = {"raster_id": raster_id, "model_id": detector.model_id,
                  "chip_id": chip.id, "level": chip.level,
                  "mode": mode, "text": prompt_text, "boxes": boxes,
                  "box_labels": [1] * len(boxes), "score_floor": floor,
                  "mask_threshold": 0.5, "max_detections": max_detections}
        config_hash = _canonical_hash(config)
        safe_id = chip.id.replace("/", "_")
        cache_path = out_dir / "raw" / safe_id / f"{config_hash}.json"
        preview = out_dir / "qualitative" / f"{safe_id}-{config_hash[:10]}.png"
        if cache_path.exists():
            result = json.loads(cache_path.read_text(encoding="utf-8"))
            if not preview.exists():
                _preview(pixels, local_labels, result.get("detections", []), preview)
            result["preview"] = str(preview)
            result["raw_path"] = str(cache_path)
            yield result
            continue

        started = time.perf_counter()
        predictions = detector.predict(pixels.rgb, prompt_text, boxes, floor)
        detections = []
        for score, mask in predictions[:max_detections]:
            mask &= pixels.valid
            record = _detection(score, mask, chip, source.transform, source.width, source.height)
            if record:
                detections.append(record)
        result = {"chip_id": chip.id, "level": chip.level, "mode": mode, "text": prompt_text,
                  "exemplar_label_ids": [label.id for label in local_labels],
                  "config_hash": config_hash, "raster_id": raster_id, "model_id": detector.model_id,
                  "seconds": time.perf_counter() - started, "detections": detections,
                  "preview": str(preview), "raw_path": str(cache_path)}
        preview.parent.mkdir(parents=True, exist_ok=True)
        _preview(pixels, local_labels, detections, preview)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"{chip.id}: {len(detections)} masks in {result['seconds']:.2f}s -> {preview}", flush=True)
        yield result


def infer_label_chips(source, labels, detector: Sam3ObjectDetector, out_dir: str | Path,
                      *, level: int = 1, mode: str = "text-box",
                      text: str | None = "dashed white road marking", floor: float = 0.05,
                      max_detections: int = 100):
    """Explore the labelled chip neighbourhoods; this is not an evaluation."""
    from .tiling import chips_for_labels

    return infer_chips(source, chips_for_labels(labels, level), labels, detector, out_dir,
                       mode=mode, text=text, floor=floor, max_detections=max_detections)

