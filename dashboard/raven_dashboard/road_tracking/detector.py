"""Road instance segmentation providers used by the dashboard.

Providers implement ``load()`` and ``segment(rgb, floor)``. Results preserve
an instance label per pixel as well as its confidence. Optional dependencies
and credentials are checked only when a provider loads.
"""
from __future__ import annotations

import base64
import json
import os
import threading
from dataclasses import dataclass
from io import BytesIO
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw

MODEL_ID = "facebook/sam3"
OPENAI_MODEL_ID = "gpt-5.4-mini"
SAM_PROMPT = "asphalt road surface"
PROMPT = SAM_PROMPT
SAM_VEHICLE_PROMPT = "cars, vans, trucks and buses"
GRAPH_PROMPT = SAM_PROMPT     # the road graph uses the union as one semantic asphalt-road mask


@dataclass
class RoadSegmentation:
    confidence: np.ndarray
    instances: np.ndarray
    occlusions: np.ndarray | None = None


def _segmentation(confidence: np.ndarray, instances: np.ndarray | None = None,
                  occlusions: np.ndarray | None = None) -> RoadSegmentation:
    confidence = np.asarray(confidence, dtype=np.uint8)
    if instances is None:
        instances = (confidence > 0).astype(np.uint8)
    if occlusions is not None:
        occlusions = np.asarray(occlusions, dtype=bool)
    return RoadSegmentation(confidence, np.asarray(instances, dtype=np.uint8), occlusions)


def use_flash_attention(model, device: str) -> bool:
    """Switch the vision encoder to FlashAttention-2 if possible; otherwise PyTorch's SDPA stays."""
    import torch

    if not device.startswith("cuda") or torch.cuda.get_device_capability(device)[0] < 8:
        return False
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return False
    model.vision_encoder.set_attn_implementation("flash_attention_2")
    return model.vision_encoder.config._attn_implementation == "flash_attention_2"


class Sam3Road:
    def __init__(self, model_id: str = MODEL_ID, device: str | None = None, prompt: str = SAM_PROMPT,
                 detect_vehicles: bool = False):
        self.model_id = model_id
        self.device = device
        self.prompt = prompt
        self.detect_vehicles = detect_vehicles
        self._inference_lock = threading.Lock()

    def load(self) -> str:
        try:
            import torch
            from transformers import Sam3Model, Sam3Processor
        except ImportError as exc:
            raise RuntimeError("SAM 3 needs PyTorch and Transformers: start with `pixi run dashboard` "
                               "(the sam3 environment)") from exc
        from huggingface_hub import get_token

        token = get_token()
        try:
            model = Sam3Model.from_pretrained(self.model_id, token=token)
            processor = Sam3Processor.from_pretrained(self.model_id, token=token)
        except OSError as exc:
            raise RuntimeError(f"could not load {self.model_id}: request access on Hugging Face and run "
                               f"`pixi run hf auth login` ({type(exc).__name__}; see the server log)") from exc
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._torch, self._processor = torch, processor
        self._model = model.to(self.device).eval()
        flash = use_flash_attention(self._model, self.device)
        tokens = processor(text=self.prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode(), self._autocast():
            self._text = self._model.get_text_features(**tokens, return_dict=True)
        self._attention = tokens["attention_mask"]
        if self.detect_vehicles:
            vehicle_tokens = processor(text=SAM_VEHICLE_PROMPT, return_tensors="pt").to(self.device)
            with torch.inference_mode(), self._autocast():
                self._vehicle_text = self._model.get_text_features(**vehicle_tokens, return_dict=True)
            self._vehicle_attention = vehicle_tokens["attention_mask"]
        name = torch.cuda.get_device_name() if self.device.startswith("cuda") else "CPU (slow)"
        return f"SAM 3 on {name}" + (" with FlashAttention-2" if flash else "")

    def _autocast(self):
        cuda = self.device.startswith("cuda")
        return self._torch.autocast("cuda" if cuda else "cpu", dtype=self._torch.float16, enabled=cuda)

    def segment(self, rgb: np.ndarray, floor: float) -> RoadSegmentation:
        with self._inference_lock:
            return self._segment(rgb, floor)

    def _segment(self, rgb: np.ndarray, floor: float) -> RoadSegmentation:
        torch = self._torch
        inputs = self._processor(images=Image.fromarray(rgb), return_tensors="pt").to(self.device)
        with torch.inference_mode(), self._autocast():
            vision = self._model.get_vision_features(pixel_values=inputs["pixel_values"])
            road_output = self._model(vision_embeds=vision, text_embeds=self._text,
                                      attention_mask=self._attention)
            if self.detect_vehicles:
                vehicle_output = self._model(vision_embeds=vision, text_embeds=self._vehicle_text,
                                             attention_mask=self._vehicle_attention)

        def masks(output, threshold):
            for key in ("pred_masks", "pred_boxes", "pred_logits", "presence_logits"):
                setattr(output, key, getattr(output, key).float())
            return self._processor.post_process_instance_segmentation(
                output, threshold=threshold, mask_threshold=0.5, target_sizes=[list(rgb.shape[:2])])[0]

        result = masks(road_output, floor)
        vehicles = masks(vehicle_output, max(floor, 0.4)) if self.detect_vehicles else None
        confidence = np.zeros(rgb.shape[:2], dtype=np.uint8)
        instances = np.zeros(rgb.shape[:2], dtype=np.uint8)
        for instance_id, (score, mask) in enumerate(zip(result["scores"].tolist(), result["masks"]), 1):
            if instance_id > 255:
                break
            selected = mask.bool().cpu().numpy()
            value = round(score * 100)
            better = selected & (value > confidence)
            confidence[better] = value
            instances[better] = instance_id
        occlusions = None
        if vehicles is not None:
            occlusions = np.zeros(rgb.shape[:2], dtype=bool)
            for mask in vehicles["masks"]:
                occlusions |= mask.bool().cpu().numpy()
        return _segmentation(confidence, instances, occlusions)


class OpenAIVisionRoad:
    """Polygon-based road instance proposal using OpenAI's vision API."""

    def __init__(self, model_id: str = OPENAI_MODEL_ID, api_key: str | None = None):
        self.model_id = model_id
        self.api_key = api_key

    def load(self) -> str:
        self.api_key = self.api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise RuntimeError("OpenAI Vision needs OPENAI_API_KEY in the server environment")
        return f"OpenAI Vision ({self.model_id}) · sends analysis chips to OpenAI"

    def segment(self, rgb: np.ndarray, floor: float) -> RoadSegmentation:
        image = Image.fromarray(np.asarray(rgb, dtype=np.uint8), "RGB")
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=90)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        prompt = (
            "Find only vehicle roads with a visible asphalt pavement surface in this aerial "
            "orthophoto. Trace the outer edge of the asphalt itself. Exclude concrete, gravel, "
            "dirt, cycle paths, sidewalks, parking areas, driveways, roofs, shadows, and bare soil. "
            "Return road "
            "instances as closed polygon footprints in image pixel coordinates (x,y), with "
            "the origin at the top left and coordinates from 0 to 1007. Each polygon must "
            "cover one continuous road stretch. Split into a new instance after a clear "
            "turn (about 30 degrees or sharper), at a junction, or where one road branches. "
            "Use several points to follow curved edges. If there is no visible road, return "
            "an empty segments array. Each segment has polygon (array of [x,y] points) and "
            "confidence (0 to 1)."
        )
        output_schema = {
            "type": "object", "additionalProperties": False, "required": ["segments"],
            "properties": {"segments": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "required": ["polygon", "confidence"],
                "properties": {"polygon": {"type": "array", "items": {
                    "type": "array", "items": {"type": "number"}}},
                    "confidence": {"type": "number"}},
            }}},
        }
        body = json.dumps({
            "model": self.model_id, "store": False,
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": f"data:image/jpeg;base64,{encoded}", "detail": "high"},
            ]}],
            "text": {"format": {"type": "json_schema", "name": "road_instances",
                                  "strict": True, "schema": output_schema}},
            "max_output_tokens": 5000,
        }).encode()
        request = Request("https://api.openai.com/v1/responses", data=body, headers={
            "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=120) as response:
                payload = json.loads(response.read())
        except HTTPError as exc:
            detail = exc.read(1000).decode("utf-8", "replace")
            raise RuntimeError(f"OpenAI Vision request failed ({exc.code}): {detail}") from None
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"OpenAI Vision request failed ({type(exc).__name__})") from None

        text = next((part["text"] for item in payload.get("output", []) if item.get("type") == "message"
                     for part in item.get("content", []) if part.get("type") == "output_text"), None)
        if not text:
            raise RuntimeError("OpenAI Vision returned no segmentation output")
        try:
            segments = json.loads(text).get("segments", [])
        except (json.JSONDecodeError, AttributeError):
            raise RuntimeError("OpenAI Vision returned invalid segmentation JSON") from None
        if not isinstance(segments, list):
            raise RuntimeError("OpenAI Vision returned an invalid segments list")

        shape = rgb.shape[:2]
        confidence = np.zeros(shape, dtype=np.uint8)
        instances = np.zeros(shape, dtype=np.uint8)
        for instance_id, segment in enumerate(segments[:255], 1):
            polygon = segment.get("polygon") if isinstance(segment, dict) else None
            if not isinstance(polygon, list) or len(polygon) < 3:
                continue
            try:
                points = [(max(0, min(shape[1] - 1, round(float(p[0])))),
                           max(0, min(shape[0] - 1, round(float(p[1]))))) for p in polygon[:300]]
                score = max(1, min(100, round(float(segment.get("confidence", 0.75)) * 100)))
            except (TypeError, ValueError, IndexError):
                continue
            if len(points) < 3:
                continue
            mask = Image.new("1", (shape[1], shape[0]))
            ImageDraw.Draw(mask).polygon(points, fill=1)
            selected = np.asarray(mask, dtype=bool)
            better = selected & (score > confidence)
            confidence[better] = score
            instances[better] = instance_id
        return _segmentation(confidence, instances)
