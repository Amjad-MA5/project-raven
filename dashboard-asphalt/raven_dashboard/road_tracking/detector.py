"""Road instance segmentation providers used by the dashboard.

Providers implement ``load()`` and ``segment(rgb, floor)``. Results preserve
an instance label per pixel as well as its confidence. Optional dependencies
and credentials are checked only when a provider loads.
"""
from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
import re
import shlex
import threading
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from .harness import RoadSegmentation, _segmentation, rasterize_polygons

MODEL_ID = "facebook/sam3"
OPENAI_MODEL_ID = "gpt-5.4-mini"
SAM_PROMPT = "asphalt road surface"
PROMPT = SAM_PROMPT
SAM_VEHICLE_PROMPT = "cars, vans, trucks and buses"
GRAPH_PROMPT = SAM_PROMPT     # the road graph uses the union as one semantic asphalt-road mask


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
    display_name = "SAM 3"
    description = "Segments the asphalt road surface locally."
    image_handling = "local"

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

    display_name = "OpenAI Vision · GPT-5.4 mini"
    description = "Traces asphalt edges. Hover over the mask for the tile’s marking condition."
    image_handling = "remote"
    osm_area = True
    marking_conditions = ("good", "faded", "absent", "unassessable")
    project_root = Path(__file__).resolve().parents[3]

    def __init__(self, model_id: str = OPENAI_MODEL_ID, api_key: str | None = None,
                 cache_dir: Path | None = None):
        self.model_id = model_id
        self.api_key = api_key
        self.cache_dir = cache_dir or self.project_root / "data/asphalt-vision"

    def _api_key(self) -> str | None:
        key = self.api_key or os.environ.get("OPENAI_API_KEY")
        if key:
            return key
        try:
            with (self.project_root / ".env").open(encoding="utf-8-sig") as env_file:
                for line in env_file:
                    match = re.fullmatch(r"\s*(?:export\s+)?OPENAI_API_KEY\s*=([^\n]*)", line.rstrip("\n"))
                    if match:
                        try:
                            values = shlex.split(match[1], comments=True)
                        except ValueError:
                            continue
                        if len(values) == 1 and values[0]:
                            return values[0]
        except FileNotFoundError:
            pass
        return None

    def load(self) -> str:
        if not self._api_key():
            return "OpenAI Vision cache available · set OPENAI_API_KEY to analyze new tiles"
        return f"OpenAI Vision ({self.model_id}) · sends uncached analysis chips to OpenAI"

    def segment(self, rgb: np.ndarray, floor: float) -> RoadSegmentation:
        buffer = BytesIO()
        Image.fromarray(rgb).save(buffer, format="JPEG", quality=90)
        jpeg = buffer.getvalue()
        key = hashlib.sha256(f"v1:{self.model_id}:".encode() + jpeg).hexdigest()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cached = self.cache_dir / f"{key}.json"
        # The view worker and area worker can ask for the same chip concurrently.
        with (self.cache_dir / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if cached.exists():
                data = json.loads(cached.read_text())
            else:
                data = self._request(jpeg, rgb.shape[:2])
                temporary = cached.with_suffix(".tmp")
                temporary.write_text(json.dumps(data, separators=(",", ":")))
                temporary.replace(cached)
        proposals = [(item["polygon"], item["confidence"]) for item in data["segments"]]
        result = rasterize_polygons(rgb.shape[:2], proposals)
        result.markings = data["markings"]
        return result

    def _request(self, jpeg: bytes, shape: tuple[int, int]) -> dict:
        api_key = self._api_key()
        if not api_key:
            raise RuntimeError("An uncached OpenAI Vision chip needs OPENAI_API_KEY in the server environment or repository .env")
        encoded = base64.b64encode(jpeg).decode("ascii")
        height, width = shape
        prompt = (
            "Trace the outer edges of asphalt vehicle carriageways in this aerial orthophoto. "
            "Exclude concrete, gravel, dirt, paths, sidewalks, parking, driveways and vehicles. "
            "Follow visible pavement edges, including across shadows where the edge is clear. "
            "Return polygons in image pixels [x,y], origin top left, "
            f"x from 0 to {width - 1}, y from 0 to {height - 1}. "
            "Use only the vertices needed to follow the edges. Return an empty segments array "
            "if no asphalt carriageway is visible. Each polygon has confidence from 0 to 1. "
            "Rate the predominant painted road marking condition on asphalt within the central "
            "75% of the image: good for clear paint, faded for worn or faint paint, absent "
            "when clearly visible pavement has no paint, or unassessable when the road or "
            "paint cannot be judged due to coverage, occlusion or image quality."
        )
        output_schema = {
            "type": "object", "additionalProperties": False, "required": ["segments", "markings"],
            "properties": {
                "markings": {"type": "string", "enum": list(self.marking_conditions)},
                "segments": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["polygon", "confidence"],
                    "properties": {"polygon": {"type": "array", "items": {
                        "type": "array", "items": {"type": "number"}}},
                        "confidence": {"type": "number"}},
                }},
            },
        }
        body = json.dumps({
            "model": self.model_id, "store": False,
            "reasoning": {"effort": "low"},
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": f"data:image/jpeg;base64,{encoded}", "detail": "high"},
            ]}],
            "text": {"format": {"type": "json_schema", "name": "road_instances",
                                  "strict": True, "schema": output_schema}},
            "max_output_tokens": 5000,
        }).encode()
        request = Request("https://api.openai.com/v1/responses", data=body, headers={
            "Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}, method="POST")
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
        if payload.get("status") != "completed" or not text:
            raise RuntimeError("OpenAI Vision returned incomplete segmentation output")
        data = json.loads(text)
        if data["markings"] not in self.marking_conditions:
            raise ValueError("Invalid road marking condition")
        for item in data["segments"]:
            polygon = item["polygon"]
            if (len(polygon) < 3 or not 0 < item["confidence"] <= 1
                    or any(len(point) != 2 or not (0 <= point[0] < width and 0 <= point[1] < height)
                           for point in polygon)):
                raise ValueError("Invalid asphalt polygon")
        return data
