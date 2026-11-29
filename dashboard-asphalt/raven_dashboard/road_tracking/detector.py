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
from PIL import Image, ImageDraw, ImageFilter

from .harness import RoadSegmentation, _segmentation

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
        with self._inference_lock:
            if not hasattr(self, "_load_message"):
                self._load_message = self._load()
            return self._load_message

    def _load(self) -> str:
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
    """Select a local SAM 3 mask and classify markings with OpenAI Vision."""

    display_name = "SAM 3 + OpenAI Vision · GPT-5.4 mini"
    description = "Reviews SAM 3 asphalt masks. Hover over the mask for the tile’s marking condition."
    image_handling = "remote"
    osm_area = True
    cache_version = 2
    review_token_budget = 1024
    fill_unidentified_vehicles = True
    marking_conditions = ("good", "faded", "absent", "unassessable")
    project_root = Path(__file__).resolve().parents[3]

    def __init__(self, sam3: Sam3Road, model_id: str = OPENAI_MODEL_ID, api_key: str | None = None,
                 cache_dir: Path | None = None):
        self.model_id = model_id
        self.api_key = api_key
        self.sam3 = sam3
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
        # Version the candidate generation and review prompt together with the model IDs.
        identity = (self.cache_version, self.model_id, self.sam3.model_id, self.sam3.prompt,
                    self.sam3.detect_vehicles, rgb.shape, floor)
        digest = hashlib.sha256(repr(identity).encode())
        digest.update(np.ascontiguousarray(rgb))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cached = self.cache_dir / f"{digest.hexdigest()}.npz"
        # Map and area workers share the selected mask, including when review rejects it.
        with (self.cache_dir / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if cached.exists():
                with np.load(cached, allow_pickle=False) as data:
                    occlusions = data["occlusions"]
                    result = RoadSegmentation(data["confidence"], data["instances"],
                                              occlusions if occlusions.size else None,
                                              data["markings"].item())
            else:
                result = self._review(rgb, floor)
                temporary = cached.with_suffix(".tmp")
                with temporary.open("wb") as output:
                    np.savez_compressed(output, confidence=result.confidence, instances=result.instances,
                                        occlusions=result.occlusions if result.occlusions is not None else
                                        np.empty(0, dtype=bool), markings=result.markings)
                temporary.replace(cached)
        return self._paint_vehicle_holes(result, fill_unidentified=self.fill_unidentified_vehicles)

    @staticmethod
    def _paint_vehicle_holes(result: RoadSegmentation, *, fill_unidentified: bool = True) -> RoadSegmentation:
        """Restore enclosed vehicle-sized gaps and bridge detected vehicles at road edges."""
        from scipy import ndimage as ndi

        vehicles = result.occlusions
        road = result.confidence > 0
        if vehicles is not None:
            road &= ~vehicles
        holes = ndi.binary_fill_holes(road) & ~road
        fill = np.zeros_like(road)
        if fill_unidentified and holes.any():
            labels, count = ndi.label(holes)
            sizes = np.bincount(labels.ravel())
            vehicle_sized = np.zeros(count + 1, dtype=bool)
            for label, bounds in enumerate(ndi.find_objects(labels), 1):
                rows, cols = bounds
                height, width = rows.stop - rows.start, cols.stop - cols.start
                if sizes[label] <= 3000 and max(height, width) <= 100:
                    vehicle_sized[label] = True
                elif sizes[label] <= 7000 and max(height, width) <= 230:
                    # Test longer gaps in their own orientation so diagonal trucks qualify.
                    points = np.argwhere(labels[bounds] == label)
                    _, axes = np.linalg.eigh(np.cov(points, rowvar=False))
                    short, long = np.ptp(points @ axes, axis=0) + 1
                    vehicle_sized[label] = (short <= 42 and long <= 230
                                            and sizes[label] >= 0.68 * short * long)
            fill = vehicle_sized[labels]

        if vehicles is not None and vehicles.any() and road.any():
            from skimage.morphology import isotropic_closing

            # Keep the extra fill on detected vehicle pixels and within the local road shape.
            bridged = isotropic_closing(road, radius=25)
            fill |= vehicles & (holes | bridged)
        if not fill.any():
            return result

        nearest = ndi.distance_transform_edt(~road, return_distances=False, return_indices=True)
        rows, cols = nearest[:, fill]
        result.confidence[fill] = result.confidence[rows, cols]
        result.instances[fill] = result.instances[rows, cols]
        if vehicles is not None:
            result.occlusions = vehicles & ~fill
        return result

    def _review(self, rgb: np.ndarray, floor: float) -> RoadSegmentation:
        self.sam3.load()
        result = self.sam3.segment(rgb, floor)
        full = result.confidence > 0
        if result.occlusions is not None:
            full &= ~result.occlusions
        if not full.any():
            result.markings = "unassessable"
            return result

        candidates = [full]
        strong = full & (result.confidence >= 65)
        if strong.any() and np.count_nonzero(strong) <= 0.9 * np.count_nonzero(full):
            candidates.append(strong)

        overlay = Image.fromarray(rgb).copy()
        draw = ImageDraw.Draw(overlay)
        colors = ("cyan", "yellow")
        for index, mask in enumerate(candidates):
            # Draw only outlines so road paint remains visible.
            interior = np.asarray(Image.fromarray(mask).convert("L").filter(ImageFilter.MinFilter(5))) > 0
            draw.bitmap((0, 0), Image.fromarray(mask & ~interior), fill=colors[index])
            x = 12 + index * 90
            draw.rectangle((x, 12, x + 85, 32), fill="black")
            draw.text((x + 3, 15), f"{index + 1}: {colors[index]}", fill=colors[index])
        buffer = BytesIO()
        overlay.save(buffer, format="JPEG", quality=92)
        choice, markings = self._request(buffer.getvalue(), len(candidates))
        selected = candidates[choice - 1] if choice else np.zeros(full.shape, dtype=bool)
        return RoadSegmentation(np.where(selected, result.confidence, 0),
                                np.where(selected, result.instances, 0),
                                result.occlusions, markings)

    def _request(self, jpeg: bytes, count: int) -> tuple[int, str]:
        prompt = (
            "Review the numbered colored outlines of candidate asphalt carriageway masks in this aerial image. "
            f"Choose the candidate ID from 1 to {count} that best follows visible asphalt vehicle roads. "
            "Prefer coverage of the road through the central 75% of the image, excluding gravel, fields, "
            "cycle paths and other off-road areas. Choose 0 if none is acceptable. Do not draw a boundary. "
            "Also rate the predominant painted road markings in the central 75%: good for clear paint, "
            "faded for faint or worn paint, absent for clearly visible pavement without paint, or "
            "unassessable when road or paint cannot be judged."
        )
        output_schema = {
            "type": "object", "additionalProperties": False, "required": ["choice", "markings"],
            "properties": {
                "choice": {"type": "integer", "enum": list(range(count + 1))},
                "markings": {"type": "string", "enum": list(self.marking_conditions)},
            },
        }
        data = self._request_review(jpeg, prompt, output_schema)
        choice, markings = data["choice"], data["markings"]
        if type(choice) is not int or not 0 <= choice <= count or markings not in self.marking_conditions:
            raise ValueError("Invalid road-mask review")
        return choice, markings

    def _request_review(self, jpeg: bytes, prompt: str, output_schema: dict) -> dict:
        api_key = self._api_key()
        if not api_key:
            raise RuntimeError("An uncached OpenAI Vision chip needs OPENAI_API_KEY in the server environment or repository .env")
        encoded = base64.b64encode(jpeg).decode("ascii")
        body = {
            "model": self.model_id, "store": False,
            "reasoning": {"effort": "low"},
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": f"data:image/jpeg;base64,{encoded}", "detail": "high"},
            ]}],
            "text": {"format": {"type": "json_schema", "name": "road_mask_review",
                                  "strict": True, "schema": output_schema}},
        }
        for budget in (self.review_token_budget, 4096):
            body["max_output_tokens"] = budget
            payload = self._post_review(body, api_key)
            status = payload.get("status")
            reason = (payload.get("incomplete_details") or {}).get("reason")
            if status != "incomplete" or reason != "max_output_tokens":
                break

        if status != "completed":
            error = (payload.get("error") or {}).get("code")
            detail = reason or error or "no reason supplied"
            raise RuntimeError(f"OpenAI Vision review ended with status {status}: {detail}")

        parts = [part for item in payload.get("output", []) if item.get("type") == "message"
                 for part in item.get("content", [])]
        if any(part.get("type") == "refusal" for part in parts):
            raise RuntimeError("OpenAI Vision refused the road-mask review")
        output = "".join(part.get("text", "") for part in parts if part.get("type") == "output_text")
        if not output:
            raise RuntimeError("OpenAI Vision completed the review without returning a decision")
        return json.loads(output)

    @staticmethod
    def _post_review(body: dict, api_key: str) -> dict:
        request = Request("https://api.openai.com/v1/responses", data=json.dumps(body).encode(), headers={
            "Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=120) as response:
                return json.loads(response.read())
        except HTTPError as exc:
            detail = exc.read(1000).decode("utf-8", "replace")
            raise RuntimeError(f"OpenAI Vision request failed ({exc.code}): {detail}") from None
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"OpenAI Vision request failed ({type(exc).__name__})") from None

class StrictOpenAIVisionRoad(OpenAIVisionRoad):
    """Review parts of SAM 3 instances independently for visible asphalt."""

    display_name = "SAM 3 + OpenAI Vision · Strict asphalt"
    description = "Keeps only regions GPT identifies as asphalt. Hover over the mask for marking condition."
    cache_version = 3
    review_token_budget = 2048
    fill_unidentified_vehicles = False

    def _review(self, rgb: np.ndarray, floor: float) -> RoadSegmentation:
        self.sam3.load()
        result = self.sam3.segment(rgb, floor)
        visible = result.confidence > 0
        if result.occlusions is not None:
            visible &= ~result.occlusions
        instances = np.where(visible, result.instances, 0)

        # Review large instances in smaller regions so soil on one end cannot
        # pass review merely because the other end is paved.
        height, width = visible.shape
        regions = []
        for instance in np.unique(instances[visible]):
            rows, cols = np.nonzero(visible & (instances == instance))
            if rows.size < 64:
                continue
            if max(np.ptp(rows), np.ptp(cols)) <= min(height, width) // 3:
                regions.append((rows, cols))
                continue
            cells = (3 * rows // height) * 3 + 3 * cols // width
            for cell in np.unique(cells):
                part = cells == cell
                if np.count_nonzero(part) >= 64:
                    regions.append((rows[part], cols[part]))
        regions.sort(key=lambda part: part[0].size, reverse=True)
        regions = regions[:16]

        confidence = np.zeros_like(result.confidence)
        kept_instances = np.zeros_like(result.instances)
        if not regions:
            return RoadSegmentation(confidence, kept_instances, result.occlusions, "unassessable")

        overlay = Image.fromarray(rgb).copy()
        draw = ImageDraw.Draw(overlay)
        colors = ("cyan", "yellow", "magenta", "lime")
        for index, (rows, cols) in enumerate(regions, 1):
            color = colors[(index - 1) % len(colors)]
            top, left = rows.min(), cols.min()
            mask = np.zeros((rows.max() - top + 1, cols.max() - left + 1), dtype=bool)
            mask[rows - top, cols - left] = True
            image = Image.fromarray(mask).convert("L")
            interior = np.asarray(image.filter(ImageFilter.MinFilter(5))) > 0
            outline = mask & ~interior
            outline[[0, -1], :] |= mask[[0, -1], :]
            outline[:, [0, -1]] |= mask[:, [0, -1]]
            draw.bitmap((left, top), Image.fromarray(outline), fill=color)
            nearest = np.argmin((rows - rows.mean()) ** 2 + (cols - cols.mean()) ** 2)
            x, y = int(cols[nearest]), int(rows[nearest])
            draw.text((x, y), str(index), fill=color, stroke_width=2, stroke_fill="black", anchor="mm")

        buffer = BytesIO()
        overlay.save(buffer, format="JPEG", quality=92)
        accepted, markings = self._review_material(buffer.getvalue(), len(regions))
        for index in accepted:
            rows, cols = regions[index - 1]
            confidence[rows, cols] = result.confidence[rows, cols]
            kept_instances[rows, cols] = result.instances[rows, cols]
        return RoadSegmentation(confidence, kept_instances, result.occlusions,
                                markings if accepted else "unassessable")

    def _review_material(self, jpeg: bytes, count: int) -> tuple[list[int], str]:
        prompt = (
            f"Independently inspect the numbered outlined regions 1 to {count} in this aerial image. "
            "Accept a region only if it follows a vehicle carriageway and its surface is clearly finished asphalt. "
            "Reject bare or compacted soil, graded roadbeds, aggregate, gravel, concrete, cycle paths, and mixed or uncertain regions. "
            "A smooth or road-shaped strip, tire tracks, and construction alignment are not proof of asphalt. "
            "Look for continuous laid pavement texture and a defined pavement edge. Painted lines can support "
            "the decision but asphalt may be unmarked. Return all accepted IDs, or an empty list. "
            "For accepted asphalt in the central 75% of the tile, rate markings as good for clear paint, "
            "faded for worn paint, absent for clearly visible pavement without paint, or unassessable otherwise."
        )
        schema = {
            "type": "object", "additionalProperties": False, "required": ["accepted", "markings"],
            "properties": {
                "accepted": {"type": "array", "items": {"type": "integer", "enum": list(range(1, count + 1))}},
                "markings": {"type": "string", "enum": list(self.marking_conditions)},
            },
        }
        data = self._request_review(jpeg, prompt, schema)
        accepted, markings = data["accepted"], data["markings"]
        if (not isinstance(accepted, list) or any(type(index) is not int or not 1 <= index <= count
                                                  for index in accepted)
                or markings not in self.marking_conditions):
            raise ValueError("Invalid asphalt material review")
        return accepted, markings
