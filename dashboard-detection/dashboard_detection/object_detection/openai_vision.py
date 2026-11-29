"""OpenAI Vision arrow proposals from asphalt-masked RGB tiles."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shlex
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from .harness import normalize_result
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = "gpt-5.4-mini"
CONDITIONS = ("good", "faded", "unassessable")
FIELDS = {
    **{key: {"type": "number", "minimum": 0, "maximum": 1000} for key in ("x0", "y0", "x1", "y1")},
    "score": {"type": "number", "minimum": 0, "maximum": 1},
    "condition": {"type": "string", "enum": list(CONDITIONS)},
}
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["arrows"],
    "properties": {"arrows": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": list(FIELDS), "properties": FIELDS,
    }}},
}
PROMPT = (
    "Find each visible painted directional arrow on the asphalt in this overhead orthophoto tile. "
    "Black areas are masked out. Ignore lane lines, lettering, vehicles and non-arrow markings. "
    "Return one tight axis-aligned box per arrow, including branching arrows as one marking. "
    "Use coordinates relative to the entire tile on a 0–1000 scale, with x increasing rightward "
    "and y increasing downward from the upper-left. Return no boxes if there are no visible arrows. "
    "Score is your confidence that the box shows an arrow, independent of paint condition. "
    "Rate each arrow good if its paint is clear and mostly intact, faded if worn or faint, "
    "or unassessable if image quality or occlusion prevents judging the visible arrow's paint."
)


class OpenAIVisionArrows:
    image_handling = "remote"
    class_conditions = CONDITIONS
    classes = ("Arrows",) * len(CONDITIONS)
    roi_buffer_m = 0.0
    batch_size = 1

    def __init__(self, model: str = DEFAULT_MODEL, *, cache_dir: Path | None = None):
        self.model = model
        self.cache_dir = cache_dir if cache_dir is not None else PROJECT_ROOT / "data/detection/openai-cache"
        self.display_name = f"Arrows · OpenAI Vision ({model})"
        self.description = "Finds arrows on the asphalt mask. Hover over a box for its paint condition."

    def load(self) -> str:
        self.api_key = os.environ.get("OPENAI_API_KEY")
        env_path = PROJECT_ROOT / ".env"
        if not self.api_key and env_path.is_file():
            for line in env_path.read_text(encoding="utf-8-sig").splitlines():
                match = re.fullmatch(r"\s*(?:export\s+)?OPENAI_API_KEY\s*=(.*)", line)
                if match:
                    values = shlex.split(match[1], comments=True)
                    if len(values) == 1 and values[0]:
                        self.api_key = values[0]
                        break
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if not self.api_key:
            return f"{self.display_name} · cached tiles only without OPENAI_API_KEY"
        return self.display_name

    def detect(self, images: list[np.ndarray], floor: float) -> list[np.ndarray]:
        return [self._detect_tile(image) if image.any() else np.empty((0, 6)) for image in images]

    def _detect_tile(self, image: np.ndarray) -> np.ndarray:
        buffer = BytesIO()
        Image.fromarray(image).save(buffer, format="JPEG", quality=95)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        body = {
            "model": self.model, "store": False,
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": PROMPT},
                {"type": "input_image", "image_url": f"data:image/jpeg;base64,{encoded}", "detail": "high"},
            ]}],
            "text": {"format": {"type": "json_schema", "name": "road_arrows", "strict": True, "schema": SCHEMA}},
            "max_output_tokens": 4096,
        }
        request_body = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(request_body).hexdigest()
        path = self.cache_dir / digest[:2] / f"{digest}.json"
        try:
            arrows = json.loads(path.read_text(encoding="utf-8"))
            return self._rows(arrows, image)
        except (FileNotFoundError, ValueError, TypeError, KeyError):
            pass
        if not self.api_key:
            raise RuntimeError("An uncached tile needs OPENAI_API_KEY in the server environment or repository .env")
        arrows = self._request(request_body)
        rows = self._rows(arrows, image)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
            temporary = Path(temp.name)
            try:
                json.dump(arrows, temp, allow_nan=False)
                temp.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        return rows

    def _request(self, request_body: bytes) -> list:
        request = Request("https://api.openai.com/v1/responses", data=request_body, headers={
            "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
        }, method="POST")
        try:
            with urlopen(request, timeout=90) as response:
                payload = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"OpenAI Vision request failed (HTTP {exc.code})") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"OpenAI Vision request failed ({type(exc).__name__})") from exc
        output = next((part["text"] for item in payload.get("output", []) if item.get("type") == "message"
                       for part in item.get("content", []) if part.get("type") == "output_text"), None)
        if payload.get("status") != "completed" or not output:
            raise RuntimeError("OpenAI Vision returned incomplete arrow detections")
        return json.loads(output)["arrows"]

    def _rows(self, arrows: list, image: np.ndarray) -> np.ndarray:
        if not isinstance(arrows, list):
            raise ValueError("Expected a list of arrows")
        height, width = image.shape[:2]
        rows = np.array([
            [arrow["x0"] * width / 1000, arrow["y0"] * height / 1000,
             arrow["x1"] * width / 1000, arrow["y1"] * height / 1000,
             arrow["score"], CONDITIONS.index(arrow["condition"])]
            for arrow in arrows
        ], dtype=float).reshape(-1, 6)
        return normalize_result(rows, len(self.classes), height)
