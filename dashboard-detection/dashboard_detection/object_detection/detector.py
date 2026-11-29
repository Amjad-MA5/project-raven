"""The built-in detection methods. See ``harness.py`` for the contract and ``METHODS.md`` for adding one."""
from __future__ import annotations

from pathlib import Path

from .harness import FLOOR, GSD, OVERLAP, TILE


class YoloModel:
    """Local Ultralytics YOLO detection weights."""

    image_handling = "local"

    def __init__(self, weights, *, display_name: str, description: str = "Local YOLO object detection.",
                 gsd: float = GSD, tile: int = TILE, overlap: int = OVERLAP):
        self.weights = Path(weights).expanduser()
        self.display_name, self.description = display_name, description
        self.gsd, self.tile, self.overlap = gsd, tile, overlap
        self.classes: list[str] = []
        self._detector = None

    def load(self) -> str:
        if not self.weights.is_file():
            raise RuntimeError(f"model weights not found: {self.weights}")
        try:
            from roadmarks import YoloDetector
            self._detector = YoloDetector(self.weights, conf=FLOOR, imgsz=self.tile)
        except ImportError as exc:
            raise RuntimeError("YOLO needs Ultralytics: start with `pixi run dashboard-detection`") from exc
        self.classes = list(self._detector.classes)
        found = ", ".join(self.classes) if len(self.classes) <= 6 else f"{len(self.classes)} classes"
        return f"{self.display_name} · {found}"

    def detect(self, images, floor: float):
        self._detector.conf = floor
        return self._detector.predict(images)
