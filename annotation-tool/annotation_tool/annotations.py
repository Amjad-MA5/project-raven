"""Local, full-resolution pixel boxes for one TIFF."""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import tempfile
import unicodedata
from pathlib import Path
from uuid import UUID


# Optional provenance of an imported box: "model" until a person edits or confirms it.
SOURCES = ("model", "model-checked")


class Conflict(ValueError):
    """Another editor or a different raster has superseded this edit."""


class AnnotationStore:
    def __init__(self, source, directory: Path):
        path = source.path.resolve()
        stat = path.stat()
        identity = json.dumps([str(path), stat.st_size, stat.st_mtime_ns]).encode()
        image_id = hashlib.sha256(identity).hexdigest()
        self.image = {"id": image_id, "name": path.name, "width": source.width, "height": source.height}
        self.path = directory / f"{path.stem[:64]}-{image_id[:16]}.json"

    @staticmethod
    def _check_class(name):
        if not isinstance(name, str) or not 1 <= len(name) <= 80 or name != name.strip():
            raise ValueError("use a class name of 1 to 80 characters")
        if any(unicodedata.category(ch) in {"Cc", "Cs", "Zl", "Zp"} for ch in name):
            raise ValueError("use a single line of text for the class name")

    def _check_box(self, box):
        if not isinstance(box, dict) or box.keys() - {"class", "angle", "source"} != {"id", "x", "y", "width", "height"}:
            raise ValueError("expected a bounding box")
        if box.get("source", "model") not in SOURCES:
            raise ValueError("box source must be one of " + ", ".join(SOURCES))
        if "class" in box:
            self._check_class(box["class"])
        if not isinstance(box["id"], str) or str(UUID(box["id"])) != box["id"]:
            raise ValueError("invalid box ID")
        x, y, w, h = (box[key] for key in ("x", "y", "width", "height"))
        width, height = self.image["width"], self.image["height"]
        # Local dimensions can exceed one raster axis when a long box is rotated.
        limit = math.hypot(width, height)
        if any(type(n) is not int or not 1 <= n <= limit for n in (w, h)):
            raise ValueError("box dimensions must be positive integer pixels within the image diagonal")
        if any(type(n) not in (int, float) or not -limit <= n <= 2 * limit for n in (x, y)):
            raise ValueError("invalid box position")
        angle = box.get("angle", 0)
        if type(angle) not in (int, float) or not 0 <= angle < 360:
            raise ValueError("box angle must be in [0, 360) degrees")
        radians = math.radians(angle)
        c, s = abs(math.cos(radians)), abs(math.sin(radians))
        rx, ry = (w * c + h * s) / 2, (w * s + h * c) / 2
        cx, cy = x + w / 2, y + h / 2
        eps = 1e-7  # Rotation and boundary clamping use floating-point coordinates.
        if not (rx - eps <= cx <= width - rx + eps and ry - eps <= cy <= height - ry + eps):
            raise ValueError("box outside the image")

    def read(self):
        try:
            contents = self.path.read_bytes()
        except FileNotFoundError:
            return {"image": self.image, "boxes": [], "classes": []}
        try:
            data = json.loads(contents)
            if data["image"] != self.image or not isinstance(data["boxes"], list):
                raise ValueError
            classes = data.setdefault("classes", [])  # Older files contain only geometry.
            if not isinstance(classes, list):
                raise ValueError
            for name in classes:
                self._check_class(name)
            known = set(classes)
            if len(known) != len(classes):
                raise ValueError
            for box in data["boxes"]:
                self._check_box(box)
                if "class" in box and box["class"] not in known:
                    raise ValueError
            if len({b["id"] for b in data["boxes"]}) != len(data["boxes"]):
                raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise OSError("invalid annotation file") from exc
        return data

    def _edit_box(self, data, before, after):
        for box in (before, after):
            if box is not None:
                self._check_box(box)
        if before is None and after is None:
            raise ValueError("empty edit")
        if before and after and before["id"] != after["id"]:
            raise ValueError("an edit must keep the box ID")
        if after and "class" in after and after["class"] not in data["classes"]:
            raise ValueError("create the class before assigning it")
        box_id = (before or after)["id"]
        boxes = {box["id"]: box for box in data["boxes"]}
        current = boxes.get(box_id)
        if current == after:
            return False  # The response to an already committed edit was lost.
        if current != before:
            raise Conflict("This box changed in another session.")
        if after is None:
            del boxes[box_id]
        else:
            boxes[box_id] = after
        data["boxes"] = list(boxes.values())
        return True

    def apply(self, edit):
        if not isinstance(edit, dict) or set(edit) not in ({"image", "before", "after"}, {"image", "add_class"}):
            raise ValueError("expected a box edit or a class name")
        if edit["image"] != self.image["id"]:
            raise Conflict("The server is showing another TIFF.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # The class list and all boxes share one locked, atomic document.
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = self.read()
            if "add_class" in edit:
                name = edit["add_class"]
                self._check_class(name)
                if name in data["classes"]:
                    return
                data["classes"].append(name)
            elif not self._edit_box(data, edit["before"], edit["after"]):
                return
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                             delete=False) as tmp:
                try:
                    json.dump(data, tmp, indent=2)
                    tmp.write("\n")
                    tmp.flush()
                    os.replace(tmp.name, self.path)
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
