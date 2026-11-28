"""Local, full-resolution pixel boxes for one TIFF."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path
from uuid import UUID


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

    def _check_box(self, box):
        if not isinstance(box, dict) or set(box) != {"id", "x", "y", "width", "height"}:
            raise ValueError("expected a bounding box")
        if not isinstance(box["id"], str) or str(UUID(box["id"])) != box["id"]:
            raise ValueError("invalid box ID")
        x, y, w, h = (box[key] for key in ("x", "y", "width", "height"))
        if any(type(value) is not int for value in (x, y, w, h)):
            raise ValueError("box coordinates must be integer pixels")
        if not (0 <= x < x + w <= self.image["width"] and 0 <= y < y + h <= self.image["height"]):
            raise ValueError("box outside the image")

    def read(self):
        try:
            contents = self.path.read_bytes()
        except FileNotFoundError:
            return {"image": self.image, "boxes": []}
        try:
            data = json.loads(contents)
            if data["image"] != self.image or not isinstance(data["boxes"], list):
                raise ValueError
            for box in data["boxes"]:
                self._check_box(box)
            if len({b["id"] for b in data["boxes"]}) != len(data["boxes"]):
                raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise OSError("invalid annotation file") from exc
        return data

    def apply(self, edit):
        if not isinstance(edit, dict) or set(edit) != {"image", "before", "after"}:
            raise ValueError("expected one annotation edit")
        if edit["image"] != self.image["id"]:
            raise Conflict("The server is showing another TIFF.")
        before, after = edit["before"], edit["after"]
        for box in (before, after):
            if box is not None:
                self._check_box(box)
        if before is None and after is None:
            raise ValueError("empty edit")
        if before and after and before["id"] != after["id"]:
            raise ValueError("an edit must keep the box ID")
        box_id = (before or after)["id"]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Server threads and other annotator processes can edit the same image.
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = self.read()
            boxes = {box["id"]: box for box in data["boxes"]}
            current = boxes.get(box_id)
            if current == after:
                return  # The response to an already committed edit was lost.
            if current != before:
                raise Conflict("This box changed in another session.")
            if after is None:
                del boxes[box_id]
            else:
                boxes[box_id] = after
            data["boxes"] = list(boxes.values())
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                             delete=False) as tmp:
                try:
                    json.dump(data, tmp, indent=2)
                    tmp.write("\n")
                    tmp.flush()
                    os.replace(tmp.name, self.path)
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
