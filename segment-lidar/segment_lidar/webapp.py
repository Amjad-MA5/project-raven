"""Small local web UI for running segment-lidar on tiles from an indexed LAS/LAZ file."""

from __future__ import annotations

import io
import json
import math
import os
import re
import secrets
import sys
import threading
import traceback
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image

from . import SamLidar, TopView

STATIC = Path(__file__).resolve().parent / "webapp"
MAX_BODY = 64_000
JOB_ID = re.compile(r"[0-9a-f]{10}")
SESSION_ID = re.compile(r"[0-9a-f]{12}")
FILE_NAME = re.compile(r"[A-Za-z0-9_.-]{1,180}")
PALETTE = np.asarray(
    [
        (255, 87, 51),
        (29, 185, 84),
        (64, 156, 255),
        (255, 196, 0),
        (204, 102, 255),
        (0, 205, 209),
        (255, 105, 180),
        (149, 222, 100),
        (255, 140, 0),
        (120, 130, 255),
        (204, 170, 0),
        (0, 170, 130),
    ],
    dtype=np.uint8,
)


class AppError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _png(image: np.ndarray, *, mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(image, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def _slug(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9]+", "-", value.strip()).strip("-").lower()
    return value[:40] or "prompt"


class Backend:
    """Holds one selected tile and runs inference in one background job at a time."""

    def __init__(
        self,
        source,
        output_dir: str | Path,
        *,
        tile_size: float = 60.0,
        stride: float = 50.0,
        resolution: float = 0.1,
        device: str | None = None,
        default_tile: int | None = None,
        max_points: int = 2_000_000,
    ):
        from laz_loader.ondemand import OnDemand

        self.source = source
        self.ondemand = OnDemand(source)
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.tile_size = float(tile_size)
        self.stride = float(stride)
        self.resolution = float(resolution)
        self.default_tile = default_tile
        self.max_points = int(max_points)
        self.device = device
        token = os.environ.get("HF_TOKEN")
        if not token:
            try:
                from huggingface_hub import get_token

                token = get_token()
            except ImportError:
                token = None
        self.model = SamLidar(resolution=self.resolution, device=device, hf_token=token)
        self.current: dict | None = None
        self._loading = False
        self._state_lock = threading.RLock()
        self._jobs_lock = threading.Lock()
        self.jobs: dict[str, dict] = {}
        self.downloads: dict[str, Path] = {}

    def info(self) -> dict:
        source = self.ondemand.source_json()
        bounds = source["bounds"]
        return {
            "name": self.source.path.name,
            "points": source["points"],
            "crs": source.get("crs"),
            "bounds": bounds,
            "default_size": self.tile_size,
            "default_stride": self.stride,
            "default_resolution": self.resolution,
            "default_tile": self.default_tile,
        }

    @staticmethod
    def _valid_grid(size: float, stride: float) -> None:
        if not math.isfinite(size) or not 5 <= size <= 500:
            raise ValueError("tile size must be between 5 and 500 metres")
        if not math.isfinite(stride) or not 1 <= stride <= size:
            raise ValueError("stride must be between 1 metre and the tile size")

    def tiles(self, size: float, stride: float) -> dict:
        self._valid_grid(size, stride)
        result = []
        sc, off = self.source.scale, self.source.offset
        for n, row, col, lo, hi in self.ondemand.tile_list(size, stride):
            result.append(
                {
                    "number": int(n),
                    "row": int(row),
                    "col": int(col),
                    "bounds": [
                        float(lo[0] * sc[0] + off[0]),
                        float(lo[1] * sc[1] + off[1]),
                        float(hi[0] * sc[0] + off[0]),
                        float(hi[1] * sc[1] + off[1]),
                    ],
                    "int_bounds": [list(map(int, lo)), list(map(int, hi))],
                }
            )
        return {"size": size, "stride": stride, "tiles": result}

    def _tile_for(self, number: int, size: float, stride: float):
        self._valid_grid(size, stride)
        if number < 0:
            raise ValueError("tile number must be non-negative")
        for item in self.ondemand.tile_list(size, stride):
            if item[0] == number:
                return item
        raise KeyError(f"tile {number} is not present in this grid")

    def load_tile(self, number: int, size: float, stride: float) -> dict:
        with self._state_lock:
            if self._loading:
                raise AppError(409, "a tile is already loading")
            with self._jobs_lock:
                if any(job["state"] == "running" for job in self.jobs.values()):
                    raise AppError(409, "wait for the current segmentation to finish before loading another tile")
            self._loading = True
        try:
            return self._load_tile(number, size, stride)
        finally:
            with self._state_lock:
                self._loading = False

    def _load_tile(self, number: int, size: float, stride: float) -> dict:
        from laz_loader.ondemand import WindowTooLarge
        item = self._tile_for(number, size, stride)
        _, row, col, lo, hi = item
        try:
            batch = self.source.window(int_bounds=(lo, hi))
        except WindowTooLarge as exc:
            raise AppError(413, str(exc)) from None
        if not len(batch):
            raise KeyError(f"tile {number} contains no points")
        if len(batch) > self.max_points:
            raise AppError(
                413,
                f"tile contains {len(batch):,} points; the limit is {self.max_points:,}. Use a smaller tile or raise --max-points.",
            )

        xyz = batch.xyz()
        if {"red", "green", "blue"}.issubset(batch.dimensions):
            rgb = np.column_stack((batch.field("red"), batch.field("green"), batch.field("blue")))
            scale = 255.0 if rgb.size and rgb.max() <= 255 else 65535.0
            points = np.column_stack((xyz, rgb / scale))
        else:
            points = xyz

        span = xyz[:, :2].max(axis=0) - xyz[:, :2].min(axis=0)
        width, height = np.floor(span / self.resolution + 1e-9).astype(np.int64) + 1
        if width > 4096 or height > 4096 or width * height > 16_000_000:
            raise AppError(413, "the projected image would exceed 16 megapixels; use a coarser --resolution")
        image = TopView().cloud_to_image(points, self.resolution)
        sid = secrets.token_hex(6)
        meta = {
            "number": int(number),
            "row": int(row),
            "col": int(col),
            "bounds": [
                float(lo[0] * self.source.scale[0] + self.source.offset[0]),
                float(lo[1] * self.source.scale[1] + self.source.offset[1]),
                float(hi[0] * self.source.scale[0] + self.source.offset[0]),
                float(hi[1] * self.source.scale[1] + self.source.offset[1]),
            ],
        }
        session = {
            "id": sid,
            "batch": batch,
            "points": points,
            "image": image,
            "rgb_png": _png(image),
            "overlay_png": None,
            "meta": meta,
        }
        with self._state_lock:
            self.current = session
        return {
            "sid": sid,
            "tile": meta,
            "points": len(batch),
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "resolution": self.resolution,
            "rgb": {"available": points.shape[1] == 6, "max": int(image.max(initial=0))},
        }

    def image(self, sid: str, kind: str) -> bytes:
        with self._state_lock:
            current = self.current
            if current is None or current["id"] != sid:
                raise KeyError("tile session expired; load the tile again")
            if kind == "rgb":
                return current["rgb_png"]
            if kind == "overlay" and current["overlay_png"] is not None:
                return current["overlay_png"]
        raise KeyError("no segmentation overlay is available yet")

    def _new_job(self, fn) -> str:
        with self._jobs_lock:
            if any(job["state"] == "running" for job in self.jobs.values()):
                raise AppError(409, "a segmentation job is already running")
            jid = secrets.token_hex(5)
            job = {"state": "running", "log": ["Starting SAM 3 segmentation…"], "result": None, "error": None}
            self.jobs[jid] = job

        def log(message: str) -> None:
            with self._jobs_lock:
                job["log"].append(str(message))

        def run() -> None:
            try:
                result = fn(log)
                with self._jobs_lock:
                    job["result"] = result
                    job["state"] = "done"
            except Exception as exc:
                traceback.print_exc()
                with self._jobs_lock:
                    job["error"] = f"{type(exc).__name__}: {exc}"
                    job["log"].append("ERROR " + job["error"])
                    job["state"] = "error"

        threading.Thread(target=run, daemon=True).start()
        return jid

    def start_segmentation(
        self,
        sid: str,
        prompt: str,
        boxes,
        score_threshold: float,
        mask_threshold: float,
        mode: str = "prompted",
        automatic_options: dict | None = None,
    ) -> str:
        if not isinstance(prompt, str):
            raise ValueError("prompt must be text")
        if mode not in ("prompted", "automatic"):
            raise ValueError("mode must be prompted or automatic")
        if not math.isfinite(score_threshold) or not 0 <= score_threshold <= 1:
            raise ValueError("score threshold must be between 0 and 1")
        if not math.isfinite(mask_threshold) or not 0 <= mask_threshold <= 1:
            raise ValueError("mask threshold must be between 0 and 1")
        if boxes is not None and (not isinstance(boxes, list) or len(boxes) > 32):
            raise ValueError("boxes must be a list with at most 32 boxes")
        if mode == "prompted" and not prompt.strip() and not boxes:
            raise ValueError("enter a text prompt or draw a box first")
        if mode == "automatic" and (prompt.strip() or boxes):
            raise ValueError("automatic mask generation does not use text or box prompts")
        if automatic_options is None:
            automatic_options = {}
        if not isinstance(automatic_options, dict):
            raise ValueError("automatic settings must be an object")
        allowed_options = {"points_per_crop", "points_per_batch", "pred_iou_thresh", "stability_score_thresh"}
        unknown = set(automatic_options) - allowed_options
        if unknown:
            raise ValueError(f"unknown automatic settings: {', '.join(sorted(unknown))}")
        options = {
            "points_per_crop": int(automatic_options.get("points_per_crop", 32)),
            "points_per_batch": int(automatic_options.get("points_per_batch", 16)),
            "pred_iou_thresh": float(automatic_options.get("pred_iou_thresh", 0.65)),
            "stability_score_thresh": float(automatic_options.get("stability_score_thresh", 0.7)),
        }
        if not 1 <= options["points_per_crop"] <= 128:
            raise ValueError("points per crop must be between 1 and 128")
        if not 1 <= options["points_per_batch"] <= 64:
            raise ValueError("points per batch must be between 1 and 64")
        for key in ("pred_iou_thresh", "stability_score_thresh"):
            if not math.isfinite(options[key]) or not 0 <= options[key] <= 1:
                raise ValueError(f"{key} must be between 0 and 1")
        with self._state_lock:
            if self._loading:
                raise AppError(409, "wait for the tile to finish loading before segmenting")
            if self.current is None or self.current["id"] != sid:
                raise KeyError("tile session expired; load the tile again")
            return self._new_job(
                lambda log: self._segment(
                    sid, prompt, boxes, score_threshold, mask_threshold, mode, options, log
                )
            )

    def _segment(
        self,
        sid: str,
        prompt: str,
        boxes,
        score_threshold: float,
        mask_threshold: float,
        mode: str,
        automatic_options: dict,
        log,
    ) -> dict:
        with self._state_lock:
            session = self.current
            if session is None or session["id"] != sid:
                raise KeyError("tile session expired; load the tile again")

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        prompt_slug = _slug(prompt or "everything")
        stem = f"{self.source.path.stem}-tile-{session['meta']['number']}-{prompt_slug}-{stamp}"
        rgb_path = self.output_dir / f"{stem}-rgb.tif"
        labels_path = self.output_dir / f"{stem}-labels.tif"
        overlay_path = self.output_dir / f"{stem}-overlay.png"
        output_path = self.output_dir / f"{stem}-segmented.laz"
        summary_path = self.output_dir / f"{stem}-summary.json"

        self.model.text_prompt.score_threshold = score_threshold
        self.model.text_prompt.mask_threshold = mask_threshold
        for name, value in automatic_options.items():
            setattr(self.model.automatic_masks, name, value)
        log(f"Projecting {len(session['batch']):,} points to {session['image'].shape[1]} × {session['image'].shape[0]} pixels.")
        task = "automatic mask generation" if mode == "automatic" else "prompted segmentation"
        log(f"Loading facebook/sam3 and running {task}; CPU inference can take several minutes.")
        started = datetime.now(timezone.utc)
        ids, labels, image = self.model.segment(
            session["points"],
            view=TopView(),
            image_path=str(rgb_path),
            labels_path=str(labels_path),
            prompt=prompt or None,
            boxes=np.asarray(boxes, dtype=np.float64) if boxes else None,
        )

        mask_ids = [int(value) for value in np.unique(labels) if value > 0]
        rgba = np.zeros((*labels.shape, 4), dtype=np.uint8)
        instances = []
        xyz = session["batch"].xyz()
        for mask_id in mask_ids:
            color = PALETTE[(mask_id - 1) % len(PALETTE)]
            pixel_mask = labels == mask_id
            rgba[pixel_mask, :3] = color
            rgba[pixel_mask, 3] = 150
            point_mask = ids == mask_id
            count = int(point_mask.sum())
            row = {"id": mask_id, "pixels": int(pixel_mask.sum()), "points": count}
            if count:
                points = xyz[point_mask]
                low, high = points.min(axis=0), points.max(axis=0)
                row["bounds"] = [*map(float, low), *map(float, high)]
            instances.append(row)
        overlay_bytes = _png(rgba, mode="RGBA")
        overlay_path.write_bytes(overlay_bytes)

        log("Writing a segmented LAZ with the original point fields, CRS, and order.")
        las = session["batch"].to_laspy()
        import laspy

        if "segment_id" in las.point_format.dimension_names:
            las.segment_id = ids.astype(np.int32, copy=False)
        else:
            las.add_extra_dim(laspy.ExtraBytesParams(name="segment_id", type=np.int32))
            las.segment_id = ids.astype(np.int32, copy=False)
        las.write(output_path)

        elapsed = (datetime.now(timezone.utc) - started).total_seconds()
        summary = {
            "source": self.source.path.name,
            "tile": session["meta"],
            "prompt": prompt,
            "mode": mode,
            "automatic_settings": automatic_options if mode == "automatic" else None,
            "resolution_m": self.resolution,
            "score_threshold": score_threshold,
            "mask_threshold": mask_threshold,
            "points": len(session["batch"]),
            "image_width": int(image.shape[1]),
            "image_height": int(image.shape[0]),
            "instances": instances,
            "labelled_points": int((ids > 0).sum()),
            "unlabelled_points": int((ids <= 0).sum()),
            "elapsed_seconds": elapsed,
            "model": "facebook/sam3",
        }
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        files = {
            "rgb": rgb_path,
            "labels": labels_path,
            "overlay": overlay_path,
            "segmented": output_path,
            "summary": summary_path,
        }
        with self._state_lock:
            if self.current and self.current["id"] == sid:
                self.current["overlay_png"] = overlay_bytes
        with self._jobs_lock:
            self.downloads.update({path.name: path for path in files.values()})
        log(f"Done: {len(instances)} masks, {summary['labelled_points']:,} labelled points, {elapsed:.1f} s.")
        return {"summary": summary, "files": {key: f"/download/{path.name}" for key, path in files.items()}}

    def job(self, jid: str, since: int = 0) -> dict | None:
        if not JOB_ID.fullmatch(jid):
            return None
        with self._jobs_lock:
            item = self.jobs.get(jid)
            if item is None:
                return None
            return {
                "state": item["state"],
                "log": item["log"][max(0, since) :],
                "n_log": len(item["log"]),
                "result": item["result"],
                "error": item["error"],
            }

    def download(self, name: str) -> Path:
        if not FILE_NAME.fullmatch(name):
            raise KeyError("not found")
        with self._jobs_lock:
            path = self.downloads.get(name)
        if path is None or not path.is_file() or path.parent.resolve() != self.output_dir:
            raise KeyError("not found")
        return path


def make_handler(backend: Backend, allowed_hosts=()):
    exact = {host.lower() for host in allowed_hosts if not host.startswith(".")}
    suffixes = tuple(host.lower() for host in allowed_hosts if host.startswith("."))

    class Handler(BaseHTTPRequestHandler):
        server_version = "segment-lidar-webapp"

        def log_message(self, fmt, *args):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

        def _send(self, status: int, body: bytes, content_type: str, extra: dict | None = None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for name, value in (extra or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload):
            self._send(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

        def _host_ok(self) -> bool:
            raw = (self.headers.get("Host") or "").lower()
            host = raw.rsplit(":", 1)[0].strip("[]")
            return host in {"localhost", "127.0.0.1", "::1"} or host in exact or any(host.endswith(s) for s in suffixes)

        def _error(self, exc: Exception):
            if isinstance(exc, AppError):
                status = exc.status
                message = str(exc)
            elif isinstance(exc, KeyError):
                status = 404
                message = str(exc.args[0]) if exc.args else "not found"
            elif isinstance(exc, (ValueError, TypeError)):
                status = 400
                message = str(exc)
            else:
                status = 500
                message = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            self._json(status, {"error": message})

        def do_GET(self):
            if not self._host_ok():
                return self._json(403, {"error": "This app only accepts requests addressed to localhost. Open it at http://localhost:<port>."})
            parsed = urlsplit(self.path)
            path = parsed.path
            try:
                if path in ("/", "/index.html"):
                    return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
                match = re.fullmatch(r"/static/(index\.js|style\.css)", path)
                if match:
                    filename = match.group(1)
                    content_type = "text/javascript; charset=utf-8" if filename.endswith(".js") else "text/css; charset=utf-8"
                    return self._send(200, (STATIC / filename).read_bytes(), content_type)
                if path == "/api/info":
                    return self._json(200, backend.info())
                if path == "/api/tiles":
                    query = parse_qs(parsed.query)
                    size = float(query.get("size", [backend.tile_size])[0])
                    stride = float(query.get("stride", [backend.stride])[0])
                    return self._json(200, backend.tiles(size, stride))
                match = re.fullmatch(r"/api/image/([0-9a-f]{12})/(rgb|overlay)\.png", path)
                if match:
                    return self._send(200, backend.image(match.group(1), match.group(2)), "image/png")
                match = re.fullmatch(r"/api/job/([0-9a-f]{10})", path)
                if match:
                    since = int(parse_qs(parsed.query).get("since", ["0"])[0])
                    job = backend.job(match.group(1), since)
                    return self._json(200, job) if job else self._json(404, {"error": "unknown job"})
                match = re.fullmatch(r"/download/([A-Za-z0-9_.-]+)", path)
                if match:
                    file = backend.download(match.group(1))
                    ctype = "application/octet-stream" if file.suffix in (".laz", ".tif") else "application/json" if file.suffix == ".json" else "image/png"
                    return self._send(200, file.read_bytes(), ctype, {"Content-Disposition": f'attachment; filename="{file.name}"'})
                return self._json(404, {"error": "not found"})
            except Exception as exc:
                self._error(exc)

        def do_POST(self):
            if not self._host_ok():
                return self._json(403, {"error": "This app only accepts requests addressed to localhost. Open it at http://localhost:<port>."})
            if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
                return self._json(415, {"error": "Content-Type must be application/json"})
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self.close_connection = True
                return self._json(400, {"error": "bad Content-Length"})
            if length < 0:
                self.close_connection = True
                return self._json(400, {"error": "bad Content-Length"})
            if length > MAX_BODY:
                self.close_connection = True
                return self._send(413, b'{"error":"request too large"}', "application/json", {"Connection": "close"})
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(data, dict):
                    raise ValueError("JSON object expected")
                if urlsplit(self.path).path == "/api/load":
                    result = backend.load_tile(int(data["tile"]), float(data["size"]), float(data["stride"]))
                    return self._json(200, result)
                if urlsplit(self.path).path == "/api/segment":
                    sid = str(data.get("sid", ""))
                    if not SESSION_ID.fullmatch(sid):
                        raise ValueError("missing or malformed tile session")
                    jid = backend.start_segmentation(
                        sid,
                        data.get("prompt", ""),
                        data.get("boxes"),
                        float(data.get("score_threshold", 0.5)),
                        float(data.get("mask_threshold", 0.5)),
                        str(data.get("mode", "prompted")),
                        data.get("automatic_settings"),
                    )
                    return self._json(202, {"job": jid})
                return self._json(404, {"error": "not found"})
            except Exception as exc:
                self._error(exc)

    return Handler


def serve(backend: Backend, port: int = 8766, bind: str = "127.0.0.1", allowed_hosts=()):
    server = ThreadingHTTPServer((bind, port), make_handler(backend, allowed_hosts))
    server.daemon_threads = True
    return server
