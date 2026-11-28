"""Loopback-only HTTP server of the dashboard.

  /                          the page (web/index.html)
  /api/info                  raster facts and the analysis grid
  /api/segment?view=x0,y0,x1,y1&level=auto|2|4|8|16
                             queue this view for road segmentation and list its masks (raster pixel coordinates)
  /mask/<level>/<i>/<j>.png  road mask of one chip's core, grey value = score in percent
  /tiles/<z>/<x>/<y>.jpg     256 px map tile at 1 : 2^z
  /overview.jpg              the whole raster, small

The data may not leave the machine: the server binds to 127.0.0.1 and refuses
requests whose Host header is not a loopback name (any port, so a forwarded
port works). Tiles and masks live in memory only.
"""
from __future__ import annotations

import io
import json
import math
import re
import threading
import traceback
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image

from . import grid
from .annotations import AnnotationStore, Conflict
from .detector import PROMPT

PAGE = Path(__file__).with_name("web") / "index.html"
TILE = 256
BACKGROUND = (18, 22, 27)
OVERVIEW_SIDE = 360
MAX_URL = 2000
TILE_PATH = re.compile(r"^/tiles/(\d{1,2})/(\d{1,7})/(\d{1,7})\.jpg$")
COMPARE_PATH = re.compile(r"^/compare/(earlier|difference)/(\d{1,2})/(\d{1,7})/(\d{1,7})\.jpg$")
MASK_PATH = re.compile(r"^/mask/(\d{1,2})/(\d{1,6})/(\d{1,6})\.png$")
HOST = re.compile(r"^(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?$", re.IGNORECASE)


class BadRequest(ValueError):
    pass


def _jpeg(rgb: np.ndarray, quality: int = 85) -> bytes:
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, format="JPEG", quality=quality)
    return out.getvalue()


def _compose(batch) -> np.ndarray:
    bands = batch.array[:3] if batch.count >= 3 else np.repeat(batch.array[:1], 3, axis=0)
    rgb = np.moveaxis(bands, 0, -1).copy()
    rgb[~batch.mask] = BACKGROUND
    return rgb


class Tiles:
    """Map tiles of an 8-bit raster, with a small in-memory cache."""

    def __init__(self, source, coverage, entries: int = 1500):
        if any(d != "uint8" for d in source.dtypes):
            raise ValueError(f"the dashboard shows 8-bit rasters; this one is {', '.join(sorted(set(source.dtypes)))}")
        self.source, self.coverage, self.entries = source, coverage, entries
        self.max_level = max(0, math.ceil(math.log2(max(source.width, source.height) / TILE)))
        self._cache: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self._empty = _jpeg(np.full((TILE, TILE, 3), BACKGROUND, dtype=np.uint8))

    def get(self, z: int, x: int, y: int) -> bytes | None:
        """JPEG bytes, or None for a tile outside the pyramid."""
        if not 0 <= z <= self.max_level:
            return None
        span = TILE << z
        x0, y0 = x * span, y * span
        if not (0 <= x0 < self.source.width and 0 <= y0 < self.source.height):
            return None
        if not self.coverage.has_data(x0, y0, x0 + span, y0 + span):
            return self._empty
        key = (z, x, y)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        width, height = min(span, self.source.width - x0), min(span, self.source.height - y0)
        out_w, out_h = max(1, math.ceil(width / (1 << z))), max(1, math.ceil(height / (1 << z)))
        batch = self.source.pixel_window(y0, x0, height, width, out_shape=(out_h, out_w))
        rgb = np.full((TILE, TILE, 3), BACKGROUND, dtype=np.uint8)
        rgb[:out_h, :out_w] = _compose(batch)
        body = _jpeg(rgb)
        with self._lock:
            self._cache[key] = body
            while len(self._cache) > self.entries:
                self._cache.popitem(last=False)
        return body

    def overview(self) -> bytes:
        scale = OVERVIEW_SIDE / max(self.source.width, self.source.height)
        shape = (max(1, round(self.source.height * scale)), max(1, round(self.source.width * scale)))
        return _jpeg(_compose(self.source.pixel_window(0, 0, self.source.height, self.source.width, out_shape=shape)))


def parse_segment(query: str) -> tuple[tuple, int | None]:
    try:
        params = parse_qs(query, keep_blank_values=True, max_num_fields=4)
    except ValueError:
        raise BadRequest("too many parameters") from None
    extra = set(params) - {"view", "level"}
    if extra:
        raise BadRequest(f"unknown parameter: {', '.join(sorted(extra))}")
    try:
        view = tuple(float(v) for v in params["view"][0].split(","))
    except (KeyError, ValueError):
        raise BadRequest("view=x0,y0,x1,y1 (raster pixels) is required") from None
    if len(view) != 4 or not all(map(math.isfinite, view)) or view[0] >= view[2] or view[1] >= view[3]:
        raise BadRequest("view must be four finite numbers with x0 < x1 and y0 < y1")
    raw_level = params.get("level", ["auto"])[0]
    if raw_level != "auto" and raw_level not in {str(v) for v in grid.LEVELS}:
        raise BadRequest(f"level must be auto or one of {', '.join(map(str, grid.LEVELS))}")
    return view, None if raw_level == "auto" else int(raw_level)


def source_info(source, tiles) -> dict:
    return {"name": source.path.name, "width": source.width, "height": source.height, "crs": source.info["crs"],
            "transform": source.info["transform"], "resolution": source.info["resolution"],
            "tile": TILE, "max_level": tiles.max_level, "levels": list(grid.LEVELS), "core": grid.CORE,
            "prompt": PROMPT}


def make_server(source, tiles: Tiles, analyzer, port: int, *, annotations: AnnotationStore | None = None,
                comparison=None) -> ThreadingHTTPServer:
    metadata = source_info(source, tiles)
    if comparison:
        metadata["comparison"] = {"earlier": comparison.earlier.path.name, "latest": source.path.name}
    info = json.dumps(metadata).encode()
    overview = tiles.overview()

    class Handler(BaseHTTPRequestHandler):
        server_version = "RavenDashboard/1"
        protocol_version = "HTTP/1.1"
        timeout = 60

        def _send(self, status: int, body: bytes, content_type: str):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _error(self, status: int, message: str):
            self._send(status, json.dumps({"error": message}).encode(), "application/json")

        def do_GET(self):
            if not HOST.match(self.headers.get("Host") or ""):
                return self._error(403, "host not allowed: open the dashboard as localhost or 127.0.0.1")
            if len(self.path) > MAX_URL:
                return self._error(414, "request too long")
            url = urlsplit(self.path)
            try:
                if url.path == "/":
                    page = PAGE.read_bytes()
                    if annotations:
                        page = page.replace(b"<!-- annotation assets -->", b'<link rel="stylesheet" href="/boxes.css"><script src="/boxes.js"></script>')
                    return self._send(200, page, "text/html; charset=utf-8")
                if annotations and url.path == "/api/annotations":
                    return self._send(200, json.dumps(annotations.read()).encode(), "application/json")
                if annotations and url.path in {"/boxes.js", "/boxes.css"}:
                    asset = PAGE.parent / url.path[1:]
                    mime = "text/javascript" if asset.suffix == ".js" else "text/css"
                    return self._send(200, asset.read_bytes(), mime)
                if url.path == "/api/info":
                    return self._send(200, info, "application/json")
                if url.path == "/overview.jpg":
                    return self._send(200, overview, "image/jpeg")
                if url.path == "/api/segment":
                    result = analyzer.request(*parse_segment(url.query))
                    return self._send(200, json.dumps(result).encode(), "application/json")
                match = MASK_PATH.match(url.path)
                if match:
                    level, i, j = map(int, match.groups())
                    body = analyzer.mask(grid.Chip(level, i, j))
                    if body is not None:
                        return self._send(200, body, "image/png")
                match = COMPARE_PATH.fullmatch(url.path)
                if comparison and match:
                    mode, z, x, y = match.groups()
                    body = comparison.get(mode, int(z), int(x), int(y))
                    if body is not None:
                        return self._send(200, body, "image/jpeg")
                match = TILE_PATH.match(url.path)
                if match:
                    body = tiles.get(*map(int, match.groups()))
                    if body is not None:
                        return self._send(200, body, "image/jpeg")
                return self._error(404, "not found")
            except BadRequest as exc:
                return self._error(400, str(exc))
            except Exception:                    # never send paths or stack frames to the client
                traceback.print_exc()
                return self._error(500, "internal error; see the server log")

        def do_POST(self):
            self.close_connection = True
            if not annotations or self.path != "/api/annotations":
                return self._error(404, "not found")
            if not HOST.fullmatch(self.headers.get("Host", "")):
                return self._error(403, "host not allowed")
            if self.headers.get_content_type() != "application/json":
                return self._error(415, "expected application/json")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    return self._error(400, "invalid edit length")
                annotations.apply(json.loads(self.rfile.read(length)))
                return self._send(200, b'{}', "application/json")
            except Conflict as exc:
                return self._error(409, str(exc))
            except (ValueError, RecursionError) as exc:
                return self._error(400, str(exc))
            except OSError:
                traceback.print_exc()
                return self._error(500, "Check the labels file and its directory on the server.")

        def log_message(self, fmt, *args):
            if args and str(args[1] if len(args) > 1 else "").startswith(("4", "5")):
                print("dashboard: " + fmt % args, flush=True)

    server = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
    server.daemon_threads = True
    return server
