"""Loopback-only HTTP server of the dashboard.

  /                          the page (web/index.html)
  /api/info                  raster facts and the registered detection methods
  /api/design                the design surface's lines (raster pixel coordinates)
  /api/detections?view=x0,y0,x1,y1&date=latest|earlier&score=0.6&model=<registered-id>
                             boxes and counts of one survey; the method starts running, this view first
  /tiles/<z>/<x>/<y>.jpg     256 px map tile at 1 : 2^z
  /compare/{earlier,difference}/<z>/<x>/<y>.jpg
                             earlier survey or visual RGB difference, aligned to the latest raster
  /overview.jpg              the whole raster, small
  /api/invoice/contract      contract items billed per piece
  /api/count                 (POST) the objects of the latest survey, frozen for an invoice
  /api/invoice               (POST) draft invoice for counted objects
  /api/invoice/<id>/<file>   invoice.html, invoice.x89, measurement.json, objects.geojson

Views and boxes are in pixels of the latest raster. The server binds to 127.0.0.1 and refuses requests whose
Host header is not a loopback name (any port, so a forwarded port works). Tiles and boxes live in memory only.
Method metadata in ``/api/info`` describes each method and whether its image tiles leave the machine.
Counts and invoices are held in memory too. Nothing is written to disk.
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
from affine import Affine
from PIL import Image
from raven_api.contract import ApiError

from .object_detection.harness import input_spec

PAGE = Path(__file__).with_name("web") / "index.html"
TILE = 256
BACKGROUND = (18, 22, 27)
OVERVIEW_SIDE = 360
MAX_URL = 2000
MAX_BODY = 1 << 20
INVOICE_PATH = re.compile(r"^/api/invoice/(inv-[0-9a-f]{12})/([a-z0-9.]{1,32})$")
TILE_PATH = re.compile(r"^/tiles/(\d{1,2})/(\d{1,7})/(\d{1,7})\.jpg$")
COMPARE_PATH = re.compile(r"^/compare/(earlier|difference)/(\d{1,2})/(\d{1,7})/(\d{1,7})\.jpg$")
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


def parse_detections(query: str, default_model: str) -> tuple[str, str, tuple, float]:
    """``(method, date, view in raster pixels, minimum score)`` of a /api/detections request."""
    try:
        params = parse_qs(query, keep_blank_values=True, max_num_fields=4)
    except ValueError:
        raise BadRequest("too many parameters") from None
    extra = set(params) - {"model", "date", "view", "score"}
    if extra:
        raise BadRequest(f"unknown parameter: {', '.join(sorted(extra))}")
    date = params.get("date", ["latest"])[0]
    if date not in {"latest", "earlier"}:
        raise BadRequest("date must be latest or earlier")
    try:
        view = tuple(float(v) for v in params["view"][0].split(","))
        score = float(params.get("score", ["0"])[0])
    except (KeyError, ValueError):
        raise BadRequest("view=x0,y0,x1,y1 (raster pixels) is required; score is a number") from None
    if len(view) != 4 or not all(map(math.isfinite, view)) or view[0] >= view[2] or view[1] >= view[3]:
        raise BadRequest("view must be four finite numbers with x0 < x1 and y0 < y1")
    if not 0 <= score <= 1:
        raise BadRequest("score must be between 0 and 1")
    return params.get("model", [default_model])[0], date, view, score


def boxes_in_pixels(result: dict, transform: Affine) -> dict:
    """Replace each box's world bounds with ``x0, y0, x1, y1`` in pixels of the raster with ``transform``."""
    inverse = ~transform
    boxes = []
    for b in result["boxes"]:
        (xa, ya), (xb, yb) = inverse @ (b["left"], b["top"]), inverse @ (b["right"], b["bottom"])
        boxes.append({"cls": b["cls"], "score": b["score"], "x0": round(min(xa, xb), 1),
                      "y0": round(min(ya, yb), 1), "x1": round(max(xa, xb), 1), "y1": round(max(ya, yb), 1)})
        if "condition" in b:
            boxes[-1]["condition"] = b["condition"]
    return {**result, "boxes": boxes}


def source_info(source, tiles, design=None, comparison=None) -> dict:
    return {"design": None if design is None else {"name": design["name"]},
            "comparison": None if comparison is None else {
                "earlier": comparison.earlier.path.name, "latest": source.path.name},
            "name": source.path.name, "width": source.width, "height": source.height, "crs": source.info["crs"],
            "transform": source.info["transform"], "resolution": source.info["resolution"],
            "tile": TILE, "max_level": tiles.max_level}


def make_server(source, tiles: Tiles, analyzer, port: int, design: dict | None = None,
                comparison=None, invoicing=None) -> ThreadingHTTPServer:
    """``analyzer`` is an ``object_detection.analyzer.Analyzer`` whose "latest" survey is ``source``.

    ``design`` is ``{"name": file name, "lines": design.load_lines(...)}`` or None; ``invoicing`` an
    ``invoicing.Invoicing`` of the same analyzer, or None.
    """
    facts = source_info(source, tiles, design, comparison)
    facts["detectors"] = [{
        "id": key,
        "name": getattr(model, "display_name", None) or key,
        "description": getattr(model, "description", "Object detection method."),
        "image_handling": getattr(model, "image_handling", "unspecified"),
        "gsd_m": input_spec(model).gsd,
    } for key, model in analyzer.detectors.items()]
    facts["default_detector"] = analyzer.default_model
    facts["score_floor"] = analyzer.floor
    facts["surveys"] = {key: survey.label for key, survey in analyzer.surveys.items()}
    facts["invoicing"] = invoicing is not None
    info = json.dumps(facts).encode()
    design_body = None if design is None else json.dumps(design).encode()
    raster = Affine(*source.info["transform"][:6])
    overview = tiles.overview()

    class Handler(BaseHTTPRequestHandler):
        server_version = "DetectionDashboard/1"
        protocol_version = "HTTP/1.1"
        timeout = 60

        def _send(self, status: int, body: bytes, content_type: str, headers: dict | None = None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for name, value in (headers or {}).items():
                self.send_header(name, value)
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
                    return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if url.path == "/api/info":
                    return self._send(200, info, "application/json")
                if url.path == "/api/invoice/contract" and invoicing is not None:
                    return self._send(200, json.dumps(invoicing.contract()).encode(), "application/json")
                if (match := INVOICE_PATH.fullmatch(url.path)) and invoicing is not None:
                    if (found := invoicing.document(*match.groups())) is None:
                        return self._error(404, "this invoice is no longer available: create it again")
                    body, kind, name = found
                    headers = {"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"} \
                        if match[2].endswith(".html") else {"Content-Disposition": f'attachment; filename="{name}"'}
                    return self._send(200, body, kind, headers)
                if url.path == "/api/design" and design_body is not None:
                    return self._send(200, design_body, "application/json")
                if url.path == "/overview.jpg":
                    return self._send(200, overview, "image/jpeg")
                if url.path == "/api/detections":
                    model, date, (x0, y0, x1, y1), score = parse_detections(url.query, analyzer.default_model)
                    if model not in analyzer.detectors:
                        raise BadRequest(f"unknown detection method: {model}")
                    if date not in analyzer.surveys:
                        return self._error(404, f"there is no {date} survey")
                    corners = [raster @ p for p in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
                    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
                    result = analyzer.request((min(xs), min(ys), max(xs), max(ys)), date, score, model)
                    return self._send(200, json.dumps(boxes_in_pixels(result, raster)).encode(), "application/json")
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

        def _refuse(self, status: int, message: str):
            self.close_connection = True              # the body may be unread
            self._error(status, message)

        def do_POST(self):
            if not HOST.match(self.headers.get("Host") or ""):
                return self._refuse(403, "host not allowed: open the dashboard as localhost or 127.0.0.1")
            action = {"/api/count": ("count", 200), "/api/invoice": ("create", 201)}.get(urlsplit(self.path).path)
            if action is None or invoicing is None:
                return self._refuse(404, "not found")
            # another website cannot send this type here without a preflight, which is not answered
            if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
                return self._refuse(415, "send application/json")
            length = self.headers.get("Content-Length", "")
            if not length.isdigit() or not 1 <= int(length) <= MAX_BODY:
                return self._refuse(400, f"the body must hold 1 to {MAX_BODY} bytes")
            try:
                payload = json.loads(self.rfile.read(int(length)))
                answer = getattr(invoicing, action[0])(payload)
                return self._send(action[1], json.dumps(answer).encode(), "application/json")
            except ApiError as exc:
                return self._error(exc.status, exc.message)
            except ValueError as exc:
                return self._error(400, str(exc))
            except Exception:
                traceback.print_exc()
                return self._error(500, "internal error; see the server log")

        def log_message(self, fmt, *args):
            if args and str(args[1] if len(args) > 1 else "").startswith(("4", "5")):
                print("dashboard: " + fmt % args, flush=True)

    server = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
    server.daemon_threads = True
    return server
