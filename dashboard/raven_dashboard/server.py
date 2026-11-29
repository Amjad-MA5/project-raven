"""Loopback-only HTTP server of the dashboard.

  /                          the page (web/index.html)
  /api/info                  raster facts and the analysis grid
  /api/design                the design surface's lines (raster pixel coordinates)
  /api/segment?view=x0,y0,x1,y1&level=auto|2|4|8|16&model=sam3|openai|graph
                             queue this view for road-instance segmentation
  /api/tracks and /api/tracks.geojson    road instances found so far, or the precomputed stretches
  /mask/<model>/<level>/<i>/<j>.png      confidence map for one chip's core
  /instances/<model>/<level>/<i>/<j>.png instance labels for one chip's core
  /tiles/<z>/<x>/<y>.jpg     256 px map tile at 1 : 2^z
  /compare/earlier/<z>/<x>/<y>.jpg and /compare/difference/<z>/<x>/<y>.jpg
                             earlier survey or visual RGB difference, aligned to the latest raster
  /overview.jpg              the whole raster, small
  /api/marks?date=latest|earlier&view=x0,y0,x1,y1[&score=0.6]
                             road-marking boxes and counts of one survey (marks.py, always running in the
                             background); view and boxes in pixels of the latest raster
  /api/marks/export?date=latest|earlier[&score=0.25]
                             every box of one survey in world coordinates (the rasters' CRS), with the file
                             name and size of its orthophoto, for the processing API (no pixels, no paths)

The server binds to 127.0.0.1 and refuses requests whose Host header is not a
loopback name (any port, so a forwarded port works). Tiles and masks live in
memory only. If OpenAI Vision is selected, analyzed image chips are sent to the
OpenAI API; SAM 3 runs locally.

With a precomputed road graph (``--roads``) the model "graph" answers from it: its
instance PNGs hold stretch ids as red + 256 * green, and it is the default model.
Nothing is written to disk in either mode.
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

from affine import Affine

from .road_tracking import grid
from .road_tracking.detector import PROMPT

PAGE = Path(__file__).with_name("web") / "index.html"
TILE = 256
BACKGROUND = (18, 22, 27)
OVERVIEW_SIDE = 360
MAX_URL = 2000
TILE_PATH = re.compile(r"^/tiles/(\d{1,2})/(\d{1,7})/(\d{1,7})\.jpg$")
COMPARE_PATH = re.compile(r"^/compare/(earlier|difference)/(\d{1,2})/(\d{1,7})/(\d{1,7})\.jpg$")
MASK_PATH = re.compile(r"^/mask/(?:([a-z0-9-]+)/)?(\d{1,2})/(\d{1,6})/(\d{1,6})\.png$")
INSTANCE_PATH = re.compile(r"^/instances/(?:([a-z0-9-]+)/)?(\d{1,2})/(\d{1,6})/(\d{1,6})\.png$")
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
    extra = set(params) - {"view", "level", "model"}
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
    model = params.get("model", ["sam3"])[0]
    if model not in {"sam3", "openai", "graph"}:
        raise BadRequest("model must be sam3, openai or graph")
    return view, None if raw_level == "auto" else int(raw_level)


def parse_marks(query: str) -> tuple[str, tuple, float]:
    """``(date, view in raster pixels, minimum score)`` of a /api/marks request."""
    try:
        params = parse_qs(query, keep_blank_values=True, max_num_fields=4)
    except ValueError:
        raise BadRequest("too many parameters") from None
    extra = set(params) - {"date", "view", "score"}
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
    return date, view, score


def parse_export(query: str) -> tuple[str, float]:
    """``(date, minimum score)`` of a /api/marks/export request."""
    try:
        params = parse_qs(query, keep_blank_values=True, max_num_fields=3)
    except ValueError:
        raise BadRequest("too many parameters") from None
    extra = set(params) - {"date", "score"}
    if extra:
        raise BadRequest(f"unknown parameter: {', '.join(sorted(extra))}")
    date = params.get("date", ["latest"])[0]
    if date not in {"latest", "earlier"}:
        raise BadRequest("date must be latest or earlier")
    try:
        score = float(params.get("score", ["0"])[0])
    except ValueError:
        raise BadRequest("score is a number") from None
    if not 0 <= score <= 1:
        raise BadRequest("score must be between 0 and 1")
    return date, score


def marks_in_pixels(result: dict, transform: Affine) -> dict:
    """Replace each box's world bounds with ``x0, y0, x1, y1`` in pixels of the raster with ``transform``."""
    inverse = ~transform
    boxes = []
    for b in result["boxes"]:
        (xa, ya), (xb, yb) = inverse * (b["left"], b["top"]), inverse * (b["right"], b["bottom"])
        boxes.append({"cls": b["cls"], "score": b["score"], "x0": round(min(xa, xb), 1),
                      "y0": round(min(ya, yb), 1), "x1": round(max(xa, xb), 1), "y1": round(max(ya, yb), 1)})
    return {**result, "boxes": boxes}


def requested_model(query: str, default: str = "sam3") -> str:
    params = parse_qs(query, keep_blank_values=True, max_num_fields=4)
    return params.get("model", [default])[0]


def source_info(source, tiles, design=None, comparison=None) -> dict:
    return {"design": None if design is None else {"name": design["name"]},
            "comparison": None if comparison is None else {
                "earlier": comparison.earlier.path.name, "latest": source.path.name},
            "name": source.path.name, "width": source.width, "height": source.height, "crs": source.info["crs"],
            "transform": source.info["transform"], "resolution": source.info["resolution"],
            "tile": TILE, "max_level": tiles.max_level, "levels": list(grid.LEVELS), "core": grid.CORE,
            "prompt": PROMPT}


def make_server(source, tiles: Tiles, analyzer, port: int, design: dict | None = None,
                comparison=None, roads=None, marks=None) -> ThreadingHTTPServer:
    """``design`` is ``{"name": file name, "lines": design.load_lines(...)}`` or None.

    ``roads`` is a loaded ``roadgraph.RoadGraph`` of the same raster, or None. ``marks`` is a started
    ``marks.MarkingDetector`` with the surveys ``latest`` and optionally ``earlier``, or None.
    """
    facts = source_info(source, tiles, design, comparison)
    raster = Affine(*source.info["transform"][:6])
    facts["marks"] = None if marks is None else {
        "surveys": {key: scan.label for key, scan in marks.scans.items()}}
    facts["segmenters"] = [{"id": key, "name": getattr(seg, "display_name", None) or (
        "SAM 3" if key == "sam3" else "OpenAI Vision · GPT-5.4 mini" if key == "openai" else key)}
        for key, seg in analyzer.segmenters.items()]
    default_model = "sam3"
    if roads is not None:
        if (roads.source["width"], roads.source["height"]) != (source.width, source.height) or \
                not np.allclose(roads.source["transform"], source.info["transform"][:6]):
            raise ValueError(f"the road graph was built for {roads.source['name']}, which does not match "
                             f"{source.path.name}")
        if roads.osm is not None:
            facts["segmenters"].append({"id": "graph", "name": "OSM reference graph"})
        else:
            default_model = "graph"
            facts["segmenters"].insert(0, {"id": "graph", "name": "Road graph (precomputed)"})
        facts["graph"] = roads.summary()
    info = json.dumps(facts).encode()
    design_body = None if design is None else json.dumps(design).encode()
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
                    return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if url.path == "/api/info":
                    return self._send(200, info, "application/json")
                if url.path == "/api/design" and design_body is not None:
                    return self._send(200, design_body, "application/json")
                if url.path == "/overview.jpg":
                    return self._send(200, overview, "image/jpeg")
                if url.path in ("/api/tracks", "/api/tracks.geojson"):
                    model = requested_model(url.query, default_model)
                    if model == "graph" and roads is not None:
                        body = roads.geojson() if url.path.endswith("geojson") else {
                            "segmenter": model, "summary": roads.summary(), "tracks": roads.tracks()}
                    elif model in analyzer.segmenters:
                        body = analyzer.geojson(model) if url.path.endswith("geojson") else {
                            "segmenter": model, "summary": analyzer.tracker(model).summary(),
                            "tracks": analyzer.tracks(model)}
                    else:
                        raise BadRequest(f"unknown segmenter: {model}")
                    return self._send(200, json.dumps(body).encode(), "application/json")
                if url.path == "/api/marks":
                    date, (x0, y0, x1, y1), score = parse_marks(url.query)
                    if marks is None or date not in marks.scans:
                        return self._error(404, f"no marking detection for the {date} survey")
                    corners = [raster * p for p in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
                    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
                    result = marks.request(date, (min(xs), min(ys), max(xs), max(ys)), score)
                    return self._send(200, json.dumps(marks_in_pixels(result, raster)).encode(), "application/json")
                if url.path == "/api/marks/export":
                    date, score = parse_export(url.query)
                    if marks is None or date not in marks.scans:
                        return self._error(404, f"no marking detection for the {date} survey")
                    return self._send(200, json.dumps(marks.export(date, score)).encode(), "application/json")
                if url.path == "/api/segment":
                    view, level = parse_segment(url.query)
                    model = requested_model(url.query, default_model)
                    if model == "graph" and roads is not None:
                        result = roads.request(view, tiles.coverage, level)
                    elif model in analyzer.segmenters:
                        result = analyzer.request(view, level, model)
                    else:
                        raise BadRequest(f"unknown segmenter: {model}")
                    return self._send(200, json.dumps(result).encode(), "application/json")
                for pattern, instances in ((MASK_PATH, False), (INSTANCE_PATH, True)):
                    match = pattern.match(url.path)
                    if not match:
                        continue
                    model, level, i, j = match.groups()
                    chip = grid.Chip(int(level), int(i), int(j))
                    body = None
                    if model == "graph":
                        if roads is not None and chip.level in grid.LEVELS:
                            body = roads.labels_png(chip) if instances else roads.confidence_png(chip)
                    else:
                        body = analyzer.mask(chip, model or "sam3", instances=instances)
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

        def log_message(self, fmt, *args):
            if args and str(args[1] if len(args) > 1 else "").startswith(("4", "5")):
                print("dashboard: " + fmt % args, flush=True)

    server = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
    server.daemon_threads = True
    return server
