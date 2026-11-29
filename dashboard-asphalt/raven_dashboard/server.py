"""Loopback-only HTTP server of the dashboard.

  /                          the page (web/index.html)
  /api/info                  raster facts and the analysis grid
  /api/design                the design surface's lines (raster pixel coordinates)
  /api/segment?view=x0,y0,x1,y1&level=auto|2|4|8|16&model=<registered-id>
                             queue segmentation, including the earlier survey with &swipe=1
  /api/area/outline          polygon and area of the road between the cuts, from the cached masks
  /api/area/calculate        compare road masks between user-drawn cut lines
  /api/area/status           area-comparison progress and result
  /api/invoice/contract      contract items billed by area
  /api/invoice               (POST) draft invoice for a measured area
  /api/invoice/<id>/<file>   invoice.html, invoice.x89, measurement.json, area.geojson
  /api/tracks and /api/tracks.geojson    road instances found so far, or the precomputed stretches
  /mask/<model>/<level>/<i>/<j>.png      confidence map for one chip's core
  /earlier/mask/<model>/<level>/<i>/<j>.png  earlier survey confidence on the same grid
  /instances/<model>/<level>/<i>/<j>.png binary road mask for one chip's core
  /tiles/<z>/<x>/<y>.jpg     256 px map tile at 1 : 2^z
  /compare/{earlier,difference,new-road}/<z>/<x>/<y>.jpg
                             earlier survey, RGB difference or road gain, aligned to the latest raster
  /overview.jpg              the whole raster, small

The server binds to 127.0.0.1 and refuses requests whose Host header is not a
loopback name (any port, so a forwarded port works). Tiles and masks live in
memory only. Provider metadata in ``/api/info`` describes each method and whether
its image chips leave the machine.

With a precomputed road graph (``--roads``) the model "graph" answers from it: its
instance PNGs hold stretch ids as red + 256 * green, and it is the default model.
Invoices are held in memory too. Nothing is written to disk in either mode.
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
from raven_api.contract import ApiError

from .road_tracking import grid
PAGE = Path(__file__).with_name("web") / "index.html"
TILE = 256
BACKGROUND = (18, 22, 27)
OVERVIEW_SIDE = 360
MAX_URL = 2000
TILE_PATH = re.compile(r"^/tiles/(\d{1,2})/(\d{1,7})/(\d{1,7})\.jpg$")
COMPARE_PATH = re.compile(r"^/compare/(earlier|difference|new-road)/(\d{1,2})/(\d{1,7})/(\d{1,7})\.jpg$")
MASK_PATH = re.compile(r"^/mask/(?:([a-z0-9-]+)/)?(\d{1,2})/(\d{1,6})/(\d{1,6})\.png$")
INSTANCE_PATH = re.compile(r"^/instances/(?:([a-z0-9-]+)/)?(\d{1,2})/(\d{1,6})/(\d{1,6})\.png$")
INVOICE_PATH = re.compile(r"^/api/invoice/(inv-[0-9a-f]{12})/([a-z0-9.]{1,32})$")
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
    extra = set(params) - {"view", "level", "model", "swipe"}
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


def requested_model(query: str, default: str) -> str:
    params = parse_qs(query, keep_blank_values=True, max_num_fields=4)
    return params.get("model", [default])[0]


def source_info(source, tiles, design=None, comparison=None) -> dict:
    return {"design": None if design is None else {"name": design["name"]},
            "comparison": None if comparison is None else {
                "earlier": comparison.earlier.path.name, "latest": source.path.name,
                **({"road_change": comparison.road_change} if comparison.road_change is not None else {})},
            "name": source.path.name, "width": source.width, "height": source.height, "crs": source.info["crs"],
            "transform": source.info["transform"], "resolution": source.info["resolution"],
            "tile": TILE, "max_level": tiles.max_level, "levels": list(grid.LEVELS),
            "analysis_level": grid.ANALYSIS_LEVEL, "core": grid.CORE}


def make_server(source, tiles: Tiles, analyzer, port: int, design: dict | None = None,
                comparison=None, roads=None, area_calculation=None, *, osm_guided: bool = False,
                earlier_analyzer=None, invoicing=None) -> ThreadingHTTPServer:
    """``design`` is ``{"name": file name, "lines": design.load_lines(...)}`` or None.

    ``roads`` is a loaded ``roadgraph.RoadGraph`` of the same raster, or None. ``osm_guided`` says the
    analyzer has an OSM guide even when ``roads`` is not that OSM graph.
    """
    facts = source_info(source, tiles, design, comparison)
    if comparison is not None and earlier_analyzer is not None:
        facts["comparison"]["live_earlier"] = True
    facts["segmenters"] = [{
        "id": key,
        "name": getattr(seg, "display_name", None) or key,
        "description": getattr(seg, "description", "Road segmentation method."),
        "image_handling": getattr(seg, "image_handling", "unspecified"),
        "inference": True,
    } for key, seg in analyzer.segmenters.items()]
    default_model = analyzer.default_model
    if roads is not None:
        if (roads.source["width"], roads.source["height"]) != (source.width, source.height) or \
                not np.allclose(roads.source["transform"], source.info["transform"][:6]):
            raise ValueError(f"the road graph was built for {roads.source['name']}, which does not match "
                             f"{source.path.name}")
        if roads.osm is not None:
            facts["segmenters"].append({"id": "graph", "name": "OSM reference graph",
                                         "description": "Mapped OSM centerlines.", "inference": False})
            osm_guided = True
        else:
            default_model = "graph"
            facts["segmenters"].insert(0, {"id": "graph", "name": "Road graph (precomputed)",
                                            "description": "Precomputed road mask.", "inference": False})
        facts["graph"] = roads.summary()
    if osm_guided:
        facts["osm_guidance"] = {"enabled": True, "buffer_m": 10}
    facts["default_segmenter"] = default_model
    if invoicing is not None:
        facts["invoicing"] = True
    info = json.dumps(facts).encode()
    design_body = None if design is None else json.dumps(design).encode()
    overview = tiles.overview()

    class Handler(BaseHTTPRequestHandler):
        server_version = "RavenDashboard/1"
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
                if url.path == "/api/area/status" and area_calculation is not None:
                    return self._send(200, json.dumps(area_calculation.status()).encode(), "application/json")
                if url.path == "/api/invoice/contract" and invoicing is not None:
                    return self._send(200, json.dumps(invoicing.contract()).encode(), "application/json")
                if (match := INVOICE_PATH.fullmatch(url.path)) and invoicing is not None:
                    if (found := invoicing.document(*match.groups())) is None:
                        return self._error(404, "this invoice is no longer available: create it again")
                    file = match[2]
                    headers = {"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"} \
                        if file.endswith(".html") else \
                        {"Content-Disposition": f'attachment; filename="{match[1]}_{file}"'}
                    return self._send(200, *found, headers)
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
                if url.path == "/api/segment":
                    view, level = parse_segment(url.query)
                    model = requested_model(url.query, default_model)
                    if model == "graph" and roads is not None:
                        result = roads.request(view, tiles.coverage, level)
                    elif model in analyzer.segmenters:
                        result = analyzer.request(view, level, model)
                    else:
                        raise BadRequest(f"unknown segmenter: {model}")
                    if earlier_analyzer is not None:
                        if model != "graph" and parse_qs(url.query).get("swipe") == ["1"]:
                            result["earlier"] = earlier_analyzer.request(view, level, model)
                        else:
                            earlier_analyzer.clear_queue()
                    return self._send(200, json.dumps(result).encode(), "application/json")
                earlier_mask = url.path.startswith("/earlier/")
                mask_analyzer = earlier_analyzer if earlier_mask else analyzer
                mask_path = url.path.removeprefix("/earlier") if earlier_mask else url.path
                for pattern, instances in ((MASK_PATH, False), (INSTANCE_PATH, True)):
                    match = pattern.fullmatch(mask_path)
                    if not match or mask_analyzer is None:
                        continue
                    model, level, i, j = match.groups()
                    chip = grid.Chip(int(level), int(i), int(j))
                    body = None
                    if model == "graph":
                        if not earlier_mask and roads is not None and chip.level in grid.LEVELS:
                            body = roads.labels_png(chip) if instances else roads.confidence_png(chip)
                    else:
                        body = mask_analyzer.mask(chip, model or default_model, instances=instances)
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
            if not HOST.match(self.headers.get("Host") or ""):
                return self._error(403, "host not allowed: open the dashboard as localhost or 127.0.0.1")
            path = urlsplit(self.path).path
            wanted = invoicing if path == "/api/invoice" else \
                area_calculation if path in ("/api/area/calculate", "/api/area/outline") else None
            if wanted is None:
                return self._error(404, "not found")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= 100_000:
                    raise ValueError("draw cuts across the road mask and select a side first")
                payload = json.loads(self.rfile.read(length))
                if path == "/api/invoice":
                    return self._send(201, json.dumps(invoicing.create(payload)).encode(), "application/json")
                outline = path == "/api/area/outline"
                drawn = payload.get("cuts"), payload.get("side")
                options = payload.get("model"), payload.get("threshold", 50)
                answer = area_calculation.outline(*drawn, *options) if outline else \
                    area_calculation.start(*drawn, payload.get("view"), *options)
            except ApiError as exc:
                return self._error(exc.status, exc.message)
            except (ValueError, TypeError, AttributeError) as exc:
                return self._error(400, str(exc))
            except Exception:
                traceback.print_exc()
                return self._error(500, "internal error; see the server log")
            return self._send(200 if outline else 202, json.dumps(answer).encode(), "application/json")

        def log_message(self, fmt, *args):
            if args and str(args[1] if len(args) > 1 else "").startswith(("4", "5")):
                print("dashboard: " + fmt % args, flush=True)

    server = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
    server.daemon_threads = True
    return server
