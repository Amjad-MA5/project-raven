"""Loopback-only HTTP server for the windowed GeoTIFF viewer."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import parse_qs, urlparse

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window


def _display_pixels(data: np.ndarray, valid: np.ndarray) -> Image.Image:
    """Convert one-, three-, or four-plus-band raster data to a browser PNG."""
    bands, height, width = data.shape

    def to_byte(channel):
        if channel.dtype == np.uint8:
            return channel
        values = channel[valid]
        if not values.size:
            return np.zeros(channel.shape, dtype=np.uint8)
        low, high = np.percentile(values.astype(np.float64), (2, 98))
        if high <= low:
            high = low + 1
        scaled = np.clip((channel.astype(np.float64) - low) * (255.0 / (high - low)), 0, 255)
        return scaled.astype(np.uint8)

    if bands == 1:
        pixels = to_byte(data[0])
        alpha = valid.astype(np.uint8) * 255
        image = Image.fromarray(np.stack((pixels, alpha), axis=-1))
    elif bands == 2:
        pixels = to_byte(data[0])
        alpha = to_byte(data[1])
        alpha = np.where(valid, alpha, 0).astype(np.uint8)
        image = Image.fromarray(np.stack((pixels, alpha), axis=-1))
    else:
        rgb = np.stack([to_byte(data[i]) for i in range(3)], axis=-1)
        if bands >= 4:
            alpha = to_byte(data[3])
            alpha = np.where(valid, alpha, 0).astype(np.uint8)
        else:
            alpha = valid.astype(np.uint8) * 255
        image = Image.fromarray(np.dstack((rgb, alpha)))
    return image


def _png(source, row: int, col: int, height: int, width: int, max_side: int) -> bytes:
    if row < 0 or col < 0 or height <= 0 or width <= 0 or row >= source.height or col >= source.width:
        raise ValueError("pixel window must start inside the raster and have positive dimensions")
    height, width = min(height, source.height - row), min(width, source.width - col)
    scale = min(1.0, max_side / max(height, width))
    out_h, out_w = max(1, round(height * scale)), max(1, round(width * scale))
    window = Window(col, row, width, height)
    with rasterio.open(source.path) as ds:
        data = ds.read(window=window, out_shape=(ds.count, out_h, out_w), resampling=Resampling.average)
        valid = ds.dataset_mask(window=window, out_shape=(out_h, out_w), resampling=Resampling.nearest) > 0
    image = _display_pixels(data, valid)
    from io import BytesIO
    result = BytesIO()
    image.save(result, format="PNG")
    return result.getvalue()


def serve(source, *, port: int = 8096) -> None:
    """Serve the UI on 127.0.0.1 only; users can forward the port over SSH/VS Code."""
    if not 1 <= int(port) <= 65535:
        raise ValueError("port must be between 1 and 65535")
    page = files("tif_loader").joinpath("web/index.html").read_text(encoding="utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            request = urlparse(self.path)
            if request.path == "/":
                body, content_type = page.encode("utf-8"), "text/html; charset=utf-8"
            elif request.path == "/info":
                body, content_type = json.dumps(source.info).encode("utf-8"), "application/json"
            elif request.path == "/render.png":
                try:
                    q = parse_qs(request.query)
                    row, col, height, width = (int(q[k][0]) for k in ("row", "col", "height", "width"))
                    max_side = min(2048, max(64, int(q.get("max_side", ["1200"])[0])))
                    body, content_type = _png(source, row, col, height, width, max_side), "image/png"
                except (KeyError, ValueError, OSError, rasterio.errors.RasterioError) as exc:
                    self.send_error(400, str(exc))
                    return
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            print("tif-loader: " + fmt % args)

    httpd = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
    print(f"tif-loader UI for {source.path.name}: http://127.0.0.1:{port}/")
    print("Forward this port in VS Code or over SSH to open it remotely. Press Ctrl+C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("stopping tif-loader UI")
    finally:
        httpd.server_close()
