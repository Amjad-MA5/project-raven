"""serve: a loopback-only server that hosts the built viewer, a launcher page and the pieces of one run.

  /                       launcher page (laz_loader/web/launcher.html)      /viewer.html   the built viewer's index.html
  /api/manifest.json      this run's manifest (never cached)                /pieces/<id>.laz   only files listed in the manifest
  everything else         the built viewer (assets, workers, wasm, icons)

Guards: Host-header check, no CORS header, path containment, no directory listings, only manifest-listed pieces. Range requests are supported.
"""
from __future__ import annotations

import ipaddress
import json
import re
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .config import DEFAULT_PORT, PACKAGE_DIR

LAUNCHER = PACKAGE_DIR / "web" / "launcher.html"


class _Limited:
    def __init__(self, f, n):
        self.f, self.n = f, n

    def read(self, k=-1):
        if self.n <= 0:
            return b""
        k = self.n if k is None or k < 0 else min(k, self.n)
        b = self.f.read(k)
        self.n -= len(b)
        return b

    def close(self):
        self.f.close()


def is_loopback(bind: str) -> bool:
    if bind == "localhost":
        return True
    try:
        return ipaddress.ip_address(bind).is_loopback
    except ValueError:
        return False


def make_handler(run_dir: Path, dist: Path, allowed_hosts: set | None = None):
    run_dir, dist = Path(run_dir).resolve(), Path(dist).resolve()
    manifest_path = run_dir / "manifest.json"
    piece_re = re.compile(r"^/pieces/([A-Za-z0-9._-]+\.laz)$")

    def served_pieces() -> dict[str, Path]:
        """file name -> path, only for pieces the manifest lists (re-read each time, so newly cropped pieces appear)."""
        try:
            m = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError):
            return {}
        out = {}
        for e in m.get("pieces", []):
            p = (run_dir / e["file"]).resolve()
            if run_dir in p.parents and p.is_file():
                out[p.name] = p
        return out

    class Handler(SimpleHTTPRequestHandler):
        server_version = "LazLoaderServe/1"

        def resolve(self, raw: str) -> Path | None:
            path = urllib.parse.unquote(urllib.parse.urlsplit(raw).path)
            if "\x00" in path or "\\" in path:
                return None
            parts = [x for x in path.split("/") if x]
            if any(x in (".", "..") for x in parts):
                return None
            if path in ("/", "/index.html"):
                return LAUNCHER if LAUNCHER.is_file() else None
            if path == "/viewer.html":
                return dist / "index.html"
            if path == "/api/manifest.json":
                return manifest_path if manifest_path.is_file() else None
            m = piece_re.match(path)
            if m:
                return served_pieces().get(m.group(1))
            if path.startswith("/pieces/") or path.startswith("/api/"):
                return None
            full = dist.joinpath(*parts).resolve() if parts else None
            return full if full is not None and (dist in full.parents) and full.is_file() else None

        def translate_path(self, path):
            return str(self.resolve(path) or "/nonexistent-laz_loader-path")

        def list_directory(self, path):
            self.send_error(404, "Not found")
            return None

        def end_headers(self):
            self.send_header("Accept-Ranges", "bytes")
            p = self.path.split("?")[0]
            if p == "/api/manifest.json" or p == "/" or p.startswith("/pieces/"):
                self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            super().end_headers()

        def _host_ok(self) -> bool:
            return allowed_hosts is None or (self.headers.get("Host") or "").lower() in allowed_hosts

        def do_GET(self):
            if not self._host_ok():
                return self.send_error(403, "Host not allowed")
            super().do_GET()

        def do_HEAD(self):
            if not self._host_ok():
                return self.send_error(403, "Host not allowed")
            super().do_HEAD()

        def send_head(self):
            path = self.resolve(self.path)
            if path is None:
                self.send_error(404, "Not found")
                return None
            rng = self.headers.get("Range")
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip()) if rng else None
            if not m or (m.group(1) == "" and m.group(2) == ""):
                return super().send_head()
            size = path.stat().st_size
            if m.group(1) == "":
                start, end = max(0, size - int(m.group(2))), size - 1
            else:
                start, end = int(m.group(1)), (int(m.group(2)) if m.group(2) else size - 1)
            end = min(end, size - 1)
            if start >= size or start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            f = open(path, "rb")
            f.seek(start)
            self.send_response(206)
            self.send_header("Content-Type", self.guess_type(str(path)))
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            return _Limited(f, end - start + 1)

    return Handler


def serve(run_dir, dist, port: int = DEFAULT_PORT, bind: str = "127.0.0.1", allow_remote: bool = False) -> None:
    if not is_loopback(bind) and not allow_remote:
        raise SystemExit(f"refusing to bind to {bind}: the data may not leave your machine. Use 127.0.0.1 (and forward the port), "
                         f"or pass --allow-remote if you really mean it.")
    if not (Path(dist) / "index.html").is_file():
        raise SystemExit("the viewer is not built yet: run `python -m laz_loader viewer setup`")
    allowed = None if allow_remote else {f"localhost:{port}", f"127.0.0.1:{port}", f"[::1]:{port}"}
    httpd = ThreadingHTTPServer((bind, port), make_handler(run_dir, dist, allowed))
    print(f"serving {run_dir} on http://{bind}:{port}/  (Ctrl-C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
