"""Static file server for the viewer: HTTP Range (206/416), no directory listings, path-traversal protection, loopback only by default.

  /           -> viz/webapp/            /libs/...  -> <store>/libs/
  /data/catalog.json, /data/datasets/<id>/{metadata.json,hierarchy.bin,octree.bin} -> <store>/   (nothing else in the store is ever served)
"""
from __future__ import annotations

import ipaddress
import os
import re
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .config import Store

WEBAPP_DIR = Path(__file__).resolve().parents[1] / "webapp"
SERVED_DATASET_FILES = {"metadata.json", "hierarchy.bin", "octree.bin"}  # never source.json (it holds the absolute path of the source file)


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


def make_handler(store: Store, webapp: Path = WEBAPP_DIR, allowed_hosts: set[str] | None = None, cors: bool = False):
    store_root = store.root.resolve()

    class Handler(SimpleHTTPRequestHandler):
        server_version = "VizServe/1"

        # ---- mapping -------------------------------------------------------------------------------------------
        def resolve(self, raw_path: str) -> Path | None:
            p = urllib.parse.unquote(urllib.parse.urlsplit(raw_path).path)
            if p in ("", "/"):
                p = "/index.html"
            if "\x00" in p or "\\" in p:
                return None
            parts = [x for x in p.split("/") if x]
            if not parts or any(x in (".", "..") for x in parts):
                return None
            if parts[0] == "libs":
                root, rel = store.libs, parts[1:]
            elif parts[0] == "data":
                rel = parts[1:]
                if rel == ["catalog.json"] or (len(rel) == 3 and rel[0] == "datasets" and rel[2] in SERVED_DATASET_FILES):
                    root = store_root
                else:
                    return None
            else:
                root, rel = webapp, parts
            root = root.resolve()
            full = root.joinpath(*rel).resolve()
            return full if (full == root or root in full.parents) and full.is_file() else None

        def translate_path(self, path):  # used by SimpleHTTPRequestHandler internals
            return str(self.resolve(path) or "/nonexistent-viz-path")

        def list_directory(self, path):
            self.send_error(404, "Not found")
            return None

        # ---- headers -------------------------------------------------------------------------------------------
        def end_headers(self):
            self.send_header("Accept-Ranges", "bytes")
            if self.path.split("?")[0].startswith("/data/"):
                self.send_header("Cache-Control", "no-store" if self.path.split("?")[0] == "/data/catalog.json" else "no-cache")
            if cors:
                self.send_header("Access-Control-Allow-Origin", "*")
            super().end_headers()

        def _host_ok(self) -> bool:
            if allowed_hosts is None:
                return True
            return (self.headers.get("Host") or "").lower() in allowed_hosts

        def do_GET(self):
            if not self._host_ok():
                return self.send_error(403, "Host not allowed")
            super().do_GET()

        def do_HEAD(self):
            if not self._host_ok():
                return self.send_error(403, "Host not allowed")
            super().do_HEAD()

        # ---- Range ---------------------------------------------------------------------------------------------
        def send_head(self):
            path = self.resolve(self.path)
            if path is None:
                self.send_error(404, "Not found")
                return None
            rng = self.headers.get("Range")
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip()) if rng else None
            if not m or (m.group(1) == "" and m.group(2) == ""):
                return super().send_head()  # no (or unsupported) Range: normal 200 response
            size = path.stat().st_size
            if m.group(1) == "":
                start, end = max(0, size - int(m.group(2))), size - 1
            else:
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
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


def serve(store: Store, port: int = 8090, bind: str = "127.0.0.1", allow_remote: bool = False, cors: bool = False) -> None:
    if not is_loopback(bind) and not allow_remote:
        raise SystemExit(f"refusing to bind to {bind}: the data may not leave your machine. Use 127.0.0.1 (and forward the port), "
                         f"or pass --allow-remote if you really mean it.")
    if not (store.libs / "potree" / "potree.js").is_file():
        raise SystemExit(f"viewer libraries are missing in {store.libs}; run `python -m viz.ingest add <file.laz>` once (it installs them)")
    allowed = None if allow_remote else {f"localhost:{port}", f"127.0.0.1:{port}", f"[::1]:{port}"}
    httpd = ThreadingHTTPServer((bind, port), make_handler(store, allowed_hosts=allowed, cors=cors))
    print(f"serving store {store.root} on http://{bind}:{port}/  (Ctrl-C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
