"""HTTP layer: stdlib ThreadingHTTPServer (no web-framework dependency, so it installs next to SNAP's pinned stack). JSON API + static files.

Safety, since this exposes a GPU box and a point-cloud file:
  * binds to 127.0.0.1 and rejects other Host headers (DNS rebinding) unless allow_remote=True;
  * POST bodies must be application/json (a web page on another origin cannot send that without a CORS preflight, and no CORS headers are ever sent);
  * the client can only pick tiles of the one configured source, never a file path; exports are written to one directory and listed by exact name;
  * request bodies are capped at 2 MB."""
from __future__ import annotations

import json
import re
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

STATIC = Path(__file__).resolve().parent.parent / "static"
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".npz": "application/octet-stream", ".csv": "text/csv"}
MAX_BODY = 2_000_000
SID = r"[0-9a-f]{10}"


def make_handler(backend, allow_remote: bool, quiet: bool = True, allowed_hosts=()):
    exact = {h.lower() for h in allowed_hosts if not h.startswith(".")}
    suffixes = tuple(h.lower() for h in allowed_hosts if h.startswith("."))          # ".devtunnels.ms" allows every host name that ends with it
    refused_seen: set = set()
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "snapweb"

        def log_message(self, fmt, *args):
            if not quiet:
                sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

        # ---- helpers ------------------------------------------------------------------------------------------------------
        def _host_name(self) -> str:
            return (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()

        def _host_ok(self) -> bool:
            if allow_remote:
                return True
            host = self._host_name()
            return host in ("localhost", "127.0.0.1", "::1") or host in exact or bool(suffixes and host.endswith(suffixes))

        def _refuse_host(self):
            """403 that says what happened and how to fix it (a browser gets a page, other clients JSON). Printed once per host name, also when quiet."""
            raw = self.headers.get("Host") or ""
            msg = (f"This server only answers requests addressed to localhost, and this one was addressed to {raw!r}. If you reach the app through a port-forwarding service "
                   f"(a VS Code dev tunnel, a proxy), start it with  --allow-host {self._host_name() or 'NAME'}  (or a suffix such as .devtunnels.ms); otherwise open http://localhost:PORT.")
            if raw not in refused_seen:
                refused_seen.add(raw); sys.stderr.write(f"refused a request addressed to Host {raw!r}: start with --allow-host {self._host_name()} if that is your forwarded address\n")
            if "text/html" in (self.headers.get("Accept") or ""):
                import html
                page = f"<!doctype html><meta charset=utf-8><title>host not allowed</title><body style='font:16px sans-serif;max-width:640px;margin:40px auto'><h2>Host not allowed</h2><p>{html.escape(msg)}</p></body>"
                return self._send(403, page.encode("utf-8"), MIME[".html"])
            return self._json(403, {"error": msg})

        def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, obj):
            self._send(status, json.dumps(obj).encode("utf-8"), "application/json")

        def _fail(self, e: Exception):
            status = 404 if isinstance(e, KeyError) else 409 if isinstance(e, LookupError) else 400 if isinstance(e, (ValueError, TypeError)) else 500
            if status == 500:
                traceback.print_exc()
            msg = e.args[0] if isinstance(e, KeyError) and e.args else str(e)
            self._json(status, {"error": f"{type(e).__name__}: {msg}" if status == 500 else str(msg)})

        # ---- GET ----------------------------------------------------------------------------------------------------------
        def do_GET(self):
            if not self._host_ok():
                return self._refuse_host()
            u = urlsplit(self.path); q = parse_qs(u.query); p = u.path
            try:
                if p in ("/", "/index.html"):
                    return self._send(200, (STATIC / "index.html").read_bytes(), MIME[".html"])
                m = re.fullmatch(r"/static/([A-Za-z0-9_.-]+)", p)
                if m:
                    f = STATIC / m.group(1)
                    if f.suffix in MIME and f.is_file():
                        return self._send(200, f.read_bytes(), MIME[f.suffix])
                    return self._json(404, {"error": "not found"})
                if p == "/api/info":
                    return self._json(200, backend.info())
                if p == "/api/overview":
                    return self._json(200, backend.overview(int(q.get("cells", ["96"])[0])))
                if p == "/api/tiles":
                    size = float(q.get("size", [backend.tile_size])[0]); stride = float(q.get("stride", [backend.stride])[0])
                    return self._json(200, {"size": size, "stride": stride, "tiles": backend.tiles(size, stride)})
                m = re.fullmatch(r"/api/job/([0-9a-f]{10})", p)
                if m:
                    j = backend.jobs.get(m.group(1), int(q.get("since", ["0"])[0]))
                    return self._json(200, j) if j else self._json(404, {"error": "unknown job"})
                m = re.fullmatch(rf"/api/cloud/({SID})/(xyz|rgb)", p)
                if m:
                    data = backend.cloud_xyz(m.group(1)) if m.group(2) == "xyz" else backend.cloud_rgb(m.group(1))
                    return self._send(200, data, "application/octet-stream")
                m = re.fullmatch(r"/exports/([A-Za-z0-9_.-]+)", p)
                if m:
                    f = backend.export_dir / m.group(1)
                    if f.suffix in (".npz", ".csv") and f.is_file() and f.parent.resolve() == backend.export_dir.resolve():
                        return self._send(200, f.read_bytes(), MIME[f.suffix], {"Content-Disposition": f'attachment; filename="{f.name}"'})
                return self._json(404, {"error": "not found"})
            except Exception as e:
                self._fail(e)

        # ---- POST ---------------------------------------------------------------------------------------------------------
        def do_POST(self):
            if not self._host_ok():
                return self._refuse_host()
            if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
                return self._json(415, {"error": "Content-Type must be application/json"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                self.close_connection = True
                return self._json(400, {"error": "bad Content-Length"})
            if n < 0:                                                         # read(-1) would block until the client closes
                self.close_connection = True
                return self._json(400, {"error": "bad Content-Length"})
            if n > MAX_BODY:
                self.close_connection = True                                  # the unread body must not be parsed as the next request
                self._send(413, json.dumps({"error": "request too large"}).encode("utf-8"), "application/json", {"Connection": "close"})
                left = min(n, 8 * MAX_BODY)                                   # let a client that is still sending finish and read the answer (bounded)
                try:
                    while left > 0:
                        chunk = self.rfile.read(min(65536, left))
                        if not chunk:
                            break
                        left -= len(chunk)
                except OSError:
                    pass
                return
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("JSON object expected")
                p = urlsplit(self.path).path
                sid = str(body.get("sid", ""))
                if p != "/api/load" and not re.fullmatch(SID, sid):
                    raise ValueError("missing or malformed sid")
                if p == "/api/load":
                    size = float(body.get("size", backend.tile_size)); stride = float(body.get("stride", backend.stride))
                    return self._json(202, {"job": backend.jobs.start(backend.load_tile, int(body["tile"]), size, stride, grid=body.get("grid"))})
                if p == "/api/segment":
                    return self._json(200, {"objects": backend.segment(sid, body.get("sets", []))})
                if p == "/api/everything":
                    backend.session(sid)
                    return self._json(202, {"job": backend.jobs.start(backend.everything, sid, body.get("params"))})
                if p == "/api/text":
                    return self._json(200, backend.text(sid, str(body.get("prompt", "")), int(body.get("topk", 5)), bool(body.get("template", True))))
                if p == "/api/export":
                    r = backend.export(sid, body.get("items", []), body.get("name"))
                    r["urls"] = [f"/exports/{f}" for f in r["files"]]
                    return self._json(200, r)
                return self._json(404, {"error": "not found"})
            except Exception as e:
                self._fail(e)

    return Handler


def serve(backend, port: int = 8765, bind: str = "127.0.0.1", allow_remote: bool = False, quiet: bool = True, allowed_hosts=()) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((bind, port), make_handler(backend, allow_remote, quiet, allowed_hosts))
    httpd.daemon_threads = True
    return httpd


def serve_in_thread(backend, port: int = 0, **kw):
    httpd = serve(backend, port, **kw)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd
