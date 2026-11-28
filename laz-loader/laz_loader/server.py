"""serve: a loopback-only server that hosts the built viewer, a launcher page, the pieces of one run and, with a source, batches built on demand.

  /                       launcher page (laz_loader/web/launcher.html)      /viewer.html   the built viewer's index.html
  /api/manifest.json      this run's manifest (never cached)                /pieces/<id>.laz   only files listed in the manifest
  /api/source.json, /api/overview.json, /api/batch?...   on-demand batches from one indexed source (see ondemand.py); built in memory, nothing saved
  everything else         the built viewer (assets, workers, wasm, icons)

Guards: Host-header check, no CORS header, path containment, no directory listings, only manifest-listed pieces, GET only for the API
(HEAD never builds a batch). Range requests are supported for pieces.
"""
from __future__ import annotations

import ipaddress
import json
import re
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .config import DEFAULT_PORT, PACKAGE_DIR
from .ondemand import RequestError

API_PATHS = ("/api/source.json", "/api/overview.json", "/api/batch", "/api/road-next", "/api/road-view")
MAX_URL = 2000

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


def make_handler(run_dir: Path | None, dist: Path, allowed_hosts: set | None = None, ondemand=None, road_navigator=None):
    """run_dir may be None (only on-demand batches); ondemand is an OnDemand or None (only the pieces of the run)."""
    run_dir, dist = (Path(run_dir).resolve() if run_dir else None), Path(dist).resolve()
    manifest_path = run_dir / "manifest.json" if run_dir else None
    piece_re = re.compile(r"^/pieces/([A-Za-z0-9._-]+\.laz)$")

    def served_pieces() -> dict[str, Path]:
        """file name -> path, only for pieces the manifest lists (re-read each time, so newly cropped pieces appear)."""
        if manifest_path is None:
            return {}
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
                return manifest_path if manifest_path is not None and manifest_path.is_file() else None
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
            p = self.path.split("?")[0]
            if not p.startswith("/api/"):
                self.send_header("Accept-Ranges", "bytes")
            if p == "/" or p.startswith("/api/") or p.startswith("/pieces/"):
                self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            super().end_headers()

        def _host_ok(self) -> bool:
            return allowed_hosts is None or (self.headers.get("Host") or "").lower() in allowed_hosts

        def _json(self, status: int, obj, retry_after: int | None = None):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if retry_after:
                self.send_header("Retry-After", str(retry_after))
            self.end_headers()
            if self.command != "HEAD":
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def _api(self, parts):
            if ondemand is None:
                if parts.path == "/api/source.json":                       # the launcher asks this on every start: answer 200, so a server without a source logs no error
                    return self._json(200, {"available": False, "reason": "this server was started without --source: only the pieces of the run are available"})
                return self._json(404, {"error": "this server was started without --source: only the pieces of the run are available"})
            if len(self.path) > MAX_URL:
                return self._json(414, {"error": "request too long"})
            try:
                params = urllib.parse.parse_qs(parts.query, keep_blank_values=True, max_num_fields=20)
            except ValueError:
                return self._json(400, {"error": "too many parameters"})
            try:
                if parts.path == "/api/source.json":
                    if params:
                        raise RequestError(400, "source.json takes no parameters")
                    return self._json(200, ondemand.source_json())
                if parts.path in ("/api/road-next", "/api/road-view"):
                    if road_navigator is None:
                        raise RequestError(404, "road navigation needs a source started with --source")
                    extra = set(params) - {"tile", "size", "stride", "previous"}
                    if extra:
                        raise RequestError(400, f"road-next does not accept: {', '.join(sorted(extra))}")
                    if len(params.get("tile", [])) != 1:
                        raise RequestError(400, "road-next needs one tile=<number>")
                    from .ondemand import _float, _int

                    tile = _int(params["tile"][0], "tile")
                    if len(params.get("size", [])) > 1:
                        raise RequestError(400, "size must be given once")
                    size = _float(params.get("size", ["100"])[0], "size", 0.01, ondemand.limits["max_window_m"])
                    if len(params.get("stride", [])) > 1 or len(params.get("previous", [])) > 1:
                        raise RequestError(400, "stride and previous may be given once")
                    stride = _float(params["stride"][0], "stride", 0.01, ondemand.limits["max_window_m"]) if "stride" in params else None
                    if stride is not None and stride > size:
                        raise RequestError(400, "stride must not exceed tile size for road following")
                    previous = _int(params["previous"][0], "previous") if "previous" in params else None
                    if not ondemand._busy.acquire(blocking=False):
                        raise RequestError(429, "busy: another batch is being built; try again in a moment", retry_after=1)
                    try:
                        try:
                            result = road_navigator.next_tile(
                                tile, size, stride, previous, aerial=parts.path == "/api/road-view"
                            )
                        except ValueError as exc:
                            if "Hugging Face token is required" in str(exc):
                                raise RequestError(503, str(exc)) from None
                            raise RequestError(422, str(exc)) from None
                        except (ImportError, PermissionError) as exc:
                            raise RequestError(503, str(exc)) from None
                        except Exception:
                            import traceback
                            traceback.print_exc()
                            raise RequestError(500, "road detection failed; see the server log") from None
                    finally:
                        ondemand._busy.release()
                    return self._json(200, result)
                if parts.path == "/api/overview.json":
                    extra = set(params) - {"cells"}
                    if extra or len(params.get("cells", [""])) != 1:
                        raise RequestError(400, "overview.json takes only cells=<8..192>")
                    cells = params.get("cells", ["96"])[0]
                    if not cells.isdigit():
                        raise RequestError(400, "cells must be a whole number")
                    return self._json(200, ondemand.overview_json(int(cells)))
                res = ondemand.batch(params)
            except RequestError as e:
                return self._json(e.status, {"error": e.message}, e.retry_after)
            except Exception:                                                  # never show paths or stack frames to the client
                import traceback
                traceback.print_exc()
                return self._json(500, {"error": "internal error while building the batch (see the server's log)"})
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(res.body)))
            self.send_header("Content-Disposition", f'{"attachment" if res.download else "inline"}; filename="{res.filename}"')
            for k, v in res.headers.items():
                self.send_header(k, v)
            self.end_headers()
            try:
                self.wfile.write(res.body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if not self._host_ok():
                return self.send_error(403, "Host not allowed")
            parts = urllib.parse.urlsplit(self.path)
            if parts.path in API_PATHS:
                return self._api(parts)
            if parts.path == "/api/manifest.json" and manifest_path is None:    # started with a source only: no run, so no pieces (200, not a logged 404)
                return self._json(200, {"pieces": []})
            super().do_GET()

        def do_HEAD(self):
            if not self._host_ok():
                return self.send_error(403, "Host not allowed")
            if urllib.parse.urlsplit(self.path).path in API_PATHS:
                self.send_response(405)
                self.send_header("Allow", "GET")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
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


def serve(run_dir, dist, port: int = DEFAULT_PORT, bind: str = "127.0.0.1", allow_remote: bool = False, ondemand=None, road_navigator=None) -> None:
    if not is_loopback(bind) and not allow_remote:
        raise SystemExit(f"refusing to bind to {bind}: the data may not leave your machine. Use 127.0.0.1 (and forward the port), "
                         f"or pass --allow-remote if you really mean it.")
    if not (Path(dist) / "index.html").is_file():
        raise SystemExit("the viewer is not built yet: run `python -m laz_loader viewer setup`")
    allowed = None if allow_remote else {f"localhost:{port}", f"127.0.0.1:{port}", f"[::1]:{port}"}
    httpd = ThreadingHTTPServer((bind, port), make_handler(run_dir, dist, allowed, ondemand, road_navigator))
    what = [x for x in (str(run_dir) if run_dir else None, f"batches from {ondemand.source.path.name}" if ondemand else None) if x]
    print(f"serving {' and '.join(what)} on http://{bind}:{port}/  (Ctrl-C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
