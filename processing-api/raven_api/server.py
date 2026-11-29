"""HTTP API Raven calls (see API.md).

  GET    /api/v1/health              service, pipeline, GPU, number of GeoTIFFs and waiting jobs
  GET    /api/v1/rasters[?refresh=1] the GeoTIFFs on this machine, with their fingerprints
  POST   /api/v1/jobs                start a job (flights by fingerprint + contract items)
  GET    /api/v1/jobs                recent jobs
  GET    /api/v1/jobs/<id>           progress of one job
  GET    /api/v1/jobs/<id>/result    the measurement file of a finished job
  DELETE /api/v1/jobs/<id>           cancel

Like the dashboards, it binds to 127.0.0.1 and refuses Host headers that are not loopback names (any port,
so a forwarded port works). Browsers may call it only from the origins in ``allow_origins`` (CORS, including
Chrome's private-network preflight). A token, when set, is required as ``Authorization: Bearer <token>``.
"""
from __future__ import annotations

import hmac
import json
import re
import subprocess
import threading
import traceback
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from . import __version__
from .contract import API_VERSION, SERVICE_STAGES, STAGES, ApiError

LOOPBACK = re.compile(r"^(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?$", re.IGNORECASE)
JOB_PATH = re.compile(r"^/api/v1/jobs/(j\d{8}-\d{6}-[0-9a-z]{4})(/result)?$")
MAX_BODY = 1 << 20
DEFAULT_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173",
                   "https://project-raven-v1.vercel.app")


@lru_cache(maxsize=1)
def gpu_name() -> str:
    """Name of the first GPU, or '' without one (nvidia-smi, so torch need not be imported)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else ""
    except (OSError, subprocess.SubprocessError):
        return ""


class Service:
    """What the handler needs: the job manager, the catalog and the access rules."""

    def __init__(self, manager, catalog, allow_origins=DEFAULT_ORIGINS, allow_hosts=(), token: str = ""):
        self.manager, self.catalog = manager, catalog
        self.allow_origins = set(allow_origins)
        self.allow_hosts = {h.lower() for h in allow_hosts}
        self.token = token
        self.refresh_lock = threading.Lock()

    def health(self) -> dict:
        p = self.manager.pipeline
        return {
            "service": "raven-processing",
            "api_version": API_VERSION,
            "version": __version__,
            "pipeline": {"id": p.id, "name": p.name, "description": getattr(p, "description", ""),
                         "simulated": bool(getattr(p, "simulated", False)),
                         "stages": list(getattr(p, "stages", SERVICE_STAGES)),
                         "problems": list(getattr(p, "problems", lambda: [])())},
            "stages": list(STAGES),
            "device": gpu_name() or "CPU",
            "rasters": len(self.catalog.list()),
            "jobs_waiting": self.manager.queued(),
            "auth_required": bool(self.token),
        }


class Handler(BaseHTTPRequestHandler):
    server_version = f"raven-api/{__version__}"
    service: Service

    def log_message(self, fmt, *args):   # quieter than the default: one line per request
        if not self.path.startswith("/api/v1/jobs/") or self.command != "GET":
            super().log_message(fmt, *args)

    # ---- access ------------------------------------------------------------------------------------------
    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").lower()
        return bool(LOOPBACK.match(host)) or host.split(":")[0] in self.service.allow_hosts

    def _cors(self) -> dict:
        origin = self.headers.get("Origin")
        if not origin or origin not in self.service.allow_origins:
            return {}
        headers = {"Access-Control-Allow-Origin": origin, "Vary": "Origin"}
        if self.command == "OPTIONS":
            headers.update({"Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
                            "Access-Control-Allow-Headers": "Content-Type, Authorization",
                            "Access-Control-Max-Age": "600"})
            if self.headers.get("Access-Control-Request-Private-Network") == "true":
                headers["Access-Control-Allow-Private-Network"] = "true"
        return headers

    def _authorized(self) -> bool:
        if not self.service.token:
            return True
        given = self.headers.get("Authorization", "")
        return given.startswith("Bearer ") and hmac.compare_digest(given[7:].encode(), self.service.token.encode())

    # ---- responses ---------------------------------------------------------------------------------------
    def _send(self, status: int, body: dict | list | None, extra: dict | None = None):
        data = b"" if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        for k, v in {**self._cors(), **(extra or {})}.items():
            self.send_header(k, v)
        if body is not None:
            self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if data and self.command != "HEAD":
            self.wfile.write(data)

    def _error(self, e: ApiError):
        self._send(e.status, e.body())

    def _internal_error(self):
        """Answer instead of dropping the connection; paths and stack frames stay in the server log."""
        traceback.print_exc()
        self.close_connection = True
        self._error(ApiError(500, "internal_error", "internal error; see the service log"))

    def _body(self) -> dict:
        length = self.headers.get("Content-Length", "")
        if not length.isdigit():
            raise ApiError(411, "length_required", "send a Content-Length")
        if int(length) > MAX_BODY:
            self.close_connection = True
            raise ApiError(413, "too_large", f"the body is limited to {MAX_BODY} bytes")
        raw = self.rfile.read(int(length))
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise ApiError(400, "bad_json", "the body is not JSON") from None

    def _guard(self) -> bool:
        if not self._host_ok():
            self._send(403, ApiError(403, "bad_host", "this service answers only on localhost; forward its port").body())
            return False
        if not self._authorized():
            self._send(401, ApiError(401, "unauthorized", "a valid access token is required").body(),
                       {"WWW-Authenticate": "Bearer"})
            return False
        return True

    # ---- methods -----------------------------------------------------------------------------------------
    def do_OPTIONS(self):
        if not self._host_ok():
            self._send(403, None)
            return
        self._send(204 if self._cors() else 403, None)

    def do_GET(self):
        if not self._guard():
            return
        url = urlsplit(self.path)
        try:
            if url.path == "/api/v1/health":
                self._send(200, self.service.health())
            elif url.path == "/api/v1/rasters":
                if parse_qs(url.query).get("refresh") == ["1"] or not self.service.catalog.list():
                    with self.service.refresh_lock:
                        self.service.catalog.refresh()
                self._send(200, {"rasters": self.service.catalog.api(),
                                 "errors": self.service.catalog.errors})
            elif url.path == "/api/v1/jobs":
                self._send(200, {"jobs": self.service.manager.list()})
            elif m := JOB_PATH.match(url.path):
                manager = self.service.manager
                if m[2]:
                    self._send(200, manager.result(m[1]))
                else:
                    job = manager.get(m[1])
                    self._send(200, job.status(manager.position(job)))
            else:
                raise ApiError(404, "not_found", f"no such path: {url.path}")
        except ApiError as e:
            self._error(e)
        except Exception:
            self._internal_error()

    def do_POST(self):
        if not self._guard():
            return
        try:
            if urlsplit(self.path).path != "/api/v1/jobs":
                raise ApiError(404, "not_found", "POST goes to /api/v1/jobs")
            body = self._body()
            # Files may have been copied in since the last scan: rescan once before refusing a fingerprint.
            try:
                job = self.service.manager.submit(body)
            except ApiError as e:
                if e.code != "raster_not_found":
                    raise
                with self.service.refresh_lock:
                    self.service.catalog.refresh()
                job = self.service.manager.submit(body)
            self._send(202, job.status(self.service.manager.position(job)), {"Location": f"/api/v1/jobs/{job.id}"})
        except ApiError as e:
            self._error(e)
        except Exception:
            self._internal_error()

    def do_DELETE(self):
        if not self._guard():
            return
        try:
            m = JOB_PATH.match(urlsplit(self.path).path)
            if not m or m[2]:
                raise ApiError(404, "not_found", "DELETE goes to /api/v1/jobs/<id>")
            self._send(200, self.service.manager.cancel(m[1]).status())
        except ApiError as e:
            self._error(e)
        except Exception:
            self._internal_error()


def make_server(service: Service, bind: str = "127.0.0.1", port: int = 8100) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"service": service})
    server = ThreadingHTTPServer((bind, port), handler)
    server.daemon_threads = True
    return server
