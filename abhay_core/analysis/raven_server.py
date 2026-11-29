"""Raven's local processing server: LandXML design + 2-3 flights -> site bundle (site_pipeline.build).
Binds to 127.0.0.1 only: the files never leave this computer. Jobs live in the system temp folder.
Run: python raven_server.py [port]   (the Vite dev server proxies /api here)

API
  POST /api/jobs                      -> {"id"}
  PUT  /api/jobs/<id>/files/<name>    raw body (design .xml, flight .las/.laz)
  POST /api/jobs/<id>/run             {"design": [name...], "flights": [{"name", "date"}...], "project"?: {...}}
  GET  /api/jobs/<id>                 -> {"state": queued|running|done|error, "stage": 0..8, "fraction", "error"?,
                                          "preview_seq"}   (stages = the frontend's STAGES)
  GET  /api/jobs/<id>/preview         -> newest live picture: {seq, grid {x0, y0 = north edge, cell, w, h}, z, zRange,
                                          dz, outline, axis, ticks, machines, flight}; z/dz base64 float32, row 0 north
  GET  /api/jobs/<id>/site/<file>     -> the finished site bundle (same format as frontend/public/local-site/)"""
import json, mimetypes, shutil, sys, tempfile, threading, traceback, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote
from site_pipeline import SiteError, build

WORK = Path(tempfile.gettempdir()) / "raven-jobs"
JOBS = {}  # id -> {"dir", "state", "stage", "fraction", "error", "preview_seq", "preview"}
RUN_LOCK = threading.Lock()  # ponytail: one job at a time; every job already uses all cores to decode


def safe_name(name):
    n = Path(name).name
    if not n or n in (".", "..") or n != name:
        raise ValueError(f"bad file name: {name!r}")
    return n


def publish(job, state):
    """Keep the newest live picture; the status says its number so the page fetches only new ones."""
    seq = job["preview_seq"] + 1
    job["preview"] = json.dumps({"seq": seq, **state}).encode(); job["preview_seq"] = seq


def run(job_id, body):
    job = JOBS[job_id]; d = job["dir"]
    job.update(state="running", stage=0, fraction=0.0)
    try:
        with RUN_LOCK:
            flights = [(d / "files" / safe_name(f["name"]), f["date"]) for f in body["flights"]]
            design = [d / "files" / safe_name(n) for n in body["design"]]
            build(d / "site", design, flights, body.get("project"),
                  lambda s, f: job.update(stage=s, fraction=round(f, 3)), lambda st: publish(job, st))
        job.update(state="done", stage=8, fraction=1.0)
    except SiteError as e:
        job.update(state="error", error=str(e))
    except Exception as e:  # shown to the user; the trace stays in this console
        traceback.print_exc()
        job.update(state="error", error=f"{type(e).__name__}: {e}")


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj=None, raw=None, ctype="application/json"):
        data = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data)))
        self.end_headers(); self.wfile.write(data)

    def _job(self, parts):
        job = JOBS.get(parts[2]) if len(parts) > 2 else None
        if job is None:
            self._send(404, {"error": "no such job"})
        return job

    def do_POST(self):
        parts = self.path.strip("/").split("/")
        if parts == ["api", "jobs"]:
            jid = uuid.uuid4().hex[:12]
            d = WORK / jid; (d / "files").mkdir(parents=True)
            JOBS[jid] = {"dir": d, "state": "queued", "stage": 0, "fraction": 0.0, "preview_seq": 0}
            return self._send(200, {"id": jid})
        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "run" and (job := self._job(parts)):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            try:
                for n in [*body["design"], *(f["name"] for f in body["flights"])]:
                    if not (job["dir"] / "files" / safe_name(n)).is_file():
                        return self._send(400, {"error": f"file not uploaded: {n}"})
            except (KeyError, TypeError, ValueError) as e:
                return self._send(400, {"error": f"bad run request: {e}"})
            threading.Thread(target=run, args=(parts[2], body), daemon=True).start()
            return self._send(202, {"id": parts[2]})
        if len(parts) != 4:
            self._send(404, {"error": "not found"})

    def do_PUT(self):
        parts = self.path.strip("/").split("/")
        if len(parts) == 5 and parts[:2] == ["api", "jobs"] and parts[3] == "files" and (job := self._job(parts)):
            try:
                name = safe_name(unquote(parts[4]))
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            left = int(self.headers.get("Content-Length", 0))
            with open(job["dir"] / "files" / name, "wb") as f:
                while left > 0:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    f.write(chunk); left -= len(chunk)
            return self._send(200, {"name": name})
        if len(parts) != 5:
            self._send(404, {"error": "not found"})

    def do_GET(self):
        parts = self.path.split("?")[0].strip("/").split("/")
        if len(parts) == 3 and parts[:2] == ["api", "jobs"] and (job := self._job(parts)):
            return self._send(200, {k: v for k, v in job.items() if k not in ("dir", "preview")})
        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "preview" and (job := self._job(parts)):
            return self._send(200, raw=job["preview"]) if job.get("preview") else self._send(404, {"error": "no preview yet"})
        if len(parts) == 5 and parts[:2] == ["api", "jobs"] and parts[3] == "site" and (job := self._job(parts)):
            try:
                p = job["dir"] / "site" / safe_name(unquote(parts[4]))
            except ValueError:
                return self._send(400, {"error": "bad file name"})
            if not p.is_file():
                return self._send(404, {"error": "not found"})
            return self._send(200, raw=p.read_bytes(), ctype=mimetypes.guess_type(p.name)[0] or "application/octet-stream")
        if len(parts) not in (3, 4, 5):
            self._send(404, {"error": "not found"})

    def log_message(self, fmt, *args):  # quiet: polling would flood the console
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    shutil.rmtree(WORK, ignore_errors=True)  # jobs from earlier runs are not served again
    WORK.mkdir(parents=True)
    print(f"Raven processing server on http://127.0.0.1:{port} (jobs in {WORK})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
