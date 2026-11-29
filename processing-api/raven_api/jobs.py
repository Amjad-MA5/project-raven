"""Jobs: one at a time on the GPU, in submission order, with progress per stage and cancellation.

A pipeline gets a :class:`JobContext`. It wraps each step in ``with ctx.stage("detect"):`` and reports
``ctx.progress(fraction, message)`` inside it; that call also raises :class:`Cancelled` once the client cancelled.
A step the pipeline does not do is marked with ``ctx.skip(stage, reason)``. Requests, status and results are
written to ``<jobs dir>/<id>/`` so finished results survive a restart of the service.
"""
from __future__ import annotations

import json
import queue
import secrets
import threading
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .catalog import Catalog, Raster
from .contract import SERVICE_STAGES, ApiError, JobRequest, parse_job_request

JOB_ID_CHARS = "0123456789abcdefghijklmnopqrstuvwxyz"
FINAL = ("done", "failed", "cancelled")


class Cancelled(Exception):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _new_id() -> str:
    return datetime.now(timezone.utc).strftime("j%Y%m%d-%H%M%S-") + "".join(secrets.choice(JOB_ID_CHARS) for _ in range(4))


class Job:
    def __init__(self, id: str, request: JobRequest | None, raw_request: dict, rasters: dict):
        self.id = id
        self.request = request
        self.raw_request = raw_request
        self.rasters = rasters        # {"previous": {"orthophoto": Raster, ...}, "current": {...}}
        self.state = "queued"
        self.stages = {s: {"state": "waiting", "fraction": 0.0, "message": ""} for s in SERVICE_STAGES}
        self.stage: str | None = None
        self.message = ""
        self.error: dict | None = None
        self.created = self.updated = _now()
        self.cancel_requested = threading.Event()
        self.lock = threading.Lock()

    def status(self, position: int | None = None) -> dict:
        with self.lock:
            done = sum(1.0 if v["state"] in ("done", "skipped") else v["fraction"] if v["state"] == "running" else 0.0
                       for v in self.stages.values())
            status = {
                "id": self.id,
                "state": self.state,
                "stage": self.stage,
                "stage_fraction": self.stages[self.stage]["fraction"] if self.stage else 0.0,
                "overall": 1.0 if self.state == "done" else round(done / len(SERVICE_STAGES), 4),
                "message": self.message,
                "stages": {k: dict(v) for k, v in self.stages.items()},
                "created_at": self.created,
                "updated_at": self.updated,
                "error": self.error,
            }
        if position is not None:
            status["queue_position"] = position
        return status


class JobContext:
    """What a pipeline sees of its job."""

    def __init__(self, job: Job, workdir: Path, on_change):
        self.job = job
        self.request: JobRequest = job.request
        self.workdir = workdir
        self._on_change = on_change

    def raster(self, slot: str, kind: str) -> Raster | None:
        """The catalog entry of a flight's GeoTIFF; ``slot`` is previous or current, ``kind`` elevation or orthophoto."""
        return self.job.rasters.get(slot, {}).get(kind)

    def _set(self, stage: str, **values):
        with self.job.lock:
            self.job.stages[stage].update(values)
            if "message" in values and values["message"]:
                self.job.message = values["message"]
            self.job.updated = _now()
        self._on_change(self.job)

    def check_cancelled(self):
        if self.job.cancel_requested.is_set():
            raise Cancelled()

    @contextmanager
    def stage(self, stage: str, message: str = ""):
        if stage not in SERVICE_STAGES:
            raise ValueError(f"unknown stage {stage!r}; use one of {SERVICE_STAGES}")
        self.check_cancelled()
        with self.job.lock:
            self.job.stage = stage
        self._set(stage, state="running", fraction=0.0, message=message)
        try:
            yield self
        except BaseException:
            self._set(stage, state="failed")
            raise
        with self.job.lock:
            ended_message = self.job.stages[stage]["message"]
        self._set(stage, state="done", fraction=1.0, message=ended_message)

    def progress(self, fraction: float, message: str | None = None):
        """Progress of the running stage, 0 to 1; raises :class:`Cancelled` once the job was cancelled."""
        self.check_cancelled()
        stage = self.job.stage
        if stage is None:
            raise RuntimeError("progress() outside a stage")
        values = {"fraction": max(0.0, min(1.0, float(fraction)))}
        if message is not None:
            values["message"] = message
        self._set(stage, **values)

    def skip(self, stage: str, reason: str):
        self.check_cancelled()
        self._set(stage, state="skipped", fraction=1.0, message=reason)


class JobManager:
    def __init__(self, pipeline, catalog: Catalog, jobs_dir: Path, keep: int = 100):
        self.pipeline = pipeline
        self.catalog = catalog
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.keep = keep
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._lock = threading.Lock()
        self._load_finished()
        self._worker = threading.Thread(target=self._work, name="raven-api-jobs", daemon=True)
        self._worker.start()

    # ---- persistence -------------------------------------------------------------------------------------
    def _dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def _save_status(self, job: Job):
        path = self._dir(job.id) / "status.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(job.status(), indent=1), encoding="utf-8")
        tmp.replace(path)

    def _load_finished(self):
        for status_file in sorted(self.jobs_dir.glob("*/status.json")):
            try:
                status = json.loads(status_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if status.get("state") not in FINAL:   # a job cut off by a restart did not finish
                status.update(state="failed", error={"code": "interrupted", "message": "the service restarted"})
            job = Job(status["id"], None, {}, {})
            job.state, job.stage, job.message = status["state"], status.get("stage"), status.get("message", "")
            job.stages.update(status.get("stages", {}))
            job.error, job.created, job.updated = status.get("error"), status.get("created_at", ""), status.get("updated_at", "")
            self._jobs[job.id] = job
            self._order.append(job.id)

    # ---- API ---------------------------------------------------------------------------------------------
    def submit(self, body: dict) -> Job:
        request = parse_job_request(body)
        missing, ambiguous, rasters = [], [], {}
        for slot, flight in request.flights().items():
            for kind, ref in flight.rasters().items():
                found = self.catalog.matches(ref.fingerprint)
                entry = {"flight": slot, "kind": kind, "file_name": ref.file_name, "fingerprint": ref.fingerprint}
                if not found:
                    missing.append(entry)
                elif len(found) > 1:
                    ambiguous.append({**entry, "locations": [r.location for r in found]})
                else:
                    rasters.setdefault(slot, {})[kind] = found[0]
        if ambiguous:
            raise ApiError(409, "ambiguous_raster",
                           "Several files on the processing server match "
                           + ", ".join(a["file_name"] for a in ambiguous) + ": remove the copies", ambiguous)
        if missing:
            raise ApiError(422, "raster_not_found",
                           "These GeoTIFFs are not on the processing server: "
                           + ", ".join(m["file_name"] or m["fingerprint"] for m in missing), missing)
        job = Job(_new_id(), request, body, rasters)
        self._dir(job.id).mkdir(parents=True)
        (self._dir(job.id) / "request.json").write_text(json.dumps(body, indent=1), encoding="utf-8")
        self._save_status(job)
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
            self._prune()
        self._queue.put(job.id)
        return job

    def _prune(self):
        while len(self._order) > self.keep:
            old = self._jobs.get(self._order[0])
            if old is not None and old.state not in FINAL:
                break
            self._jobs.pop(self._order.pop(0), None)

    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise ApiError(404, "job_not_found", f"no job {job_id}")
        return job

    def position(self, job: Job) -> int | None:
        if job.state != "queued":
            return None
        with self._lock:
            waiting = [j for j in self._order if self._jobs[j].state == "queued"]
        return waiting.index(job.id) + 1 if job.id in waiting else None

    def list(self) -> list[dict]:
        with self._lock:
            jobs = [self._jobs[j] for j in reversed(self._order)]
        return [{k: v for k, v in j.status().items() if k != "stages"} for j in jobs]

    def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        with job.lock:
            if job.state in FINAL:
                return job
            job.cancel_requested.set()
            if job.state == "queued":
                job.state, job.updated = "cancelled", _now()
        self._save_status(job)
        return job

    def result(self, job_id: str) -> dict:
        job = self.get(job_id)
        if job.state != "done":
            raise ApiError(409, "not_done", f"job {job_id} is {job.state}")
        return json.loads((self._dir(job_id) / "result.json").read_text(encoding="utf-8"))

    def evidence(self, job_id: str) -> dict:
        """The boxes behind a finished job's counts (``work/evidence.json``), if its pipeline wrote them."""
        job = self.get(job_id)
        if job.state != "done":
            raise ApiError(409, "not_done", f"job {job_id} is {job.state}")
        path = self._dir(job_id) / "work" / "evidence.json"
        if not path.is_file():
            raise ApiError(404, "no_evidence", f"the {self.pipeline.id} pipeline wrote no evidence for job {job_id}")
        return json.loads(path.read_text(encoding="utf-8"))

    def queued(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.state in ("queued", "running"))

    def shutdown(self):
        self._queue.put(None)

    # ---- worker ------------------------------------------------------------------------------------------
    def _work(self):
        while True:
            job_id = self._queue.get()
            if job_id is None:
                return
            job = self._jobs.get(job_id)
            if job is None or job.state != "queued":
                continue
            self._run(job)

    def _run(self, job: Job):
        workdir = self._dir(job.id) / "work"
        workdir.mkdir(exist_ok=True)
        last_save = [0.0]

        def changed(j: Job):
            if time.monotonic() - last_save[0] > 2:
                last_save[0] = time.monotonic()
                self._save_status(j)

        with job.lock:
            job.state, job.updated = "running", _now()
        self._save_status(job)
        try:
            result = self.pipeline.run(JobContext(job, workdir, changed))
            if not isinstance(result, dict) or not result.get("measurements"):
                raise ApiError(500, "no_measurements", "the pipeline measured nothing for this contract")
            tmp = self._dir(job.id) / "result.tmp"
            tmp.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._dir(job.id) / "result.json")
            with job.lock:
                job.state, job.stage, job.message = "done", None, "finished"
        except Cancelled:
            with job.lock:
                job.state, job.message = "cancelled", "cancelled"
        except ApiError as e:
            with job.lock:
                job.state, job.error = "failed", {"code": e.code, "message": e.message}
        except Exception as e:   # the pipeline's own errors: report them, keep serving
            (self._dir(job.id) / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
            with job.lock:
                job.state = "failed"
                job.error = {"code": "pipeline_error", "message": f"{type(e).__name__}: {e}"}
        with job.lock:
            job.updated = _now()
        self._save_status(job)
