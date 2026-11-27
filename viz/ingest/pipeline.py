"""The `add` pipeline: inspect -> scan -> normalise header (temp copy) -> convert -> align offset -> publish -> catalog."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

from . import catalog, converter, las_header
from .config import BYTES_PER_POINT_UNCOMPRESSED, Store, check_id, default_id, utcnow


class IngestError(Exception):
    pass


class Job:
    """Progress log + state file for one `add`. The log always ends with an explicit DONE or FAILED line."""

    def __init__(self, store: Store, dataset_id: str):
        store.jobs.mkdir(parents=True, exist_ok=True)
        self.name = f"{dataset_id}-{time.strftime('%Y%m%dT%H%M%S')}"
        self.log_path = store.jobs / f"{self.name}.log"
        self.state_path = store.jobs / f"{self.name}.json"
        self.state = {"job": self.name, "id": dataset_id, "state": "running", "pid": os.getpid(), "started": utcnow(),
                      "finished": None, "error": None}
        self._write_state()

    @classmethod
    def attach(cls, store: Store, name: str) -> "Job":
        """Re-open a job created by a parent process (used by `add --detach`)."""
        j = cls.__new__(cls)
        j.name = name
        j.log_path = store.jobs / f"{name}.log"
        j.state_path = store.jobs / f"{name}.json"
        j.state = json.loads(j.state_path.read_text())
        j.state["pid"] = os.getpid()
        j._write_state()
        return j

    def _write_state(self) -> None:
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        os.replace(tmp, self.state_path)

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a") as fh:
            fh.write(line + "\n")

    def done(self) -> None:
        self.log("DONE")
        self.state.update(state="done", finished=utcnow())
        self._write_state()

    def fail(self, err: str) -> None:
        self.log(f"FAILED: {err}")
        self.state.update(state="failed", finished=utcnow(), error=err)
        self._write_state()


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def list_jobs(store: Store, limit: int = 20) -> list[dict]:
    """Newest first. A job that says 'running' but whose process is gone is reported as 'stale'."""
    out = []
    for p in store.jobs.glob("*.json"):
        try:
            st = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if st.get("state") == "running" and not _pid_alive(st.get("pid")):
            st["state"] = "stale"
        out.append(st)
    out.sort(key=lambda s: (s.get("started") or "", s.get("job") or ""), reverse=True)
    return out[:limit]


def read_log_tail(store: Store, name: str, lines: int = 8) -> list[str]:
    p = store.jobs / f"{name}.log"
    return p.read_text().splitlines()[-lines:] if p.is_file() else []


def sha256_file(path: Path, on_progress=None) -> str:
    h = hashlib.sha256()
    done = 0
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
            done += len(block)
    return h.hexdigest()


def _preflight(store: Store, info: las_header.LasInfo) -> None:
    need = info.bytes + int(info.point_count * BYTES_PER_POINT_UNCOMPRESSED * 1.05) + (1 << 30)
    free = shutil.disk_usage(store.tmp).free
    if free < need:
        raise IngestError(f"not enough free disk space in {store.tmp}: need about {need / 1e9:.1f} GB "
                          f"(temporary copy + octree + 1 GB headroom), have {free / 1e9:.1f} GB")


def add(src: str | os.PathLike, store: Store, dataset_id: str | None = None, title: str | None = None, force: bool = False,
        encoding: str = "UNCOMPRESSED", verify: bool = False, keep_work: bool = False, job: Job | None = None) -> dict:
    """Ingest one .las/.laz. Returns the catalog entry. Raises IngestError (and logs FAILED) on any problem; nothing partial is left behind."""
    src = Path(src).expanduser().resolve()
    dataset_id = check_id(dataset_id) if dataset_id else default_id(src)
    store.ensure()
    job = job or Job(store, dataset_id)
    work = store.tmp / f"{dataset_id}-{os.getpid()}"
    backup = None
    try:
        if catalog.get(store, dataset_id) and not force:
            raise IngestError(f"dataset {dataset_id!r} already exists (use --force to replace it)")
        if store.dataset_dir(dataset_id).exists() and not force:
            raise IngestError(f"{store.dataset_dir(dataset_id)} already exists (use --force to replace it)")
        t_start = time.monotonic()
        job.log(f"ingest {src.name} as {dataset_id!r} into {store.root}")
        info = las_header.inspect(src)
        job.log(f"LAS {info.version}, point format {info.point_format}, {info.point_count:,} points, {info.bytes / 1e6:.1f} MB, "
                f"scale {info.scale}, crs {info.crs}")
        _preflight(store, info)
        job.log("hashing source (SHA-256)")
        digest = sha256_file(src)

        conv_dir = converter.ensure_converter(store, job.log)
        converter.ensure_libs(store, job.log)

        job.log("scanning all points for the true integer extents")
        last = [0]

        def prog(done: int, total: int) -> None:
            if done // 20_000_000 > last[0]:
                last[0] = done // 20_000_000
                job.log(f"scan: {done:,}/{total:,} points")

        lo, hi, n = las_header.scan_extents(src, prog)
        err = las_header.header_error_m(info, lo, hi)
        header_ok = err <= 0
        job.log(f"scanned {n:,} points; header box {'contains every point' if header_ok else f'is too tight by up to {err * 1e6:.1f} micrometres'}")

        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        norm = work / f"{dataset_id}.normalized{src.suffix.lower()}"
        pad = las_header.write_normalized_copy(src, norm, info, lo, hi)
        job.log("wrote temporary copy with a half-step-padded header box (source untouched)")

        out = work / "octree"
        conv_info = converter.run_converter(store, norm, out, encoding, job.log)
        adj = converter.align_metadata_offset(out / "metadata.json", info.offset, info.scale, lo)
        meta = json.loads((out / "metadata.json").read_text())
        if int(meta["points"]) != info.point_count:
            raise IngestError(f"converter wrote {meta['points']:,} points but the source has {info.point_count:,}")
        job.log(f"converted: {int(meta['points']):,} points in {conv_info['seconds']} s, peak RSS {conv_info['peak_rss_mb']} MB; "
                f"offset aligned to the source grid")

        tmin, tmax = las_header.true_extent(info, lo, hi)
        octree_bytes = (out / "octree.bin").stat().st_size
        dataset_bytes = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
        entry = {
            "id": dataset_id,
            "title": title or dataset_id,
            "path": f"datasets/{dataset_id}/metadata.json",
            "points": info.point_count,
            "bbox": {"min": [float(v) for v in tmin], "max": [float(v) for v in tmax]},
            "crs": info.crs,
            "attributes": [a["name"] for a in meta["attributes"]],
            "source": {"name": src.name, "bytes": info.bytes, "sha256": digest, "las_version": info.version,
                       "point_format": info.point_format, "scale": info.scale, "offset": info.offset},
            "normalize": {"pad_scale_steps": pad["pad_scale_steps"], "header_was_valid": header_ok,
                          "header_error_m": round(max(err, 0.0), 9), "min_integer": [int(v) for v in lo],
                          "max_integer": [int(v) for v in hi], **adj},
            "converter": {"name": "PotreeConverter", "version": converter.CONVERTER_VERSION, "encoding": encoding,
                          "seconds": conv_info["seconds"], "peak_rss_mb": conv_info["peak_rss_mb"]},
            "octree_bytes": octree_bytes,
            "dataset_bytes": dataset_bytes,
            "created": utcnow(),
            "verify": {"status": "not-run", "at": None, "detail": None},
        }
        (out / "source.json").write_text(json.dumps({**entry, "source_path": str(src)}, indent=2))

        final = store.dataset_dir(dataset_id)
        if final.exists():  # --force: keep the old copy until the new one is in place
            backup = work / "previous"
            os.replace(final, backup)
        os.replace(out, final)
        try:
            catalog.upsert(store, entry, replace=True)
        except Exception:
            shutil.rmtree(final, ignore_errors=True)
            if backup is not None:
                os.replace(backup, final)
            raise
        job.log(f"registered {dataset_id!r} ({octree_bytes / 1e9:.2f} GB octree) after {time.monotonic() - t_start:.0f} s")

        if verify:
            from . import verify as verify_mod
            result = verify_mod.verify_dataset(store, dataset_id, log=job.log)
            job.log(f"verification: {result['status']}")
            entry = catalog.get(store, dataset_id) or entry
            if result["status"] == "fail":
                why = result["detail"].get("reason") or "fields differ: " + ", ".join(k for k, v in result["detail"].get("fields", {}).items() if not v)
                raise IngestError(f"verification failed ({why}); the dataset stays registered and is flagged VERIFY FAILED in the catalog")
        job.done()
        return entry
    except KeyboardInterrupt:
        job.fail("interrupted")
        raise
    except Exception as e:
        msg = e.args[0] if isinstance(e, (IngestError, las_header.LasError, converter.ConverterError, catalog.CatalogError)) and e.args else repr(e)
        if not isinstance(e, (IngestError, las_header.LasError, converter.ConverterError, catalog.CatalogError)):
            job.log("unexpected error:\n" + traceback.format_exc())
        job.fail(str(msg))
        raise IngestError(str(msg)) from e
    finally:
        if not keep_work:
            shutil.rmtree(work, ignore_errors=True)
