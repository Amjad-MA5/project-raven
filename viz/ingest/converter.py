"""Fetching/caching the pinned PotreeConverter, running it, and correcting `offset` in its metadata.json."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import resource
import shutil
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

from .config import CONVERTER_URL, CONVERTER_VERSION, CONVERTER_ZIP, CONVERTER_ZIP_SHA256, Store

PROGRESS_RE = re.compile(r"\[(\d+)%, (\d+)s\], \[([A-Z]+): (\d+)%")
Log = Callable[[str], None]


class ConverterError(Exception):
    pass


def converter_dir(store: Store) -> Path:
    return store.tools / f"PotreeConverter-{CONVERTER_VERSION}"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(dst: Path, log: Log) -> None:
    log(f"downloading {CONVERTER_URL}")
    try:
        with urllib.request.urlopen(CONVERTER_URL, timeout=120) as r, open(dst, "wb") as fh:
            shutil.copyfileobj(r, fh)
    except Exception as e:  # fall back to the GitHub CLI if direct download is blocked
        if shutil.which("gh"):
            log(f"direct download failed ({e}); trying gh")
            subprocess.run(["gh", "release", "download", CONVERTER_VERSION, "-R", "potree/PotreeConverter",
                            "-p", CONVERTER_ZIP, "-D", str(dst.parent), "--clobber"], check=True)
            # `gh release download -D <dir>` writes <dir>/<asset name>, which is exactly dst
        else:
            raise ConverterError(f"cannot download {CONVERTER_URL}: {e}") from e


def ensure_converter(store: Store, log: Log = print) -> Path:
    """Return the directory holding the PotreeConverter binary, downloading and verifying it once."""
    target = converter_dir(store)
    binary = target / "PotreeConverter"
    if binary.is_file() and os.access(binary, os.X_OK):
        return target
    store.tools.mkdir(parents=True, exist_ok=True)
    work = store.tools / f".fetch-{os.getpid()}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        zpath = work / CONVERTER_ZIP
        _download(zpath, log)
        got = _sha256(zpath)
        if got != CONVERTER_ZIP_SHA256:
            raise ConverterError(f"SHA-256 mismatch for {CONVERTER_ZIP}: got {got}, expected {CONVERTER_ZIP_SHA256}")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(work / "x")
        inner = work / "x" / f"PotreeConverter_{CONVERTER_VERSION}_x64_linux"
        if not (inner / "PotreeConverter").is_file():
            raise ConverterError("unexpected layout inside the converter zip")
        (inner / "PotreeConverter").chmod(0o755)  # zip extraction drops the executable bit
        shutil.rmtree(target, ignore_errors=True)
        os.replace(inner, target)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    out = subprocess.run([str(binary), "--help"], env=_env(target), capture_output=True, text=True)
    if "PotreeConverter <source>" not in (out.stdout + out.stderr):
        raise ConverterError(f"converter smoke test failed: {(out.stdout + out.stderr)[-300:]}")
    log(f"PotreeConverter {CONVERTER_VERSION} ready in {target}")
    return target


def ensure_libs(store: Store, log: Log = print) -> Path:
    """Copy the Potree JS/CSS bundle shipped with the converter into <store>/libs once."""
    if (store.libs / "potree" / "potree.js").is_file():
        return store.libs
    src = converter_dir(store) / "resources" / "page_template" / "libs"
    if not src.is_dir():
        raise ConverterError(f"viewer libraries not found at {src}")
    tmp = store.root / f".libs-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp)
    shutil.rmtree(store.libs, ignore_errors=True)
    os.replace(tmp, store.libs)
    log(f"viewer libraries copied to {store.libs}")
    return store.libs


def _env(conv_dir: Path) -> dict:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{conv_dir}:{env.get('LD_LIBRARY_PATH', '')}"  # bundled liblaszip.so
    return env


def run_converter(store: Store, src: Path, out_dir: Path, encoding: str = "UNCOMPRESSED", log: Log = print,
                  on_progress: Callable[[str, int, int], None] | None = None) -> dict:
    """Run PotreeConverter on src into out_dir (must not exist). Returns timing/resource info; raises ConverterError on failure."""
    if encoding not in ("UNCOMPRESSED", "BROTLI"):
        raise ConverterError(f"unknown encoding {encoding!r} (use UNCOMPRESSED or BROTLI)")
    conv = converter_dir(store)
    cmd = [str(conv / "PotreeConverter"), str(src), "-o", str(out_dir), "--encoding", encoding]
    log("running: " + " ".join(cmd))
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, env=_env(conv), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            universal_newlines=True)
    tail: list[str] = []
    last = (-1, "")
    phase_seconds: dict[str, int] = {}
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        m = PROGRESS_RE.search(line)
        if m:
            overall, secs, phase, pct = int(m[1]), int(m[2]), m[3], int(m[4])
            phase_seconds[phase] = secs
            if on_progress:
                on_progress(phase, overall, pct)
            if (overall // 10, phase) != last:  # one log line per 10 % step / phase change
                last = (overall // 10, phase)
                log(f"converter: {overall}% overall, {phase} {pct}%, {secs}s elapsed")
        else:
            tail.append(line)
            tail = tail[-40:]
    code = proc.wait()
    after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if code != 0 or not (out_dir / "metadata.json").is_file():
        errs = [l for l in tail if "ERROR" in l or "rror" in l] or tail[-8:]
        raise ConverterError(f"PotreeConverter exited with code {code}: " + " | ".join(errs)[-600:])
    return {"seconds": round(time.monotonic() - t0, 1), "exit_code": code, "phase_seconds": phase_seconds,
            "peak_rss_mb": round(max(before, after) / 1024, 1)}


def align_metadata_offset(meta_path: Path, src_offset, scale, lo) -> dict:
    """Add the half-step padding back to `offset` so that  offset == source_offset + lo*scale  exactly.

    The converter wrote offset = (lo - 0.5)*scale + source_offset and rounded every coordinate DOWN, so
    octree_integer == source_integer - lo. With the corrected offset, int*scale + offset reproduces the source coordinate.
    """
    meta = json.loads(meta_path.read_text())
    old = [float(v) for v in meta["offset"]]
    decimals = max(8, int(math.ceil(-math.log10(min(scale)))) + 4)
    new = [round(float(src_offset[i]) + int(lo[i]) * float(scale[i]), decimals) for i in range(3)]
    for i in range(3):
        if abs((new[i] - old[i]) - 0.5 * scale[i]) > 1e-3 * scale[i]:
            raise ConverterError(f"unexpected converter offset on axis {i}: {old[i]!r} (expected {new[i] - 0.5 * scale[i]!r})")
    meta["offset"] = new
    tmp = meta_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=4))
    os.replace(tmp, meta_path)
    return {"offset_from_converter": old, "offset_corrected": new}
