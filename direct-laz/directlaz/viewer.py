"""viewer: a pinned, self-built OpenLiDARViewer in direct-laz/.cache/. Nothing is installed system-wide and the upstream source is never modified.

Pins (all checked): Node tarball SHA-256, the viewer's git commit, and the SHA-256 of its package-lock.json.
Licence: OpenLiDARViewer is AGPL-3.0. We build it unmodified for local use and serve it as shipped; our launcher is a separate page.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

from .config import CACHE, utcnow

NODE_VERSION = "v22.23.5"                       # Node 22 LTS ("Jod"); the viewer needs ^22.18.0 || >=24.11.0
NODE_TARBALL = f"node-{NODE_VERSION}-linux-x64.tar.xz"
NODE_URL = f"https://nodejs.org/dist/{NODE_VERSION}/{NODE_TARBALL}"
NODE_SHA256 = "cdeb8670a0c81f51b4dc4ac61919f9b1ad917b304bf8221eb939570663d240f8"
VIEWER_REPO = "https://github.com/Aurtechmx/openlidarviewer.git"
VIEWER_TAG = "v0.7.1"                           # latest published release when this was written; `main` is an alpha
VIEWER_COMMIT = "1efd64f6703abcc81b7e9c6e8ebd67ff2e43a3a2"
VIEWER_LOCK_SHA256 = "87c3623341545b3a8077d40a88424e640667a02d282a299a7d40ce27bdb2fee5"
LICENCE = "AGPL-3.0"


class ViewerError(Exception):
    pass


def paths(cache: Path = CACHE) -> dict:
    return {"cache": cache, "node": cache / "node" / f"node-{NODE_VERSION}-linux-x64", "src": cache / "openlidarviewer",
            "dist": cache / "openlidarviewer" / "dist", "meta": cache / "viewer.json", "npm_cache": cache / "npm-cache"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ensure_node(cache: Path = CACHE, log=print, use_system: bool = False) -> Path:
    """Return the directory holding bin/node. Downloads the pinned tarball (checksum verified) unless --use-system-node."""
    if use_system:
        exe = shutil.which("node")
        if not exe:
            raise ViewerError("--use-system-node: no `node` on PATH")
        out = subprocess.run([exe, "--version"], capture_output=True, text=True).stdout.strip()
        m = re.match(r"v(\d+)\.(\d+)", out)
        if not m or not ((int(m[1]), int(m[2])) >= (22, 18)):
            raise ViewerError(f"system node {out} is too old: the viewer needs Node >= 22.18 (or >= 24.11)")
        return Path(exe).resolve().parent.parent
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise ViewerError(f"the pinned Node build is linux-x64; this is {platform.system()} {platform.machine()}. Install Node >= 22.18 and use --use-system-node")
    p = paths(cache)
    node = p["node"]
    if (node / "bin" / "node").is_file():
        return node
    (cache / "node").mkdir(parents=True, exist_ok=True)
    tmp = cache / "node" / f".fetch-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        tgz = tmp / NODE_TARBALL
        log(f"downloading {NODE_URL}")
        with urllib.request.urlopen(NODE_URL, timeout=120) as r, open(tgz, "wb") as fh:
            shutil.copyfileobj(r, fh)
        got = _sha256(tgz)
        if got != NODE_SHA256:
            raise ViewerError(f"SHA-256 mismatch for {NODE_TARBALL}: got {got}, expected {NODE_SHA256}")
        with tarfile.open(tgz) as t:
            t.extractall(tmp / "x", filter="data")
        shutil.rmtree(node, ignore_errors=True)
        os.replace(tmp / "x" / f"node-{NODE_VERSION}-linux-x64", node)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out = subprocess.run([str(node / "bin" / "node"), "--version"], capture_output=True, text=True).stdout.strip()
    if out != NODE_VERSION:
        raise ViewerError(f"unpacked node reports {out!r}, expected {NODE_VERSION}")
    log(f"Node {out} ready in {node}")
    return node


def ensure_source(cache: Path = CACHE, log=print) -> Path:
    p = paths(cache)
    src = p["src"]

    def head() -> str:
        return subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    if src.is_dir() and head() == VIEWER_COMMIT:
        return src
    shutil.rmtree(src, ignore_errors=True)
    cache.mkdir(parents=True, exist_ok=True)
    log(f"cloning {VIEWER_REPO} at {VIEWER_TAG}")
    r = subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", VIEWER_TAG, VIEWER_REPO, str(src)], capture_output=True, text=True)
    if r.returncode != 0:
        raise ViewerError(f"git clone failed: {r.stderr.strip()[-300:]}")
    if head() != VIEWER_COMMIT:
        got = head()
        shutil.rmtree(src, ignore_errors=True)
        raise ViewerError(f"tag {VIEWER_TAG} now points at {got}, not the pinned {VIEWER_COMMIT}; refusing to build (update the pin after reviewing the change)")
    lock = _sha256(src / "package-lock.json")
    if lock != VIEWER_LOCK_SHA256:
        shutil.rmtree(src, ignore_errors=True)
        raise ViewerError(f"package-lock.json hash {lock} differs from the pinned {VIEWER_LOCK_SHA256}")
    log(f"viewer source at {VIEWER_TAG} ({VIEWER_COMMIT[:7]}), lockfile verified")
    return src


def _run(cmd, cwd, env, log, what: str, timeout: int) -> None:
    log(f"{what}: {' '.join(cmd)}")
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            tail = (tail + [line])[-25:]
        if time.monotonic() - t0 > timeout:
            proc.kill()
            raise ViewerError(f"{what} timed out after {timeout} s")
    code = proc.wait()
    if code != 0:
        raise ViewerError(f"{what} failed (exit {code}):\n" + "\n".join(tail[-15:]))
    log(f"{what}: done in {time.monotonic() - t0:.0f} s")


def build(cache: Path = CACHE, log=print, use_system_node: bool = False, rebuild: bool = False) -> dict:
    p = paths(cache)
    meta = None
    if p["meta"].is_file() and not rebuild:
        try:
            meta = json.loads(p["meta"].read_text())
        except json.JSONDecodeError:
            meta = None
    if meta and meta.get("viewer", {}).get("commit") == VIEWER_COMMIT and meta.get("node", {}).get("version") == (None if use_system_node else NODE_VERSION) \
            and (p["dist"] / "index.html").is_file():
        log("viewer already built for the pinned versions (use --rebuild to redo)")
        return meta
    node = ensure_node(cache, log, use_system_node)
    src = ensure_source(cache, log)
    env = dict(os.environ)
    env["PATH"] = f"{node / 'bin'}:{env['PATH']}"
    env["npm_config_cache"] = str(p["npm_cache"])
    env["npm_config_update_notifier"] = "false"
    env["NODE_OPTIONS"] = "--max-old-space-size=4096"
    env["CI"] = "1"
    npm = str(node / "bin" / "npm")
    _run([npm, "ci", "--ignore-scripts", "--no-audit", "--no-fund"], src, env, log, "npm ci (lifecycle scripts disabled)", 1800)
    shutil.rmtree(p["dist"], ignore_errors=True)
    _run([npm, "run", "build"], src, env, log, "npm run build (tsc --noEmit && vite build)", 3600)
    if not (p["dist"] / "index.html").is_file():
        raise ViewerError("build finished but dist/index.html is missing")
    files = [f for f in p["dist"].rglob("*") if f.is_file()]
    node_ver = subprocess.run([str(node / "bin" / "node"), "--version"], capture_output=True, text=True).stdout.strip()
    meta = {"built": utcnow(), "licence": LICENCE,
            "viewer": {"repo": VIEWER_REPO, "tag": VIEWER_TAG, "commit": VIEWER_COMMIT, "package_lock_sha256": VIEWER_LOCK_SHA256},
            "node": {"version": None if use_system_node else NODE_VERSION, "reported": node_ver, "sha256": None if use_system_node else NODE_SHA256},
            "dist": {"path": str(p["dist"]), "files": len(files), "bytes": sum(f.stat().st_size for f in files)},
            "note": "OpenLiDARViewer is AGPL-3.0. It is built unmodified for local use; the launcher page is a separate file."}
    tmp = p["meta"].with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(tmp, p["meta"])
    log(f"viewer built: {meta['dist']['files']} files, {meta['dist']['bytes'] / 1e6:.1f} MB in {p['dist']}")
    return meta


def status(cache: Path = CACHE) -> dict | None:
    p = paths(cache)
    if not p["meta"].is_file():
        return None
    meta = json.loads(p["meta"].read_text())
    meta["ready"] = (p["dist"] / "index.html").is_file()
    return meta
