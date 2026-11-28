#!/usr/bin/env python
"""Download the SNAP Aerial checkpoint (SNAP_Aerial.pth, "SNAP - Aerial" in the README of neu-3dvi/SNAP: trained on STPLS3D + DALES) from Google Drive and verify it.

    pixi run -e engine download-checkpoint                          # to /root/SNAP/checkpoints/SNAP_Aerial.pth
    pixi run -e engine download-checkpoint --out /somewhere/SNAP_Aerial.pth
    python download_checkpoint.py --help

What it does, in order:
  1. a file already at --out whose SHA-256 matches is left alone (nothing is downloaded);
  2. a file there with another hash is NOT touched unless --force (it may be a different checkpoint you want to keep);
  3. the download goes to `<out>.part`; a failed, tiny (Drive's HTML error page) or wrong-hash download is deleted and the old file stays as it was;
  4. the hash is compared with the pinned one (the file the project was tested with); if the maintainers replaced the file on Drive, pass --accept-any-hash (the file
     is still checked as below) or --sha256 <new hash>;
  5. if torch is importable the file is loaded with weights_only=True (tensors and plain containers only, so a pickle cannot run code) and must hold a `model` dict;
  6. only then is it renamed to --out.
Exit status: 0 ok, 2 refused or failed (the message says what to do). Needs `gdown` (it is in the `engine` pixi environment)."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

DRIVE_ID = "1VnRuXuLfxs-CTG5_bAbJ5MO7Kd-MSCAK"                                      # "SNAP - Aerial" in the SNAP README
SHA256 = "0c5870513430d5d3c5412911a4203fdebfc6cce7292c422c5f601b45fa44b79f"          # of the file downloaded 2026-11-28 (199,168,122 bytes)
DEFAULT_OUT = "/root/SNAP/checkpoints/SNAP_Aerial.pth"
MIN_BYTES = 50_000_000                                                              # a Drive error page is a few KB; the real file is about 199 MB


class DownloadError(RuntimeError):
    pass


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def gdown_fetch(file_id: str, dest: Path) -> None:
    import gdown                                                                    # only needed when something really is downloaded
    got = gdown.download(id=file_id, output=str(dest), quiet=False)
    if got is None:
        raise RuntimeError("gdown returned no file (Drive download quota exceeded, the link is no longer shared, or there is no network)")


def load_check(path) -> dict:
    """weights_only load: refuses anything but tensors and plain containers. Returns a short summary; skipped (None) when torch is not installed."""
    try:
        import torch
    except ImportError:
        return {"skipped": "torch not installed"}
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or not isinstance(ck.get("model"), dict) or not ck["model"]:
        raise ValueError("no `model` state dict in the file")
    n = sum(v.numel() for v in ck["model"].values() if hasattr(v, "numel"))
    return {"tensors": len(ck["model"]), "parameters_M": round(n / 1e6, 1)}


def _drop(p: Path) -> None:
    try:
        p.unlink()
    except FileNotFoundError:
        pass


def ensure(out, file_id: str = DRIVE_ID, sha256: str | None = SHA256, force: bool = False, accept_any_hash: bool = False,
           fetch=gdown_fetch, check=load_check, log=print) -> Path:
    """Make sure `out` holds the verified checkpoint; returns its path. Raises DownloadError with an actionable message."""
    out = Path(out)
    part = out.with_name(out.name + ".part")
    if out.exists():
        have = sha256_file(out)
        if sha256 and have == sha256:
            log(f"{out} is already there and its SHA-256 matches ({have[:12]}...); nothing to download")
            if check:
                try:
                    log(f"weights_only load ok: {check(out)}")
                except Exception as e:
                    raise DownloadError(f"{out} has the expected hash but does not load as plain weights: {type(e).__name__}: {e}") from e
            return out
        if not force:
            raise DownloadError(f"{out} exists with SHA-256 {have[:12]}... (expected {(sha256 or 'any')[:12]}...). It was left untouched. "
                                f"Use --force to replace it, or --out to download somewhere else.")
        log(f"--force: {out} will be replaced only after a verified download")
    out.parent.mkdir(parents=True, exist_ok=True)
    _drop(part)
    log(f"downloading Google Drive file {file_id} to {part}")
    try:
        fetch(file_id, part)
    except Exception as e:
        _drop(part)
        raise DownloadError(f"download failed: {type(e).__name__}: {e}\nOpen https://drive.google.com/file/d/{file_id}/view in a browser, download it by hand "
                            f"and put it at {out}; run this script again to verify it.") from e
    size = part.stat().st_size if part.exists() else 0
    if size < MIN_BYTES:
        _drop(part)
        raise DownloadError(f"the downloaded file is only {size} bytes (expected about 199 MB): probably Drive's error page (quota or sharing). Nothing was installed.")
    got = sha256_file(part)
    if sha256 and got != sha256 and not accept_any_hash:
        _drop(part)
        raise DownloadError(f"SHA-256 mismatch: got {got}, expected {sha256}. Nothing was installed. If the SNAP authors replaced the file, "
                            f"re-run with --accept-any-hash (it is still checked with weights_only) or --sha256 {got}.")
    if check:
        try:
            log(f"weights_only load ok: {check(part)}")
        except Exception as e:
            _drop(part)
            raise DownloadError(f"the file does not load as plain weights ({type(e).__name__}: {e}). Nothing was installed.") from e
    os.replace(part, out)
    log(f"installed {out} ({size:,} bytes, SHA-256 {got})")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=DEFAULT_OUT, help=f"where to put the checkpoint (default {DEFAULT_OUT})")
    ap.add_argument("--id", default=DRIVE_ID, help="Google Drive file id (default: SNAP - Aerial)")
    ap.add_argument("--sha256", default=SHA256, help="expected SHA-256 (default: the pinned hash of the tested file)")
    ap.add_argument("--accept-any-hash", action="store_true", help="install a download whose hash differs from the pinned one (still checked with weights_only)")
    ap.add_argument("--force", action="store_true", help="replace an existing file whose hash differs (only after a verified download)")
    a = ap.parse_args(argv)
    try:
        ensure(a.out, a.id, a.sha256, a.force, a.accept_any_hash)
    except DownloadError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
