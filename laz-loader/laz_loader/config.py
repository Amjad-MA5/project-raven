"""Constants and small shared helpers."""
from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path

from . import __version__

TOOL = f"laz-loader {__version__}"
PACKAGE_DIR = Path(__file__).resolve().parent
ROOT = PACKAGE_DIR.parent                      # laz-loader/
CACHE = ROOT / ".cache"                        # pinned Node + viewer build (git-ignored)
DEFAULT_OUT = ROOT / "out"                     # run directories (git-ignored)

DEFAULT_MAX_POINTS = 3_000_000                 # OpenLiDARViewer's stated load budget on a capable desktop
DEFAULT_BIN_M = 1.0
DEFAULT_PORT = 8095
AXES = {"x": 0, "y": 1}
AXIS_FIELD = {0: "X", 1: "Y"}


def utcnow() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def piece_id(rank: int, total: int) -> str:
    """p01.. (width grows with the number of pieces so ids sort as text)."""
    return f"p{rank:0{max(2, len(str(total)))}d}"


def run_name(path) -> str:
    stem = Path(path).name
    for ext in (".copc.laz", ".laz", ".las"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    name = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")
    if not name:
        raise ValueError(f"cannot derive a run name from {path!r}; pass --out")
    return name[:64]
