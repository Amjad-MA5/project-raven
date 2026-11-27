"""Paths, constants and small helpers shared by the ingestion modules."""
from __future__ import annotations

import datetime as _dt
import os
import re
from dataclasses import dataclass
from pathlib import Path

CONVERTER_VERSION = "2.1.2"
CONVERTER_ZIP = f"PotreeConverter_{CONVERTER_VERSION}_x64_linux.zip"
CONVERTER_URL = f"https://github.com/potree/PotreeConverter/releases/download/{CONVERTER_VERSION}/{CONVERTER_ZIP}"
CONVERTER_ZIP_SHA256 = "f4040fc9fb30a42a60a7c86b6ee86706e8ad05100e1ae117b8fa13c717855c97"  # official 2.1.2 Linux x64 zip
# PotreeConverter 2.1.3-2.1.5 do not build on Linux/g++ and ship Windows binaries only, hence the pin to 2.1.2.

DEFAULT_STORE = "/root/potree-store"
ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
BYTES_PER_POINT_UNCOMPRESSED = 37  # Potree 2.0 record for the attributes PotreeConverter writes for LAS point format 6/7


def utcnow() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def check_id(value: str) -> str:
    if not ID_RE.match(value):
        raise ValueError(f"invalid dataset id {value!r}: use 1-64 chars of a-z 0-9 . _ - (first char a letter or digit)")
    return value


def default_id(path: str | os.PathLike) -> str:
    name = Path(path).name
    for ext in (".copc.laz", ".laz", ".las"):
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
            break
    value = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:64].strip("-")
    if not value:
        raise ValueError(f"cannot derive a dataset id from {path!r}; pass --id")
    return check_id(value)


@dataclass(frozen=True)
class Store:
    """Directory layout of the store; see viz/README.md."""
    root: Path

    @classmethod
    def open(cls, root: str | os.PathLike | None = None) -> "Store":
        return cls(Path(root or os.environ.get("VIZ_STORE") or DEFAULT_STORE).expanduser().resolve())

    @property
    def catalog(self) -> Path: return self.root / "catalog.json"
    @property
    def lock(self) -> Path: return self.root / "catalog.lock"
    @property
    def libs(self) -> Path: return self.root / "libs"
    @property
    def tools(self) -> Path: return self.root / "tools"
    @property
    def datasets(self) -> Path: return self.root / "datasets"
    @property
    def jobs(self) -> Path: return self.root / "jobs"
    @property
    def tmp(self) -> Path: return self.root / "tmp"

    def dataset_dir(self, dataset_id: str) -> Path:
        return self.datasets / check_id(dataset_id)

    def ensure(self) -> "Store":
        for p in (self.root, self.tools, self.datasets, self.jobs, self.tmp):
            p.mkdir(parents=True, exist_ok=True)
        return self
