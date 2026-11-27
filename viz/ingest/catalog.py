"""catalog.json: a small, lock-protected, atomically written list of registered datasets."""
from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager

from .config import Store, check_id, utcnow

SCHEMA_VERSION = 1


class CatalogError(Exception):
    pass


@contextmanager
def _locked(store: Store):
    store.root.mkdir(parents=True, exist_ok=True)
    with open(store.lock, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _read(store: Store) -> dict:
    if not store.catalog.is_file():
        return {"version": SCHEMA_VERSION, "updated": utcnow(), "datasets": []}
    try:
        data = json.loads(store.catalog.read_text())
    except json.JSONDecodeError as e:
        raise CatalogError(f"{store.catalog} is not valid JSON ({e}); fix or remove it") from e
    if not isinstance(data, dict) or not isinstance(data.get("datasets"), list):
        raise CatalogError(f"{store.catalog} has an unexpected structure")
    return data


def _write(store: Store, data: dict) -> None:
    data["version"] = SCHEMA_VERSION
    data["updated"] = utcnow()
    tmp = store.catalog.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, store.catalog)  # readers (the webapp) never see a half-written file


def load(store: Store) -> dict:
    return _read(store)


def get(store: Store, dataset_id: str) -> dict | None:
    return next((d for d in _read(store)["datasets"] if d.get("id") == dataset_id), None)


def upsert(store: Store, entry: dict, replace: bool = False) -> None:
    check_id(entry["id"])
    with _locked(store):
        data = _read(store)
        existing = [i for i, d in enumerate(data["datasets"]) if d.get("id") == entry["id"]]
        if existing and not replace:
            raise CatalogError(f"dataset {entry['id']!r} already exists (use --force to replace it)")
        if existing:
            data["datasets"][existing[0]] = entry
        else:
            data["datasets"].append(entry)
        _write(store, data)


def update(store: Store, dataset_id: str, patch: dict) -> dict:
    """Shallow-merge `patch` into an entry (nested dicts are merged one level deep)."""
    with _locked(store):
        data = _read(store)
        for d in data["datasets"]:
            if d.get("id") == dataset_id:
                for k, v in patch.items():
                    d[k] = {**d.get(k, {}), **v} if isinstance(v, dict) and isinstance(d.get(k), dict) else v
                _write(store, data)
                return d
    raise CatalogError(f"no dataset {dataset_id!r} in the catalog")


def remove(store: Store, dataset_id: str) -> bool:
    with _locked(store):
        data = _read(store)
        keep = [d for d in data["datasets"] if d.get("id") != dataset_id]
        if len(keep) == len(data["datasets"]):
            return False
        data["datasets"] = keep
        _write(store, data)
        return True
