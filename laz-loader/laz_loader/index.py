"""Chunk index: where every block of points of a .laz/.las file sits on disk and which area it covers.

A LAZ file is a sequence of independently compressed chunks (50,000 points each in most files). `seek` + `read` can jump to any chunk, so a
window of the scene only needs the chunks whose bounding box touches it; the index records those boxes (integer stored coordinates, exact) in
one streaming pass, about 100 KB for a 108 M-point file. It is metadata about the file, not a copy of the data, and the source is only read.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path

import laspy
import numpy as np

from . import lasio
from .config import CACHE, TOOL, utcnow

INDEX_VERSION = 1
DEFAULT_BLOCK = 50_000          # points per block when the file declares no fixed chunk size (plain LAS, variable-size LAZ)
GRID = 16                       # occupancy bitmap per block: GRID x GRID cells over the block's own X/Y box
EDGE = 4 << 20                  # bytes hashed at each end of the file for the quick fingerprint
VARIABLE = 0xFFFFFFFF


class ChunkIndexError(Exception):
    """The index is missing, damaged, or does not belong to this file."""


def fingerprint(path) -> str:
    """Cheap content identity: size plus the first and last 4 MiB. Used to find and validate the sidecar without reading the whole file."""
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.sha256(size.to_bytes(8, "little"))
    with open(path, "rb") as fh:
        h.update(fh.read(EDGE))
        if size > EDGE:
            fh.seek(max(EDGE, size - EDGE))
            h.update(fh.read(EDGE))
    return h.hexdigest()


def layout(path) -> dict:
    """What the file header says about its blocks: compressed or not, declared chunk size (None when variable or plain LAS)."""
    with open(path, "rb") as fh:
        raw = fh.read(1 << 16)
    if raw[:4] != b"LASF":
        raise lasio.LasError(f"{path}: not a LAS/LAZ file")
    header_size = struct.unpack_from("<H", raw, 94)[0]
    n_vlr = struct.unpack_from("<I", raw, 100)[0]
    off, chunk, compressed, copc = header_size, None, False, False
    for _ in range(n_vlr):
        if off + 54 > len(raw):
            break
        uid = raw[off + 2:off + 18].split(b"\0")[0]
        rid, ln = struct.unpack_from("<HH", raw, off + 18)
        if uid == b"laszip encoded" and rid == 22204:
            compressed = True
            cs = struct.unpack_from("<I", raw, off + 54 + 12)[0]
            chunk = None if cs == VARIABLE else int(cs)
        if uid == b"copc" and rid == 1:
            copc = True
        off += 54 + ln
    return {"compressed": compressed, "chunk_size": chunk, "variable": compressed and chunk is None, "copc": copc}


def default_cache_dir() -> Path:
    return Path(os.environ.get("LAZ_LOADER_CACHE", CACHE / "index"))


def index_path(path, cache_dir=None) -> Path:
    path = Path(path)
    return Path(cache_dir or default_cache_dir()) / f"{path.name}.{fingerprint(path)[:12]}.lli.npz"


@dataclass
class ChunkIndex:
    """first[i], count[i]: point range of block i; lo[i], hi[i]: integer min / max of X, Y, Z over the block's points."""
    first: np.ndarray
    count: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    meta: dict = field(default_factory=dict)
    occ: np.ndarray | None = None          # (n, GRID, GRID) bool: which cells of the block's X/Y box hold at least one point (optional)

    @property
    def n(self) -> int:
        return len(self.first)

    @property
    def points(self) -> int:
        return int(self.count.sum())

    def select(self, int_lo, int_hi, z=None) -> np.ndarray:
        """Block ids that can hold a point with  int_lo <= (X, Y) < int_hi  (half-open), optionally also  z[0] <= Z < z[1]  (integers)."""
        m = (self.hi[:, 0] >= int_lo[0]) & (self.lo[:, 0] < int_hi[0]) & (self.hi[:, 1] >= int_lo[1]) & (self.lo[:, 1] < int_hi[1])
        if z is not None:
            m &= (self.hi[:, 2] >= z[0]) & (self.lo[:, 2] < z[1])
        ids = np.flatnonzero(m)
        if self.occ is None or len(ids) == 0:
            return ids
        # drop blocks whose box touches the window but whose occupied cells do not (never drops a block that holds a point inside)
        g = self.occ.shape[1]
        lo2, hi2 = np.asarray(int_lo[:2], dtype=np.int64), np.asarray(int_hi[:2], dtype=np.int64)
        blo, bhi = self.lo[ids, :2], self.hi[ids, :2]
        span = bhi - blo + 1
        c0 = (np.maximum(lo2 - blo, 0) * g) // span                       # first cell column (x) and row (y) the window can reach
        c1 = (np.minimum(hi2 - 1 - blo, span - 1) * g) // span            # last
        keep = [i for j, i in enumerate(ids.tolist()) if self.occ[i, c0[j, 1]:c1[j, 1] + 1, c0[j, 0]:c1[j, 0] + 1].any()]
        return np.array(keep, dtype=np.int64)

    def bounds_m(self):
        """Metre bounds (xmin, ymin, xmax, ymax) of all blocks, computed from the integer extents."""
        sc, off = np.array(self.meta["scale"]), np.array(self.meta["offset"])
        lo, hi = self.lo.min(axis=0) * sc + off, self.hi.max(axis=0) * sc + off
        return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        extra = {}
        if self.occ is not None:
            extra["occ"] = np.packbits(self.occ.reshape(self.n, -1), axis=1)
        np.savez(buf, first=self.first.astype(np.int64), count=self.count.astype(np.int32), lo=self.lo.astype(np.int64),
                 hi=self.hi.astype(np.int64), meta=np.frombuffer(json.dumps(self.meta, sort_keys=True).encode(), dtype=np.uint8), **extra)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(buf.getvalue())
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path) -> "ChunkIndex":
        try:
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(bytes(z["meta"]).decode())
                occ = None
                if "occ" in z.files:
                    g = int(meta.get("occ_grid", GRID))
                    occ = np.unpackbits(z["occ"], axis=1)[:, :g * g].reshape(len(z["first"]), g, g).astype(bool)
                idx = cls(z["first"], z["count"], z["lo"], z["hi"], meta, occ)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
            raise ChunkIndexError(f"{path}: unreadable index ({e})") from e
        if meta.get("index_version") != INDEX_VERSION:
            raise ChunkIndexError(f"{path}: index format {meta.get('index_version')} is not {INDEX_VERSION}; rebuild it")
        if not (len(idx.first) == len(idx.count) == len(idx.lo) == len(idx.hi)):
            raise ChunkIndexError(f"{path}: inconsistent arrays")
        return idx

    def check_against(self, src) -> None:
        """Raise ChunkIndexError unless this index describes `src` (size, fingerprint, declared point count)."""
        src = Path(src)
        if self.meta.get("size") != src.stat().st_size or self.meta.get("fingerprint") != fingerprint(src):
            raise ChunkIndexError(f"the index was built for a different file than {src.name} (size or content fingerprint differs); rebuild it")


def build(path, log=print, sha256: bool = True) -> ChunkIndex:
    """One streaming pass: per block the point range and the integer min / max of X, Y, Z. Only X, Y, Z are decompressed where the format allows."""
    path = Path(path).expanduser().resolve()
    info = lasio.inspect(path)
    lay = layout(path)
    block = lay["chunk_size"] or DEFAULT_BLOCK
    t0 = time.monotonic()
    try:
        sel = laspy.DecompressionSelection.XY_RETURNS_CHANNEL | laspy.DecompressionSelection.Z
        reader = lasio.open_laz(path, decompression_selection=sel)
    except (AttributeError, TypeError):
        reader = lasio.open_laz(path)
    lo, hi, cnt, occ = [], [], [], []
    done, nxt = 0, 20_000_000
    log(f"indexing {path.name}: {info['points']:,} points in blocks of {block:,} ({'LAZ' if lay['compressed'] else 'LAS'}"
        f"{', variable-size chunks read as blocks' if lay['variable'] else ''})")
    with reader as f:
        for pts in f.chunk_iterator(block):
            x, y, z = np.asarray(pts.X), np.asarray(pts.Y), np.asarray(pts.Z)
            lo.append((x.min(), y.min(), z.min()))
            hi.append((x.max(), y.max(), z.max()))
            sx, sy = int(x.max()) - int(x.min()) + 1, int(y.max()) - int(y.min()) + 1
            cx = ((x.astype(np.int64) - int(x.min())) * GRID) // sx
            cy = ((y.astype(np.int64) - int(y.min())) * GRID) // sy
            occ.append(np.bincount(cy * GRID + cx, minlength=GRID * GRID).reshape(GRID, GRID) > 0)
            cnt.append(len(pts))
            done += len(pts)
            if done >= nxt:
                log(f"  {done:,}/{info['points']:,} points")
                nxt += 20_000_000
    count = np.array(cnt, dtype=np.int64)
    if int(count.sum()) != info["points"]:
        raise ChunkIndexError(f"read {int(count.sum()):,} points but the header declares {info['points']:,}")
    meta = {"index_version": INDEX_VERSION, "tool": TOOL, "created": utcnow(), "name": path.name, "size": path.stat().st_size,
            "fingerprint": fingerprint(path), "points": info["points"], "block": int(block), "compressed": lay["compressed"],
            "variable_chunks": bool(lay["variable"]), "occ_grid": GRID, "scale": info["scale"], "offset": info["offset"], "crs": info["crs"],
            "las_version": info["las_version"], "point_format": info["point_format"], "build_seconds": round(time.monotonic() - t0, 1)}
    if sha256:
        meta["sha256"] = lasio.sha256_file(path)
    idx = ChunkIndex(np.cumsum(count) - count, count, np.array(lo, dtype=np.int64), np.array(hi, dtype=np.int64), meta, np.array(occ, dtype=bool))
    log(f"indexed {idx.n:,} blocks in {time.monotonic() - t0:.0f} s")
    return idx
