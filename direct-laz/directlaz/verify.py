"""verify: prove that the pieces on disk equal the source.

Per piece: the file matches the manifest (size, SHA-256), its header box contains every point, every point lies in the piece's band, and its bounds
equal the true extents. Then an order-independent 64-bit checksum over EVERY field of every point is computed per piece and, from the source, per band;
they must be equal. A piece whose band holds every source point of that band is thereby proven complete and unaltered, and a missing, duplicated or
changed point is attributed to its piece. When all pieces exist this proves the pieces partition the source exactly.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import laspy
import numpy as np

from . import lasio
from .config import AXES, utcnow
from .crop import CropError, load_manifest
from .plan import load_plan

M64, U = 2**64, np.uint64
M1, M2 = U(0x9E3779B97F4A7C15), U(0xBF58476D1CE4E5B9)


def _mix(h, a):
    h = (h ^ a) * M1
    h ^= (h >> U(31))
    h = h * M2
    h ^= (h >> U(29))
    return h


def _u64(a) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype.kind == "f":
        a = np.ascontiguousarray(a).view({4: np.uint32, 8: np.uint64}[a.dtype.itemsize])
    return a.astype(np.int64).astype(np.uint64) if a.dtype.kind in "iub" else a.astype(np.uint64)


class Acc:
    """Order-independent multiset checksum of points: (count, sum of hashes mod 2^64, xor of hashes)."""

    def __init__(self):
        self.n, self.s1, self.s2 = 0, 0, 0

    def add(self, pts, names) -> None:
        n = len(pts)
        if n == 0:
            return
        h = np.full(n, 0xCBF29CE484222325, dtype=np.uint64)
        for name in names:
            col = np.asarray(pts[name])
            cols = [col] if col.ndim == 1 else [col[:, j] for j in range(col.shape[1])]
            for c in cols:
                h = _mix(h, _u64(c))
        self.n += n
        self.s1 = (self.s1 + int(h.sum(dtype=np.uint64))) % M64
        self.s2 ^= int(np.bitwise_xor.reduce(h))

    def key(self):
        return (self.n, self.s1, self.s2)


def verify_run(out_dir, log=print, chunk: int = 4_000_000) -> dict:
    t0 = time.monotonic()
    out_dir = Path(out_dir).expanduser().resolve()
    plan = load_plan(out_dir)
    man = load_manifest(out_dir)
    if man is None or not man.get("pieces"):
        raise CropError(f"{out_dir} has no pieces yet (no manifest.json): run `crop` first")
    problems: list[str] = []
    if man.get("plan_hash") != plan["plan_hash"]:
        raise CropError("manifest.json belongs to a different plan than plan.json; re-run `crop` (with --force) for this plan")
    s = plan["source"]
    axis = AXES[plan["split"]["axis"]]
    sc, off = np.array(s["scale"]), np.array(s["offset"])
    ps = {p["id"]: p for p in plan["pieces"]}
    names = None
    results: dict[str, dict] = {}
    piece_acc: dict[str, Acc] = {}

    for e in man["pieces"]:
        pid, p = e["id"], ps[e["id"]]
        r = results[pid] = {"points": e["points"], "checks": {}}
        f = out_dir / e["file"]
        if not f.is_file():
            r["checks"]["file_exists"] = False
            problems.append(f"{pid}: file {e['file']} is missing")
            continue
        r["checks"]["file_exists"] = True
        r["checks"]["size_matches_manifest"] = f.stat().st_size == e["bytes"]
        r["checks"]["sha256_matches_manifest"] = lasio.sha256_file(f) == e["sha256"]
        acc, lo, hi, n = Acc(), np.full(3, np.iinfo(np.int64).max), np.full(3, np.iinfo(np.int64).min), 0
        band_ok = True
        with laspy.open(str(f)) as fh:
            h = fh.header
            names = names or list(h.point_format.dimension_names)
            r["checks"]["header_count_matches"] = int(h.point_count) == e["points"] == p["points"]
            r["checks"]["layout_matches_source"] = (str(h.version) == s["las_version"] and int(h.point_format.id) == s["point_format"]
                                                   and [float(v) for v in h.scales] == s["scale"] and [float(v) for v in h.offsets] == s["offset"])
            for pts in fh.chunk_iterator(chunk):
                a = lasio.axis_ints(pts, axis)
                band_ok &= bool(a.min() >= p["lo_int"] and a.max() < p["hi_int"])
                for j, nm in enumerate("XYZ"):
                    v = np.asarray(getattr(pts, nm)).astype(np.int64)
                    lo[j], hi[j] = min(lo[j], int(v.min())), max(hi[j], int(v.max()))
                acc.add(pts, names)
                n += len(pts)
            tmin, tmax = lo * sc + off, hi * sc + off
            r["checks"]["header_box_contains_points"] = bool(np.all(np.array(h.mins) <= tmin + 1e-9) and np.all(np.array(h.maxs) >= tmax - 1e-9))
        r["checks"]["points_read_equal_header"] = n == e["points"]
        r["checks"]["all_points_in_band"] = band_ok
        r["checks"]["manifest_bounds_equal_true_extent"] = (np.allclose(e["bounds"]["min"], tmin, atol=1e-6) and np.allclose(e["bounds"]["max"], tmax, atol=1e-6))
        piece_acc[pid] = acc
        for k, ok in r["checks"].items():
            if not ok:
                problems.append(f"{pid}: check failed: {k}")

    # ---- source side: per-band checksum, only for the bands that have a piece on disk ----
    source_compared = False
    src = Path(s["path"])
    if src.is_file() and src.stat().st_size == s["bytes"] and lasio.sha256_file(src) == s["sha256"] and piece_acc:
        have = [ps[pid] for pid in piece_acc]
        have.sort(key=lambda p: p["lo_int"])
        los = np.array([p["lo_int"] for p in have], dtype=np.int64)
        his = np.array([p["hi_int"] for p in have], dtype=np.int64)
        src_acc = {p["id"]: Acc() for p in have}
        log(f"source pass: comparing {len(have)} band(s) against the pieces")
        done = 0
        with laspy.open(str(src)) as fh:
            for pts in fh.chunk_iterator(chunk):
                a = lasio.axis_ints(pts, axis)
                k = np.searchsorted(los, a, side="right") - 1
                m = (k >= 0) & (a < his[np.clip(k, 0, None)])
                for j, p in enumerate(have):
                    idx = np.flatnonzero(m & (k == j))
                    if idx.size:
                        src_acc[p["id"]].add(pts[idx], names)
                done += len(pts)
        source_compared = True
        for pid, acc in piece_acc.items():
            same = acc.key() == src_acc[pid].key()
            results[pid]["checks"]["checksum_equals_source_band"] = same
            results[pid]["source_band_points"] = src_acc[pid].n
            if not same:
                problems.append(f"{pid}: pieces hold {acc.n:,} points / source band holds {src_acc[pid].n:,}; checksums differ "
                                f"({'count differs' if acc.n != src_acc[pid].n else 'same count, a point was altered or swapped'})")
    else:
        log("source file not available (missing or changed): piece-level checks only")

    written = sum(r["points"] for r in results.values())
    complete = len(results) == len(plan["pieces"]) and source_compared and not problems
    # "pass" is reserved for a run whose pieces were compared with the planned source; without the source, only the piece-level checks ran
    status = "fail" if problems else ("pass" if source_compared else "unverified")
    result = {"status": status, "at": utcnow(), "plan_hash": plan["plan_hash"], "source_compared": source_compared,
              "pieces_on_disk": len(results), "pieces_planned": len(plan["pieces"]), "points_in_pieces": written,
              "points_in_source": s["points"], "complete_partition": bool(complete), "problems": problems, "pieces": results,
              "seconds": round(time.monotonic() - t0, 1)}
    tmp = out_dir / "verify.json.tmp"
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    os.replace(tmp, out_dir / "verify.json")
    return result


def summarize(res: dict) -> str:
    lines = [f"verify: {res['status'].upper()}  ({res['pieces_on_disk']} of {res['pieces_planned']} pieces on disk, "
             f"{res['points_in_pieces']:,} of {res['points_in_source']:,} points, source compared: {res['source_compared']}, {res['seconds']} s)"]
    for pid, r in res["pieces"].items():
        bad = [k for k, ok in r["checks"].items() if not ok]
        lines.append(f"  {pid}: {r['points']:>10,} points  " + ("all " + str(len(r["checks"])) + " checks pass" if not bad else "FAILED: " + ", ".join(bad)))
    if res["complete_partition"]:
        lines.append("every source point is in exactly one piece, with every field unchanged")
    if res["status"] == "unverified":
        lines.append("  the planned source file is missing or has changed, so the pieces were not compared with it: only the piece-level checks ran")
    for p in res["problems"]:
        lines.append("  problem: " + p)
    return "\n".join(lines)
