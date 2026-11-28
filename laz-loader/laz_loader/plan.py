"""plan: one streaming pass -> exact density histogram along the split axis -> top-first band edges.

All decisions are made on the stored integer coordinates; bands are half-open [lo_int, hi_int); every point is in exactly one band.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import lasio
from .config import AXES, DEFAULT_BIN_M, DEFAULT_MAX_POINTS, TOOL, piece_id, utcnow

MAX_BINS = 20_000_000


class PlanError(Exception):
    pass


class Hist:
    """Point counts per ABSOLUTE bin index (floor(int_coord / bin_int)), grown on demand in both directions."""

    def __init__(self):
        self.base: int | None = None
        self.counts = np.zeros(0, dtype=np.int64)

    def add(self, idx: np.ndarray) -> None:
        lo, hi = int(idx.min()), int(idx.max())
        if self.base is None:
            self.base, self.counts = lo, np.zeros(hi - lo + 1, dtype=np.int64)
        else:
            if lo < self.base:
                self.counts = np.concatenate([np.zeros(self.base - lo, dtype=np.int64), self.counts])
                self.base = lo
            end = self.base + len(self.counts) - 1
            if hi > end:
                self.counts = np.concatenate([self.counts, np.zeros(hi - end, dtype=np.int64)])
        if len(self.counts) > MAX_BINS:
            raise PlanError(f"{len(self.counts):,} bins is too many: increase --bin-m")
        c = np.bincount(idx - self.base)
        self.counts[: len(c)] += c


def split_bins(counts: np.ndarray, mode: str, max_points: int | None = None, bins_per_band: int | None = None,
               bands: int | None = None) -> list[tuple[int, int]]:
    """Cut bins into top-first bands. counts[i] = points in bin i (index 0 = LOWEST bin).

    Returns [(lo_i, hi_i)] half-open index ranges, ordered from the top, continuous over [first non-empty bin, last non-empty bin + 1);
    every band holds at least one point. Pure function (unit-tested).
    """
    nz = np.flatnonzero(counts)
    if len(nz) == 0:
        raise PlanError("no points")
    lo_all, hi_all = int(nz[0]), int(nz[-1]) + 1
    if mode == "max-points":
        if not max_points or max_points < 1:
            raise PlanError("--max-points must be at least 1")
        out, top, cur = [], hi_all, 0
        for i in range(hi_all - 1, lo_all - 1, -1):
            c = int(counts[i])
            if cur > 0 and cur + c > max_points:
                out.append((i + 1, top))
                top, cur = i + 1, 0
            cur += c
        out.append((lo_all, top))
        return out
    if mode == "bands":
        if not bands or bands < 1:
            raise PlanError("--bands must be at least 1")
        total = int(counts[lo_all:hi_all].sum())
        cum = np.cumsum(counts[lo_all:hi_all][::-1])           # top-first cumulative counts
        cuts, last = [], 0
        for k in range(1, bands):
            j = int(np.searchsorted(cum, total * k / bands, side="left")) + 1   # bins taken from the top
            if j > last and j < len(cum):
                cuts.append(j)
                last = j
        edges, start = [], 0
        for j in cuts + [len(cum)]:
            edges.append((hi_all - j, hi_all - start))
            start = j
        return edges
    if mode == "height":
        if not bins_per_band or bins_per_band < 1:
            raise PlanError("--height must cover at least one bin")
        out, top = [], hi_all
        while top > lo_all:
            lo = max(lo_all, top - bins_per_band)
            if counts[lo:top].sum() > 0:                         # bands without points are not created
                out.append((lo, top))
            top = lo
        return out
    raise PlanError(f"unknown mode {mode!r}")


def canonical_hash(source: dict, split: dict, edges: list) -> str:
    ident = {k: source[k] for k in ("bytes", "sha256", "points", "scale", "offset", "point_format", "las_version")}
    blob = json.dumps({"source": ident, "split": split, "edges": edges}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def make_plan(src, axis: str = "y", max_points: int | None = None, height_m: float | None = None, bands: int | None = None,
              bin_m: float = DEFAULT_BIN_M, log=print) -> dict:
    t0 = time.monotonic()
    given = [x for x in (max_points, height_m, bands) if x is not None]
    if len(given) > 1:
        raise PlanError("give only one of --max-points, --height, --bands")
    if axis not in AXES and axis != "auto":
        raise PlanError("--axis must be x, y or auto")
    if bin_m <= 0:
        raise PlanError("--bin-m must be positive")
    info = lasio.inspect(src)
    log(f"source {info['name']}: LAS {info['las_version']}, point format {info['point_format']}, {info['points']:,} points, {info['bytes'] / 1e6:.1f} MB, crs {info['crs']}")
    log("hashing source (SHA-256)")
    info["sha256"] = lasio.sha256_file(info["path"])

    axes = list(AXES.values()) if axis == "auto" else [AXES[axis]]
    bin_int = {a: max(1, int(round(bin_m / info["scale"][a]))) for a in axes}
    hists = {a: Hist() for a in axes}
    lo = np.full(3, np.iinfo(np.int64).max, dtype=np.int64)
    hi = np.full(3, np.iinfo(np.int64).min, dtype=np.int64)
    n = 0
    log("density pass: streaming every point once")
    nxt = 20_000_000
    for pts in lasio.chunks(info["path"]):
        for k, name in enumerate("XYZ"):
            a = np.asarray(getattr(pts, name))
            lo[k], hi[k] = min(lo[k], int(a.min())), max(hi[k], int(a.max()))
        for a in axes:
            hists[a].add(lasio.axis_ints(pts, a) // bin_int[a])
        n += len(pts)
        if n >= nxt:
            log(f"  {n:,}/{info['points']:,} points")
            nxt += 20_000_000
    if n != info["points"]:
        raise PlanError(f"read {n:,} points but the header declares {info['points']:,}")
    info["extent_int"] = {"min": [int(v) for v in lo], "max": [int(v) for v in hi]}

    if axis == "auto":
        ext = [(hi[a] - lo[a]) * info["scale"][a] for a in axes]
        a_sel = axes[int(np.argmax(ext))] if ext[0] != ext[1] else AXES["y"]
        log(f"auto axis: x extent {ext[0]:.1f} m, y extent {ext[1]:.1f} m -> split along {'xy'[a_sel]}")
    else:
        a_sel = AXES[axis]
    H, bi, sc, off = hists[a_sel], bin_int[a_sel], info["scale"][a_sel], info["offset"][a_sel]

    if height_m is not None:
        mode, hb = "height", max(1, math.ceil(round(height_m / sc) / bi))
    elif bands is not None:
        mode, hb = "bands", None
    else:
        mode, hb = "max-points", None
        max_points = max_points or DEFAULT_MAX_POINTS
    ranges = split_bins(H.counts, mode, max_points=max_points, bins_per_band=hb, bands=bands)

    comp_ratio = info["bytes"] / info["points"]
    pieces, edges = [], []
    for rank, (i_lo, i_hi) in enumerate(ranges, 1):
        pts_n = int(H.counts[i_lo:i_hi].sum())
        lo_int, hi_int = (H.base + i_lo) * bi, (H.base + i_hi) * bi
        edges.append([lo_int, hi_int])
        pieces.append({"id": piece_id(rank, len(ranges)), "rank": rank, "lo_int": lo_int, "hi_int": hi_int,
                       "lo_m": round(lo_int * sc + off, 6), "hi_m": round(hi_int * sc + off, 6), "points": pts_n,
                       "est_laz_mb": round(pts_n * comp_ratio / 1e6, 1),
                       "over_budget": bool(mode == "max-points" and pts_n > max_points)})
    if sum(p["points"] for p in pieces) != info["points"]:
        raise PlanError("internal error: band counts do not add up to the source count")
    split = {"axis": "xy"[a_sel], "order": "top-first", "mode": mode, "max_points": max_points if mode == "max-points" else None,
             "height_m": height_m, "bands": bands, "bin_m": bin_m, "bin_int": bi}
    plan = {"version": 1, "tool": TOOL, "created": utcnow(), "plan_hash": canonical_hash(info, split, edges),
            "source": info, "split": split, "pieces": pieces}
    log(f"plan: {len(pieces)} pieces in {time.monotonic() - t0:.0f} s")
    return plan


def format_table(plan: dict) -> str:
    s = plan["split"]
    rows = [("PIECE", "RANK", f"{s['axis'].upper()} RANGE (m)", "POINTS", "~LAZ MB", "NOTE")]
    for p in plan["pieces"]:
        rows.append((p["id"], str(p["rank"]), f"{p['hi_m']:.2f} .. {p['lo_m']:.2f}", f"{p['points']:,}", f"{p['est_laz_mb']:.1f}",
                     "over budget" if p["over_budget"] else ""))
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip() for r in rows]
    tot = sum(p["points"] for p in plan["pieces"])
    lines.append(f"{len(plan['pieces'])} pieces, {tot:,} points; split along {s['axis'].upper()}, {s['mode']}"
                 + (f" {s['max_points']:,}" if s["mode"] == "max-points" else "") + f"; plan {plan['plan_hash'][:12]}")
    return "\n".join(lines)


def write_plan(plan: dict, out_dir) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "plan.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(plan, indent=2) + "\n")
    os.replace(tmp, path)
    return path


def load_plan(path) -> dict:
    p = Path(path)
    p = p / "plan.json" if p.is_dir() else p
    try:
        plan = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise PlanError(f"cannot read plan {p}: {e}") from e
    if plan.get("version") != 1 or "pieces" not in plan:
        raise PlanError(f"{p} is not a laz_loader plan")
    return plan
