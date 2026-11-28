"""crop: ONE streaming pass over the source, writing the selected bands as .laz pieces. Pieces are written under temporary names
and renamed only after the whole pass succeeded; a failure leaves no partial piece and the manifest untouched."""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import laspy
import numpy as np

from . import lasio
from .config import AXES, TOOL, utcnow
from .plan import PlanError, load_plan


class CropError(Exception):
    pass


def parse_pieces(spec: str | None, total: int) -> list[int]:
    spec = (spec or "all").strip().lower()
    if spec == "all":
        return list(range(1, total + 1))
    ranks: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        try:
            if "-" in part:
                a, b = (int(v) for v in part.split("-", 1))
                if a > b:
                    raise ValueError
                rng = range(a, b + 1)
            else:
                rng = [int(part)]
        except ValueError:
            raise CropError(f"cannot read piece selection {spec!r}: use e.g. 1, 1-3, 1,4,6-8 or all") from None
        for r in rng:
            if r < 1 or r > total:
                raise CropError(f"piece {r} is not in the plan (the plan has pieces 1..{total})")
            ranks.add(r)
    return sorted(ranks)


def _piece_header(sh) -> laspy.LasHeader:
    """A header for a piece: same version, point format (extra dimensions included), scale, offset, encoding and CRS records."""
    h = laspy.LasHeader(point_format=sh.point_format, version=sh.version)
    h.scales, h.offsets = np.array(sh.scales), np.array(sh.offsets)
    h.global_encoding = sh.global_encoding
    h.system_identifier = sh.system_identifier
    h.generating_software = "directlaz"
    h.file_source_id = sh.file_source_id
    for v in sh.vlrs:
        if type(v).__name__ != "ExtraBytesVlr":   # laspy regenerates the extra-bytes record from the point format
            h.vlrs.append(v)
    for v in getattr(sh, "evlrs", []) or []:
        h.evlrs.append(v)
    return h


def load_manifest(out_dir) -> dict | None:
    p = Path(out_dir) / "manifest.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError as e:
        raise CropError(f"{p} is not valid JSON ({e})") from e


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def crop(src, out_dir, pieces: str | None = "all", force: bool = False, log=print, chunk: int = 4_000_000) -> dict:
    t0 = time.monotonic()
    src, out_dir = Path(src).expanduser().resolve(), Path(out_dir).expanduser().resolve()
    plan = load_plan(out_dir)
    ps = plan["pieces"]
    s = plan["source"]
    if not src.is_file():
        raise CropError(f"{src}: no such file")
    if src.stat().st_size != s["bytes"] or lasio.sha256_file(src) != s["sha256"]:
        raise CropError("the source file differs from the one that was planned (size or SHA-256): run `plan` again")
    want = parse_pieces(pieces, len(ps))

    old = load_manifest(out_dir)
    done: dict[int, dict] = {}
    if old is not None:
        if old.get("plan_hash") != plan["plan_hash"]:
            if not force:
                raise CropError(f"{out_dir} holds pieces from a different plan ({str(old.get('plan_hash'))[:12]} vs {plan['plan_hash'][:12]}); "
                                f"use another --out, or --force to discard them")
            log("--force: discarding pieces of the previous plan")
            shutil.rmtree(out_dir / "pieces", ignore_errors=True)
        else:
            for e in old["pieces"]:
                f = out_dir / e["file"]
                if f.is_file() and f.stat().st_size == e["bytes"] and not force:
                    done[e["rank"]] = e
    todo = [r for r in want if r not in done]
    for r in want:
        if r in done:
            log(f"{ps[r - 1]['id']}: already written for this plan, skipping (use --force to redo)")
    if not todo:
        log("nothing to do")
        return old or {}

    need = int(sum(ps[r - 1]["est_laz_mb"] for r in todo) * 1.3e6) + (256 << 20)
    pdir = out_dir / "pieces"
    pdir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(pdir).free
    if free < need:
        raise CropError(f"not enough free disk space in {pdir}: need about {need / 1e9:.2f} GB, have {free / 1e9:.2f} GB")

    axis = AXES[plan["split"]["axis"]]
    order = sorted(range(len(ps)), key=lambda i: ps[i]["lo_int"])             # ascending by lo for searchsorted
    los = np.array([ps[i]["lo_int"] for i in order], dtype=np.int64)
    his = np.array([ps[i]["hi_int"] for i in order], dtype=np.int64)
    rank_of = np.array([ps[i]["rank"] for i in order], dtype=np.int64)
    sel = {r: {"part": pdir / f"{ps[r - 1]['id']}.laz.part", "final": pdir / f"{ps[r - 1]['id']}.laz", "n": 0,
               "lo": np.full(3, np.iinfo(np.int64).max, dtype=np.int64), "hi": np.full(3, np.iinfo(np.int64).min, dtype=np.int64)} for r in todo}
    writers: dict[int, laspy.LasWriter] = {}
    log(f"cropping {len(todo)} piece(s) {[ps[r - 1]['id'] for r in todo]} from {src.name} ({s['points']:,} points) in one pass")
    try:
        with laspy.open(str(src)) as f:
            hdr_src = f.header
            for r in todo:
                writers[r] = laspy.open(str(sel[r]["part"]), mode="w", header=_piece_header(hdr_src), do_compress=True)
            total = n = 0
            nxt = 20_000_000
            for pts in f.chunk_iterator(chunk):
                a = lasio.axis_ints(pts, axis)
                k = np.searchsorted(los, a, side="right") - 1
                inside = (k >= 0) & (a < his[np.clip(k, 0, None)])
                if not inside.all():
                    raise CropError(f"{int((~inside).sum())} points lie outside every planned band: the plan does not match this file")
                rk = rank_of[k]
                X, Y, Z = (np.asarray(getattr(pts, c)).astype(np.int64) for c in "XYZ")
                for r in todo:
                    idx = np.flatnonzero(rk == r)
                    if idx.size == 0:
                        continue
                    writers[r].write_points(pts[idx])
                    st = sel[r]
                    st["n"] += int(idx.size)
                    for j, arr in enumerate((X, Y, Z)):
                        v = arr[idx]
                        st["lo"][j], st["hi"][j] = min(st["lo"][j], int(v.min())), max(st["hi"][j], int(v.max()))
                n += len(pts)
                if n >= nxt:
                    log(f"  {n:,}/{s['points']:,} points")
                    nxt += 20_000_000
            if n != s["points"]:
                raise CropError(f"read {n:,} points but the plan expects {s['points']:,}")
        for w in writers.values():
            w.close()
        writers.clear()
        for r in todo:
            if sel[r]["n"] != ps[r - 1]["points"]:
                raise CropError(f"{ps[r - 1]['id']}: wrote {sel[r]['n']:,} points but the plan counted {ps[r - 1]['points']:,}")
    except BaseException:
        for w in writers.values():
            try:
                w.close()
            except Exception:
                pass
        for st in sel.values():
            st["part"].unlink(missing_ok=True)
        raise

    sc, off = np.array(s["scale"]), np.array(s["offset"])
    entries = dict(done)
    for r in todo:
        st, p = sel[r], ps[r - 1]
        os.replace(st["part"], st["final"])
        entries[r] = {"id": p["id"], "rank": r, "file": f"pieces/{p['id']}.laz", "points": st["n"], "bytes": st["final"].stat().st_size,
                      "sha256": lasio.sha256_file(st["final"]),
                      "bounds": {"min": [round(float(v), 6) for v in st["lo"] * sc + off], "max": [round(float(v), 6) for v in st["hi"] * sc + off]},
                      "band": {"axis": plan["split"]["axis"], "lo_int": p["lo_int"], "hi_int": p["hi_int"]}, "created": utcnow()}
        log(f"{p['id']}: {st['n']:,} points, {entries[r]['bytes'] / 1e6:.1f} MB")
    manifest = {"version": 1, "tool": TOOL, "plan_hash": plan["plan_hash"], "updated": utcnow(), "source": s,
                "pieces": [entries[r] for r in sorted(entries)]}
    _write_json(out_dir / "manifest.json", manifest)
    log(f"manifest has {len(manifest['pieces'])} of {len(ps)} pieces; this pass took {time.monotonic() - t0:.0f} s")
    return manifest
