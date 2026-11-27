"""Point-by-point check that a dataset's octree holds exactly the points of its source .laz.

Order-independent: every point becomes a 64-bit hash of all comparable fields (positions mapped onto the octree's integer grid);
the multiset checksum (count, sum, xor) of the source must equal that of octree.bin. Per-field checksums locate any mismatch.
"""
from __future__ import annotations

import json
import struct
import time
from pathlib import Path
from typing import Callable

import laspy
import numpy as np

from . import catalog
from .config import Store, utcnow

Log = Callable[[str], None]
M64, U = 2**64, np.uint64
M1, M2 = U(0x9E3779B97F4A7C15), U(0xBF58476D1CE4E5B9)
FIELDS = ["X", "Y", "Z", "intensity", "return_number", "number_of_returns", "class_flags", "classification", "user_data",
          "scan_angle", "point_source_id", "gps_time_bits", "red", "green", "blue"]
EXPECTED_ATTRS = [("position", 12), ("intensity", 2), ("return number", 1), ("number of returns", 1), ("classification flags", 1),
                  ("classification", 1), ("user data", 1), ("scan angle", 2), ("point source id", 2), ("gps-time", 8), ("rgb", 6)]
NODE_DTYPE = np.dtype([("X", "<i4"), ("Y", "<i4"), ("Z", "<i4"), ("intensity", "<u2"), ("rn", "u1"), ("nr", "u1"), ("cflags", "u1"),
                       ("cls", "u1"), ("ud", "u1"), ("sa", "<i2"), ("psid", "<u2"), ("gps", "<f8"), ("rgb", "<u2", (3,))])
RECORD = NODE_DTYPE.itemsize  # 37


def _mix(h, a):
    h = (h ^ a) * M1
    h ^= (h >> U(31))
    h = h * M2
    h ^= (h >> U(29))
    return h


def _u64(a):
    return np.asarray(a).astype(np.int64).astype(np.uint64)


class _Acc:
    def __init__(self):
        self.n = 0
        self.s1 = 0
        self.s2 = 0
        self.m = {k: 0 for k in FIELDS}

    def add(self, f: dict) -> None:
        n = len(f["X"])
        h = np.full(n, 0xCBF29CE484222325, dtype=np.uint64)
        z = np.zeros(n, dtype=np.uint64)
        for k in FIELDS:
            h = _mix(h, f[k])
        self.n += n
        self.s1 = (self.s1 + int(h.sum(dtype=np.uint64))) % M64
        self.s2 ^= int(np.bitwise_xor.reduce(h))
        for k in FIELDS:
            self.m[k] = (self.m[k] + int(_mix(z, f[k]).sum(dtype=np.uint64))) % M64


def parse_hierarchy(dataset_dir: Path, meta: dict) -> dict:
    """name -> (num_points, byte_offset, byte_size) for every node that stores points (Potree 2.0 hierarchy.bin)."""
    data = (dataset_dir / "hierarchy.bin").read_bytes()
    nodes: dict = {}

    def load_chunk(root: str, off: int, size: int) -> None:
        cnt = size // 22
        ents = [struct.unpack_from("<BBIQQ", data, off + i * 22) for i in range(cnt)]
        names = [None] * cnt
        names[0] = root
        pos, proxies = 1, []
        for i, (t, mask, n, boff, bsz) in enumerate(ents):
            name = names[i]
            if t == 2:  # proxy: its children live in another hierarchy chunk
                proxies.append((name, boff, bsz))
                continue
            nodes[name] = (n, boff, bsz)
            for c in range(8):
                if mask & (1 << c):
                    names[pos] = name + str(c)
                    pos += 1
        if pos != cnt:
            raise ValueError(f"hierarchy chunk entry count mismatch ({pos} != {cnt})")
        for name, boff, bsz in proxies:
            load_chunk(name, boff, bsz)

    load_chunk("r", 0, meta["hierarchy"]["firstChunkSize"])
    return nodes


def verify_dataset(store: Store, dataset_id: str, log: Log = print, chunk: int = 4_000_000) -> dict:
    t0 = time.monotonic()
    entry = catalog.get(store, dataset_id)
    if entry is None:
        raise catalog.CatalogError(f"no dataset {dataset_id!r} in the catalog")
    ddir = store.dataset_dir(dataset_id)
    meta = json.loads((ddir / "metadata.json").read_text())
    sj = json.loads((ddir / "source.json").read_text())
    src = Path(sj["source_path"])

    def finish(status: str, detail: dict) -> dict:
        detail["seconds"] = round(time.monotonic() - t0, 1)
        result = {"status": status, "at": utcnow(), "detail": detail}
        catalog.update(store, dataset_id, {"verify": result})
        return result

    if not src.is_file():
        return finish("skipped", {"reason": f"source file not found: {src}"})
    if src.stat().st_size != entry["source"]["bytes"]:
        return finish("skipped", {"reason": "source file size differs from the one that was ingested"})
    if meta.get("encoding", "DEFAULT") not in ("DEFAULT", "UNCOMPRESSED"):
        return finish("skipped", {"reason": f"encoding {meta.get('encoding')!r} is not supported by verify (only uncompressed octrees)"})
    if [(a["name"], a["size"]) for a in meta["attributes"]] != EXPECTED_ATTRS:
        return finish("skipped", {"reason": "octree attribute layout differs from the LAS point format 6/7 layout verify understands"})
    if entry["source"]["point_format"] < 6:
        return finish("skipped", {"reason": "verify supports LAS point formats 6 and 7"})

    # ---- structure of the octree ----
    nodes = parse_hierarchy(ddir, meta)
    total = sum(v[0] for v in nodes.values())
    fsize = (ddir / "octree.bin").stat().st_size
    spans = sorted((v[1], v[2]) for v in nodes.values())
    prev, covered, disjoint = 0, 0, True
    for o, s in spans:
        disjoint &= o >= prev
        prev = o + s
        covered += s
    structure = {"nodes": len(nodes), "points_in_tree": total, "sizes_match": all(v[2] == RECORD * v[0] for v in nodes.values()),
                 "bytes_covered": covered, "octree_bytes": fsize, "non_overlapping": disjoint}
    log(f"verify: octree has {len(nodes):,} nodes, {total:,} points, {covered:,} of {fsize:,} bytes covered")
    if not (total == entry["points"] and structure["sizes_match"] and covered == fsize and disjoint):
        return finish("fail", {"reason": "octree structure is inconsistent", "structure": structure})

    # ---- positions: the integer grids must differ by a whole number of steps ----
    sc = np.array(meta["scale"])
    off_o = np.array(meta["offset"])
    off_s = np.array(entry["source"]["offset"])
    delta = (off_s - off_o) / sc
    misalignment = float(np.max(np.abs(delta - np.rint(delta))))
    # float64 spacing near a northing of 5.9 million is about 1 nm = 1e-5 steps, so the offset can only be whole steps to within float noise;
    # anything beyond a thousandth of a step (0.1 micrometre) is a real misalignment.
    if misalignment > 1e-3:
        return finish("fail", {"reason": "octree offset is not aligned with the source grid (positions cannot be bit-exact)",
                               "delta_steps": delta.tolist(), "offset_misalignment_steps": misalignment, "structure": structure})
    d = np.rint(delta).astype(np.int64)

    # ---- source pass ----
    acc_s = _Acc()
    chan, dirs, edge = np.zeros(4, np.int64), np.zeros(2, np.int64), np.zeros(2, np.int64)
    with laspy.open(str(src)) as f:
        for ci, pts in enumerate(f.chunk_iterator(chunk)):
            P = lambda k: np.asarray(pts[k])  # noqa: E731
            nib = (P("synthetic").astype(np.uint8) | (P("key_point").astype(np.uint8) << 1)
                   | (P("withheld").astype(np.uint8) << 2) | (P("overlap").astype(np.uint8) << 3))
            chan += np.bincount(P("scanner_channel"), minlength=4)[:4]
            dirs += np.bincount(P("scan_direction_flag"), minlength=2)[:2]
            edge += np.bincount(P("edge_of_flight_line"), minlength=2)[:2]
            acc_s.add({
                "X": _u64(P("X").astype(np.int64) + d[0]), "Y": _u64(P("Y").astype(np.int64) + d[1]), "Z": _u64(P("Z").astype(np.int64) + d[2]),
                "intensity": _u64(P("intensity")), "return_number": _u64(P("return_number")), "number_of_returns": _u64(P("number_of_returns")),
                "class_flags": _u64(nib), "classification": _u64(P("classification")), "user_data": _u64(P("user_data")),
                "scan_angle": _u64(P("scan_angle")), "point_source_id": _u64(P("point_source_id")),
                "gps_time_bits": np.ascontiguousarray(P("gps_time"), dtype=np.float64).view(np.uint64),
                "red": _u64(P("red")), "green": _u64(P("green")), "blue": _u64(P("blue"))})
            if ci % 5 == 0:
                log(f"verify: source {acc_s.n:,} points hashed")

    # ---- octree pass ----
    acc_o = _Acc()
    mm = np.memmap(ddir / "octree.bin", dtype=np.uint8, mode="r")
    batch, bn = [], 0

    def flush():
        nonlocal batch, bn
        if not batch:
            return
        r = np.concatenate(batch)
        batch, bn = [], 0
        acc_o.add({"X": _u64(r["X"]), "Y": _u64(r["Y"]), "Z": _u64(r["Z"]), "intensity": _u64(r["intensity"]),
                   "return_number": _u64(r["rn"]), "number_of_returns": _u64(r["nr"]), "class_flags": _u64(r["cflags"]),
                   "classification": _u64(r["cls"]), "user_data": _u64(r["ud"]), "scan_angle": _u64(r["sa"]),
                   "point_source_id": _u64(r["psid"]), "gps_time_bits": np.ascontiguousarray(r["gps"]).view(np.uint64),
                   "red": _u64(r["rgb"][:, 0]), "green": _u64(r["rgb"][:, 1]), "blue": _u64(r["rgb"][:, 2])})

    for k, (o, s) in enumerate(spans):
        batch.append(np.array(mm[o:o + s]).view(NODE_DTYPE))
        bn += s // RECORD
        if bn >= chunk:
            flush()
            if k % 500 == 0:
                log(f"verify: octree {acc_o.n:,} points hashed")
    flush()
    del mm

    joint = acc_s.n == acc_o.n and acc_s.s1 == acc_o.s1 and acc_s.s2 == acc_o.s2
    fields = {k: acc_s.m[k] == acc_o.m[k] for k in FIELDS}
    dropped = {"scanner_channel": [int(i) for i in np.nonzero(chan)[0]], "scan_direction_flag": [int(i) for i in np.nonzero(dirs)[0]],
               "edge_of_flight_line": [int(i) for i in np.nonzero(edge)[0]]}
    info_dropped = any(len(v) > 1 for v in dropped.values())
    detail = {"points": acc_s.n, "joint_identical": joint, "fields": fields, "positions_exact": True,
              "offset_misalignment_steps": misalignment,
              "octree_integer_equals_source_integer_plus": d.tolist(),
              "flags_not_stored_in_octree": dropped, "information_lost_in_flags": info_dropped, "structure": structure}
    log(f"verify: {'every point and every field identical' if joint else 'MISMATCH in ' + ', '.join(k for k, v in fields.items() if not v)}")
    if info_dropped:
        log("verify: note: scanner channel / scan direction / edge-of-flight-line vary in the source but are not stored by the octree")
    return finish("pass" if joint else "fail", detail)
