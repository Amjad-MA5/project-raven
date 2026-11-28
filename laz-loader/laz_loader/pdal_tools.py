"""PDAL in laz-loader: an independent reader, in-memory filter pipelines on Batches, file info, and COPC writing.

* `read_run` reads a run of points with PDAL's `readers.las` (`start` + `count` jump straight to a chunk), so PDAL can be a second backend behind the same index
  and an independent oracle for the laspy path (`LazSource(path, backend="pdal")`).
* `run_stages` / `Batch.pdal(...)` push a Batch through any PDAL pipeline from memory. The result keeps the *original* LAS records of the surviving points
  (nothing is re-quantised); PDAL's results can come back as extra-bytes dimensions (`extras`) or as updated fields (`copy_back`).
* `pdal_info`, `build_copc`: header facts / statistics, and a RAM-guarded COPC writer that keeps scale, offset and CRS.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import laspy
import numpy as np

from . import lasio
from .batch import Batch


class PdalError(Exception):
    """PDAL is unavailable, refused, or gave something that cannot be mapped back onto the LAS records."""


def _pdal():
    try:
        import pdal
    except ImportError as e:                                           # pragma: no cover
        raise PdalError("python-pdal is not installed; it is part of the pixi environment (run through `pixi run`)") from e
    return pdal


# laspy dimension name -> PDAL dimension name (X, Y, Z are handled separately; extra-bytes dimensions keep their own names)
DIM = {"intensity": "Intensity", "return_number": "ReturnNumber", "number_of_returns": "NumberOfReturns", "synthetic": "Synthetic",
       "key_point": "KeyPoint", "withheld": "Withheld", "overlap": "Overlap", "scanner_channel": "ScanChannel",
       "scan_direction_flag": "ScanDirectionFlag", "edge_of_flight_line": "EdgeOfFlightLine", "classification": "Classification",
       "user_data": "UserData", "scan_angle": "ScanAngleRank", "scan_angle_rank": "ScanAngleRank", "point_source_id": "PointSourceId",
       "gps_time": "GpsTime", "red": "Red", "green": "Green", "blue": "Blue", "nir": "Infrared"}
INV = {v: k for k, v in DIM.items() if k != "scan_angle_rank"}
SCAN_ANGLE_STEP = 0.006                                               # LAS 1.4 stores the scan angle in units of 0.006 degrees


def records_from_pdal(arr: np.ndarray, header: laspy.LasHeader) -> np.ndarray:
    """PDAL's array (float64 X, Y, Z and named dimensions) -> the LAS record array of `header`'s point format.

    X, Y, Z are rounded to the stored integers ((v - offset) / scale); with float64 that is exact for coordinates PDAL computed from those integers.
    """
    pf = header.point_format
    out = np.zeros(len(arr), dtype=pf.dtype())
    rec = laspy.PackedPointRecord(out, pf)
    sc, off = np.asarray(header.scales), np.asarray(header.offsets)
    names = arr.dtype.names
    for dim in pf.dimension_names:
        if dim in ("X", "Y", "Z"):
            k = "XYZ".index(dim)
            out[dim] = np.rint((arr[dim] - off[k]) / sc[k]).astype(np.int32)
            continue
        pn = DIM.get(dim, dim)
        if pn not in names:
            raise PdalError(f"PDAL's output has no dimension {pn!r} (needed for {dim!r}); got {names}")
        v = np.asarray(arr[pn])
        if dim == "scan_angle":
            v = np.rint(v / SCAN_ANGLE_STEP)
        elif dim == "scan_angle_rank":
            v = np.rint(v)
        rec[dim] = v.astype(rec[dim].dtype, copy=False) if v.dtype.kind in "iuf" else v
    return out


def pdal_array(batch: Batch, row_ids: bool = True) -> np.ndarray:
    """Batch -> numpy structured array PDAL can read (float64 X, Y, Z, standard dimension names, plus `LlRow`, the row number in the batch)."""
    n = len(batch)
    rec = batch.record
    fields, cols = [("X", "f8"), ("Y", "f8"), ("Z", "f8")], []
    xyz = batch.xyz()
    cols += [xyz[:, 0], xyz[:, 1], xyz[:, 2]]
    for dim in batch.dimensions:
        if dim in ("X", "Y", "Z"):
            continue
        v = np.asarray(rec[dim])
        if dim == "scan_angle":
            v, pn = (v * SCAN_ANGLE_STEP).astype(np.float32), "ScanAngleRank"
        else:
            pn = DIM.get(dim, dim)
        fields.append((pn, v.dtype.str))
        cols.append(v)
    if row_ids:
        fields.append(("LlRow", "u4"))
        cols.append(np.arange(n, dtype=np.uint32))
    out = np.zeros(n, dtype=fields)
    for (name, _), c in zip(fields, cols):
        out[name] = c
    return out


def first_array(pipe):
    """The first output array of an executed pipeline, or None: PDAL returns no array at all when no point survives."""
    arrays = pipe.arrays
    return arrays[0] if len(arrays) else None


def read_run(path, start: int, count: int, header: laspy.LasHeader) -> np.ndarray:
    """`count` points from point number `start`, read by PDAL's readers.las (which seeks to the chunk) and mapped to LAS records."""
    pdal = _pdal()
    pipe = pdal.Pipeline(json.dumps([{"type": "readers.las", "filename": str(path), "start": int(start), "count": int(count),
                                      "use_eb_vlr": True, "nosrs": True}]))
    try:
        pipe.execute()
    except RuntimeError as e:
        raise PdalError(f"PDAL could not read {path}: {e}") from e
    out = first_array(pipe)
    return np.zeros(0, dtype=header.point_format.dtype()) if out is None else records_from_pdal(out, header)


# ---------------------------------------------------------------------------------------------------------------- pipelines
def _num(s, default, cast=float, *, name="argument", lo=0.0, hi=1000.0):
    """A preset argument: a finite number above `lo` and at most `hi`; anything else is a PdalError (a bad value would otherwise reach PDAL, or raise ValueError)."""
    if s in (None, ""):
        return default
    try:
        v = cast(s)
    except ValueError:
        raise PdalError(f"{name} must be a {'whole ' if cast is int else ''}number, not {s!r}") from None
    if not math.isfinite(v) or not lo < v <= hi:
        raise PdalError(f"{name} must be above {lo:g} and at most {hi:g}, not {s!r}")
    return v


MAX_ARGS = {"outlier": 2, "voxel": 2, "sample": 1, "ground": 1, "hag": 1, "normals": 1}


def resolve(spec):
    """A stage spec -> (stages, extras, copy_back). `spec` is a preset name, a PDAL stage dict, or a list mixing both.

    Presets ('name' or 'name:arg:arg'):
      outlier[:mean_k[:multiplier]]  statistical outlier removal (filters.outlier, then drop class 7)         default 8, 3.0
      voxel:<size_m>                 one original point per voxel (filters.voxeldownsize, mode first)
      sample:<radius_m>              Poisson-disk thinning (filters.sample)
      ground[:cell_m]                SMRF ground classification (filters.smrf); updates `classification` (2 ground, 1 other)
      hag[:cell_m]                   height above ground (SMRF + filters.hag_nn) as extra dimension HeightAboveGround
      normals[:knn]                  normals and curvature (filters.normal) as extra dimensions NormalX/Y/Z, Curvature
    """
    if isinstance(spec, dict):
        return [spec], [], []
    if isinstance(spec, (list, tuple)):
        st, ex, cb = [], [], []
        for s in spec:
            a, b, c = resolve(s)
            st += a
            ex += [e for e in b if e not in ex]
            cb += [e for e in c if e not in cb]
        return st, ex, cb
    if not isinstance(spec, str):
        raise PdalError(f"cannot read a PDAL stage spec from {spec!r}")
    name, *args = spec.split(":")
    a = lambda i: args[i] if len(args) > i else None
    if name in MAX_ARGS and len(args) > MAX_ARGS[name]:
        raise PdalError(f"{name} takes at most {MAX_ARGS[name]} argument(s): {spec!r}")
    if name == "outlier":
        return ([{"type": "filters.outlier", "method": "statistical", "mean_k": _num(a(0), 8, int, name="mean_k"), "multiplier": _num(a(1), 3.0, name="multiplier", hi=100.0)},
                 {"type": "filters.range", "limits": "Classification![7:7]"}], [], [])
    if name == "voxel":
        if not a(0):
            raise PdalError("voxel needs a size in metres: 'voxel:0.5'")
        if a(1) not in (None, "first"):
            raise PdalError("only mode 'first' keeps original points; PDAL's 'center' mode creates new points")
        return ([{"type": "filters.voxeldownsize", "cell": _num(a(0), None, name="voxel size"), "mode": "first"}], [], [])
    if name == "sample":
        if not a(0):
            raise PdalError("sample needs a radius in metres: 'sample:1.0'")
        return ([{"type": "filters.sample", "radius": _num(a(0), None, name="sample radius")}], [], [])
    if name == "ground":
        return ([{"type": "filters.smrf", "cell": _num(a(0), 1.0, name="cell size")}], [], ["Classification"])
    if name == "hag":
        return ([{"type": "filters.smrf", "cell": _num(a(0), 1.0, name="cell size")}, {"type": "filters.hag_nn"}], ["HeightAboveGround"], [])
    if name == "normals":
        return ([{"type": "filters.normal", "knn": _num(a(0), 8, int, name="knn", lo=2)}], ["NormalX", "NormalY", "NormalZ", "Curvature"], [])
    raise PdalError(f"unknown preset {name!r}; presets: outlier, voxel, sample, ground, hag, normals (or give PDAL stage dicts)")


def run_stages(batch: Batch, spec, extras=(), copy_back=()) -> Batch:
    """Run PDAL stages on `batch` in memory and return a Batch of the surviving points.

    The points returned are the original LAS records of the points PDAL kept (found through a row-number dimension), so nothing is re-quantised.
    A stage that moves points or invents new ones is refused. `extras` are PDAL dimensions to attach as float32 extra-bytes dimensions;
    `copy_back` are PDAL dimensions ('Classification', ...) whose new values replace the LAS fields.
    """
    stages, ex, cb = resolve(spec)
    extras, copy_back = list(dict.fromkeys([*ex, *extras])), list(dict.fromkeys([*cb, *copy_back]))
    if len(batch) == 0:
        return batch
    pdal = _pdal()
    arr = pdal_array(batch)
    pipe = pdal.Pipeline(json.dumps(stages), arrays=[arr])
    try:
        pipe.execute()
    except RuntimeError as e:
        raise PdalError(f"PDAL pipeline failed: {e}") from e
    out = first_array(pipe)
    if out is None:                                                          # nothing survived: an empty result that still carries the requested dimensions
        out = np.zeros(0, dtype=[("LlRow", "u4"), ("X", "f8"), ("Y", "f8"), ("Z", "f8")] + [(n, "f4") for n in extras] + [(n, "f4") for n in copy_back])
    if "LlRow" not in (out.dtype.names or ()):
        raise PdalError("a stage dropped the row-number dimension; cannot map the result back onto the original points")
    rows = out["LlRow"].astype(np.int64)
    if len(rows) and (rows.max() >= len(batch) or not all(np.array_equal(out[c], arr[c][rows]) for c in ("X", "Y", "Z"))):
        raise PdalError("the pipeline moved points or created new ones (e.g. filters.voxeldownsize mode 'center'); only filters that select, "
                        "classify or add dimensions can be applied to a Batch")
    res = batch.take(rows)
    for pn in copy_back:
        la = INV.get(pn, pn)
        if pn not in out.dtype.names or la not in batch.dimensions:
            raise PdalError(f"cannot copy back {pn!r}")
        rec = laspy.PackedPointRecord(res.array, res.point_format)           # writes into res.array; handles packed bit fields too
        rec[la] = np.asarray(out[pn]).astype(np.asarray(rec[la]).dtype, copy=False)
    if extras:
        las = res.to_laspy()
        for pn in extras:
            if pn not in out.dtype.names:
                raise PdalError(f"PDAL produced no dimension {pn!r} (got {out.dtype.names})")
            las.add_extra_dim(laspy.ExtraBytesParams(name=pn, type=np.float32))
            las[pn] = np.asarray(out[pn]).astype(np.float32)
        res = Batch.from_laspy(las, res.info)
    res.info.update(pdal=[s.get("type") for s in stages], points_before_pdal=len(batch))
    return res


# ------------------------------------------------------------------------------------------------------------------- info
def pdal_info(path, stats: bool = False) -> dict:
    """What PDAL says about the file: header-only quick info; with stats=True also per-dimension statistics (one streaming pass over the whole file)."""
    pdal = _pdal()
    path = Path(path)
    reader = {"type": "copc" if path.name.lower().endswith(".copc.laz") else "las"}
    pipe = pdal.Pipeline(json.dumps([{"type": f"readers.{reader['type']}", "filename": str(path)}]))
    qi = pipe.quickinfo
    info = next(iter(qi.values())) if qi else {}
    out = {"reader": f"readers.{reader['type']}", "num_points": info.get("num_points"), "bounds": info.get("bounds"),
           "dimensions": [d.strip() for d in str(info.get("dimensions", "")).split(",") if d.strip()],
           "srs": (info.get("srs", {}) or {}).get("horizontal", (info.get("srs", {}) or {}).get("compoundwkt", ""))[:120] or None}
    if stats:
        sp = pdal.Pipeline(json.dumps([{"type": f"readers.{reader['type']}", "filename": str(path)}, {"type": "filters.stats", "dimensions": "X,Y,Z,Intensity,Classification,ReturnNumber"}]))
        sp.execute_streaming(chunk_size=2_000_000)
        st = sp.metadata["metadata"]["filters.stats"]["statistic"]
        out["stats"] = {s["name"]: {k: s[k] for k in ("count", "minimum", "maximum", "average", "stddev")} for s in st}
    return out


# ------------------------------------------------------------------------------------------------------------------- COPC
COPC_BYTES_PER_POINT = 90         # measured: PDAL's writers.copc held about 83 bytes per point in memory (strip of 6.35 M points: 525 MB)


def mem_available() -> int:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def build_copc(src, out, *, force: bool = False, ignore_ram_guard: bool = False, log=print) -> Path:
    """Write a COPC copy of `src` (PDAL writers.copc, header scale / offset / CRS forwarded). Opt-in: the library never does this by itself.

    PDAL holds all points in memory while writing; the guard refuses when the estimate does not fit in the RAM that is available.
    """
    pdal = _pdal()
    src, out = Path(src).expanduser().resolve(), Path(out).expanduser().resolve()
    info = lasio.inspect(src)
    if out.exists() and not force:
        raise PdalError(f"{out} exists; pass force=True / --force to replace it")
    if not out.name.lower().endswith(".copc.laz"):
        raise PdalError("the output name must end in .copc.laz")
    need, avail = info["points"] * COPC_BYTES_PER_POINT, mem_available()
    if need > 0.85 * avail and not ignore_ram_guard:
        raise PdalError(f"building a COPC of {info['points']:,} points needs about {need / 1e9:.1f} GB of RAM (PDAL keeps every point in memory, "
                        f"about {COPC_BYTES_PER_POINT} bytes each) but only {0.85 * avail / 1e9:.1f} GB (85 % of the {avail / 1e9:.1f} GB currently available) may be used. "
                        f"Build it from a piece or window instead, "
                        f"or pass ignore_ram_guard=True / --ignore-ram-guard at your own risk.")
    tmp = out.with_name(out.name + ".part")
    out.parent.mkdir(parents=True, exist_ok=True)
    log(f"PDAL: {src.name} -> {out.name} ({info['points']:,} points, estimated {need / 1e9:.1f} GB of RAM, {avail / 1e9:.1f} GB available)")
    pipe = pdal.Pipeline(json.dumps([{"type": "readers.las", "filename": str(src)},
                                     {"type": "writers.copc", "filename": str(tmp), "forward": "all"}]))
    try:
        n = pipe.execute()
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    log(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {n:,} points)")
    return out
