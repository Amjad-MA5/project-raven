"""On-demand batches for the viewer: the server builds a batch from the source in memory and sends it, so nothing is written to disk.

    GET /api/source.json     what the source is (name, points, CRS, extent, limits, presets)
    GET /api/overview.json   point-density map from the chunk index (for the footprint map)
    GET /api/batch?...       one batch as .laz (or .las) bytes. Exactly one selector:
        window=x0,y0,x1,y1             metres in the source CRS (half-open, like LazSource.window)
        center=x,y[&size=100]          a square of `size` metres around a point
        tile=k[&size=100][&stride=s]   the k-th tile that holds points, counted from the top-left (X-LL-Tiles says how many there are)
        random=i[&size=100]            random crop number i (a pure function of seed and i)
      options: seed=0   max_points=N (random subsample of what is in the window; default 1,000,000, the server's limit is 3,000,000)
               voxel=m (thin to one point per voxel first)   pdal=outlier,voxel:0.1 (PDAL presets, applied before the point budget; names only)
               format=laz|las   download=1 (Content-Disposition: attachment, for an explicit save)

The same request through the library gives the same points: LazSource.window / tiles / random_batch with the same arguments.
Guards: only the listed parameters; numbers must be finite and in range; the index bounds the points a request may decode before anything is
decoded; one batch at a time (a second request gets 429); the answer may not exceed the viewer's 256 MiB embed limit. A client never sends PDAL
stage JSON, only preset names. Nothing is written: no temporary file, no cache entry.
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from . import pdal_tools
from .pdal_tools import PdalError
from .sampling import NoBatch, WindowTooLarge

LIMITS = {
    "default_points": 1_000_000,          # what a request gets when it names no max_points
    "max_points": 3_000_000,              # the viewer's stated load budget on a capable desktop
    "max_decode_points": 24_000_000,      # about 16 s of decoding at 1.5 million points per second
    "max_window_m": 1000.0,
    "max_bytes": 256 * 1024 * 1024,       # the viewer's cap on a load-file message
    "max_presets": 3,
}
PRESET_NAMES = ("outlier", "voxel", "sample", "ground", "hag", "normals")
PRESET_CHOICES = [                       # what the launcher offers; any combination of PRESET_NAMES is accepted
    {"label": "none", "value": ""},
    {"label": "remove outliers", "value": "outlier"},
    {"label": "one point per 0.1 m voxel", "value": "voxel:0.1"},
    {"label": "outliers, then 0.1 m voxel", "value": "outlier,voxel:0.1"},
    {"label": "ground classification (SMRF)", "value": "ground"},
]
ALLOWED = ("window", "center", "size", "tile", "stride", "random", "seed", "max_points", "voxel", "pdal", "format", "download")
SELECTORS = ("window", "center", "tile", "random")
MAX_QUERY = 1000


class RequestError(Exception):
    def __init__(self, status: int, message: str, retry_after: int | None = None):
        super().__init__(message)
        self.status, self.message, self.retry_after = status, message, retry_after


@dataclass
class Result:
    body: bytes
    filename: str
    headers: dict = field(default_factory=dict)
    download: bool = False


def _one(params: dict, key: str):
    v = params.get(key)
    if v is None:
        return None
    if len(v) != 1:
        raise RequestError(400, f"parameter {key!r} given more than once")
    return v[0]


def _float(s: str, key: str, lo: float | None = None, hi: float | None = None) -> float:
    try:
        x = float(s)
    except ValueError:
        raise RequestError(400, f"{key} must be a number, not {s[:30]!r}") from None
    if not math.isfinite(x):
        raise RequestError(400, f"{key} must be finite")
    if (lo is not None and x < lo) or (hi is not None and x > hi):
        raise RequestError(400, f"{key} must be between {lo} and {hi}")
    return x


def _int(s: str, key: str, lo: int = 0, hi: int = 2 ** 31 - 1) -> int:
    if not re.fullmatch(r"[0-9]{1,10}", s):
        raise RequestError(400, f"{key} must be a whole number >= 0, not {s[:30]!r}")
    x = int(s)
    if not lo <= x <= hi:
        raise RequestError(400, f"{key} must be between {lo} and {hi}")
    return x


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)[:80]


class OnDemand:
    """Builds batches from one indexed source for the HTTP layer (server.py). No HTTP in here, so it is tested directly as well as over sockets."""

    def __init__(self, source, limits: dict | None = None):
        if source.index is None:
            raise ValueError("on-demand batches need a chunk index: `pixi run ll index <file>` (or build_index())")
        self.source = source
        self.limits = {**LIMITS, **(limits or {})}
        self._busy = threading.Lock()
        self._memo = threading.Lock()
        self._overview, self._tiles = {}, {}

    # ---- descriptions -------------------------------------------------------------------------------------------------------
    def bounds(self):
        idx = self.source.index
        sc, off = self.source.scale, self.source.offset
        lo, hi = idx.lo[idx.count > 0].min(axis=0), idx.hi[idx.count > 0].max(axis=0)
        return [float(lo[0] * sc[0] + off[0]), float(lo[1] * sc[1] + off[1]), float(hi[0] * sc[0] + off[0]), float(hi[1] * sc[1] + off[1])], \
               [float(lo[2] * sc[2] + off[2]), float(hi[2] * sc[2] + off[2])]

    def source_json(self) -> dict:
        s = self.source
        xy, z = self.bounds()
        dims = s.header.point_format.dimension_names
        return {"available": True, "name": s.path.name, "points": len(s), "crs": s.info.get("crs"), "bounds": xy, "z": z, "scale": list(map(float, s.scale)),
                "point_format": s.info["point_format"], "dimensions": list(dims), "chunks": int(s.index.n), "limits": dict(self.limits),
                "presets": PRESET_CHOICES, "default_size": 100.0}

    def overview_json(self, cells: int = 96) -> dict:
        """Points per cell from the chunk index: each block's points are spread over the cells of its occupancy bitmap that hold points (over the
        centre of its box when the index has no bitmap). Rounded so that the cells sum exactly to the points in the file."""
        cells = max(8, min(int(cells), 192))
        with self._memo:
            if cells in self._overview:
                return self._overview[cells]
        idx, s = self.source.index, self.source
        (x0, y0, x1, y1), _ = self.bounds()
        w, h = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
        nx = cells if w >= h else max(1, round(cells * w / h))
        ny = cells if h > w else max(1, round(cells * h / w))
        keep = np.flatnonzero(idx.count > 0)
        lo, span = idx.lo[keep, :2], idx.hi[keep, :2] - idx.lo[keep, :2] + 1
        if idx.occ is not None:
            g = idx.occ.shape[1]
            occ = idx.occ[keep]
            per_block = np.maximum(occ.reshape(len(keep), -1).sum(axis=1), 1)
            b, r, c = np.nonzero(occ)                                          # every occupied cell of every block
            px, py = lo[b, 0] + (c + 0.5) * span[b, 0] / g, lo[b, 1] + (r + 0.5) * span[b, 1] / g
            weight = idx.count[keep][b] / per_block[b]
        else:
            px, py = lo[:, 0] + span[:, 0] / 2.0, lo[:, 1] + span[:, 1] / 2.0
            weight = idx.count[keep].astype(np.float64)
        cx, cy = px * s.scale[0] + s.offset[0], py * s.scale[1] + s.offset[1]
        ix = np.clip(((cx - x0) / w * nx).astype(int), 0, nx - 1)
        iy = np.clip(((y1 - cy) / h * ny).astype(int), 0, ny - 1)             # row 0 is the top (north)
        grid = np.zeros((ny, nx), dtype=np.float64)
        np.add.at(grid, (iy, ix), weight)
        cum = np.rint(np.cumsum(grid.ravel()))
        grid = np.diff(cum, prepend=0.0).astype(np.int64).reshape(ny, nx)     # rounding of the running total: whole numbers that still add up exactly
        out = {"bounds": [x0, y0, x1, y1], "nx": int(nx), "ny": int(ny), "counts": grid.ravel().tolist(), "chunks": int(idx.n), "points": int(grid.sum())}
        with self._memo:
            self._overview[cells] = out
        return out

    def tile_list(self, size: float, stride: float | None):
        """Tiles of the grid whose blocks hold points, in tile_grid order: [(grid number, row, col, lo, hi), ...] (memoised)."""
        key = (round(size, 6), None if stride is None else round(stride, 6))
        with self._memo:
            if key in self._tiles:
                return self._tiles[key]
        idx = self.source.index
        out = [(n, r, c, lo, hi) for n, (r, c, lo, hi) in enumerate(self.source.tile_grid(size, stride)) if len(idx.select(lo, hi))]
        with self._memo:
            if len(self._tiles) >= 8:
                self._tiles.pop(next(iter(self._tiles)))
            self._tiles[key] = out
        return out

    # ---- requests ------------------------------------------------------------------------------------------------------------
    def parse(self, params: dict) -> dict:
        lim = self.limits
        for k in params:
            if k not in ALLOWED:
                raise RequestError(400, f"unknown parameter {k!r}; allowed: {', '.join(ALLOWED)}")
        got = [k for k in SELECTORS if k in params]
        if len(got) != 1:
            raise RequestError(400, f"give exactly one of {', '.join(SELECTORS)}" + (f" (got {', '.join(got)})" if got else ""))
        q = {"selector": got[0]}
        size = _one(params, "size")
        q["size"] = _float(size, "size", 0.01, lim["max_window_m"]) if size is not None else 100.0
        if size is not None and got[0] == "window":
            raise RequestError(400, "size goes with center, tile or random, not window")
        v = _one(params, got[0])
        if got[0] == "window":
            parts = v.split(",")
            if len(parts) != 4:
                raise RequestError(400, "window needs x0,y0,x1,y1")
            x0, y0, x1, y1 = (_float(p, "window") for p in parts)
            if not (x0 < x1 and y0 < y1):
                raise RequestError(400, "window must have x0 < x1 and y0 < y1")
            if x1 - x0 > lim["max_window_m"] or y1 - y0 > lim["max_window_m"]:
                raise RequestError(413, f"window sides may be at most {lim['max_window_m']:g} m")
            q["bounds"] = (x0, y0, x1, y1)
        elif got[0] == "center":
            parts = v.split(",")
            if len(parts) != 2:
                raise RequestError(400, "center needs x,y")
            cx, cy = (_float(p, "center") for p in parts)
            h = q["size"] / 2.0
            q["bounds"] = (cx - h, cy - h, cx + h, cy + h)
        else:
            q["index"] = _int(v, got[0])
        stride = _one(params, "stride")
        if stride is not None and got[0] != "tile":
            raise RequestError(400, "stride goes with tile")
        q["stride"] = _float(stride, "stride", 0.01, lim["max_window_m"]) if stride is not None else None
        q["seed"] = _int(_one(params, "seed") or "0", "seed")
        mp = _one(params, "max_points")
        q["max_points"] = _int(mp, "max_points", 1) if mp is not None else lim["default_points"]
        if q["max_points"] > lim["max_points"]:
            raise RequestError(400, f"max_points may be at most {lim['max_points']:,} on this server")
        vx = _one(params, "voxel")
        q["voxel"] = _float(vx, "voxel", 0.001, 100.0) if vx is not None else None
        presets = [p for p in (_one(params, "pdal") or "").split(",") if p]
        if len(presets) > lim["max_presets"]:
            raise RequestError(400, f"at most {lim['max_presets']} PDAL presets")
        for p in presets:
            if p.split(":")[0] not in PRESET_NAMES:
                raise RequestError(400, f"unknown PDAL preset {p.split(':')[0]!r}; presets: {', '.join(PRESET_NAMES)}")
            try:
                pdal_tools.resolve(p)
            except PdalError as e:
                raise RequestError(400, str(e)) from None
        q["pdal"] = presets or None
        fmt = _one(params, "format") or "laz"
        if fmt not in ("laz", "las"):
            raise RequestError(400, "format must be laz or las")
        q["format"] = fmt
        dl = _one(params, "download") or "0"
        if dl not in ("0", "1"):
            raise RequestError(400, "download must be 0 or 1")
        q["download"] = dl == "1"
        return q

    def _build(self, q: dict):
        s, lim = self.source, self.limits
        seed_seq = np.random.SeedSequence([q["seed"]])
        name, extra = "", {}
        try:
            if q["selector"] == "random":
                b = s.random_batch(q["index"], size=q["size"], seed=q["seed"], max_points=q["max_points"], voxel=q["voxel"],
                                   subsample="voxel" if q["voxel"] else "random", pdal=q["pdal"], max_decode=lim["max_decode_points"])
                name = f"random{q['index']}_s{q['seed']}_{q['size']:g}m"
                return b, name, extra
            if q["selector"] == "tile":
                tl = self.tile_list(q["size"], q["stride"])
                if q["index"] >= len(tl):
                    raise RequestError(404, f"tile {q['index']} does not exist: {len(tl)} tiles of {q['size']:g} m hold points (numbered from 0)")
                n, r, c, lo, hi = tl[q["index"]]
                b = s.window(int_bounds=(lo, hi), max_decode=lim["max_decode_points"])
                seed_seq = np.random.SeedSequence([q["seed"], n])
                b.info.update(tile=(r, c), tile_number=n)
                extra = {"X-LL-Tile": str(q["index"]), "X-LL-Tiles": str(len(tl)), "X-LL-Tile-Row-Col": f"{r},{c}"}
                name = f"tile{q['index']}_{q['size']:g}m"
            else:
                b = s.window(q["bounds"], max_decode=lim["max_decode_points"])
                x0, y0, x1, y1 = q["bounds"]
                name = f"w{x0:.0f}_{y0:.0f}_{x1:.0f}_{y1:.0f}"
        except WindowTooLarge as e:
            raise RequestError(413, str(e)) from None
        except NoBatch as e:
            raise RequestError(404, str(e)) from None
        n_in = len(b)
        b = s._budget(b, q["max_points"], "voxel" if q["voxel"] else "random", q["voxel"], "first", seed_seq, q["pdal"])
        b.info["points_in_window"] = n_in
        return b, name, extra

    def batch(self, params: dict) -> Result:
        q = self.parse(params)
        if not self._busy.acquire(blocking=False):
            raise RequestError(429, "busy: another batch is being built; try again in a moment", retry_after=1)
        t0 = time.time()
        try:
            try:
                b, name, extra = self._build(q)
            except PdalError as e:
                raise RequestError(501 if "is not installed" in str(e) else 400, f"PDAL: {e}") from None
            if len(b) == 0:
                n_in = b.info.get("points_in_window", 0)
                raise RequestError(404, "no points in this window" if not n_in else "no points left after the PDAL filters")
            data = b.to_laz_bytes() if q["format"] == "laz" else b.to_las_bytes()
        finally:
            self._busy.release()
        if len(data) > self.limits["max_bytes"]:
            raise RequestError(413, f"the batch is {len(data) / 2**20:.0f} MiB, above the viewer's {self.limits['max_bytes'] / 2**20:.0f} MiB limit; lower max_points")
        sc, off = self.source.scale, self.source.offset
        win = b.info.get("window_int")
        bb = b.bounds()
        headers = {
            "X-LL-Points": str(len(b)),
            "X-LL-Points-In-Window": str(b.info.get("points_in_window", len(b))),
            "X-LL-Decoded": str(b.info.get("points_decoded", "")),
            "X-LL-Seconds": f"{time.time() - t0:.3f}",
            "X-LL-Bounds": ",".join(f"{v:.3f}" for v in (bb[0], bb[1], bb[3], bb[4])),
            "X-LL-Presets": ",".join(q["pdal"] or []),
            "X-LL-Format": q["format"],
            **extra,
        }
        if win:
            headers["X-LL-Window"] = ",".join(f"{v:.3f}" for v in (win[0][0] * sc[0] + off[0], win[0][1] * sc[1] + off[1], win[1][0] * sc[0] + off[0], win[1][1] * sc[1] + off[1]))
        stem = _safe(self.source.path.name.split(".")[0])
        return Result(data, f"{stem}_{name}.{q['format']}", headers, q["download"])
