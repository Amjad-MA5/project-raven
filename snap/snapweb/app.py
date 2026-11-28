"""Backend logic of the SNAP web app: tiles from a laz-loader source, one engine, sessions, the GUI's actions (click prompts, segment everything,
text search) and export. No HTTP here (server.py), no torch (engines), so all of it is testable on a CPU."""
from __future__ import annotations

import base64
import csv
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import bridge, postproc


def b64_int32(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<i4").tobytes()).decode("ascii")


@dataclass
class TileSession:
    sid: str
    tile: dict                       # bridge.export_tile output (coord float32 tile-local, color 0..255, origin)
    snap: "bridge.SnapTile"          # model input + the map from every original point to its voxel
    info: dict
    objects: dict = field(default_factory=dict)      # id -> dict(idx, label, label_score, iou, source, prompt)
    cache: dict | None = None        # 'segment everything' results kept for text search: ids + tokens
    counter: int = 0


class Jobs:
    """Long actions run in a thread; the browser polls for log lines (the GUI's console panel) and the result."""

    def __init__(self):
        self.jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def start(self, fn, *args, **kw) -> str:
        jid = uuid.uuid4().hex[:10]
        job = dict(state="running", log=[], result=None, error=None, started=time.time())
        with self._lock:
            self.jobs[jid] = job
            for old in [k for k, v in self.jobs.items() if v["state"] != "running" and time.time() - v["started"] > 3600]:
                del self.jobs[old]

        def run():
            try:
                job["result"] = fn(*args, log=lambda s: job["log"].append(str(s)), **kw)
                job["state"] = "done"
            except Exception as e:                                           # the browser shows the message; the traceback goes to the server log
                job["error"] = f"{type(e).__name__}: {e}"
                job["log"].append("ERROR " + job["error"])
                traceback.print_exc()
                job["state"] = "error"
        threading.Thread(target=run, daemon=True).start()
        return jid

    def get(self, jid: str, since: int = 0):
        j = self.jobs.get(jid)
        if j is None:
            return None
        return dict(state=j["state"], log=j["log"][since:], n_log=len(j["log"]), result=j["result"], error=j["error"])


class Backend:
    MAX_SESSIONS = 3

    def __init__(self, engine, source, snap_root, export_dir, *, grid_size: float = bridge.AERIAL_GRID, tile_size: float = 60.0, stride: float = 50.0,
                 label_template: str = "segment {c}", max_voxels: int = 200_000, log=print):
        self.max_voxels = max_voxels
        self.engine, self.source, self.snap_root, self.export_dir = engine, source, snap_root, Path(export_dir)
        self.grid_size, self.tile_size, self.stride, self.log = grid_size, tile_size, stride, log
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.sessions: dict[str, TileSession] = {}
        self.engine_lock = threading.Lock()          # one GPU, one tile's features at a time
        self.engine_sid: str | None = None
        self.jobs = Jobs()
        from laz_loader.ondemand import OnDemand
        self.ondemand = OnDemand(source)
        self._tiles_cache: dict = {}

    # ---- source description -----------------------------------------------------------------------------------------------
    def info(self) -> dict:
        sj = self.ondemand.source_json()
        return dict(engine=self.engine.name, domain=self.engine.domain, labels=list(self.engine.labels), grid_size=self.grid_size,
                    tile_size=self.tile_size, stride=self.stride, source=dict(name=sj["name"], points=sj["points"], bounds=sj["bounds"], z=sj["z"], crs=sj.get("crs")),
                    checkpoint=getattr(self.engine, "checkpoint_report", None), everything_defaults={**postproc.EVERYTHING_DEFAULTS, "init_voxel": postproc.INIT_VOXEL.get(self.engine.domain, 10.0)})

    def overview(self, cells: int = 96) -> dict:
        return self.ondemand.overview_json(cells)

    def tiles(self, size: float, stride: float) -> list:
        sc, off = self.source.scale, self.source.offset
        out = []
        for n, r, c, lo, hi in self.ondemand.tile_list(size, stride):
            out.append(dict(n=n, row=r, col=c, x0=lo[0] * sc[0] + off[0], y0=lo[1] * sc[1] + off[1], x1=hi[0] * sc[0] + off[0], y1=hi[1] * sc[1] + off[1]))
        return out

    # ---- load ---------------------------------------------------------------------------------------------------------------
    def load_tile(self, n: int, size: float, stride: float, *, grid: float | None = None, log=print) -> dict:
        grid = self.grid_size if grid in (None, 0) else float(grid)
        if not 0.02 <= grid <= 1.0:
            raise ValueError(f"voxel size {grid:g} m is outside 0.02 .. 1 m")
        match = [t for t in self.ondemand.tile_list(size, stride) if t[0] == int(n)]
        if not match:
            raise ValueError(f"tile {n} does not exist for size {size:g} / stride {stride:g}")
        _, r, c, lo, hi = match[0]
        t0 = time.time()
        batch = self.source.window(int_bounds=(lo, hi))
        if len(batch) < 100:
            raise ValueError(f"tile {n} holds only {len(batch)} points")
        batch.info.update(tile=(r, c), tile_number=int(n))
        log(f"read tile {n} (row {r}, col {c}): {len(batch):,} points in {time.time() - t0:.1f} s")
        tile = bridge.export_tile(batch)
        log(f"colour: raw maximum {tile['rgb_raw_max']:.0f} -> treated as {tile['rgb_scale']} (scaled to 0..255)")
        st = bridge.prepare_tile(tile, self.snap_root, grid_size=grid, seed=int(n))
        log(f"grid {grid:g} m: {st.n_points:,} points -> {st.n_voxels:,} voxels")
        if st.n_voxels > self.max_voxels:
            raise ValueError(f"{st.n_voxels:,} voxels at {grid:g} m is above the limit of {self.max_voxels:,} (GPU memory grows about linearly with voxels: ~0.04 GB per 1000 on a T4 for the backbone, more for Segment Everything). Use a smaller tile or a coarser voxel size, or raise --max-voxels.")
        sid = uuid.uuid4().hex[:10]
        sess = TileSession(sid=sid, tile=tile, snap=st, info=dict(tile=int(n), row=r, col=c, size=size, stride=stride, grid=grid, source=self.source.path.name))
        with self.engine_lock:
            t0 = time.time()
            self.engine.set_tile(st.model_input)
            self.engine_sid = sid
        log(f"features extracted in {time.time() - t0:.1f} s ({self.engine.name} engine)")
        self.sessions[sid] = sess
        while len(self.sessions) > self.MAX_SESSIONS:
            self.sessions.pop(next(iter(self.sessions)))
        return dict(sid=sid, grid=grid, n_points=st.n_points, n_voxels=st.n_voxels, origin=(tile["origin"] + st.shift).tolist(),
                    z_range=[float(st.model_input["coord"][:, 2].min()), float(st.model_input["coord"][:, 2].max())])

    def session(self, sid: str) -> TileSession:
        s = self.sessions.get(sid)
        if s is None:
            raise KeyError("unknown or expired session; load the tile again")
        return s

    def cloud_xyz(self, sid: str) -> bytes:
        return np.ascontiguousarray(self.session(sid).snap.model_input["coord"].numpy(), dtype="<f4").tobytes()

    def cloud_rgb(self, sid: str) -> bytes:
        c = self.session(sid).snap.model_input["color"].numpy()                      # normalised -1..1, back to 0..255 for display (the GUI does the same)
        return np.clip((c + 1.0) * 127.5, 0, 255).astype(np.uint8).tobytes()

    def _activate(self, s: TileSession):
        if self.engine_sid != s.sid:                                                  # another tile's features are loaded: swap (one backbone pass)
            self.engine.set_tile(s.snap.model_input)
            self.engine_sid = s.sid

    # ---- objects ------------------------------------------------------------------------------------------------------------
    def _store(self, s: TileSession, mask: np.ndarray, token, iou: float, source: str, prompt=None) -> dict:
        s.counter += 1
        oid = f"m{s.counter}"
        idx = np.flatnonzero(mask).astype(np.int32)
        label, score = self.engine.classify(np.asarray(token)[None])[0]
        s.objects[oid] = dict(idx=idx, label=label, label_score=score, iou=float(iou), source=source, token=np.asarray(token, dtype=np.float32), prompt=prompt)
        if len(s.objects) > 5000:
            s.objects.pop(next(iter(s.objects)))
        return self._public(oid, s.objects[oid])

    @staticmethod
    def _public(oid: str, o: dict) -> dict:
        return dict(id=oid, label=o["label"], label_score=round(float(o["label_score"]), 4), iou=round(float(o["iou"]), 4), n=int(len(o["idx"])), source=o["source"],
                    prompt=None if o["prompt"] is None else [float(v) for v in o["prompt"]], idx=b64_int32(o["idx"]))

    # ---- GUI actions --------------------------------------------------------------------------------------------------------
    def segment(self, sid: str, sets: list) -> list:
        """Click sets -> one mask each. A set of several clicks is averaged to one prompt point, exactly as the GUI's segment() does."""
        s = self.session(sid)
        pts = [np.mean(np.asarray(p, dtype=np.float64).reshape(-1, 3), axis=0) for p in sets if len(p)]
        if not pts:
            return []
        with self.engine_lock:
            self._activate(s)
            masks, tokens, iou = self.engine.decode(np.asarray(pts, dtype=np.float32))
        return [self._store(s, masks[k], tokens[k], iou[k], "click", pts[k]) for k in range(len(pts))]

    def everything(self, sid: str, params: dict | None = None, *, log=print) -> dict:
        s = self.session(sid)
        p = {k: v for k, v in (params or {}).items() if k in ("init_voxel", "max_iter", "min_pts", "nms_iou", "iou_thresh") and v is not None}
        coord = s.snap.model_input["coord"].numpy()
        t0 = time.time()
        with self.engine_lock:
            self._activate(s)
            masks, tokens, iou, prompts = postproc.segment_everything(coord, self.engine.decode, self.engine.domain, log=log, **p)
        out = [self._store(s, masks[k], tokens[k], iou[k], "everything", prompts[k]) for k in range(len(masks))]
        s.cache = dict(ids=[o["id"] for o in out], tokens=np.asarray(tokens))
        log(f"segment everything: {len(out)} masks cached for text search ({time.time() - t0:.1f} s)")
        return dict(objects=out)

    def text(self, sid: str, prompt: str, topk: int = 5, template: bool = True) -> dict:
        """Rank the cached 'segment everything' masks by CLIP similarity of their text token with the query (the GUI's find_best_mask_from_text)."""
        s = self.session(sid)
        if not s.cache or not len(s.cache["ids"]):
            raise LookupError("no cached masks: run Segment Everything first")
        q = prompt.strip()
        if not q:
            raise ValueError("empty text prompt")
        text = getattr(self.engine, "template", "segment {c}").format(c=q) if template else q
        with self.engine_lock:
            vec = self.engine.embed_text(text)
        order, sim = postproc.rank_by_text(s.cache["tokens"], vec, topk)
        res = []
        for i, v in zip(order, sim):
            oid = s.cache["ids"][int(i)]
            res.append(dict(id=oid, similarity=round(float(v), 4), label=s.objects[oid]["label"] if oid in s.objects else None))
        return dict(query=prompt, embedded_as=text, results=res)

    # ---- export -------------------------------------------------------------------------------------------------------------
    def export(self, sid: str, items: list, name: str | None = None) -> dict:
        """items: [{id, name?}]. Writes one .npz (instance id per ORIGINAL point, row order of the laz-loader tile) and one .csv (per-instance table, world coordinates)."""
        s = self.session(sid)
        objs = []
        for it in items:
            o = s.objects.get(it["id"])
            if o is None:
                raise KeyError(f"unknown object {it['id']}")
            objs.append((it, o))
        if not objs:
            raise ValueError("nothing to export: finalize or pick at least one object")
        n_vox, inv = s.snap.n_voxels, s.snap.inverse
        masks = []
        for _, o in objs:
            m = np.zeros(n_vox, dtype=bool); m[o["idx"]] = True; masks.append(m)
        ids = bridge.masks_to_point_ids(masks, [o["iou"] for _, o in objs], inv, n_vox)            # overlaps: higher predicted IoU wins
        world = s.tile["coord"].astype(np.float64) + s.tile["origin"]
        stem = f"{Path(self.source.path).stem}_tile{s.info['tile']:04d}_{time.strftime('%Y%m%d_%H%M%S')}"
        stem = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in (name or stem))
        rows = []
        for k, (it, o) in enumerate(objs, start=1):
            pts = world[ids == k]
            row = dict(instance_id=k, name=it.get("name") or o["label"], label=o["label"], label_score=round(float(o["label_score"]), 4), iou=round(float(o["iou"]), 4),
                       source=o["source"], n_points=int(len(pts)), n_voxels=int(len(o["idx"])))
            if len(pts):
                lo, hi, mean = pts.min(0), pts.max(0), pts.mean(0)
                row.update(x_min=lo[0], y_min=lo[1], z_min=lo[2], x_max=hi[0], y_max=hi[1], z_max=hi[2], cx=mean[0], cy=mean[1], cz=mean[2])
            rows.append(row)
        np.savez_compressed(self.export_dir / f"{stem}.npz", instance_id=ids.astype(np.int32), names=np.array([r["name"] for r in rows]), labels=np.array([r["label"] for r in rows]),
                            iou=np.array([r["iou"] for r in rows]), origin=s.tile["origin"], shift=s.snap.shift, grid_size=s.info.get("grid", self.grid_size), tile=np.array(s.info["tile"]),
                            row_order=np.array("rows follow the laz-loader Batch of this tile; world xyz = coord + origin"), engine=np.array(self.engine.name))
        cols = ["instance_id", "name", "label", "label_score", "iou", "source", "n_points", "n_voxels", "x_min", "y_min", "z_min", "x_max", "y_max", "z_max", "cx", "cy", "cz"]
        with open(self.export_dir / f"{stem}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
        return dict(files=[f"{stem}.npz", f"{stem}.csv"], instances=len(rows), points_labelled=int((ids > 0).sum()), points=int(len(ids)))
