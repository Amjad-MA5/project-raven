"""Road-marking detection that always runs in the background, for every survey the dashboard shows.

Uses Danny's ``roadmarks`` package (``detection/roadmarks`` on branch ``danny``; no imports from raven) as is:
``Roi`` and ``OrthoTiler`` cut each orthophoto into overlapping tiles over its road map, a YOLO model finds the
markings, ``scan`` drops boxes cut by an inner tile edge or centred off the road map, and ``suppress`` removes
duplicates from overlaps. The model only sees road-map pixels; everything else is blacked out.

The road map is a file per survey, or ``live``: the road the dashboard's own segmentation (the model selected in
the page) has found so far (live_roi.py). A live map grows as you look around. Tiles it newly reaches, or whose
road changed, are scanned again; boxes off the current map are dropped. The earlier survey uses the same map,
since the dashboard segments the latest raster.

One daemon thread with one model works through the tiles of all surveys, a chunk at a time, alternating between
surveys. Tiles under the view last asked for go first, then the nearest ones, until each road map is done. Boxes
are kept in world coordinates (the rasters' common CRS), so an earlier survey's boxes land on the latest map grid
in the right place. Everything stays in memory; nothing is written to disk.
"""
from __future__ import annotations

import math
import sys
import threading
import time
import traceback
from pathlib import Path

CHUNK = 16                      # tiles per scan call (one model batch)
SCALE = 2.0                     # downsampling used in training and in the batch runs (v2_n_bal: 2 on 2.5 cm = 5 cm)
MAX_BOXES = 2000                # boxes returned for one view
LIVE = "live"                   # road map: the dashboard's own segmentation
LIVE_EVERY = 2.0                # seconds between rebuilds of a growing live road map


REPO_DETECTION = Path(__file__).resolve().parents[2] / "detection"   # detection/roadmarks in this repository


def import_roadmarks(path=None):
    """The ``roadmarks`` package, from ``path`` (the folder that contains ``roadmarks/``) or this repository."""
    if not path and (REPO_DETECTION / "roadmarks" / "__init__.py").is_file():
        path = REPO_DETECTION
    if path:
        folder = Path(path).expanduser().resolve()
        if not (folder / "roadmarks" / "__init__.py").is_file():
            raise RuntimeError(f"no roadmarks package in {folder}: pass --roadmarks <folder with roadmarks/>")
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    try:
        import roadmarks
    except ImportError as exc:
        raise RuntimeError("the marking detector needs the roadmarks package (detection/roadmarks in this "
                           "repository) and its dependencies: run it in the pixi detect environment") from exc
    return roadmarks


class SurveyScan:
    """Tiles, progress and boxes of one orthophoto. Tiles are keyed by their place ``(col, row)``."""

    def __init__(self, key: str, ortho, roi, label: str | None = None):
        self.key, self.ortho = key, Path(ortho)
        self.live = roi == LIVE
        self.roi_path = None if self.live or not roi else Path(roi)
        self.label = label or self.ortho.name
        self.state, self.message = "loading", "waiting for the model"
        self.tiler = None
        self.roi = None
        self.crs = None
        self.road_map = "live" if self.live else (self.roi_path.name if self.roi_path else None)
        self.tiles: dict = {}            # (col, row) -> Tile on the current road map
        self.bounds: dict = {}           # (col, row) -> world bounds
        self.centres: dict = {}          # (col, row) -> world centre
        self.road: dict = {}             # (col, row) -> road share of the tile on the current map
        self.scanned: dict = {}          # (col, row) -> road share when it was scanned
        self.todo: set = set()
        self.raw: list = []              # every box found so far (native pixels), before de-duplication
        self.boxes: list[dict] = []      # de-duplicated, on the current road map, world coordinates
        self.focus = None                # world view (left, bottom, right, top) asked for last
        self.version = 0
        self.scale = None
        self.options: dict = {}

    def open(self, roadmarks, scale: float, gsd: float | None, tile: int, overlap: int, buffer_m: float,
             min_roi: float):
        """Read the raster ``scale`` times downsampled or, with ``gsd``, at ``gsd`` metres per model pixel."""
        import rasterio
        if not self.live and (self.roi_path is None or not self.roi_path.exists()):
            raise RuntimeError(f"no road map for {self.label}: {self.roi_path or 'none given'}")
        with rasterio.open(self.ortho) as src:
            self.crs = src.crs
            scale = gsd / abs(src.res[0]) if gsd else scale   # rasters of different pixel size: same model GSD
        self.scale = scale
        self.options = dict(scale=scale, tile=tile, overlap=overlap, min_roi_fraction=min_roi)
        if not self.live:
            self.use_roi(roadmarks, roadmarks.Roi.from_file(self.roi_path, crs=self.crs, buffer_m=buffer_m))

    def use_roi(self, roadmarks, roi) -> None:
        """Scan over ``roi`` from now on: new tiles and tiles whose road changed are (re)scanned."""
        self.roi = roi
        if self.tiler is None:
            self.tiler = roadmarks.OrthoTiler(self.ortho, roi, **self.options)
        self.tiler.roi = roi
        tiles = self.tiler.tiles()
        self.tiles = {(t.col, t.row): t for t in tiles}
        self.bounds = {k: self.tiler.tile_bounds(t) for k, t in self.tiles.items()}
        self.centres = {k: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for k, b in self.bounds.items()}
        self.road = {k: round(roi.fraction(*b), 4) for k, b in self.bounds.items()}
        self.todo = {k for k in self.tiles if self.scanned.get(k) != self.road[k]}

    def next_chunk(self, size: int) -> list:
        """Undone tiles under the focus view first, then the nearest to it (or row order without a view)."""
        if not self.todo:
            return []
        if self.focus is None:
            return sorted(self.todo, key=lambda k: (k[1], k[0]))[:size]
        left, bottom, right, top = self.focus
        cx, cy = (left + right) / 2, (bottom + top) / 2

        def key(k):
            x0, y0, x1, y1 = self.bounds[k]
            outside = not (x0 < right and x1 > left and y0 < top and y1 > bottom)
            return outside, math.hypot(self.centres[k][0] - cx, self.centres[k][1] - cy)
        return sorted(self.todo, key=key)[:size]

    def view_done(self, view) -> bool:
        left, bottom, right, top = view
        return not any(self.bounds[k][0] < right and self.bounds[k][2] > left and self.bounds[k][1] < top
                       and self.bounds[k][3] > bottom for k in self.todo)

    def rebuild(self, roadmarks) -> None:
        """De-duplicate every box found so far and keep those centred on the current road map."""
        self.boxes = []
        if self.tiler is not None:
            transform = self.tiler.transform
            for b in roadmarks.suppress(self.raw):
                left, bottom, right, top = b.world(transform)
                if self.roi is not None and not self.roi.contains((left + right) / 2, (bottom + top) / 2):
                    continue
                self.boxes.append({"cls": b.cls, "score": round(float(b.score), 4), "left": left,
                                   "bottom": bottom, "right": right, "top": top})
        self.version += 1


class MarkingDetector:
    """Background detection over all surveys. ``surveys``: ``{key: (ortho path, road map path or "live", label)}``.

    ``live`` (a ``LiveRoadMap``) is required when a survey's road map is ``"live"``.
    """

    def __init__(self, surveys: dict, weights, *, roadmarks_path=None, scale: float = SCALE,
                 gsd: float | None = None, tile: int = 640, overlap: int = 128, buffer_m: float = 1.5,
                 min_roi: float = 0.005, conf: float = 0.25, detector=None, live=None):
        self.scans = {key: SurveyScan(key, *spec) for key, spec in surveys.items()}
        self.weights, self.roadmarks_path = weights, roadmarks_path
        self.options = dict(scale=scale, gsd=gsd, tile=tile, overlap=overlap, buffer_m=buffer_m, min_roi=min_roi)
        self.conf = conf
        self.detector = detector         # a ready detector (tests); otherwise YOLO from ``weights``
        self.live = live
        self.live_key = None
        self.live_checked = 0.0
        self.classes: list[str] = []
        self.model_state, self.model_message = "loading", "loading the marking detector"
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="marks", daemon=True)

    # ---- control -----------------------------------------------------------------------------------
    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop = True
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=10)
        for scan in self.scans.values():
            if scan.tiler is not None:
                scan.tiler.close()

    # ---- called by request threads -----------------------------------------------------------------
    def _common(self, scan) -> dict:
        state = scan.state if self.model_state != "error" else "error"
        message = scan.message if self.model_state != "error" else self.model_message
        if state == "waiting" and self.live is not None and self.live.problem():
            message = f"waiting for the road segmentation: {self.live.model}: {self.live.problem()}"
        road_map = self.live.describe() if scan.live and self.live is not None else scan.road_map
        return {"survey": scan.key, "label": scan.label, "state": state, "message": message,
                "tiles_done": len(scan.tiles) - len(scan.todo), "tiles_total": len(scan.tiles),
                "road_map": road_map, "live": scan.live, "classes": list(self.classes), "version": scan.version}

    def request(self, key: str, view, min_score: float = 0.0) -> dict:
        """Status, counts and boxes of one survey for a world view ``(left, bottom, right, top)``.

        The view also becomes the place this survey is scanned next.
        """
        if key not in self.scans:
            raise KeyError(key)
        left, bottom, right, top = view
        with self._lock:
            scan = self.scans[key]
            scan.focus = tuple(view)
            boxes = [b for b in scan.boxes if b["score"] >= min_score]
            inside = [b for b in boxes if b["left"] < right and b["right"] > left
                      and b["bottom"] < top and b["top"] > bottom]
            counts: dict = {}
            for b in boxes:
                counts[b["cls"]] = counts.get(b["cls"], 0) + 1
            in_view: dict = {}
            for b in inside:
                in_view[b["cls"]] = in_view.get(b["cls"], 0) + 1
            result = {**self._common(scan), "view_done": bool(scan.tiles) and scan.view_done(view),
                      "counts": counts, "counts_in_view": in_view, "boxes": inside[:MAX_BOXES],
                      "truncated": len(inside) > MAX_BOXES}
        self._wake.set()
        return result

    def export(self, key: str, min_score: float = 0.0) -> dict:
        """Every box of one survey in world coordinates, with the facts another service needs to match the raster."""
        if key not in self.scans:
            raise KeyError(key)
        with self._lock:
            scan = self.scans[key]
            return {**self._common(scan), "file_name": scan.ortho.name, "size_bytes": scan.ortho.stat().st_size,
                    "crs": scan.crs.to_string() if scan.crs else None, "scale": scan.scale,
                    "boxes": [dict(b) for b in scan.boxes if b["score"] >= min_score]}

    # ---- worker thread -----------------------------------------------------------------------------
    def _set(self, scan, state, message):
        with self._lock:
            scan.state, scan.message = state, message

    def _done_message(self, scan) -> str:
        where = self.live.describe() if scan.live and self.live is not None else scan.road_map
        return f"all {len(scan.tiles)} areas scanned at scale {scan.scale:.2f} (road map {where})"

    def _load(self):
        roadmarks = import_roadmarks(self.roadmarks_path)
        if self.detector is None:
            weights = Path(self.weights) if self.weights else None
            if weights is None or not weights.is_file():
                raise RuntimeError(f"marking detector weights not found: {weights} (--marks-weights)")
            try:
                self.detector = roadmarks.YoloDetector(weights, conf=self.conf)
            except ImportError as exc:
                raise RuntimeError("the marking detector needs ultralytics: start with "
                                   "scripts/dashboard_detector.sh (the pixi detect environment)") from exc
        self.classes = list(self.detector.classes)
        for scan in self.scans.values():
            self._set(scan, "loading", "reading the road map")
            try:
                if scan.live and self.live is None:
                    raise RuntimeError("a live road map needs the dashboard's segmentation")
                scan.open(roadmarks, **self.options)
            except Exception as exc:
                traceback.print_exc()
                message = str(exc) if isinstance(exc, (RuntimeError, ValueError, OSError)) else \
                    f"could not open ({type(exc).__name__}); see the server log"
                self._set(scan, "error", message)
                continue
            if scan.live:
                self._set(scan, "waiting", "waiting for the road segmentation: select a model and look at the road")
            else:
                self._set(scan, "scanning" if scan.tiles else "done",
                          f"{len(scan.tiles)} areas on the road map at scale {scan.scale:.2f}" if scan.tiles
                          else "no road in the road map")
        return roadmarks

    def _follow_live(self, roadmarks, force: bool = False) -> None:
        """Rebuild the live road map when the segmentation has grown or the model changed (at most every 2 s)."""
        live_scans = [s for s in self.scans.values() if s.live and s.state != "error"]
        if not live_scans or self.live is None:
            return
        now = time.monotonic()
        if not force and now - self.live_checked < LIVE_EVERY:
            return
        self.live_checked = now
        key = self.live.update()
        if key == self.live_key:
            return
        self.live_key = key
        roi = self.live.roi(roadmarks, key[0])
        with self._lock:
            for scan in live_scans:
                if roi is None:
                    scan.roi, scan.tiles, scan.bounds, scan.centres, scan.todo = None, {}, {}, {}, set()
                    scan.boxes, scan.version = [], scan.version + 1
                    scan.state = "waiting"
                    scan.message = f"waiting for the road segmentation: no road from {key[0]} yet"
                    continue
                scan.use_roi(roadmarks, roi)
                scan.rebuild(roadmarks)
                scan.state = "scanning" if scan.todo else "done"
                scan.message = (f"{len(scan.tiles)} areas on the road map ({self.live.describe(key[0])})"
                                if scan.todo else self._done_message(scan))

    def _run(self):
        try:
            roadmarks = self._load()
        except Exception as exc:
            traceback.print_exc()
            with self._lock:
                self.model_state = "error"
                self.model_message = str(exc) if isinstance(exc, RuntimeError) else \
                    f"marking detector failed to load ({type(exc).__name__}); see the server log"
            return
        with self._lock:
            self.model_state, self.model_message = "ready", f"{type(self.detector).__name__} · {', '.join(self.classes)}"
        order = list(self.scans.values())
        turn = 0
        while not self._stop:
            try:
                self._follow_live(roadmarks)
            except Exception:
                traceback.print_exc()
            with self._lock:
                active = [s for s in order if s.state == "scanning" and s.todo]
                if not active:
                    pick = None
                else:
                    scan = active[turn % len(active)]
                    turn += 1
                    chunk = scan.next_chunk(CHUNK)
                    pick = (scan, chunk, [scan.tiles[k] for k in chunk], {k: scan.road[k] for k in chunk})
            if pick is None:
                self._wake.wait(1.0)
                self._wake.clear()
                continue
            scan, chunk, tiles, shares = pick
            try:
                found = roadmarks.scan(scan.tiler, self.detector, tiles=tiles, batch=CHUNK)
            except Exception as exc:
                traceback.print_exc()
                self._set(scan, "error", f"detection failed ({type(exc).__name__}); see the server log")
                continue
            with self._lock:
                scan.scanned.update(shares)
                scan.todo.difference_update(k for k in chunk if scan.road.get(k) == shares[k])
                scan.raw.extend(found)
                scan.rebuild(roadmarks)
                if not scan.todo:
                    scan.state, scan.message = "done", self._done_message(scan)
