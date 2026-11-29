"""Road-marking detection that always runs in the background, for every survey the dashboard shows.

Uses Danny's ``roadmarks`` package (``detection/roadmarks`` on branch ``danny``; no imports from raven) as is:
``Roi`` and ``OrthoTiler`` cut each orthophoto into overlapping tiles over its road map, a YOLO model finds the
markings, ``scan`` drops boxes cut by an inner tile edge, and ``suppress`` removes duplicates from overlaps.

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
GSD = 0.05                      # metres per model pixel the detector was trained at (v2_n_bal: scale 2 on 2.5 cm)
MAX_BOXES = 2000                # boxes returned for one view


def import_roadmarks(path=None):
    """The ``roadmarks`` package, from ``path`` (the folder that contains ``roadmarks/``) if given."""
    if path:
        folder = Path(path).expanduser().resolve()
        if not (folder / "roadmarks" / "__init__.py").is_file():
            raise RuntimeError(f"no roadmarks package in {folder}: pass --roadmarks <raven checkout>/detection")
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    try:
        import roadmarks
    except ImportError as exc:
        raise RuntimeError("the marking detector needs the roadmarks package: pass --roadmarks "
                           "<raven checkout>/detection") from exc
    return roadmarks


class SurveyScan:
    """Tiles, progress and boxes of one orthophoto."""

    def __init__(self, key: str, ortho, roi, label: str | None = None):
        self.key, self.ortho, self.roi_path = key, Path(ortho), Path(roi) if roi else None
        self.label = label or self.ortho.name
        self.state, self.message = "loading", "waiting for the model"
        self.tiler = None
        self.tiles: list = []
        self.centres: list = []          # world centre of each tile
        self.bounds: list = []           # world bounds of each tile
        self.todo: set[int] = set()
        self.raw: list = []              # every box found so far (native pixels), before de-duplication
        self.boxes: list[dict] = []      # de-duplicated, world coordinates
        self.focus = None                # world view (left, bottom, right, top) asked for last
        self.version = 0
        self.scale = None

    def open(self, roadmarks, scale: float | None, gsd: float, tile: int, overlap: int, buffer_m: float,
             min_roi: float):
        """``scale`` fixes the downsampling; without it each raster is read at ``gsd`` metres per model pixel."""
        import rasterio
        if self.roi_path is None or not self.roi_path.exists():
            raise RuntimeError(f"no road map for {self.label}: {self.roi_path or 'none given'}")
        with rasterio.open(self.ortho) as src:
            crs = src.crs
            scale = scale or gsd / abs(src.res[0])          # rasters of different pixel size: same model GSD
        self.scale = scale
        roi = roadmarks.Roi.from_file(self.roi_path, crs=crs, buffer_m=buffer_m)
        self.tiler = roadmarks.OrthoTiler(self.ortho, roi, scale=scale, tile=tile, overlap=overlap,
                                          min_roi_fraction=min_roi)
        self.tiles = self.tiler.tiles()
        self.bounds = [self.tiler.tile_bounds(t) for t in self.tiles]
        self.centres = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in self.bounds]
        self.todo = set(range(len(self.tiles)))

    def next_chunk(self, size: int) -> list[int]:
        """Undone tiles under the focus view first, then the nearest to it (or row order without a view)."""
        if not self.todo:
            return []
        if self.focus is None:
            return sorted(self.todo)[:size]
        left, bottom, right, top = self.focus
        cx, cy = (left + right) / 2, (bottom + top) / 2

        def key(i):
            x0, y0, x1, y1 = self.bounds[i]
            outside = not (x0 < right and x1 > left and y0 < top and y1 > bottom)
            return outside, math.hypot(self.centres[i][0] - cx, self.centres[i][1] - cy)
        return sorted(self.todo, key=key)[:size]

    def view_done(self, view) -> bool:
        left, bottom, right, top = view
        return not any(self.bounds[i][0] < right and self.bounds[i][2] > left and self.bounds[i][1] < top
                       and self.bounds[i][3] > bottom for i in self.todo)


class MarkingDetector:
    """Background detection over all surveys. ``surveys``: ``{key: (ortho path, road map path, label)}``."""

    def __init__(self, surveys: dict, weights, *, roadmarks_path=None, scale: float | None = None,
                 gsd: float = GSD, tile: int = 640,
                 overlap: int = 128, buffer_m: float = 1.5, min_roi: float = 0.005, conf: float = 0.25,
                 detector=None):
        self.scans = {key: SurveyScan(key, *spec) for key, spec in surveys.items()}
        self.weights, self.roadmarks_path = weights, roadmarks_path
        self.options = dict(scale=scale, gsd=gsd, tile=tile, overlap=overlap, buffer_m=buffer_m, min_roi=min_roi)
        self.conf = conf
        self.detector = detector         # a ready detector (tests); otherwise YOLO from ``weights``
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
            state = scan.state if self.model_state != "error" else "error"
            message = scan.message if self.model_state != "error" else self.model_message
            result = {"survey": key, "label": scan.label, "state": state, "message": message,
                      "tiles_done": len(scan.tiles) - len(scan.todo), "tiles_total": len(scan.tiles),
                      "view_done": bool(scan.tiles) and scan.view_done(view), "classes": list(self.classes),
                      "counts": counts, "counts_in_view": in_view, "boxes": inside[:MAX_BOXES],
                      "truncated": len(inside) > MAX_BOXES, "version": scan.version}
        self._wake.set()
        return result

    # ---- worker thread -----------------------------------------------------------------------------
    def _set(self, scan, state, message):
        with self._lock:
            scan.state, scan.message = state, message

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
                                   "scripts/dashboard_detector.sh (raven's detect environment)") from exc
        self.classes = list(self.detector.classes)
        for scan in self.scans.values():
            self._set(scan, "loading", "reading the road map")
            try:
                scan.open(roadmarks, **self.options)
            except Exception as exc:
                traceback.print_exc()
                message = str(exc) if isinstance(exc, (RuntimeError, ValueError, OSError)) else \
                    f"could not open ({type(exc).__name__}); see the server log"
                self._set(scan, "error", message)
                continue
            self._set(scan, "scanning" if scan.tiles else "done",
                      f"{len(scan.tiles)} areas on the road map at scale {scan.scale:.2f}" if scan.tiles
                      else "no road in the road map")
        return roadmarks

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
        order = [s for s in self.scans.values()]
        turn = 0
        while not self._stop:
            with self._lock:
                active = [s for s in order if s.state == "scanning" and s.todo]
                if not active:
                    pick = None
                else:
                    scan = active[turn % len(active)]
                    turn += 1
                    pick = (scan, scan.next_chunk(CHUNK))
            if pick is None:
                self._wake.wait(1.0)
                self._wake.clear()
                continue
            scan, chunk = pick
            try:
                found = roadmarks.scan(scan.tiler, self.detector, tiles=[scan.tiles[i] for i in chunk],
                                       batch=CHUNK)
            except Exception as exc:
                traceback.print_exc()
                self._set(scan, "error", f"detection failed ({type(exc).__name__}); see the server log")
                continue
            with self._lock:
                scan.todo.difference_update(chunk)
                scan.raw.extend(found)
                kept = roadmarks.suppress(scan.raw)
                transform = scan.tiler.transform
                scan.boxes = []
                for b in kept:
                    left, bottom, right, top = b.world(transform)
                    scan.boxes.append({"cls": b.cls, "score": round(float(b.score), 4), "left": left,
                                       "bottom": bottom, "right": right, "top": top})
                scan.version += 1
                if not scan.todo:
                    scan.state, scan.message = "done", f"all {len(scan.tiles)} areas scanned at scale {scan.scale:.2f}"
