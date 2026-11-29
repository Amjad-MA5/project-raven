"""SegFly + 3D: the raven surface-fusion engine (branch ``danny``) as a dashboard road model.

For every chip the dashboard asks for:

1. SegFly-Firefly (DINOv3 ViT-B/16 + MLP head) labels the orthophoto at about 2.5 cm/px as asphalt, gravel,
   bare soil, vegetation or other (``raven.surface_fusion.predict``). Its vehicle and truck classes become
   occlusions, which the analyzer removes from the road.
2. The cleaned flight surface of the raster's survey date (``raven.surface_fusion.heights``: point-cloud grid,
   ``clean_surface``, ``layers.classify``) and the EP/OKD layer model are sampled at every chip pixel from
   raven's common 0.5 m grid.
3. ``raven.surface_fusion.fuse`` crosses material and height into a build state per pixel (asphalt finished,
   partial package, base complete, subgrade reached, review cases, ...), exactly as ``raven fuse`` does.

Road = visibly paved pixels. On the planned pavement (OKD footprint) a paved pixel is road only where its height
lies inside the asphalt layer (finished or partial package); paved-looking pixels at the unbound-base top, below
the asphalt package or above design are vetoed (raven ASSUMPTIONS V5, V7). Outside the design corridor (and on
the bridge) there is no height reference, so paved pixels stay road, unverified. The build state is returned as
the extra layer ``state`` for the page's build-state view.

Needs a raven checkout (``config/raven.yaml``, cached grids from ``raven ingest`` in ``data/derived/``, and the
SegFly-Firefly / DINOv3 clones under ``surface_fusion.model_dir``) and raven's ``detect`` environment (PyTorch).
``scripts/dashboard_segfly3d.sh`` starts the dashboard that way. Informational only, like every other model here
(raven ASSUMPTIONS V4, V5, T2).
"""
from __future__ import annotations

import os
import re
import sys
import threading
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import grid
from .detector import RoadSegmentation

DISPLAY_NAME = "SegFly + 3D (raven engine)"
VETO_STATES = ("review_paved_at_base_top", "review_paved_below_package", "above_design")
MIN_ROAD_M2 = 2.0                      # paved specks smaller than this are not road instances
MAX_SIDE = 4096                        # largest SegFly input per chip; coarse levels are read coarser than 2.5 cm


def _import_raven(root: Path):
    if not (root / "raven" / "surface_fusion.py").is_file():
        raise RuntimeError(f"SegFly + 3D needs the raven checkout (branch danny) with raven/surface_fusion.py; "
                           f"not found under {root}: start the dashboard with --raven /path/to/project-raven")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from raven import surface_fusion
    return surface_fusion


def survey_date(name: str, dates) -> str | None:
    """The flight date of a raster from its file name (ISO date or the K158 ``_YYMMDD_Bestand`` form)."""
    iso = re.search(r"(\d{4}-\d{2}-\d{2})", name)
    k158 = re.search(r"_(\d{2})(\d{2})(\d{2})_Bestand", name, re.IGNORECASE)
    found = iso.group(1) if iso else f"20{k158.group(1)}-{k158.group(2)}-{k158.group(3)}" if k158 else None
    return found if found in set(dates) else None


def _epsg(crs) -> str | None:
    match = re.search(r"(\d{4,5})\D*$", str(crs or ""))
    return match.group(1) if match else None


def read_window(source, window, side: int) -> tuple[np.ndarray, np.ndarray]:
    """``(rgb, valid)`` of a raster-pixel window resampled to ``side`` x ``side``; outside the raster is black."""
    x0, y0, x1, y1 = window
    scale = (x1 - x0) / side                                   # raster pixels per output pixel
    rgb = np.zeros((side, side, 3), dtype=np.uint8)
    valid = np.zeros((side, side), dtype=bool)
    cx0, cy0 = max(x0, 0), max(y0, 0)
    cx1, cy1 = min(x1, source.width), min(y1, source.height)
    if cx0 >= cx1 or cy0 >= cy1:
        return rgb, valid
    left, top = int(round((cx0 - x0) / scale)), int(round((cy0 - y0) / scale))
    width = max(1, min(side - left, int(round((cx1 - cx0) / scale))))
    height = max(1, min(side - top, int(round((cy1 - cy0) / scale))))
    batch = source.pixel_window(cy0, cx0, cy1 - cy0, cx1 - cx0, out_shape=(height, width))
    bands = batch.array[:3] if batch.count >= 3 else np.repeat(batch.array[:1], 3, axis=0)
    rgb[top:top + height, left:left + width] = np.moveaxis(np.where(batch.mask[None], bands, 0), 0, -1)
    valid[top:top + height, left:left + width] = batch.mask
    return rgb, valid


def chip_cells(transform, window, side: int, cells) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row, column and inside-mask of raven's 0.5 m grid cell under every chip pixel centre.

    ``transform``: the raster's affine as ``(a, b, c, d, e, f)``; ``cells``: ``(xmin, ymax, res, height, width)``.
    """
    a, b, c, d, e, f = [float(v) for v in transform[:6]]
    x0, y0, x1, _ = window
    step = (x1 - x0) / side
    u = x0 + (np.arange(side) + 0.5) * step
    v = y0 + (np.arange(side) + 0.5) * step
    X, Y = np.meshgrid(u, v)
    E, N = a * X + b * Y + c, d * X + e * Y + f
    xmin, ymax, res, height, width = cells
    col = np.floor((E - xmin) / res).astype(np.int64)
    row = np.floor((ymax - N) / res).astype(np.int64)
    ok = (col >= 0) & (col < width) & (row >= 0) & (row < height)
    return np.clip(row, 0, height - 1), np.clip(col, 0, width - 1), ok


def road_confidence(paved_prob: np.ndarray, material: np.ndarray, fused: np.ndarray, on_pavement: np.ndarray,
                    veto_codes, paved_class: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``(confidence 0..100, vetoed)``: paved pixels, minus those on the planned pavement whose height says no."""
    paved = material == paved_class
    confidence = np.where(paved, np.clip(np.round(paved_prob * 100), 0, 100), 0).astype(np.uint8)
    vetoed = paved & on_pavement & np.isin(fused, list(veto_codes))
    confidence[vetoed] = 0
    return confidence, vetoed


def road_instances(road: np.ndarray, min_pixels: int) -> np.ndarray:
    """Connected road areas as instance labels 1..255 (largest first); specks under ``min_pixels`` are dropped."""
    labels, count = ndimage.label(road, structure=np.ones((3, 3), bool))
    out = np.zeros(road.shape, np.uint8)
    if not count:
        return out
    sizes = np.bincount(labels.ravel())[1:]
    order = [i for i in np.argsort(-sizes) if sizes[i] >= min_pixels][:255]
    lookup = np.zeros(count + 1, np.uint8)
    lookup[np.asarray(order, dtype=np.int64) + 1] = np.arange(1, len(order) + 1, dtype=np.uint8)
    return lookup[labels]


class SegFly3DRoad:
    """Dashboard road model: SegFly material x flight height vs EP/OKD (raven surface fusion)."""

    def __init__(self, raven_root=None, *, config=None, date: str | None = None, model: str | None = None,
                 device: str | None = None, max_side: int = MAX_SIDE, source=None):
        self.raven_root = raven_root or os.environ.get("RAVEN_ROOT")
        self.source = source                                 # given: the flight heights load with the model
        self.config, self.date, self.model_name = config, date, model
        self.device, self.max_side = device, int(max_side)
        self.display_name = DISPLAY_NAME
        self._lock = threading.Lock()
        self._stats: dict = {}                               # (level, chip id) -> per-chip areas in m2
        self._loaded = False
        self.layers = {}
        if self.raven_root:                                  # the legend only needs raven's tables, not torch
            try:
                self._legend(_import_raven(Path(self.raven_root).expanduser().resolve()))
            except Exception:                                # load() reports the problem when the model is chosen
                pass

    def _legend(self, sf):
        classes = {str(code): {"name": name, "colour": "#%02x%02x%02x" % sf.PALETTE[code]}
                   for code, name in sf.FUSED.items() if code in sf.PALETTE}
        self.layers = {"state": {"title": "Build state (SegFly + 3D)", "classes": classes}}

    # ---- loading -------------------------------------------------------------------------------------
    def load(self) -> str:
        if not self.raven_root:
            raise RuntimeError("SegFly + 3D needs the raven checkout: start the dashboard with "
                               "--raven /path/to/project-raven (or scripts/dashboard_segfly3d.sh)")
        root = Path(self.raven_root).expanduser().resolve()
        sf = _import_raven(root)
        try:
            import torch
            import torch.nn.functional  # noqa: F401
            from raven.config import load_config
            from raven.engine import flags
            from raven.engine.layers import SIDE_STATES, build_model, road_state_names
            from raven.grid import Grid
            from raven.ingest import design as design_io
        except ImportError as exc:
            raise RuntimeError(f"SegFly + 3D needs raven's detect environment ({exc.name} is missing): "
                               f"start with scripts/dashboard_segfly3d.sh") from exc
        self._legend(sf)
        cfg = load_config(Path(self.config).expanduser() if self.config else root / "config" / "raven.yaml")
        if self.date and self.date not in cfg.dates:
            raise RuntimeError(f"--raven-date {self.date} is not a raven flight ({', '.join(cfg.dates)})")
        cells = Grid.from_config(cfg)
        options = cfg["surface_fusion"]
        name = self.model_name or options["model"]
        try:
            model = build_model(design_io.load_design(cfg, cells), cfg)
        except OSError as exc:
            raise RuntimeError("raven has no cached design grids: run `pixi run python -m raven ingest` in the "
                               "raven checkout first") from exc
        self._raven = dict(sf=sf, cfg=cfg, cells=cells, model=model, flags=flags, road_names=road_state_names(model),
                           side_names=SIDE_STATES)
        self._heights = {}                                   # date -> sampled arrays (filled on first chip)
        device = torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        try:
            self._models = sf.load_models(name, Path(options["model_dir"]), device)
        except (OSError, ImportError) as exc:
            raise RuntimeError(f"could not load {name} from {options['model_dir']} (surface_fusion.model_dir): "
                               f"{type(exc).__name__}; see the server log") from exc
        self._torch, self._device, self._options, self._name = torch, device, options, name
        self.gsd = float(options["gsd_m"])
        if self.source is not None:
            self._heights_for(self._date_of(self.source))
        self._loaded = True
        gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU (slow)"
        return f"SegFly + 3D ({name}) on {gpu} · heights from raven {', '.join(cfg.dates)}"

    def _heights_for(self, date: str) -> dict:
        """raven's cleaned surface, geometric state and corridor of one flight on the common grid (cached)."""
        if date in self._heights:
            return self._heights[date]
        r = self._raven
        sf, cfg, cells, model = r["sf"], r["cfg"], r["cells"], r["model"]
        try:
            surface, geo, occluded = sf.heights(cfg, cells, date, model)
            latest = surface if date == cfg.dates[-1] else sf.heights(cfg, cells, cfg.dates[-1], model)[0]
        except OSError as exc:
            raise RuntimeError(f"raven has no cached flight grids for {date}: run `pixi run python -m raven ingest` "
                               f"in the raven checkout first") from exc
        bridge = r["flags"].bridge_mask(model, cells, cfg, latest=latest)
        self._heights[date] = dict(
            z=surface.z.astype(np.float32), geo=geo.astype(np.uint8), occluded=occluded.astype(bool),
            corridor=(np.isfinite(model.ep) | np.isfinite(model.okd)) & ~bridge,
            pavement=np.asarray(model.road, bool) & ~bridge,
            okd=model.okd.astype(np.float32), base_top=model.bands[0].bottom.astype(np.float32))
        return self._heights[date]

    def _date_of(self, source) -> str:
        cfg = self._raven["cfg"]
        date = self.date or survey_date(Path(str(source.path)).name, cfg.dates)
        if date is None:
            raise RuntimeError(f"cannot tell the flight date of {Path(str(source.path)).name}: start with "
                               f"--raven-date (one of {', '.join(cfg.dates)})")
        return date

    # ---- the road model ------------------------------------------------------------------------------
    def segment(self, rgb, floor):
        raise RuntimeError("SegFly + 3D needs the chip's position: it runs through Analyzer (segment_window)")

    def segment_window(self, source, chip, rgb: np.ndarray, valid: np.ndarray, floor: float) -> RoadSegmentation:
        if not self._loaded:
            raise RuntimeError("SegFly + 3D is not loaded")
        r, torch = self._raven, self._torch
        sf, cells = r["sf"], r["cells"]
        crs = (source.info or {}).get("crs")
        if _epsg(crs) and _epsg(r["cfg"]["crs"]) and _epsg(crs) != _epsg(r["cfg"]["crs"]):
            raise RuntimeError(f"the raster is in {crs}, raven's grid in {r['cfg']['crs']}")
        heights = self._heights_for(self._date_of(source))
        side = rgb.shape[0]
        x0, _, x1, _ = chip.window
        resolution = abs(float(source.info["resolution"][0]))
        big = int(min(self.max_side, max(side, round((x1 - x0) * resolution / self.gsd))))
        image, image_valid = (rgb, valid) if big == side else read_window(source, chip.window, big)
        o = self._options
        probs, machine = sf.predict(self._models, image, self._device, int(o["window_px"]), int(o["overlap_px"]),
                                    int(o["batch"]), machine=True)
        if big != side:
            F = torch.nn.functional
            probs = F.interpolate(probs[None], size=(side, side), mode="area")[0]
            machine = F.interpolate(machine[None, None], size=(side, side), mode="area")[0, 0]
        probs, machine = probs.float().cpu().numpy(), machine.float().cpu().numpy()
        material = probs.argmax(0).astype(np.uint8)
        material[~valid] = 255

        rows, cols, inside = chip_cells(source.info["transform"], chip.window, side,
                                        (cells.xmin, cells.ymax, cells.res, cells.height, cells.width))
        def take(name, fill):
            return np.where(inside, heights[name][rows, cols], fill)
        z, okd, base_top = take("z", np.nan), take("okd", np.nan), take("base_top", np.nan)
        geo, occluded = take("geo", 255).astype(np.uint8), take("occluded", False)
        corridor, pavement = take("corridor", False) & valid, take("pavement", False)
        model = r["model"]
        with np.errstate(invalid="ignore"):
            fused = sf.fuse(material, geo, z, base_top, model.top_tol, occluded, r["road_names"], r["side_names"])
        fused[corridor & ~np.isfinite(z)] = sf.CODE["no_height"]          # as in raven fuse
        fused[corridor & (fused == 0)] = sf.CODE["okd_without_ep"]
        fused[~corridor] = 0

        veto = [sf.CODE[name] for name in VETO_STATES]
        confidence, vetoed = road_confidence(probs[sf.PAVED], material, fused, pavement & corridor, veto, sf.PAVED)
        confidence[~valid] = 0
        vehicles = (machine >= 0.5) & valid
        pixel_m = (x1 - x0) * resolution / side
        instances = road_instances((confidence >= floor * 100) & ~vehicles, int(np.ceil(MIN_ROAD_M2 / pixel_m ** 2)))
        confidence[instances == 0] = 0
        self._record(chip, confidence, vetoed, fused, pavement & corridor, vehicles, valid, pixel_m ** 2, sf.FUSED)
        return RoadSegmentation(confidence, instances, vehicles, {"state": fused})

    # ---- running totals for the banner ---------------------------------------------------------------
    def _record(self, chip, confidence, vetoed, fused, on_pavement, vehicles, valid, pixel_m2, names):
        core = slice(grid.MARGIN, grid.MARGIN + grid.CORE)
        if confidence.shape[0] != grid.CHIP:
            core = slice(None)
        road = (confidence[core, core] > 0) & ~vehicles[core, core]
        checked = on_pavement[core, core]
        codes, counts = np.unique(fused[core, core][valid[core, core]], return_counts=True)
        entry = {"road_checked_m2": float((road & checked).sum() * pixel_m2),
                 "road_unchecked_m2": float((road & ~checked).sum() * pixel_m2),
                 "vetoed_m2": float(vetoed[core, core].sum() * pixel_m2),
                 "states_m2": {names[int(c)]: float(n * pixel_m2) for c, n in zip(codes, counts) if c}}
        with self._lock:
            self._stats[(chip.level, chip.id)] = entry

    def summary(self, level: int | None) -> dict | None:
        """Areas over the chips of one detail level analyzed so far (m2), or None before the first."""
        with self._lock:
            entries = [v for (lv, _), v in self._stats.items() if lv == level]
        if not entries:
            return None
        states: dict = {}
        for entry in entries:
            for name, area in entry["states_m2"].items():
                states[name] = states.get(name, 0.0) + area
        total = lambda key: round(sum(e[key] for e in entries))
        return {"level": level, "chips": len(entries), "road_checked_m2": total("road_checked_m2"),
                "road_unchecked_m2": total("road_unchecked_m2"), "vetoed_m2": total("vetoed_m2"),
                "states_m2": {k: round(v) for k, v in sorted(states.items(), key=lambda kv: -kv[1])}}
