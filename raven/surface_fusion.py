"""Visible surface material inside the design corridor, fused with height against EP/OKD (V4, V5).

Zero-shot public aerial segmentation models (SegFly-Firefly, SegFormer on the Semantic Drone Dataset) label
each orthophoto pixel as one of five materials. Inside the design corridor (EP or OKD present) the material is
crossed with the engine's geometric build state (``layers.classify``) of the cleaned flight surface, so height
confirms the construction layer and contradictions become review cells. Informational only: nothing here
feeds a billed quantity (T2).

    pixi run -e detect python -m raven fuse [--model segfly|segformer|ensemble] [--date 2026-11-05]
"""
from __future__ import annotations

import json
import logging
import struct
import sys
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy import ndimage

from raven.grid import Grid

log = logging.getLogger(__name__)

MATERIALS = ["asphalt", "gravel", "bare_soil", "vegetation", "other"]   # asphalt = any paved surface
PAVED, GRAVEL, SOIL, VEG, OTHER = range(5)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

SEGFLY_CLASSES = ["road", "walkway", "dirt", "gravel", "grass", "vegetation", "tree", "ground_obstacles", "vehicle",
                  "water", "building", "roof", "parking_lot", "constructions", "truck"]
SEGFLY_MAP = {"road": PAVED, "walkway": PAVED, "parking_lot": PAVED, "gravel": GRAVEL, "dirt": SOIL,
              "grass": VEG, "vegetation": VEG, "tree": VEG}
SDD_MAP = {"paved-area": PAVED, "gravel": GRAVEL, "rocks": GRAVEL, "dirt": SOIL,
           "grass": VEG, "vegetation": VEG, "tree": VEG, "bald-tree": VEG}

# ---------------------------------------------------------------------------------------------------------
# fused state codes (uint8). Road = OKD footprint, sides = EP only.
FUSED = {
    0: "outside_corridor",
    10: "asphalt_finished",               # paved, height at OKD within the finished tolerance
    11: "asphalt_partial_package",        # paved, between base top and OKD - finished tol (binder only? L4)
    12: "review_paved_at_base_top",       # paved look but height at the unbound-base top: likely base
    13: "review_paved_below_package",     # paved below the asphalt package: old / temporary road
    20: "base_complete",                  # gravel at the base top
    21: "review_gravel_above_base_top",   # gravel inside the asphalt band
    22: "base_in_progress",               # gravel between EP and base top
    23: "review_gravel_at_finish",        # gravel at finished level
    30: "earthworks_below_subgrade",      # soil/gravel below EP
    31: "subgrade_reached",               # soil at EP
    32: "review_soil_above_subgrade",     # soil inside the pavement structure
    40: "review_vegetation_or_other_on_road",
    50: "side_earthworks_below_subgrade",
    51: "side_subgrade",
    52: "side_topsoil_vegetated",
    53: "side_topsoil_bare",
    54: "side_vegetated_below_topsoil",
    55: "review_paved_outside_road",
    56: "review_gravel_outside_road",
    57: "side_other",
    60: "above_design",
    70: "occluded",
    80: "no_height",
    81: "okd_without_ep",                 # OKD defined but no EP: outside the layer model
}
CODE = {v: k for k, v in FUSED.items()}


def fuse(material, geo, z, base_top, top_tol, occluded, road_names, side_names):
    """Per-element lookup: visible material x geometric state -> FUSED code. Inputs broadcast to one shape.

    material: int 0..4 (MATERIALS); geo: uint8 from layers.classify (road 0..N, sides 100+k, 255 outside);
    z / base_top: heights [m] (base_top = OKD - asphalt package, nan off the road); occluded: bool.
    """
    m = np.asarray(material); g = np.asarray(geo).astype(np.int16); z = np.asarray(z, float)
    out = np.zeros(np.broadcast(m, g, z).shape, np.uint8)
    rn = {n: i for i, n in enumerate(road_names)}
    below, sub, fin, above = rn["below_subgrade"], rn["subgrade_reached"], rn["finished"], rn["above_design"]
    road = g < 100
    side = (g >= 100) & (g != 255)
    with np.errstate(invalid="ignore"):
        at_base = z < base_top + top_tol          # within the base-top band (classify already put it >= top-tol)
    mid = road & (g > sub) & (g < fin)            # unbound base complete .. below finished
    def put(mask, name):
        out[mask & (out == 0)] = CODE[name]
    # road
    put(road & (g == above), "above_design")
    put(road & (m == PAVED) & (g == fin), "asphalt_finished")
    put(road & (m == PAVED) & mid & ~at_base, "asphalt_partial_package")
    put(road & (m == PAVED) & mid & at_base, "review_paved_at_base_top")
    put(road & (m == PAVED) & (g <= sub), "review_paved_below_package")
    put(road & (m == GRAVEL) & mid & at_base, "base_complete")
    put(road & (m == GRAVEL) & mid & ~at_base, "review_gravel_above_base_top")
    put(road & (m == GRAVEL) & (g == sub), "base_in_progress")
    put(road & (m == GRAVEL) & (g == fin), "review_gravel_at_finish")
    put(road & np.isin(m, (GRAVEL, SOIL)) & (g == below), "earthworks_below_subgrade")
    put(road & (m == SOIL) & (g == sub), "subgrade_reached")
    put(road & (m == SOIL) & (g > sub), "review_soil_above_subgrade")
    put(road & np.isin(m, (VEG, OTHER)), "review_vegetation_or_other_on_road")
    # sides: side_names = [below, at_subgrade, topsoil, above]
    s = g - 100
    put(side & (s == 3), "above_design")
    put(side & (m == PAVED), "review_paved_outside_road")
    put(side & np.isin(m, (GRAVEL, SOIL)) & (s == 0), "side_earthworks_below_subgrade")
    put(side & (m == GRAVEL), "review_gravel_outside_road")
    put(side & (m == SOIL) & (s == 1), "side_subgrade")
    put(side & (m == SOIL) & (s == 2), "side_topsoil_bare")
    put(side & (m == VEG) & (s == 2), "side_topsoil_vegetated")
    put(side & (m == VEG) & (s < 2), "side_vegetated_below_topsoil")
    put(side & (m == OTHER), "side_other")
    # occlusion and missing height override the material/height reading
    occ = np.asarray(occluded, bool) & (road | side)
    out[occ] = CODE["occluded"]
    out[(road | side) & ~np.isfinite(z)] = CODE["no_height"]
    return out


def implied_material(material, fused):
    """Material after the height veto: paved-looking cells at the unbound-base top become gravel."""
    m = np.array(material, copy=True)
    m[np.asarray(fused) == CODE["review_paved_at_base_top"]] = GRAVEL
    return m


# ---------------------------------------------------------------------------------------------------------
# models
def _load_safetensors(path):
    import torch
    dt = {"F32": np.float32, "F16": np.float16, "I64": np.int64}
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n)); buf = fh.read()
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        arr = (np.frombuffer(buf[a:b], np.uint16).astype(np.uint32) << 16).view(np.float32) if v["dtype"] == "BF16" \
            else np.frombuffer(buf[a:b], dt[v["dtype"]])
        out[k.removeprefix("module.")] = torch.from_numpy(arr.reshape(v["shape"]).copy())
    return out


def _mapping(classes, table):
    M = np.zeros((len(classes), len(MATERIALS)), np.float32)
    for i, c in enumerate(classes):
        M[i, table.get(c, OTHER)] = 1
    return M


class SegFly:
    """SegFly-Firefly RGB: DINOv3 ViT-B/16 + MLP head, 15 classes (CC BY-NC-SA 4.0)."""
    name = "segfly"

    def __init__(self, root: Path, device):
        import torch.nn as nn
        sys.path.insert(0, str(root / "dinov3"))
        from dinov3.hub.backbones import dinov3_vitb16
        net = nn.Module()
        net.backbone = dinov3_vitb16(pretrained=False)
        net.head = nn.Module()
        net.head.model = nn.Sequential(nn.Conv2d(768, 256, 3, padding=1), nn.ReLU(), nn.Dropout2d(0.1),
                                       nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(), nn.Dropout2d(0.1),
                                       nn.Conv2d(256, 15, 1))
        res = net.load_state_dict(_load_safetensors(root / "SegFly-Firefly/Firefly_RGB/model.safetensors"), strict=False)
        if res.missing_keys:
            raise RuntimeError(f"SegFly weights incomplete: {res.missing_keys[:5]}")
        self.net = net.eval().to(device)
        self.classes = SEGFLY_CLASSES
        self.to_materials = _mapping(self.classes, SEGFLY_MAP)
        self.machine = np.isin(self.classes, ["vehicle", "truck"]).astype(np.float32)   # M8

    def logits(self, x):  # x (B,3,H,W) normalised, H, W multiples of 16
        import torch.nn.functional as F
        B, _, H, W = x.shape
        f = self.net.backbone.get_intermediate_layers(x, n=1)[0]
        f = f[0] if isinstance(f, tuple) else f
        if f.ndim == 3:
            f = f[:, -(H // 16) * (W // 16):, :].permute(0, 2, 1).reshape(B, 768, H // 16, W // 16)
        return F.interpolate(self.net.head.model(f), size=(H, W), mode="bilinear", align_corners=False)


class SegFormerSDD:
    """SegFormer-B5 trained on the Semantic Drone Dataset labels, 24 classes (licence unstated)."""
    name = "segformer"

    def __init__(self, root: Path, device):
        from transformers import SegformerForSemanticSegmentation
        # from_pretrained maps the 2021 checkpoint keys onto the current module names; .bin is read weights_only
        net, info = SegformerForSemanticSegmentation.from_pretrained(root / "segformer-sdd", local_files_only=True,
                                                                     output_loading_info=True)
        if info["missing_keys"] or info["mismatched_keys"]:
            raise RuntimeError(f"SegFormer weights incomplete: {list(info['missing_keys'])[:5]}")
        cfg = net.config
        self.net = net.eval().to(device)
        self.classes = [cfg.id2label[i] for i in range(len(cfg.id2label))]
        self.to_materials = _mapping(self.classes, SDD_MAP)
        self.machine = np.isin(self.classes, ["car"]).astype(np.float32)   # M8

    def logits(self, x):
        import torch.nn.functional as F
        return F.interpolate(self.net(pixel_values=x).logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


MODELS = {"segfly": SegFly, "segformer": SegFormerSDD}


def model_dir(cfg) -> Path:
    """surface_fusion.model_dir, relative to the repo root unless absolute (scripts/fetch_models.sh fills it)."""
    p = Path(cfg["surface_fusion"]["model_dir"])
    return p if p.is_absolute() else cfg.root / p


def pick_device():
    """CUDA, then Apple MPS, then CPU (CPU works but a full corridor run takes hours instead of minutes)."""
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    log.warning("no GPU found: surface fusion runs on CPU and will be slow")
    return torch.device("cpu")


def load_models(names, root, device):
    names = ["segfly", "segformer"] if names == "ensemble" else [names] if isinstance(names, str) else list(names)
    return [MODELS[n](Path(root), device) for n in names]


def predict(models, rgb, device, win=640, overlap=160, batch=8, machine=False):
    """Sliding-window softmax over (H, W, 3) uint8 -> (5, H, W) material probabilities (mean over models), as a
    tensor on ``device``. With machine=True also return the (H, W) probability of a vehicle/truck class (M8)."""
    import torch
    import torch.nn.functional as F
    H, W, _ = rgb.shape
    x = torch.from_numpy(rgb).to(device).permute(2, 0, 1).float().div_(255)
    x = ((x - torch.tensor(MEAN, device=device)[:, None, None]) / torch.tensor(STD, device=device)[:, None, None])[None]
    ph, pw = max(win, H), max(win, W)
    if (ph, pw) != (H, W):
        x = F.pad(x, (0, pw - W, 0, ph - H), mode="reflect" if (pw - W < W and ph - H < H) else "constant")
    step = win - overlap
    ys = sorted(set(range(0, ph - win + 1, step)) | {ph - win})
    xs = sorted(set(range(0, pw - win + 1, step)) | {pw - win})
    pos = [(y, c) for y in ys for c in xs]
    mats = torch.zeros(len(MATERIALS), ph, pw, device=device)
    macc = torch.zeros(ph, pw, device=device) if machine else None
    wsum = torch.zeros(1, ph, pw, device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for k in range(0, len(pos), batch):
            chunk = pos[k:k + batch]
            crops = torch.cat([x[:, :, y:y + win, c:c + win] for y, c in chunk])
            for mdl in models:
                p = mdl.logits(crops).float().softmax(1)
                pm = torch.einsum("bkhw,km->bmhw", p, torch.from_numpy(mdl.to_materials).to(device))
                pv = torch.einsum("bkhw,k->bhw", p, torch.from_numpy(mdl.machine).to(device)) if machine else pm[:, 0]
                for (y, c), pi, pq in zip(chunk, pm, pv):
                    mats[:, y:y + win, c:c + win] += pi
                    if machine:
                        macc[y:y + win, c:c + win] += pq
            for y, c in chunk:
                wsum[:, y:y + win, c:c + win] += 1
    mats = (mats / (wsum * len(models)))[:, :H, :W]
    if machine:
        return mats, (macc / (wsum[0] * len(models)))[:H, :W]
    return mats


def read_rgb(path, bounds, gsd):
    """Orthophoto window resampled (area average) to gsd; returns (H, W, 3) uint8 and validity (alpha > 0)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    with rasterio.open(path) as s:
        w = from_bounds(*bounds, transform=s.transform)
        shape = (int(round((bounds[3] - bounds[1]) / gsd)), int(round((bounds[2] - bounds[0]) / gsd)))
        a = s.read(window=w, out_shape=(s.count, *shape), resampling=Resampling.average, boundless=True, fill_value=0)
    valid = a[3] > 0 if a.shape[0] >= 4 else a[:3].any(0)
    return np.ascontiguousarray(a[:3].transpose(1, 2, 0)), valid


def orthophoto(cfg, date):
    rel = cfg["surface_fusion"]["orthophotos"][date]
    p = cfg.raw_dir / rel
    return p if p.exists() else next(p.parent.glob(p.name))


# ---------------------------------------------------------------------------------------------------------
# corridor run
def heights(cfg, grid, date, model_layers):
    """Cleaned flight surface, geometric state and occlusion on the common grid."""
    from raven.engine.layers import classify
    from raven.engine.surface import clean_surface
    from raven.ingest import pointcloud as pc_io
    S = clean_surface(pc_io.load_flight(cfg, grid, date), grid, cfg)
    return S, classify(S.z, model_layers), S.rough.copy()   # rough already includes tall objects (M1)


def material_corridor(cfg, grid, corridor, date, models, device):
    """Model inference over 0.5 m-aligned blocks touching the corridor -> (5, H, W) uint8 percent fractions on
    the common grid, coverage percent, machine (vehicle/truck) percent, and a 0.25 m paved mask
    (0/1, 255 outside the corridor)."""
    sf = cfg["surface_fusion"]
    gsd, ctx = float(sf["gsd_m"]), float(sf["context_m"])
    k = grid.cells(float(sf["block_m"]))
    sub = int(round(grid.res / gsd)); sub4 = int(round(0.25 / gsd))
    pad = int(round(ctx / gsd))
    ortho = orthophoto(cfg, date)
    H, W = grid.shape
    frac = np.full((len(MATERIALS), H, W), 255, np.uint8)
    cover = np.zeros((H, W), np.uint8)
    mach = np.full((H, W), 255, np.uint8)
    paved25 = np.full((2 * H, 2 * W), 255, np.uint8)
    blocks = [(r, c) for r in range(0, H, k) for c in range(0, W, k) if corridor[r:r + k, c:c + k].any()]
    t0 = time.time()
    for i, (r, c) in enumerate(blocks):
        h, w = min(k, H - r), min(k, W - c)
        x0, y1 = grid.xmin + c * grid.res, grid.ymax - r * grid.res
        b = (x0 - ctx, y1 - h * grid.res - ctx, x0 + w * grid.res + ctx, y1 + ctx)
        rgb, valid = read_rgb(ortho, b, gsd)
        import torch
        p, q = predict(models, rgb, device, sf["window_px"], sf["overlap_px"], sf["batch"], machine=True)
        p = p[:, pad:pad + h * sub, pad:pad + w * sub]; q = q[pad:pad + h * sub, pad:pad + w * sub]
        v = torch.from_numpy(valid[pad:pad + h * sub, pad:pad + w * sub]).to(device).float()
        pool = lambda t, s: torch.nn.functional.avg_pool2d(t[None], s)[0]
        num = pool(p * v, sub); cov = pool(v[None], sub)[0]
        f = (num / cov.clamp_min(1e-6)).mul(100).round().byte().cpu().numpy()
        cm = corridor[r:r + h, c:c + w]
        frac[:, r:r + h, c:c + w][:, cm] = f[:, cm]
        cover[r:r + h, c:c + w][cm] = (cov * 100).round().byte().cpu().numpy()[cm]
        mq = (pool((q * v)[None], sub)[0] / cov.clamp_min(1e-6)).mul(100).round().byte().cpu().numpy()
        mach[r:r + h, c:c + w][cm] = mq[cm]
        n4 = pool(p * v, sub4).argmax(0).cpu().numpy() == PAVED
        ok4 = (pool(v[None], sub4)[0] > 0.5).cpu().numpy()
        cm4 = np.repeat(np.repeat(cm, 2, 0), 2, 1)
        tile = np.where(ok4, n4.astype(np.uint8), 255)
        paved25[2 * r:2 * (r + h), 2 * c:2 * (c + w)][cm4] = tile[cm4]
        if i % 10 == 0 or i == len(blocks) - 1:
            log.info("block %d/%d (%.0fs)", i + 1, len(blocks), time.time() - t0)
    return frac, cover, mach, paved25


def run(cfg, model_name=None, date=None, out_dir=None) -> Path:
    import torch
    from raven.engine import flags
    from raven.engine.layers import build_model, road_state_names, SIDE_STATES
    from raven.ingest import design as design_io
    sf = cfg["surface_fusion"]
    model_name = model_name or sf["model"]
    date = date or cfg.dates[-1]
    grid = Grid.from_config(cfg)
    out = Path(out_dir) if out_dir else cfg.outputs_dir / "surface_fusion" / f"run_{datetime.now():%Y%m%d-%H%M%S}_{model_name}_{date}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lm = build_model(design_io.load_design(cfg, grid), cfg)
    S, geo, occluded = heights(cfg, grid, date, lm)
    latest = S if date == cfg.dates[-1] else heights(cfg, grid, cfg.dates[-1], lm)[0]
    bridge = flags.bridge_mask(lm, grid, cfg, latest=latest)
    corridor = (np.isfinite(lm.ep) | np.isfinite(lm.okd)) & ~bridge
    device = pick_device()
    models = load_models(model_name, model_dir(cfg), device)
    frac, cover, mach, paved25 = material_corridor(cfg, grid, corridor, date, models, device)
    log.info("material done (%.0fs)", time.time() - t0)

    seen = corridor & (cover >= 50)
    material = np.where(seen, frac.argmax(0), 255).astype(np.uint8)
    base_top = lm.bands[0].bottom                       # OKD - asphalt package (L1), nan off the road
    fused = fuse(material, geo, S.z, base_top, lm.top_tol, occluded, road_state_names(lm), SIDE_STATES)
    fused[seen & ~np.isfinite(S.z)] = CODE["no_height"]   # classify leaves these outside; keep them counted
    fused[seen & (fused == 0)] = CODE["okd_without_ep"]
    fused[~seen] = 0
    ca = grid.cell_area

    grid.write(out / "material_0p5m.tif", np.concatenate([frac, cover[None]]), nodata=255,
               bands="asphalt,gravel,bare_soil,vegetation,other,coverage (percent)", model=model_name, date=date)
    grid.write(out / "machine_0p5m.tif", mach, nodata=255, band="vehicle+truck probability (percent)", model=model_name, date=date)
    grid.write(out / "fused_state_0p5m.tif", fused, nodata=0, legend=json.dumps(FUSED))
    g25 = Grid(grid.xmin, grid.ymax, 0.25, grid.width * 2, grid.height * 2, grid.crs)
    g25.write(out / "pavement_25cm.tif", paved25, nodata=255, model=model_name, date=date)

    areas = {FUSED[c]: round(float((fused == c).sum() * ca), 1) for c in np.unique(fused) if c}
    names = road_state_names(lm)
    geo_names = {i: n for i, n in enumerate(names)} | {100 + i: n for i, n in enumerate(SIDE_STATES)}
    cross = {}
    for m in range(len(MATERIALS)):
        row = {}
        for gcode, gname in geo_names.items():
            a = float((seen & (material == m) & (geo == gcode) & ~occluded).sum() * ca)
            if a:
                row[gname] = round(a, 1)
        cross[MATERIALS[m]] = row
    road_seen = seen & lm.road & np.isfinite(S.z) & ~occluded
    geo_fin = road_seen & (geo == names.index("finished"))
    paved = road_seen & (material == PAVED)
    agree = dict(road_seen_m2=round(float(road_seen.sum() * ca)),
                 finished_and_paved_m2=round(float((geo_fin & paved).sum() * ca)),
                 finished_not_paved_m2=round(float((geo_fin & ~paved).sum() * ca)),
                 paved_not_finished_m2=round(float((paved & ~geo_fin).sum() * ca)))
    # finished-asphalt sensitivity to the allowable shortfall below OKD (L4)
    dokd = S.z - lm.okd
    sens = {f"{int(t*100)}cm": round(float((paved & (dokd >= -t) & (dokd <= lm.above_margin)).sum() * ca))
            for t in cfg["uncertainty"]["finished_tolerances_m"]}
    review = np.isin(fused, [c for c, n in FUSED.items() if n.startswith("review_")])
    zprops = lambda comp: dict(states={FUSED[c]: round(float((comp & (fused == c)).sum() * ca), 1)
                                       for c in np.unique(fused[comp])})
    zones = flags.zones(review, grid, float(sf["review_min_zone_m2"]), zprops)
    (out / "review_zones.geojson").write_text(json.dumps(zones))
    report = dict(model=model_name, date=date, gsd_m=sf["gsd_m"], corridor_m2=round(float(corridor.sum() * ca)),
                  seen_m2=round(float(seen.sum() * ca)), bridge_excluded_m2=round(float((bridge & (np.isfinite(lm.ep) | np.isfinite(lm.okd))).sum() * ca)),
                  fused_areas_m2=dict(sorted(areas.items(), key=lambda kv: -kv[1])),
                  material_m2={MATERIALS[m]: round(float((material == m).sum() * ca)) for m in range(5)},
                  material_vs_geometric_state_m2=cross, finished_agreement=agree,
                  paved_within_shortfall_m2=sens, review_zones=len(zones["features"]),
                  assumptions=["V4", "V5", "L1", "L4", "M1"], seconds=round(time.time() - t0, 1))
    (out / "fused.json").write_text(json.dumps(report, indent=1))
    _quicklook(out, fused, corridor)
    latest_link = out.parent / f"latest_{date}"
    tmp = latest_link.with_name(f".tmp-{uuid4().hex}")
    tmp.symlink_to(out.resolve(), target_is_directory=True); tmp.replace(latest_link)
    log.info("surface fusion -> %s (%.0fs)", out, time.time() - t0)
    return out


def machine_mask(cfg, grid, date, run=None):
    """Cells covered by a vehicle/truck in the dated orthophoto (M8), grown by the configured margin; None when
    the date has no fusion run or the option is disabled. Applied as an extra mask in clean_surface."""
    m = cfg["masks"].get("semantic_machines") or {}
    if run is None and not m.get("enabled", False):
        return None
    run = Path(run) if run is not None else cfg.outputs_dir / "surface_fusion" / f"latest_{date}"
    if not (run / "machine_0p5m.tif").exists():
        return None
    p = grid.read(run / "machine_0p5m.tif")
    mask = (p != 255) & (p >= 100 * float(m.get("min_probability", 0.3)))
    k = grid.cells(float(m.get("grow_m", 0.5)))
    return ndimage.binary_dilation(mask, iterations=k) if k and mask.any() else mask


def paved_mask(cfg, grid, date, run=None):
    """Cells visibly paved in the dated orthophoto (V6): paved share >= layers.visible_pavement.min_fraction of an
    observed 0.5 m cell. None when the date has no fusion run (e.g. no orthophoto) or the gate is disabled."""
    v = cfg["layers"].get("visible_pavement") or {}
    if run is None and not v.get("enabled", False):
        return None
    run = Path(run) if run is not None else cfg.outputs_dir / "surface_fusion" / f"latest_{date}"
    if not (run / "material_0p5m.tif").exists():
        return None
    a = grid.read(run / "material_0p5m.tif")
    seen = (a[5] != 255) & (a[5] >= 50) & (a[0] != 255)
    return seen & (a[PAVED] >= 100 * float(v.get("min_fraction", 0.5)))


PALETTE = {10: (30, 110, 255), 11: (110, 70, 160), 12: (255, 0, 0), 13: (255, 120, 0), 20: (200, 200, 200),
           21: (255, 60, 160), 22: (160, 160, 120), 23: (255, 0, 255), 30: (120, 70, 30), 31: (180, 120, 60),
           32: (255, 200, 0), 40: (255, 255, 0), 50: (120, 70, 30), 51: (180, 120, 60), 52: (40, 160, 40),
           53: (150, 200, 100), 54: (90, 120, 60), 55: (150, 150, 150), 56: (255, 180, 120), 57: (90, 90, 140),
           60: (0, 200, 255), 70: (0, 0, 120), 80: (255, 255, 255), 81: (128, 128, 128)}


def _quicklook(out, fused, corridor):
    from PIL import Image
    r, c = np.nonzero(corridor)
    f = fused[r.min():r.max() + 1, c.min():c.max() + 1]
    rgb = np.full(f.shape + (3,), 245, np.uint8)
    for code, col in PALETTE.items():
        rgb[f == code] = col
    im = Image.fromarray(rgb)
    im.thumbnail((3000, 3000), Image.NEAREST)
    im.save(out / "fused_quicklook.png")
    (out / "fused_legend.json").write_text(json.dumps({FUSED[k]: v for k, v in PALETTE.items()}, indent=1))
