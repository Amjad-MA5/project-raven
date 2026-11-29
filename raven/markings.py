"""White road markings on the dated orthophoto inside the road (OKD) footprint (V8).

Classical detection, no training: thin bright low-saturation structures that stand out of the local road surface
(white top-hat on min(R, G, B)), kept only as elongated components of lane-line size. Yellow (temporary site)
markings are excluded on purpose: only white markings are taken as evidence that the top asphalt course is laid.

Output: ``outputs/surface_fusion/latest_<date>/markings_25cm.tif``: percent of each 0.25 m cell covered by white
marking pixels (255 outside the road footprint). ``raven.road_area`` reads it per 10 m piece.

    pixi run python -m raven markings --date 2026-11-05
"""
from __future__ import annotations

import logging
import time

import numpy as np
from scipy import ndimage

from raven.grid import Grid

log = logging.getLogger(__name__)


def detect_white_lines(rgb, valid, gsd, *, tophat_m=0.6, min_contrast=40, min_bright=150, max_chroma=45,
                       min_len_m=1.0, max_width_m=0.6, min_area_m2=0.05):
    """Boolean mask of white marking pixels in an (H, W, 3) uint8 image."""
    import cv2
    from skimage.measure import label, regionprops_table
    lo = rgb.min(2).astype(np.int16); hi = rgb.max(2).astype(np.int16)
    k = max(3, int(round(tophat_m / gsd)) | 1)
    tophat = cv2.morphologyEx(lo.astype(np.uint8), cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    cand = valid & (tophat >= min_contrast) & (lo >= min_bright) & ((hi - lo) <= max_chroma)
    lab = label(cand, connectivity=2)
    if lab.max() == 0:
        return cand
    t = regionprops_table(lab, properties=("label", "area", "major_axis_length", "minor_axis_length"))
    area = t["area"] * gsd * gsd
    keep = (area >= min_area_m2) & (t["major_axis_length"] * gsd >= min_len_m) & \
           (t["minor_axis_length"] * gsd <= max_width_m) & (t["major_axis_length"] >= 2.5 * t["minor_axis_length"])
    lut = np.zeros(lab.max() + 1, bool); lut[t["label"][keep]] = True
    return lut[lab]


def run(cfg, date, gsd=0.05, block_m=64.0, context_m=2.0):
    from raven.engine import flags
    from raven.engine.layers import build_model
    from raven.engine.surface import clean_surface
    from raven.ingest import design as design_io
    from raven.ingest import pointcloud as pc_io
    from raven.surface_fusion import orthophoto, read_rgb
    t0 = time.time()
    grid = Grid.from_config(cfg)
    model = build_model(design_io.load_design(cfg, grid), cfg)
    latest = clean_surface(pc_io.load_flight(cfg, grid, cfg.dates[-1]), grid, cfg)
    road = model.road & ~flags.bridge_mask(model, grid, cfg, latest=latest)
    road = ndimage.binary_dilation(road, iterations=1)            # edge lines sit on the footprint boundary
    g25 = Grid(grid.xmin, grid.ymax, 0.25, grid.width * 2, grid.height * 2, grid.crs)
    out = np.full(g25.shape, 255, np.uint8)
    k = grid.cells(block_m); sub = int(round(0.25 / gsd)); per = int(round(grid.res / gsd))
    pad = int(round(context_m / gsd))
    ortho = orthophoto(cfg, date)
    H, W = grid.shape
    blocks = [(r, c) for r in range(0, H, k) for c in range(0, W, k) if road[r:r + k, c:c + k].any()]
    for i, (r, c) in enumerate(blocks):
        h, w = min(k, H - r), min(k, W - c)
        x0, y1 = grid.xmin + c * grid.res, grid.ymax - r * grid.res
        b = (x0 - context_m, y1 - h * grid.res - context_m, x0 + w * grid.res + context_m, y1 + context_m)
        rgb, valid = read_rgb(ortho, b, gsd)
        m = detect_white_lines(rgb, valid, gsd)[pad:pad + h * per, pad:pad + w * per]
        frac = m.reshape(h * per // sub, sub, w * per // sub, sub).mean((1, 3))
        rm = np.repeat(np.repeat(road[r:r + h, c:c + w], 2, 0), 2, 1)
        blk = out[2 * r:2 * (r + h), 2 * c:2 * (c + w)]
        blk[rm] = np.round(frac[rm] * 100).astype(np.uint8)
        if i % 20 == 0 or i == len(blocks) - 1:
            log.info("markings %s block %d/%d (%.0fs)", date, i + 1, len(blocks), time.time() - t0)
    dest = cfg.outputs_dir / "surface_fusion" / f"latest_{date}"
    dest.mkdir(parents=True, exist_ok=True)
    g25.write(dest / "markings_25cm.tif", out, nodata=255, band="white marking cover (percent)", date=date)
    return dest / "markings_25cm.tif"


def markings(cfg, grid25, date, crop):
    """Marking cover percent on the 0.25 m crop, or None without a markings run for the date."""
    p = cfg.outputs_dir / "surface_fusion" / f"latest_{date}" / "markings_25cm.tif"
    return None if not p.exists() else grid25.read(p)[crop]
