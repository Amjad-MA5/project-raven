"""Vertical bias between two flights, estimated on hard stable surfaces outside the work area (A3)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from raven.engine.surface import Surface
from raven.grid import Grid


def nmad(a: np.ndarray) -> float:
    a = np.asarray(a)
    return float(1.4826 * np.median(np.abs(a - np.median(a)))) if a.size else float("nan")


def stable_mask(work_area: np.ndarray, grid: Grid, cfg) -> np.ndarray:
    return ~ndimage.binary_dilation(work_area, iterations=grid.cells(cfg["alignment"]["stable_buffer_m"]))


def vertical_bias(A: Surface, B: Surface, stable: np.ndarray, grid: Grid, cfg) -> dict:
    a = cfg["alignment"]
    dz = B.z_raw - A.z_raw
    hard = stable & np.isfinite(dz) & (np.abs(dz) < a["max_abs_dz"])
    for s in (A, B):
        hard &= (s.roughness < a["hard_roughness_max"]) & (s.slope < a["hard_slope_max"]) & ~s.rough
    d = dz[hard]
    # spatial consistency: medians of 200 m blocks
    blk = grid.cells(200.0)
    meds = []
    H, W = grid.shape
    for r in range(0, H, blk):
        for c in range(0, W, blk):
            s = hard[r:r + blk, c:c + blk]
            if s.sum() * grid.cell_area > 500:
                meds.append(float(np.median(dz[r:r + blk, c:c + blk][s])))
    u = cfg["uncertainty"]
    k = grid.cells(u.get("block_size_m", 50.0))
    means = []
    for r in range(0, H, k):
        for c in range(0, W, k):
            sample = hard[r:r+k, c:c+k]
            if sample.sum() >= 0.5 * k * k:
                means.append(float(dz[r:r+k, c:c+k][sample].mean(dtype=np.float64)))
    iqr = float(np.subtract(*np.percentile(meds, [75, 25]))) if len(meds) >= 4 else None
    floor = float(a["residual_sigma_m"])
    block_sigma = nmad(means) if len(means) >= 4 else u.get("block_sigma_fallback_m", 0.035)
    uncertainty = dict(block_size_m=k * grid.res, n_reference_blocks=len(means),
                       block_sigma_m=block_sigma, block_fallback=len(means) < 4,
                       common_sigma_m=max(floor, iqr / 1.349) if iqr is not None else floor,
                       common_floor_m=floor, common_iqr_available=iqr is not None)
    return dict(volume_uncertainty=uncertainty, bias_m=float(np.median(d)) if d.size else 0.0, nmad_m=nmad(d), n_cells=int(d.size),
                area_m2=float(d.size * grid.cell_area), n_blocks=len(meds),
                block_median_spread_m=float(np.ptp(meds)) if meds else None,
                block_median_iqr_m=iqr)
