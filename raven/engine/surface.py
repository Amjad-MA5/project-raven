"""Clean as-built surface per flight: mask vehicles/vegetation by slope-corrected roughness and fill
them from neighbouring ground (M1) instead of dropping area."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from raven.grid import Grid


@dataclass
class Surface:
    z: np.ndarray          # cleaned surface (nan where no data within fill distance)
    z_raw: np.ndarray      # mean height per cell
    rough: np.ndarray      # bool: masked as vehicle / vegetation
    filled: np.ndarray     # bool: value came from a neighbour
    roughness: np.ndarray  # slope-corrected roughness [m]
    slope: np.ndarray      # |gradient| [m/m]
    tall: np.ndarray | None = None  # tall-object mask before nearest fill


def slope_of(z: np.ndarray, res: float) -> np.ndarray:
    zf = np.where(np.isfinite(z), z, np.nanmedian(z))
    gy, gx = np.gradient(zf, res)
    return np.hypot(gx, gy)


def supported_mound(z, candidates, grid, window, max_grade, roughness_limit):
    """Check for continuous side slopes along eight transects through each candidate cap."""
    r, c = np.nonzero(candidates)
    supported = np.ones(r.size, dtype=bool)
    step = grid.cells(1.0)
    radius = window // 2
    # Include the edge even when the grid resolution does not divide the window.
    offsets = sorted(set(range(step, radius, step)) | {radius})
    for dr, dc in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        previous = z[r, c]
        previous_offset = 0
        for offset in offsets:
            rr, cc = r + dr * offset, c + dc * offset
            inside = (rr >= 0) & (rr < z.shape[0]) & (cc >= 0) & (cc < z.shape[1])
            height = z[np.clip(rr, 0, z.shape[0]-1), np.clip(cc, 0, z.shape[1]-1)]
            distance = (offset - previous_offset) * grid.res * np.hypot(dr, dc)
            supported &= inside & (np.abs(height - previous) <= max_grade * distance + roughness_limit)
            previous, previous_offset = height, offset
    out = np.zeros_like(candidates)
    out[r, c] = supported
    return out


def clean_surface(flight: dict, grid: Grid, cfg, extra_mask: np.ndarray | None = None) -> Surface:
    """extra_mask: optional cells to mask and fill as well, e.g. machines seen in the dated orthophoto (M8)."""
    m = cfg["masks"]
    z = flight["zmean"].astype(np.float32)
    slope = slope_of(z, grid.res)
    roughness = (flight["zmax"] - flight["zmin"]) - slope * grid.res * np.sqrt(2)
    rough = np.isfinite(z) & (roughness >= m["roughness_max"])
    # tall narrow objects (trees, posts, trucks): high above the local ground, narrower than the window.
    # Embankments, preload and stockpiles wider than the window survive the opening and stay in.
    zf = np.where(np.isfinite(z), z, np.nanmin(z))
    k = grid.cells(m["tall_object_max_width_m"]) | 1
    ground = ndimage.grey_opening(zf, size=(k, k))
    tall = np.isfinite(z) & (z - ground > m["tall_object_min_height_m"])
    max_grade = m.get("mound_max_grade")
    if max_grade is not None and k > 1:
        tall &= ~supported_mound(z, tall & ~rough, grid, k, max_grade, m["roughness_max"])
    rough |= tall
    if extra_mask is not None:
        rough |= extra_mask & np.isfinite(z)
    bad = ~np.isfinite(z) | rough
    dist, idx = ndimage.distance_transform_edt(bad, return_distances=True, return_indices=True)
    zc = z[tuple(idx)]
    zc[dist * grid.res > m["fill_max_distance_m"]] = np.nan
    filled = bad & np.isfinite(zc)
    return Surface(zc.astype(np.float32), z, rough, filled, roughness.astype(np.float32), slope.astype(np.float32), tall)
