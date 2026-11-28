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


def slope_of(z: np.ndarray, res: float) -> np.ndarray:
    zf = np.where(np.isfinite(z), z, np.nanmedian(z))
    gy, gx = np.gradient(zf, res)
    return np.hypot(gx, gy)


def clean_surface(flight: dict, grid: Grid, cfg) -> Surface:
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
    rough |= np.isfinite(z) & (z - ground > m["tall_object_min_height_m"])
    bad = ~np.isfinite(z) | rough
    dist, idx = ndimage.distance_transform_edt(bad, return_distances=True, return_indices=True)
    zc = z[tuple(idx)]
    zc[dist * grid.res > m["fill_max_distance_m"]] = np.nan
    filled = bad & np.isfinite(zc)
    return Surface(zc.astype(np.float32), z, rough, filled, roughness.astype(np.float32), slope.astype(np.float32))
