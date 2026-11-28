"""Flags that keep non-billable or unplanned material out of the bill and in front of the site manager:
- bridge zones (multi-level structures, D4)
- change OUTSIDE the design area (D3): possible unbilled / unplanned work
- material ABOVE the design finished surface (M2): stockpiles, preload, structures
"""
from __future__ import annotations

import numpy as np
from rasterio.features import shapes
from rasterio.transform import from_origin
from scipy import ndimage
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

from raven.engine.layers import LayerModel
from raven.engine.surface import Surface
from raven.grid import Grid


def _fill_nearest(a: np.ndarray) -> np.ndarray:
    bad = ~np.isfinite(a)
    if not bad.any():
        return a
    idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def bridge_mask(model: LayerModel, grid: Grid, cfg, latest: Surface | None = None) -> np.ndarray:
    """Multi-level structures: steep jumps inside the design surfaces, plus (if given) cells where the latest
    flight sees something far above the road design (a deck over the road below it)."""
    m = cfg["masks"]
    k = grid.cells(3.0) | 1
    out = np.zeros(grid.shape, bool)
    for surf in (model.ep, model.okd):
        f = _fill_nearest(surf.astype(np.float32))   # avoid fake jumps at the design boundary
        jump = ndimage.maximum_filter(f, k) - ndimage.minimum_filter(f, k)
        out |= np.isfinite(surf) & (jump > m["bridge_design_jump_m"])
    if latest is not None:
        deck = model.road & np.isfinite(latest.z_raw) & (latest.z_raw - model.okd > m["bridge_asbuilt_above_m"])
        deck = ndimage.binary_opening(deck, iterations=grid.cells(2.0))   # wide structures only, not posts
        out |= deck
    return ndimage.binary_dilation(out, iterations=grid.cells(m["bridge_buffer_m"])) & model.work_area


def zones(mask: np.ndarray, grid: Grid, min_area_m2: float, props) -> dict:
    """Connected components of mask >= min area -> GeoJSON FeatureCollection; props(component_mask) -> dict."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return {"type": "FeatureCollection", "features": []}
    sizes = ndimage.sum(mask, lab, np.arange(1, n + 1)) * grid.cell_area
    keep = np.nonzero(sizes >= min_area_m2)[0] + 1
    lab = np.where(np.isin(lab, keep), lab, 0).astype(np.int32)
    objs = ndimage.find_objects(lab)
    feats = []
    for k in keep:
        sl = objs[k - 1]
        sub = lab[sl] == k
        r0, c0 = sl[0].start, sl[1].start
        tr = from_origin(grid.xmin + c0 * grid.res, grid.ymax - r0 * grid.res, grid.res, grid.res)
        geom = unary_union([shape(g) for g, v in shapes(sub.astype(np.uint8), mask=sub, transform=tr) if v == 1])
        geom = geom.simplify(grid.res, preserve_topology=True)
        full = np.zeros(grid.shape, bool); full[sl] = sub
        p = dict(id=int(k), area_m2=round(float(sub.sum() * grid.cell_area), 1),
                 centroid_E=round(geom.centroid.x, 1), centroid_N=round(geom.centroid.y, 1))
        p.update(props(full))
        feats.append({"type": "Feature", "properties": p, "geometry": mapping(geom)})
    feats.sort(key=lambda f: -f["properties"]["area_m2"])
    return {"type": "FeatureCollection", "features": feats}


def outside_design(A: Surface, B: Surface, bias: float, model: LayerModel, grid: Grid, cfg) -> tuple[dict, np.ndarray]:
    f = cfg["flags"]["outside_design"]
    near = np.isfinite(model.ep) | np.isfinite(model.okd)
    near = ndimage.binary_dilation(near, iterations=grid.cells(f["buffer_m"]))
    dz = (B.z - bias) - A.z
    m = ~near & np.isfinite(dz) & (np.abs(dz) >= f["min_abs_dz"]) & ~A.rough & ~B.rough
    m = ndimage.binary_opening(m, iterations=1)
    ca = grid.cell_area

    def props(c):
        d = dz[c]
        return dict(fill_m3=round(float(d[d > 0].sum() * ca)), cut_m3=round(float(-d[d < 0].sum() * ca)),
                    max_rise_m=round(float(d.max()), 2), max_drop_m=round(float(d.min()), 2),
                    review="unplanned or unbilled work? (outside design model)")
    return zones(m, grid, f["min_zone_m2"], props), m


def above_design(S: Surface, baseline: Surface, model: LayerModel, bridge: np.ndarray, grid: Grid, cfg):
    """Zones where the surface is above the design finished surface, typed per zone as
    'cut still to do' (original ground, present in the baseline) or 'added material' (stockpile / preload)."""
    from raven.engine.quantities import above_design_split
    f = cfg["flags"]["above_design"]
    excess = S.z - model.finished_top()
    m = model.work_area & ~bridge & np.isfinite(excess) & (excess > f["margin_m"])
    orig, added = above_design_split(S.z, baseline.z, model)
    ca = grid.cell_area

    def props(c):
        o, a = float(np.nansum(orig[c]) * ca), float(np.nansum(added[c]) * ca)
        kind = "added material (stockpile / preload / overfill)" if a > o else "original ground (cut still to do)"
        return dict(type=kind, volume_added_m3=round(a), volume_original_m3=round(o),
                    max_above_m=round(float(excess[c].max()), 2),
                    review="not billable as built work" if a > o else "remaining cut to design")
    return zones(m, grid, f["min_zone_m2"], props), m, np.where(m, excess, np.nan).astype(np.float32)
