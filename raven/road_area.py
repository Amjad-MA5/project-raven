"""Road area built per interval from the dated orthophotos, with height as a broad check (V6, V7).

Built at a date = inside the road (OKD) footprint, visibly paved in that date's orthophoto (SegFly mask at 0.25 m,
``raven fuse``) and with the surface inside the asphalt package height (base top - layer tolerance .. OKD + the
above-design margin). A date without an orthophoto (the pre-construction 2025 survey) counts only road already
finished by height (existing road at design level). Newly built = built at the end and not at the start.

At-design vs below-design is decided once per piece of road (the paved cells of a ``piece_m`` square), from
the median height against OKD, instead of per cell: cells on a road that sits at the threshold no longer flip.

Informational and cross-checked against the 0.5 m engine; billed volumes stay with the layer model (T2).
"""
from __future__ import annotations

import numpy as np

from raven.grid import Grid

CLASS = {0: "not_built", 1: "new_at_design", 2: "new_below_design", 3: "built_before", 4: "paved_outside_package",
         255: "outside_road"}


def _up(a, sl):
    return np.repeat(np.repeat(a[sl], 2, 0), 2, 1)


def _pavement(cfg, grid25, date, crop):
    p = cfg.outputs_dir / "surface_fusion" / f"latest_{date}" / "pavement_25cm.tif"
    return None if not p.exists() else grid25.read(p)[crop] == 1


def piece_medians(values, rows, cols, k):
    """Median of values per k x k cell square; returns per-element median of its square."""
    import pandas as pd
    tile = (rows // k).astype(np.int64) * 1_000_000 + cols // k
    med = pd.Series(values).groupby(tile).transform("median").to_numpy()
    return med


def area_classes(road, built_A, built_B, new, outside_pkg, dokd_B, k, tol):
    """CLASS codes per cell plus the per-piece median height vs OKD (nan off the built end surface)."""
    rr, cc = np.nonzero(built_B)
    med = np.full(built_B.shape, np.nan, np.float32)
    if rr.size:
        med[rr, cc] = piece_medians(dokd_B[rr, cc], rr, cc, k)
    cls = np.zeros(built_B.shape, np.uint8)
    with np.errstate(invalid="ignore"):
        cls[built_A & built_B] = 3
        cls[new & (med >= -tol)] = 1
        cls[new & (med < -tol)] = 2
    cls[outside_pkg & ~built_B] = 4
    cls[~road] = 255
    return cls, med


def interval_area(cfg, grid: Grid, model, surfaces, A, B, bridge):
    from raven.engine.layers import classify, road_state_names
    ra = cfg.raw.get("road_area") or {}
    if not ra.get("enabled", False):
        return None
    g25 = Grid(grid.xmin, grid.ymax, 0.25, grid.width * 2, grid.height * 2, grid.crs)
    road = model.road & ~bridge
    r, c = np.nonzero(road)
    sl = np.s_[r.min():r.max() + 1, c.min():c.max() + 1]
    crop = np.s_[2 * r.min():2 * (r.max() + 1), 2 * c.min():2 * (c.max() + 1)]
    paved_B = _pavement(cfg, g25, B, crop)
    if paved_B is None:
        return None
    paved_A = _pavement(cfg, g25, A, crop)
    road25 = _up(road, sl)
    okd, base_top = _up(model.okd, sl), _up(model.bands[0].bottom, sl)
    lo, hi = base_top - model.top_tol, okd + model.above_margin
    zA, zB = _up(surfaces[A].z, sl), _up(surfaces[B].z, sl)
    with np.errstate(invalid="ignore"):
        in_pkg_B = (zB >= lo) & (zB <= hi)
        built_B = road25 & paved_B & in_pkg_B
        if paved_A is not None:
            built_A = road25 & paved_A & (zA >= lo) & (zA <= hi)
        else:   # no orthophoto: only road already finished by height counts as built (existing road at design level)
            fin = road_state_names(model).index("finished")
            built_A = _up(classify(np.where(road, surfaces[A].z, np.nan), model) == fin, sl) & road25
        new = built_B & ~built_A & np.isfinite(zA)
        outside_pkg = road25 & paved_B & np.isfinite(zB) & ~in_pkg_B
    k = int(round(float(ra.get("piece_m", 10.0)) / 0.25))
    ca = 0.0625
    tol = model.finished_tol
    cls, med = area_classes(road25, built_A, built_B, new, outside_pkg, zB - okd, k, tol)
    full = np.full(g25.shape, 255, np.uint8); full[crop] = cls
    new_m2 = float(new.sum() * ca)
    at = float((cls == 1).sum() * ca); below = float((cls == 2).sum() * ca)
    sens = {f"{int(t * 100)}cm": round(float((new & (med >= -t)).sum() * ca)) for t in cfg["uncertainty"]["finished_tolerances_m"]}
    from raven.engine.quantities import item
    src = "orthophoto at 0.25 m" + ("" if paved_A is not None else f"; {A} has no orthophoto: existing road at design height counts as built")
    items = [
        item("Road area newly paved (orthophoto)", "m2", new_m2, billable=False, assumptions=["V4", "V6", "V7", "L1"],
             note=f"paved at {B}, not at {A}; surface inside the asphalt package height; {src}"),
        item("  of which at design surface (per 10 m piece)", "m2", at, rng=[min(sens.values()), max(sens.values())],
             billable=False, assumptions=["V7", "L4"], note=f"piece median ≥ OKD − {tol * 100:.0f} cm; range = shortfall 3/5/8 cm"),
        item("  of which below design surface (per 10 m piece)", "m2", below, billable=False, assumptions=["V7", "L4"],
             note="paved but the piece median is lower: binder only / partial package / offset (L4)"),
        item("Paved road surface at end date (orthophoto)", "m2", float(built_B.sum() * ca), billable=False,
             assumptions=["V4", "V6"], note="cumulative, inside the asphalt package height"),
        item("Paved in the road footprint but outside the package height (review)", "m2", float((cls == 4).sum() * ca),
             billable=False, assumptions=["V6"], note="old or temporary road, or paved-looking surface at the wrong level"),
    ]
    info = dict(new_m2=round(new_m2), at_design_m2=round(at), below_design_m2=round(below), at_design_by_shortfall_m2=sens,
                paved_end_m2=round(float(built_B.sum() * ca)), start_has_orthophoto=paved_A is not None, piece_m=k * 0.25)
    return dict(items=items, raster=full, grid=g25, info=info)
