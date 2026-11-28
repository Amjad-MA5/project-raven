"""Quantities per flight interval (billable work) and per flight (status vs design).

Every item carries: value, unit, ± uncertainty, optional [lo, hi] range, billable flag and the
assumption IDs it depends on (ASSUMPTIONS.md). Quantities never come from anything but geometry (T2).
"""
from __future__ import annotations

import copy

import numpy as np

from raven.engine.layers import (OUTSIDE, SIDE_STATES, LayerModel, build_model, classify, layer_cake,
                                 road_state_names)
from raven.grid import Grid


def item(name, unit, value, unc=None, rng=None, billable=True, assumptions=(), note=""):
    r = lambda v: None if v is None else (round(float(v), 1) if abs(v) < 1000 else round(float(v)))
    return dict(item=name, unit=unit, value=r(value), uncertainty=r(unc),
                range=None if rng is None else [r(min(rng)), r(max(rng))],
                billable=billable, assumptions=list(assumptions), note=note)


def _completed_areas(stA, stB, model, ca) -> dict:
    """area that reached each road level (and side levels) for the first time in this interval"""
    names = road_state_names(model)
    above = len(names) - 1
    out = {}
    roadA = np.where(stA < 100, stA, OUTSIDE).astype(np.int16)
    roadB = np.where(stB < 100, stB, OUTSIDE).astype(np.int16)
    okr = (roadA != OUTSIDE) & (roadB != OUTSIDE) & (roadB != above)
    for k in range(1, above):
        out[names[k]] = float(((roadB >= k) & (roadA < k) & okr).sum() * ca)
    sA, sB = stA.astype(np.int16) - 100, stB.astype(np.int16) - 100
    oks = (stA >= 100) & (stA != OUTSIDE) & (stB >= 100) & (stB != OUTSIDE) & (sB != 3)
    for k in (1, 2):
        out[SIDE_STATES[k]] = float(((sB >= k) & (sA < k) & oks).sum() * ca)
    return out


def interval(A, B, bias: dict, model: LayerModel, bridge: np.ndarray, grid: Grid, cfg) -> tuple[list, dict]:
    ca = grid.cell_area
    sigma = float(cfg["alignment"]["residual_sigma_m"])
    zA = A.z
    zB = B.z - bias["bias_m"]
    valid = model.work_area & ~bridge & np.isfinite(zA) & np.isfinite(zB)
    zA_v = np.where(valid, zA, np.nan); zB_v = np.where(valid, zB, np.nan)
    cake = layer_cake(zA_v, zB_v, model)

    def vol(a, sign):
        sel = np.isfinite(a) & ((a > 0) if sign > 0 else (a < 0))
        return float(abs(a[sel].sum()) * ca), float(sel.sum() * ca)

    items = []
    fill, a_fill = vol(cake["earthworks"], +1); cut, a_cut = vol(cake["earthworks"], -1)
    exc, a_exc = vol(cake["excavation_above_subgrade"], +1)
    items.append(item("Earthworks fill (below design subgrade)", "m3", fill, sigma * a_fill,
                      assumptions=["A3", "D3", "L5", "L6", "L8", "M2"]))
    items.append(item("Earthworks cut – total", "m3", cut + exc, sigma * (a_cut + a_exc),
                      assumptions=["A3", "L5", "L6", "L8", "M3"], note="= below subgrade + above subgrade (next two lines)"))
    items.append(item("  of which cut below design subgrade", "m3", cut, sigma * a_cut, billable=False,
                      note="breakdown of the line above"))
    items.append(item("  of which excavation above subgrade (soil / old pavement)", "m3", exc, sigma * a_exc, billable=False,
                      note="breakdown of the line above – may include breaking up old pavement (separate item?)"))
    # road layers (+ thickness sensitivity for the fixed layers, L1)
    delta = float(cfg["uncertainty"]["layer_thickness_delta_m"])
    sens = {}
    for d in (-delta, +delta):
        c2 = copy.deepcopy(cfg.raw)
        for l in c2["layers"]["stack"]:
            if l["thickness"] != "rest":
                l["thickness"] = float(l["thickness"]) + d
        m2 = build_model({"subgrade": model.ep, "finished": model.okd}, type(cfg)(c2, cfg.root))
        ck = layer_cake(zA_v, zB_v, m2)
        for b in m2.bands:
            sens.setdefault(b.name, []).append(vol(ck[b.name], +1)[0])
    for b in model.bands:
        placed, a_pl = vol(cake[b.name], +1)
        fixed = b.name != model.bands[-1].name
        items.append(item(f"{b.name.replace('_', ' ').capitalize()} placed", "m3", placed, sigma * a_pl,
                          rng=sens.get(b.name), assumptions=["A3", "D1", "L1", "L2", "L4"] if fixed else ["A3", "D1", "L1", "L2"],
                          note=f"range = layer thickness ±{delta*100:.0f} cm"))
        if b.density:
            items.append(item(f"{b.name.replace('_', ' ').capitalize()} placed (mass)", "t", placed * b.density,
                              sigma * a_pl * b.density, rng=[v * b.density for v in sens.get(b.name, [])],
                              assumptions=["L1", "L3"], note=f"density {b.density} t/m³"))
    tps, a_tp = vol(cake["topsoil"], +1)
    items.append(item("Topsoil / shoulder material placed (sides)", "m3", tps, sigma * a_tp, assumptions=["M4", "D1"],
                      note=f"band EP .. EP+{cfg['sides']['topsoil_thickness']} m outside the paved road"))
    added, _ = vol(cake["above_design"], +1)
    items.append(item("Material placed ABOVE design surface", "m3", added, billable=False, assumptions=["M2"],
                      note="stockpile / preload / overfill – not billable as built work; see above-design zones"))
    # areas completed (+ range from shifting B by ±sigma)
    stA = classify(zA_v, model)
    areas = _completed_areas(stA, classify(zB_v, model), model, ca)
    lo = _completed_areas(stA, classify(zB_v - sigma, model), model, ca)
    hi = _completed_areas(stA, classify(zB_v + sigma, model), model, ca)
    label = {"subgrade_reached": "Road area brought to subgrade (Planum)", "finished": "Road area finished to design surface",
             "side_at_subgrade": "Side area (slopes/shoulders) brought to subgrade", "side_topsoil": "Side area covered (topsoil/shoulder)"}
    for k, v in areas.items():
        name = label.get(k, f"Road area with {k.replace('_complete', '').replace('_', ' ')} completed")
        items.append(item(name, "m2", v, rng=[lo[k], hi[k]], assumptions=["A3", "D1", "L1", "L4"] if "finished" in k else ["A3", "D1", "L1"]))
    rasters = {f"change_{k}": v.astype(np.float32) for k, v in cake.items()}
    info = dict(valid_area_m2=float(valid.sum() * ca), bridge_masked_m2=float((bridge & model.work_area).sum() * ca),
                filled_vehicle_cells_m2=float((valid & (A.filled | B.filled)).sum() * ca), bias=bias)
    return items, dict(rasters=rasters, info=info)


def above_design_split(z: np.ndarray, z_base: np.ndarray, model: LayerModel) -> tuple[np.ndarray, np.ndarray]:
    """Height above the design finished surface, split per cell into
    original ground (already there in the baseline flight -> cut still to do) and
    added material (placed since the baseline -> stockpile / preload / overfill)."""
    top = model.finished_top()
    base = np.where(np.isfinite(z_base), z_base, -np.inf)
    original = np.clip(np.fmin(z, base) - top, 0, None)
    added = np.clip(z - np.fmax(base, top), 0, None)
    return original, added


def flight_status(S, model: LayerModel, bridge: np.ndarray, grid: Grid, baseline=None) -> tuple[dict, np.ndarray]:
    """State areas and remaining volumes to design for one flight (cumulative progress)."""
    ca = grid.cell_area
    z = np.where(model.work_area & ~bridge, S.z, np.nan)
    st = classify(z, model)
    names = road_state_names(model)
    areas = {n: float((st == k).sum() * ca) for k, n in enumerate(names)}
    areas.update({n: float((st == 100 + k).sum() * ca) for k, n in enumerate(SIDE_STATES)})
    road_total = float((model.road & ~bridge).sum() * ca)
    zb = baseline.z if baseline is not None else z
    orig, added = above_design_split(z, zb, model)
    remaining = dict(earthworks_to_subgrade_m3=float(np.nansum(np.clip(model.ep - z, 0, None)) * ca),
                     cut_still_to_do_above_design_m3=float(np.nansum(orig) * ca),
                     added_above_design_m3=float(np.nansum(added) * ca))
    for b in model.bands:
        miss = np.clip(b.top - np.fmax(z, b.bottom), 0, None)
        remaining[f"{b.name}_missing_m3"] = float(np.nansum(np.where(model.road, np.fmin(miss, b.top - b.bottom), np.nan)) * ca)
    fin = areas["finished"]
    status = dict(state_areas_m2={k: round(v) for k, v in areas.items()}, road_area_m2=round(road_total),
                  road_finished_pct=round(100 * fin / road_total, 1) if road_total else None,
                  remaining={k: round(v) for k, v in remaining.items()},
                  no_data_in_work_area_m2=round(float((model.work_area & ~bridge & ~np.isfinite(S.z)).sum() * ca)))
    return status, st
