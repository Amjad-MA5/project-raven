"""Quantities per flight interval (billable work) and per flight (status vs design).

Every item carries: value, unit, ± uncertainty, optional [lo, hi] range, billable flag and the
assumption IDs it depends on (ASSUMPTIONS.md). Quantities never come from anything but geometry (T2).
"""
from __future__ import annotations

import copy

import numpy as np

from raven.engine.align import nmad
from raven.engine.layers import (OUTSIDE, SIDE_STATES, LayerModel, build_model, classify, layer_cake,
                                 road_state_names)
from raven.grid import Grid


def item(name, unit, value, unc=None, rng=None, billable=True, assumptions=(), note=""):
    r = lambda v: None if v is None else (round(float(v), 1) if abs(v) < 1000 else round(float(v)))
    return dict(item=name, unit=unit, value=r(value), uncertainty=r(unc),
                range=None if rng is None else [r(min(rng)), r(max(rng))],
                billable=billable, assumptions=list(assumptions), note=note)


def earthwork_activity(report: dict) -> dict:
    """Sum the reported quantities over adjacent surveys, counting placement and excavation separately."""
    fields = {
        "fill_m3": "Earthworks fill (below design subgrade)",
        "cut_m3": "Earthworks cut – total",
        "cut_below_subgrade_m3": "of which cut below design subgrade",
        "cut_above_subgrade_m3": "of which excavation above subgrade (soil / old pavement)",
    }
    phases = []
    dates = sorted(report["flights"])
    for start, end in zip(dates, dates[1:]):
        items = report["intervals"][f"{start}->{end}"]["items"]
        quantities = {item["item"].strip(): item["value"] for item in items}
        amounts = {key: quantities[label] for key, label in fields.items()}
        phases.append(dict(start=start, end=end, **amounts, gross_activity_m3=amounts["fill_m3"] + amounts["cut_m3"]))
    totals = {key: sum(phase[key] for phase in phases) for key in (*fields, "gross_activity_m3")}
    return dict(phases=phases, totals=totals)


def _completed_areas(stA, stB, model, ca, masks=None) -> dict:
    """area that reached each road level (and side levels) for the first time in this interval"""
    names = road_state_names(model)
    above = len(names) - 1
    out = {}
    roadA = np.where(stA < 100, stA, OUTSIDE).astype(np.int16)
    roadB = np.where(stB < 100, stB, OUTSIDE).astype(np.int16)
    okr = (roadA != OUTSIDE) & (roadB != OUTSIDE) & (roadB != above)
    for k in range(1, above):
        reached = (roadB >= k) & (roadA < k) & okr
        out[names[k]] = float(reached.sum() * ca)
        if masks is not None:
            masks["reached_" + names[k]] = reached.astype(np.uint8)
    sA, sB = stA.astype(np.int16) - 100, stB.astype(np.int16) - 100
    oks = (stA >= 100) & (stA != OUTSIDE) & (stB >= 100) & (stB != OUTSIDE) & (sB != 3)
    for k in (1, 2):
        reached = (sB >= k) & (sA < k) & oks
        out[SIDE_STATES[k]] = float(reached.sum() * ca)
        if masks is not None:
            masks["reached_" + SIDE_STATES[k]] = reached.astype(np.uint8)
    return out


def volume_uncertainty(support: np.ndarray, grid: Grid, calibration: dict) -> float:
    """Propagate a local height error per occupied block plus a common height error."""
    k = grid.cells(calibration["block_size_m"])
    r, c = np.nonzero(support)
    columns = (support.shape[1] + k - 1) // k
    block_id = (r // k) * columns + c // k
    areas = np.bincount(block_id) * grid.cell_area
    return float(np.hypot(calibration["block_sigma_m"] * np.linalg.norm(areas),
                          calibration["common_sigma_m"] * areas.sum()))


def finished_sensitivity(zA, zB, model, bridge, grid, tolerances, paved_A=None, paved_B=None):
    """Apply each allowable shortfall to both dates with the upper bound from classify.
    With visible-pavement masks (V6) a date counts as finished only where it is also paved."""
    road = model.road & ~bridge & np.isfinite(zA) & np.isfinite(zB)
    a, b, top = zA[road], zB[road], model.okd[road]
    pa = np.ones(a.shape, bool) if paved_A is None else paved_A[road]
    pb = np.ones(b.shape, bool) if paved_B is None else paved_B[road]
    results = []
    for tol in sorted(set(tolerances) | {model.finished_tol}):
        newly_finished = ~((a >= top - tol) & pa) & (b >= top - tol) & (b <= top + model.above_margin) & pb
        results.append(dict(shortfall_m=tol, newly_finished_m2=float(newly_finished.sum() * grid.cell_area)))
    return results


def gate_pavement(cake, model, zA, zB, paved_A, paved_B):
    """V6: a rise into the top (bound) layer counts as that layer only where the end date is visibly paved;
    elsewhere it is unbound material and moves to the bottom ('rest') layer. Where the end date is newly paved
    over unbound material that already sat inside the top layer at the start, that material was covered or
    trimmed: the top layer present at the end is counted, and the covered start material is returned."""
    top, rest = model.bands[0], model.bands[-1]
    road = model.road & np.isfinite(zA) & np.isfinite(zB)
    unpaved = road & ~paved_B
    moved = np.where(unpaved, np.nan_to_num(cake[top.name]), 0.0)
    cake[top.name] = np.where(unpaved, np.where(np.isfinite(cake[top.name]), 0.0, np.nan), cake[top.name])
    cake[rest.name] = np.where(np.isfinite(cake[rest.name]), cake[rest.name] + moved, cake[rest.name])
    covered = np.zeros(zA.shape, np.float32)
    if paved_A is not None:
        newly = road & paved_B & ~paved_A
        occ_a = np.clip(np.fmin(zA, top.top) - top.bottom, 0, None)          # unbound material in the top layer at A
        occ_b = np.clip(np.fmin(zB, top.top) - top.bottom, 0, None)          # top layer present at B
        add = np.where(newly, np.clip(np.fmin(occ_a, occ_b), 0, None), 0.0)  # present at B but not counted as a rise
        cake[top.name] = np.where(newly, np.nan_to_num(cake[top.name]) + add, cake[top.name])
        covered = add.astype(np.float32)
    return cake, moved.astype(np.float32), covered


def interval(A, B, bias: dict, model: LayerModel, bridge: np.ndarray, grid: Grid, cfg, *, export_breakdowns=False,
             paved_A: np.ndarray | None = None, paved_B: np.ndarray | None = None) -> tuple[list, dict]:
    """paved_A / paved_B: optional visible-pavement masks of the two dates (V6, from the dated orthophotos).
    None for paved_B keeps the geometry-only layer model; None for paved_A only (no orthophoto at the start)
    applies the end-date gate without the covered-material correction."""
    ca = grid.cell_area
    sigma = float(cfg["alignment"]["residual_sigma_m"])
    zA = A.z
    zB = B.z - bias["bias_m"]
    valid = model.work_area & ~bridge & np.isfinite(zA) & np.isfinite(zB)
    zA_v = np.where(valid, zA, np.nan); zB_v = np.where(valid, zB, np.nan)
    cake = layer_cake(zA_v, zB_v, model)
    gated = paved_B is not None
    if gated:
        cake, moved_to_base, covered = gate_pavement(cake, model, zA_v, zB_v, paved_A, paved_B)

    uncertainty = bias.get("volume_uncertainty")
    if uncertainty is None:  # support existing callers supplying only a scalar bias
        uncertainty = dict(block_size_m=cfg["uncertainty"].get("block_size_m", 50.0),
                           block_sigma_m=cfg["uncertainty"].get("block_sigma_fallback_m", 0.035),
                           common_sigma_m=sigma, block_fallback=True)

    gone = np.zeros(grid.shape, bool)
    if A.tall is not None:
        gone = (model.work_area & ~bridge & A.tall & ~B.rough & np.isfinite(B.z_raw) &
                (A.z_raw - (B.z_raw - bias["bias_m"]) > cfg["masks"]["tall_object_min_height_m"]))
    pending_cut = valid & gone & (zB < zA)
    below = np.where(pending_cut, 0.0, cake["earthworks"])
    above = np.where(pending_cut, 0.0, cake["excavation_above_subgrade"])

    def vol(a, sign):
        sel = np.isfinite(a) & ((a > 0) if sign > 0 else (a < 0))
        return float(abs(a[sel].sum()) * ca), sel

    items = []
    fill, a_fill = vol(cake["earthworks"], +1); cut, a_cut = vol(below, -1)
    exc, a_exc = vol(above, +1)
    items.append(item("Earthworks fill (below design subgrade)", "m3", fill, volume_uncertainty(a_fill, grid, uncertainty),
                      assumptions=["A3", "D3", "L5", "L6", "L8", "M2"]))
    items.append(item("Earthworks cut – total", "m3", cut + exc, volume_uncertainty(a_cut | a_exc, grid, uncertainty),
                      assumptions=["A3", "L5", "L6", "L8", "M3", "M7"], note="= below subgrade + above subgrade (next two lines)"))
    items.append(item("  of which cut below design subgrade", "m3", cut, volume_uncertainty(a_cut, grid, uncertainty), billable=False,
                      note="breakdown of the line above"))
    items.append(item("  of which excavation above subgrade (soil / old pavement)", "m3", exc, volume_uncertainty(a_exc, grid, uncertainty), billable=False,
                      note="breakdown of the line above – may include breaking up old pavement (separate item?)"))
    review_depth = np.where(valid, np.where(pending_cut, zA - zB, 0.0), np.nan)
    items.append(item("Lowering beneath disappeared tall objects", "m3", np.nansum(review_depth) * ca,
                      billable=False, assumptions=["M1", "M7", "L9"], note="Earlier ground was interpolated. Held out of excavation."))
    items.append(item("Disappeared tall-object footprint", "m2", gone.sum() * ca, billable=False,
                      assumptions=["M1", "M7"], note="Review for vegetation clearing or moved equipment."))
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
        if gated:
            ck = gate_pavement(ck, m2, zA_v, zB_v, paved_A, paved_B)[0]
        for b in m2.bands:
            sens.setdefault(b.name, []).append(vol(ck[b.name], +1)[0])
    for b in model.bands:
        placed, a_pl = vol(cake[b.name], +1)
        volume_sigma = volume_uncertainty(a_pl, grid, uncertainty)
        fixed = b.name != model.bands[-1].name
        items.append(item(f"{b.name.replace('_', ' ').capitalize()} placed", "m3", placed, volume_sigma,
                          rng=sens.get(b.name), assumptions=["A3", "D1", "L1", "L2", "L4"] if fixed else ["A3", "D1", "L1", "L2"],
                          note=f"range = layer thickness ±{delta*100:.0f} cm"))
        if b.density:
            items.append(item(f"{b.name.replace('_', ' ').capitalize()} placed (mass)", "t", placed * b.density,
                              volume_sigma * b.density, rng=[v * b.density for v in sens.get(b.name, [])],
                              assumptions=["A3", "D1", "L1", "L2", "L3", "L4"], note=f"density {b.density} t/m³"))
    if gated:
        items.append(item(f"  of which unbound material in the {model.bands[0].name} layer (not visibly paved)", "m3",
                          float(moved_to_base.sum() * ca), billable=False, assumptions=["V6", "L1"],
                          note=f"rise into the {model.bands[0].name} band where the end orthophoto shows no pavement; included in "
                               f"{model.bands[-1].name.replace('_', ' ')} placed"))
        items.append(item(f"  of which {model.bands[0].name} laid over unbound material already at its level", "m3",
                          float(covered.sum() * ca), billable=False, assumptions=["V6", "L1"],
                          note="newly paved; the start surface already sat inside the layer (covered or trimmed); included above"))
    tps, a_tp = vol(cake["topsoil"], +1)
    items.append(item("Topsoil / shoulder material placed (sides)", "m3", tps, volume_uncertainty(a_tp, grid, uncertainty), assumptions=["M4", "D1"],
                      note=f"band EP .. EP+{cfg['sides']['topsoil_thickness']} m outside the paved road"))
    added, _ = vol(cake["above_design"], +1)
    items.append(item("Material placed ABOVE design surface", "m3", added, billable=False, assumptions=["M2"],
                      note="stockpile / preload / overfill – not billable as built work; see above-design zones"))
    # areas completed (+ range from shifting B by ±sigma)
    stA = classify(zA_v, model)
    stB = classify(zB_v, model)
    finished_code = road_state_names(model).index("finished")
    def unpaved_not_finished(st, paved):          # V6: finished level without visible pavement = base complete
        if paved is not None:
            st[(st == finished_code) & ~paved] = finished_code - 1
        return st
    stA = unpaved_not_finished(stA, paved_A if gated else None)
    stB = unpaved_not_finished(stB, paved_B)
    breakdowns = {} if export_breakdowns else None
    areas = _completed_areas(stA, stB, model, ca, breakdowns)
    finished = road_state_names(model).index("finished")
    stable_road = (stA == finished) & (stB == finished) & ~A.filled & ~B.filled
    residual = zB[stable_road] - zA[stable_road]
    road_check = dict(area_m2=float(residual.size * ca),
                      median_cm=100 * float(np.median(residual)) if residual.size else None,
                      nmad_cm=100 * nmad(residual) if residual.size else None)
    lo = _completed_areas(stA, unpaved_not_finished(classify(zB_v - sigma, model), paved_B), model, ca)
    hi = _completed_areas(stA, unpaved_not_finished(classify(zB_v + sigma, model), paved_B), model, ca)
    label = {"subgrade_reached": "Road area brought to subgrade (Planum)", "finished": "Road area finished to design surface",
             "side_at_subgrade": "Side area (slopes/shoulders) brought to subgrade", "side_topsoil": "Side area covered (topsoil/shoulder)"}
    for k, v in areas.items():
        name = label.get(k, f"Road area with {k.replace('_complete', '').replace('_', ' ')} completed")
        items.append(item(name, "m2", v, rng=[lo[k], hi[k]], assumptions=["A3", "D1", "L1", "L4"] if "finished" in k else ["A3", "D1", "L1"]))
    rasters = {f"change_{k}": v.astype(np.float32) for k, v in cake.items()}
    rasters["newly_finished_road"] = np.where(valid & model.road, (stB == finished) & (stA < finished), 255).astype(np.uint8)
    rasters["cut_billable_depth"] = (np.maximum(-below, 0) + np.nan_to_num(above)).astype(np.float32)
    if export_breakdowns:
        breakdowns.pop("reached_finished", None)  # already exported as newly_finished_road
        rasters.update(breakdowns)
        rasters["cut_below_ep"] = np.maximum(-below, 0).astype(np.float32)
        rasters["cut_above_ep"] = above.astype(np.float32)
    rasters["cut_pending_review"] = review_depth.astype(np.float32)
    comparable = model.work_area & ~bridge & np.isfinite(A.z_raw) & np.isfinite(B.z_raw) & ~B.rough
    rasters["disappeared_tall_objects"] = np.where(comparable, gone, 255).astype(np.uint8)
    for line in items:
        if line["uncertainty"] is not None:
            line["assumptions"].append("U1")
        if gated and any(k in line["item"].lower() for k in ("asphalt", "base", "finished")) and "V6" not in line["assumptions"]:
            line["assumptions"].append("V6")
    scenarios = finished_sensitivity(zA_v, zB_v, model, bridge, grid,
                                     cfg["uncertainty"].get("finished_tolerances_m", [0.03, 0.05, 0.08]),
                                     paved_A if gated else None, paved_B)
    info = dict(finished_sensitivity=scenarios, finished_road_check=road_check, valid_area_m2=float(valid.sum() * ca), bridge_masked_m2=float((bridge & model.work_area).sum() * ca),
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
