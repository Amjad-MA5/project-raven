"""Road area built per interval from the dated orthophotos, with height as the layer check (V6, V7).

Every decision is made per piece of road (the cells of a ``piece_m`` square inside the OKD footprint that are
paved in the end-date orthophoto), from medians, never per cell:

- built at the end: the piece's median surface lies inside the asphalt layer (above the unbound-base top by more
  than the layer tolerance, at most OKD + the above-design margin). Paved-looking cells at base-top level are
  compacted gravel or phantom asphalt, not road built;
- built before: most of the piece was built at the start by the same rule on the start date's orthophoto, so each
  cell is counted as newly paved at most once across intervals (a later surface course adds asphalt volume in the
  layer model, not new area). For the pre-construction survey without an orthophoto, existing road = the piece
  was already inside the asphalt layer and its median height changed by less than ``unchanged_m``;
- new and marked with white lines in the end orthophoto (V8): finished, the top course is laid, whatever its
  height inside the layer; new and unmarked: at design / below design from the median height vs OKD against the
  finished tolerance (L4);
- outside the asphalt layer: marked = existing road at another level, unmarked = review;
- as-built asphalt thickness (L1 evidence): marked new pieces whose start surface sat at the unbound-base top rose
  by the thickness of the asphalt laid.

Informational and cross-checked against the 0.5 m engine; billed volumes stay with the layer model (T2).
"""
from __future__ import annotations

import numpy as np

from raven.grid import Grid

CLASS = {0: "not_built", 1: "new_at_design", 2: "new_below_design", 3: "built_before", 4: "paved_outside_package",
         5: "new_marked", 6: "existing_road_other_level", 255: "outside_road"}


def _up(a, sl):
    return np.repeat(np.repeat(a[sl], 2, 0), 2, 1)


def _pavement(cfg, grid25, date, crop):
    p = cfg.outputs_dir / "surface_fusion" / f"latest_{date}" / "pavement_25cm.tif"
    return None if not p.exists() else grid25.read(p)[crop] == 1


def _pieces(rr, cc, k):
    return (rr // k).astype(np.int64) * 1_000_000 + cc // k


def built_at(road, paved, z, okd, base_top, *, k, top_tol, above_margin):
    """Cells built at one date: paved pieces whose median surface lies inside the asphalt layer."""
    import pandas as pd
    out = np.zeros(road.shape, bool)
    rr, cc = np.nonzero(road & paved & np.isfinite(z))
    if rr.size:
        piece = _pieces(rr, cc, k)
        df = pd.DataFrame(dict(piece=piece, lo=(z - base_top)[rr, cc], dokd=(z - okd)[rr, cc]))
        g = df.groupby("piece").agg(lo=("lo", "median"), dokd=("dokd", "median"))
        ok = (g.lo > top_tol) & (g.dokd <= above_margin)
        out[rr, cc] = ok.reindex(piece).to_numpy()
    return out


def piece_classes(road, built_A, paved_B, zA, zB, okd, base_top, *, k, top_tol, finished_tol, above_margin,
                  unchanged_m, shortfalls=(), marked_B=None, min_marking_pct=0.5, marking_ring=1, base_band_m=0.05):
    """CLASS code per cell (road footprint), the cells newly finished per extra shortfall, and as-built asphalt
    thickness samples (piece cell count, median rise) from marked new pieces that started at the base top.
    built_A: cells built at the start (built_at on the start orthophoto), or None without one.
    marked_B: white-marking cover percent per cell at the end date (raven.markings), or None. Marking cover is the
    mean over all road cells of the piece and ``marking_ring`` pieces around it: markings belong to a road section,
    and a single 10 m square in a wide junction or between dashes can hold no line."""
    import pandas as pd
    cls = np.zeros(road.shape, np.uint8)
    cls[~road] = 255
    sel = road & paved_B & np.isfinite(zB)
    rr, cc = np.nonzero(sel)
    if not rr.size:
        return cls, {t: 0 for t in shortfalls}, []
    piece = _pieces(rr, cc, k)
    df = pd.DataFrame(dict(piece=piece, dokd=(zB - okd)[rr, cc], lo_B=(zB - base_top)[rr, cc],
                           lo_A=(zA - base_top)[rr, cc], dokd_A=(zA - okd)[rr, cc], dz=(zB - zA)[rr, cc],
                           bA=built_A[rr, cc] if built_A is not None else np.zeros(rr.size, bool)))
    g = df.groupby("piece").agg(dokd=("dokd", "median"), lo_B=("lo_B", "median"), lo_A=("lo_A", "median"),
                                dokd_A=("dokd_A", "median"), dz=("dz", "median"), bA=("bA", "mean"), n=("dz", "size"))
    if marked_B is not None:
        from scipy import ndimage
        shape = (-(-road.shape[0] // k), -(-road.shape[1] // k))
        r2, c2 = np.nonzero(road)
        S = np.zeros(shape); N = np.zeros(shape)
        np.add.at(S, (r2 // k, c2 // k), marked_B[r2, c2].astype(float)); np.add.at(N, (r2 // k, c2 // k), 1)
        w = 2 * marking_ring + 1
        S = ndimage.uniform_filter(S, w, mode="constant"); N = ndimage.uniform_filter(N, w, mode="constant")
        cover = np.divide(S, N, out=np.zeros_like(S), where=N > 0)
        pr, pc = (g.index.to_numpy() // 1_000_000), (g.index.to_numpy() % 1_000_000)
        marked = pd.Series(cover[pr, pc] >= min_marking_pct, index=g.index)
    else:
        marked = pd.Series(False, index=g.index)
    in_B = (g.lo_B > top_tol) & (g.dokd <= above_margin)
    if built_A is not None:
        before = g.bA >= 0.5
    else:   # no start orthophoto: existing road inside the asphalt layer with unchanged height
        before = (g.lo_A > top_tol) & (g.dokd_A <= above_margin) & (g.dz.abs() < unchanged_m)
    state = np.where(~in_B, np.where(marked, 6, 4),
                     np.where(before, 3, np.where(marked, 5, np.where(g.dokd >= -finished_tol, 1, 2))))
    cls[rr, cc] = pd.Series(state, index=g.index).reindex(piece).to_numpy()
    new = in_B & ~before
    extra = {t: int(g.n[new & (marked | (g.dokd >= -t))].sum()) for t in shortfalls}
    started_at_base = (g.lo_A.abs() <= base_band_m) & ~before
    thick = g[new & marked & started_at_base]
    return cls, extra, list(zip(thick.n.astype(int), thick.dz.astype(float)))


def interval_area(cfg, grid: Grid, model, surfaces, A, B, bridge):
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
    k = int(round(float(ra.get("piece_m", 10.0)) / 0.25))
    shortfalls = [float(t) for t in cfg["uncertainty"]["finished_tolerances_m"]]
    road25, zA, zB = _up(road, sl), _up(surfaces[A].z, sl), _up(surfaces[B].z, sl)
    okd, base_top = _up(model.okd, sl), _up(model.bands[0].bottom, sl)
    geo = dict(k=k, top_tol=model.top_tol, above_margin=model.above_margin)
    built_A = None if paved_A is None else built_at(road25, paved_A, zA, okd, base_top, **geo)
    from raven.markings import markings
    marked_B = markings(cfg, g25, B, crop)
    if marked_B is not None:
        marked_B = np.where(marked_B == 255, 0, marked_B)
    cls, by_t, thick = piece_classes(road25, built_A, paved_B, zA, zB, okd, base_top, finished_tol=model.finished_tol,
                                     unchanged_m=float(ra.get("unchanged_m", 0.05)), shortfalls=shortfalls,
                                     marked_B=marked_B, min_marking_pct=float(ra.get("min_marking_pct", 0.5)), **geo)
    full = np.full(g25.shape, 255, np.uint8); full[crop] = cls
    ca = 0.0625
    area = {name: float((cls == code).sum() * ca) for code, name in CLASS.items() if code != 255}
    new_m2 = area["new_at_design"] + area["new_below_design"] + area["new_marked"]
    finished_m2 = area["new_at_design"] + area["new_marked"]
    if thick:
        n = np.array([t[0] for t in thick], float); dz = np.array([t[1] for t in thick])
        o = np.argsort(dz); cw = np.cumsum(n[o]) / n.sum()
        q = lambda p: float(dz[o][np.searchsorted(cw, p)])
        thickness = dict(area_m2=round(float(n.sum() * 0.0625)), pieces=len(thick), median_cm=round(100 * q(0.5), 1),
                         p25_cm=round(100 * q(0.25), 1), p75_cm=round(100 * q(0.75), 1),
                         assumed_cm=round(100 * float(np.nanmedian(model.bands[0].top - model.bands[0].bottom)), 1))
    else:
        thickness = None
    sens = {f"{int(round(t * 100))}cm": round(v * ca) for t, v in by_t.items()}
    tol = model.finished_tol
    from raven.engine.quantities import item
    src = f"built at {A} by the same rule" if paved_A is not None else f"{A} has no orthophoto: unchanged height inside the asphalt layer"
    mk = "" if marked_B is not None else f" (no markings run for {B})"
    items = [
        item("Road area newly paved (orthophoto)", "m2", new_m2, billable=False, assumptions=["V4", "V6", "V7", "L1"],
             note=f"paved at {B} inside the asphalt layer; not built before ({src}); decided per {k * 0.25:.0f} m piece"),
        item("  of which finished, marked with white lines (top course laid)", "m2", area["new_marked"], billable=False,
             assumptions=["V8"], note="white markings in the end orthophoto" + mk),
        item("  of which below design, unmarked (partial package)", "m2", area["new_below_design"], billable=False,
             assumptions=["V7", "V8", "L4"], note="asphalt layer present, no white markings, piece median below the tolerance"),
        item("Paved road built before", "m2", area["built_before"], billable=False, assumptions=["V7"],
             note=f"already built at {A} ({src})"),
        item("Existing marked road at another level (outside the new asphalt layer)", "m2", area["existing_road_other_level"],
             billable=False, assumptions=["V7", "V8"], note="white-marked road whose height is outside the design layer: existing road, tie-in"),
        item("Paved-looking surface outside the asphalt layer, unmarked (review)", "m2", area["paved_outside_package"],
             billable=False, assumptions=["V6", "V7"], note="at base-top level or above design: compacted gravel, phantom asphalt, raised structures"),
    ]
    info = dict(new_m2=round(new_m2), finished_m2=round(finished_m2), **{k_: round(v) for k_, v in area.items()},
                finished_by_shortfall_m2=sens, start_has_orthophoto=paved_A is not None, markings=marked_B is not None,
                asphalt_thickness_marked_new=thickness, piece_m=k * 0.25)
    return dict(items=items, raster=full, grid=g25, info=info, sens=sens, crop=crop, finished_codes=(1, 5))


def finalize_finished(items, extra, ra, grid, model_finished_tol):
    """Final decision (2026-11-29): the billed 'Road area finished to design surface' is the orthophoto road area
    (V7, V8), aggregated to the common 0.5 m grid so workbook squares and backend stations reconcile exactly; the
    height-only engine value stays as a non-billable cross-check line."""
    cls = ra["raster"]
    count = np.isin(cls, ra["finished_codes"]).reshape(grid.height, 2, grid.width, 2).sum((1, 3))
    rr, cc = np.indices(count.shape)
    fin = (count >= 3) | ((count == 2) & ((rr + cc) % 2 == 0))   # unbiased: half of the 2-of-4 ties count
    old = extra["rasters"]["newly_finished_road"]
    new = np.where(old == 255, 255, fin.astype(np.uint8)).astype(np.uint8)
    extra["rasters"]["newly_finished_height_only"] = old
    extra["rasters"]["newly_finished_road"] = new
    value = float((new == 1).sum() * grid.cell_area)
    name = "Road area finished to design surface"
    line = next(i for i in items if i["item"] == name)
    cross = dict(line, item="Road area finished – height only, 0.5 m (cross-check)", billable=False,
                 note="previous engine rule: surface within the finished tolerance of OKD per 0.5 m cell")
    rng = sorted(ra["sens"].values())
    line.update(value=round(value) if value >= 1000 else round(value, 1),
                range=[rng[0], rng[-1]] if rng else None,
                assumptions=sorted(set(line["assumptions"]) | {"V4", "V7", "V8"}),
                note=(f"orthophoto road area: paved, inside the asphalt layer, new; marked = top course laid, unmarked = "
                      f"piece median ≥ OKD − {model_finished_tol * 100:.0f} cm; per 10 m piece; range = shortfall "
                      f"{'/'.join(ra['sens'])} on unmarked road; 0.5 m cells from ≥ 3 of 4 finished 0.25 m cells, ties alternate"))
    items.insert(items.index(line) + 1, cross)
    extra["info"]["finished_sensitivity_height_only"] = extra["info"]["finished_sensitivity"]
    extra["info"]["finished_sensitivity"] = [dict(shortfall_m=int(k[:-2]) / 100, newly_finished_m2=v) for k, v in ra["sens"].items()]

