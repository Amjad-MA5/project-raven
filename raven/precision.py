"""Fine-grid road height inspection and spatially held-out estimator comparisons."""
from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from raven.engine.quantities import finished_sensitivity
from raven.precision_inputs import road_colours, road_grid, split_points
from raven.validate import Ctx

log = logging.getLogger(__name__)


def neighbourhood(residual, neighbours, colours, height_scale, colour_scale):
    """Estimate a local design residual. A missing centre always stays missing."""
    numerator = np.nan_to_num(residual).copy()
    denominator = np.ones_like(residual)
    best_edge = np.full(len(residual), np.nan, np.float32)
    for direction, adjacent in enumerate(neighbours):
        other = residual[adjacent]
        valid = (adjacent >= 0) & np.isfinite(residual) & np.isfinite(other)
        weight = np.exp(-0.5 * np.square((other-residual) / height_scale))
        weight *= 0.5 if direction < 4 else 0.25
        if colours is not None:
            contrast = np.sqrt(np.mean(np.square(colours - colours[adjacent]), axis=1))
            common = valid & np.isfinite(contrast)
            best_edge = np.fmax(best_edge, np.where(common, contrast, np.nan))
            weight *= np.where(common, np.exp(-0.5 * np.square(contrast/colour_scale)), 1.)
        weight = np.where(valid, weight, 0.)
        numerator += weight * np.nan_to_num(other)
        denominator += weight
    return np.where(np.isfinite(residual), numerator/denominator, np.nan), best_edge


def estimates(z, shift, count, direct, road, colours, settings):
    valid = direct & (count >= settings["min_points_per_half"]) & np.isfinite(road.top)
    residual = np.where(valid, z - road.top, np.nan)
    centred = residual - shift
    local, edge = neighbourhood(centred, road.neighbours, None, settings["height_scale_m"], settings["rgb_scale"])
    methods = dict(raw=residual, centred=centred, local=local)
    if colours is not None:
        methods["image"], edge = neighbourhood(centred, road.neighbours, colours,
                                               settings["height_scale_m"], settings["rgb_scale"])
    return methods, edge


def strict_classes(pooled, first, second, eligible, footprint, tol):
    """1 within the two-sided band, 2 below, 3 above, 4 split disagreement, 5 insufficient."""
    result = np.where(footprint, 5, 255).astype(np.uint8)
    valid = footprint & eligible & np.isfinite(pooled) & np.isfinite(first) & np.isfinite(second)
    result[valid] = 4
    for code, mask in ((1, lambda z: np.abs(z) <= tol), (2, lambda z: z < -tol), (3, lambda z: z > tol)):
        result[valid & mask(pooled) & mask(first) & mask(second)] = code
    return result


def error_stats(errors, selection, blocks, minimum):
    """Mean absolute error with one vote per supported spatial block."""
    mask = selection & np.isfinite(errors)
    ids = blocks[mask]
    if not len(ids):
        return dict(blocks=0, cells=0, block_mae_cm=None, p90_abs_cm=None), {}
    keys, idx, counts = np.unique(ids, return_inverse=True, return_counts=True)
    accepted = counts >= minimum
    vals = np.abs(errors[mask]) * 100
    means = np.bincount(idx, weights=vals) / counts
    supported = accepted[idx]
    block_values = {int(k): float(v) for k,v in zip(keys[accepted], means[accepted])}
    return dict(blocks=len(block_values), cells=int(supported.sum()),
                block_mae_cm=float(np.mean(means[accepted])) if block_values else None,
                p90_abs_cm=float(np.percentile(vals[supported],90)) if block_values else None), block_values


def paired_gain(base, image, seed):
    keys = sorted(base.keys() & image.keys())
    if not keys:
        return None
    diff = np.array([base[k] - image[k] for k in keys])
    rng = np.random.default_rng(seed)
    sampled = rng.choice(diff, size=(2000,len(keys)), replace=True).mean(axis=1)
    return dict(blocks=len(keys), mean_cm=float(diff.mean()), interval_cm=np.percentile(sampled,[2.5,97.5]).tolist())


def test_estimators(road, direct, colours, count, z, shift, settings, blocks, test, interior):
    estimates_a, edge = estimates(z[0],shift[0],count[0],direct,road,colours,settings)
    # Predict the second half at its actual mean sampling position in the fine cell.
    # The raw-cell and native parent baselines make a constant-height prediction.
    truth = z[1] - road.top
    weights = count[0].reshape(-1,4)
    total = weights.sum(axis=1)
    parent = (np.nan_to_num(z[0].reshape(-1,4))*weights).sum(axis=1) / np.maximum(total,1)
    errors = {"parent": np.repeat(parent,4) - road.top - truth}
    errors["raw"] = estimates_a["raw"] - truth
    for name in estimates_a.keys() - {"raw"}:
        errors[name] = estimates_a[name] + shift[1] - truth
    # Select using the first half only. All methods see the very same test cells.
    common = interior & direct & (count[1] >= settings["min_points_per_half"]) & (abs(estimates_a["raw"]) < .15)
    if colours is not None:
        photo_valid = np.all(np.isfinite(colours),axis=1)
    else:
        photo_valid = np.zeros(len(test),bool)
    minimum = max(1,int(np.ceil(settings["min_block_area_m2"]/road.grid.cell_area)))
    result, by_block = {}, {}
    groups = {"development": ~test, "holdout": test}
    if colours is not None:
        groups["holdout_photo"] = test & photo_valid
        groups["holdout_edges"] = test & photo_valid & (edge >= settings["rgb_scale"])
    for group, region in groups.items():
        result[group], by_block[group] = {}, {}
        for name in ("parent", *estimates_a):
            stats, block_values = error_stats(errors[name], common & region, blocks, minimum)
            result[group][name], by_block[group][name] = stats, block_values
    chosen = "raw"
    # Prefer a simpler estimator for improvements smaller than the predeclared margin.
    for name in estimates_a:
        score = result["development"][name]["block_mae_cm"]
        previous = result["development"][chosen]["block_mae_cm"]
        if score is not None and previous is not None and previous-score >= settings["adoption_gain_cm"]:
            chosen = name
    gains = {group: paired_gain(by_block[group]["local"],by_block[group]["image"],settings["seed"])
             for group in groups if colours is not None and group.startswith("holdout")}
    primary = paired_gain(by_block["holdout"]["parent"],by_block["holdout"][chosen],settings["seed"])
    return chosen, result, gains, primary, estimates_a


def fine_map(path, road, data, tags):
    grid = road.grid
    image = np.full(grid.shape, 255, np.uint8)
    image[road.row,road.col] = data
    grid.write(path, image, nodata=255, **tags)


def control_stats(change, control, blocks, settings, cell_area):
    good = control & np.isfinite(change)
    ids, reverse, n = np.unique(blocks[good], return_inverse=True, return_counts=True)
    vals = change[good]*100
    keep = n * cell_area >= settings["min_block_area_m2"]
    vals_kept = vals[keep[reverse]]
    medians = [np.median(vals[reverse==k]) for k in np.flatnonzero(keep)]
    return dict(blocks=int(keep.sum()), area_m2=float(len(vals_kept)*cell_area),
                median_cm=float(np.median(vals_kept)) if len(vals_kept) else None,
                block_median_abs_p90_cm=float(np.percentile(np.abs(medians),90)) if medians else None,
                within_2cm_pct=float(100*np.mean(np.abs(vals_kept)<=2)) if len(vals_kept) else None)


def exterior_repeatability(ctx, earlier, later, settings):
    """Fit the pair offset using development blocks and score other exterior blocks."""
    sa, sb = ctx.S[earlier], ctx.S[later]
    a = ctx.cfg["alignment"]
    direct = ctx.stable.copy()
    for s in (sa,sb):
        direct &= ~s.rough & np.isfinite(s.z_raw) & (s.slope < a["hard_slope_max"]) & (s.roughness < a["hard_roughness_max"])
    r,c = np.nonzero(direct)
    dz = sb.z_raw[r,c]-sa.z_raw[r,c]
    size = ctx.grid.cells(settings["holdout_block_m"])
    br,bc = r//size,c//size
    test = (br+2*bc)%3==0
    ids = br*((ctx.grid.width+size-1)//size)+bc
    fit = ~test & (np.abs(dz)<a["max_abs_dz"])
    if not fit.any():
        return dict(fit_cells=0,bias_cm=None,holdout=None)
    bias = float(np.median(dz[fit]))
    return dict(fit_cells=int(fit.sum()),bias_cm=100*bias,
                holdout=control_stats(dz-bias,test,ids,settings,ctx.grid.cell_area))


def injection_test(road, direct, colours, count, z, shift, settings, blocks, test, interior, chosen, first):
    """One high-coverage square per holdout block. Inject into independent second-half points."""
    width = road.grid.cells(settings["injection_size_m"])
    tiles = (road.row//width)*((road.grid.width+width-1)//width)+road.col//width
    common = direct & np.isfinite(first) & (abs(z[0]-road.top)<.15) & np.all(count >= settings["min_points_per_half"],axis=0)
    candidate = common & test & interior
    unique, counts = np.unique(tiles[candidate], return_counts=True)
    candidates = unique[counts >= width**2 * settings["injection_min_coverage"]]
    # Retain one patch per block. Reject tiles crossing a partition boundary.
    group = {}
    available = np.flatnonzero(np.isin(tiles,candidates))
    order = available[np.argsort(tiles[available],kind="stable")]
    for ix in np.split(order,np.flatnonzero(np.diff(tiles[order]))+1):
        if not ix.size or not np.all(test[ix] & interior[ix]) or np.ptp(blocks[ix]) != 0:
            continue
        key = int(blocks[ix[0]])
        score = int(common[ix].sum())
        if key not in group or score > group[key][0]:
            group[key] = score, ix
    selected = [v[1] for v in group.values()]
    mask = np.zeros(len(first),bool)
    for ix in selected:
        mask[ix] = True
    rows = []
    for cm in settings["injection_steps_cm"]:
        if selected:
            raised = z[1] + mask.astype(np.float32)*(cm/100)
            after = estimates(raised,shift[1],count[1],direct,road,colours,settings)[0][chosen]
            medians = np.array([100*np.median((after[ix]-first[ix])[common[ix]]) for ix in selected])
        else:
            medians = np.empty(0)
        rows.append(dict(true_cm=cm, sites=len(medians),
                         median_recovered_cm=float(np.median(medians)) if medians.size else None,
                         p90_abs_error_cm=float(np.percentile(np.abs(medians-cm),90)) if medians.size else None,
                         outside_2cm_pct=float(100*np.mean(np.abs(medians)>2)) if medians.size else None))
    return rows


def _measure(cfg, out: Path):
    out.mkdir(parents=True,exist_ok=True)
    settings = cfg["precision"]
    ctx = Ctx(cfg)
    road = road_grid(ctx)
    g = road.grid
    r,c = road.row//2,road.col//2
    footprint = np.isfinite(road.top)
    direct, hard, parent_z = {}, {}, {}
    for date,s in ctx.S.items():
        direct[date] = (~s.filled & ~s.rough & np.isfinite(s.z_raw))[r,c]
        hard[date] = direct[date] & (s.slope[r,c] < cfg["alignment"]["hard_slope_max"]) & (
            s.roughness[r,c] < cfg["alignment"]["hard_roughness_max"])
        parent_z[date] = s.z_raw[r,c]
    parent_top = ctx.model.okd[r,c]
    biases = {pair: b["bias_m"] for pair,b in ctx.bias.items()}
    shortfalls = settings["shortfalls_m"]
    nominal, exterior = {}, {}
    for a,b in cfg.intervals():
        exterior[a,b] = exterior_repeatability(ctx,a,b,settings)
        scenarios = finished_sensitivity(ctx.S[a].z,ctx.S[b].z-biases[a,b],ctx.model,ctx.bridge,ctx.grid,shortfalls)
        nominal[a,b] = {round(row["shortfall_m"]*100,6):row["newly_finished_m2"] for row in scenarios}
    del ctx
    size = g.cells(settings["holdout_block_m"])
    br,bc = road.row//size, road.col//size
    blocks = br*((g.width+size-1)//size) + bc
    test = (br+2*bc)%3 == 0
    # One-cell guard on all boundaries prevents neighbourhoods crossing between partitions.
    interior = (road.row%size>0) & (road.col%size>0) & (road.row%size<size-1) & (road.col%size<size-1)
    result = dict(settings=settings, resolution_m=g.res, inspected_design_m2=float(footprint.sum()*g.cell_area),
                  flights={}, intervals={})
    heights, quality = {}, {}
    for i,date in enumerate(cfg.dates):
        log.info("sampling %s",date)
        flight = cfg.flight(date)
        path = cfg.raw_dir / flight["orthophoto"] if flight.get("orthophoto") else None
        colours = road_colours(path,road) if path and path.is_file() else None
        first_split, repeat_split = split_points(cfg.raw_dir/flight["pointcloud"],road,
                                                [settings["seed"]+i, settings["repeat_seed"]+i])
        count,z,shift = first_split
        chosen, metrics, gains, primary, trained = test_estimators(road,direct[date],colours,count,z,shift,settings,blocks,test,interior)
        first = trained[chosen]
        injections = injection_test(road,direct[date],colours,count,z,shift,settings,blocks,test,interior,chosen,first)
        second = estimates(z[1],shift[1],count[1],direct[date],road,colours,settings)[0][chosen]
        total = count.sum(axis=0)
        def pooled(x):
            return (np.nan_to_num(x)*count).sum(axis=0) / np.maximum(1,total)
        h = estimates(pooled(z),pooled(shift),total,direct[date],road,colours,settings)[0][chosen]
        quality[date] = direct[date] & footprint & np.all(count >= settings["min_points_per_half"],axis=0)
        heights[date] = h
        tol = settings["inspection_band_m"]
        classes = strict_classes(h,first,second,quality[date],footprint,tol)
        repeat_count, repeat_z, repeat_shift = repeat_split
        _, repeat_scores, _, _, repeat_methods = test_estimators(
            road,direct[date],colours,repeat_count,repeat_z,repeat_shift,settings,blocks,test,interior)
        # Keep the first split's estimator fixed even if the second split ranks methods differently.
        repeat_a = repeat_methods[chosen]
        repeat_b = estimates(repeat_z[1],repeat_shift[1],repeat_count[1],direct[date],road,colours,settings)[0][chosen]
        repeat_quality = direct[date] & footprint & np.all(repeat_count >= settings["min_points_per_half"],axis=0)
        repeat_classes = strict_classes(h,repeat_a,repeat_b,repeat_quality,footprint,tol)
        primary_within = float((classes==1).sum()*g.cell_area)
        repeat_within = float((repeat_classes==1).sum()*g.cell_area)
        common_support = quality[date] & repeat_quality
        classes[footprint & ~common_support] = 5
        classes[common_support & (classes!=repeat_classes)] = 4
        quality[date] = common_support
        repeat_check = dict(primary_within_m2=primary_within, repeat_within_m2=repeat_within,
                            consensus_within_m2=float((classes==1).sum()*g.cell_area),
                            holdout=repeat_scores["holdout"][chosen], parent_holdout=repeat_scores["holdout"]["parent"])
        cm = f"{tol*100:g}"
        filename = f"road_inspection_{date}.tif"
        fine_map(out/filename,road,classes,dict(date=date, band_cm=cm, estimator=chosen,
                 classes="1 within band, 2 below, 3 above, 4 split disagreement, 5 insufficient, 255 outside"))
        areas = {name:float((classes==code).sum()*g.cell_area) for code,name in enumerate(
            ["within","below","above","disagreement","insufficient"],1)}
        stress = []
        for offset in (-tol,0.,tol):
            area = ((np.abs(h+offset)<=tol) & quality[date]).sum()*g.cell_area
            stress.append(dict(shift_cm=100*offset, pooled_within_m2=float(area)))
        review = None
        if colours is not None:
            from raven.precision_review import write_review
            review = write_review(out,date,road,classes,colours,path,settings)
        result["flights"][date] = dict(ortho_review=review, repeat=repeat_check, chosen=chosen, scores=metrics, image_gain=gains, parent_gain=primary, injections=injections,
                    photo_coverage_m2=float((np.isfinite(colours[:,0]) & footprint).sum()*g.cell_area) if colours is not None else None,
                    classes_m2=areas, datum_stress=stress, raster=filename)
    for i,(a,b) in enumerate(cfg.intervals()):
        common = quality[a] & quality[b]
        za,zb = heights[a], heights[b]-biases[a,b]
        scenarios = []
        for tol in shortfalls:
            def area(first,last):
                m = common & (first < -tol) & (last >= -tol) & (last <= cfg["layers"]["above_design_margin"])
                return float(m.sum()*g.cell_area)
            cm=round(tol*100,6)
            scenarios.append(dict(shortfall_cm=cm, fine_m2=area(za,zb),
                                  parent_same_support_m2=area(parent_z[a]-parent_top,parent_z[b]-biases[a,b]-parent_top),
                                  production_full_m2=nominal[a,b][cm]))
        earlier = parent_z[a]-parent_top
        cohort = common & hard[a] & hard[b] & (earlier>=-cfg["layers"]["finished_tolerance"]) & (
            earlier <= cfg["layers"]["above_design_margin"])
        controls = {"earlier_finished":control_stats(zb-za,cohort & test & interior,blocks,settings,g.cell_area)}
        if i:
            previous = cfg.dates[i-1]
            near_prior = hard[previous] & (np.abs(parent_z[a]-parent_z[previous]-biases[previous,a])<=.15)
            controls["earlier_finished_prior_grade"] = control_stats(zb-za,cohort & near_prior & test & interior,
                                                                    blocks,settings,g.cell_area)
        result["intervals"][f"{a} to {b}"] = dict(common_area_m2=float(common.sum()*g.cell_area),
                                                  scenarios=scenarios, controls=controls, exterior=exterior[a,b], bias_cm=biases[a,b]*100)
    (out/"precision.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    with (out/"finish_scenarios.csv").open("w",newline="") as f:
        records = [dict(interval=key,**s) for key,iv in result["intervals"].items() for s in iv["scenarios"]]
        writer = csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    from raven.precision_report import render
    (out/"precision.md").write_text(render(result))


def run(cfg, out: Path) -> Path:
    """Publish only complete experiments. Prior runs and their evidence remain addressable."""
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".precision-", dir=out) as tmp:
        stage = Path(tmp) / "report"
        _measure(cfg, stage)
        completed = out / f"run_{datetime.now():%Y%m%d-%H%M%S-%f}_{Path(tmp).name[-8:]}"
        stage.rename(completed)
        link = Path(tmp) / "latest"
        link.symlink_to(completed.resolve(), target_is_directory=True)
        link.replace(out / "latest")
    return completed
