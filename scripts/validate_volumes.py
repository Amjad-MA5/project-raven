"""Validate orthophoto help for the 3D volumes (M8, V4): machine masking and material attribution.

1. Machine mask: recompute every interval with the engine (quantities.interval) with and without the SegFly
   vehicle/truck mask; report item deltas against their own uncertainty, how much the roughness mask already
   caught, and whether detected machines really stand above the ground in 3D (median height per object).
2. Material attribution: split each volume component by the visible material (placement by the end-date top,
   cut by the start-date top), reconcile the split to the billed items, and attach per-material precision
   measured on the human-labelled patches.

    .pixi/envs/detect/bin/python -m scripts.validate_volumes
Private outputs: outputs/volumes/run_<ts>/ (volumes.json, summary.md, volumes.html) and outputs/volumes/latest.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import ndimage

from raven.config import load_config
from raven.engine import flags, quantities
from raven.engine.align import stable_mask, vertical_bias
from raven.engine.layers import build_model
from raven.engine.surface import clean_surface
from raven.grid import Grid
from raven.ingest import design as design_io
from raven.ingest import pointcloud as pc_io
from raven.surface_fusion import MATERIALS, machine_mask

FUSION = Path("outputs/surface_fusion")
BAKEOFF = Path("outputs/segfly/bakeoff/results.json")
COMPONENTS = {   # raster key in quantities.interval -> (label, sign, attribute to)
    "fill": ("Earthworks fill (below EP)", "end"),
    "cut": ("Earthworks cut, billable (below + above EP)", "start"),
    "change_unbound_base": ("Unbound base placed", "end"),
    "change_asphalt": ("Asphalt placed", "end"),
    "change_topsoil": ("Topsoil / shoulder placed", "end"),
    "change_above_design": ("Placed above design (not billed)", "end"),
}


def material_fractions(grid, date):
    """(5, H, W) float fractions from the dated fusion run, nan where unseen; None without a run."""
    p = FUSION / f"latest_{date}" / "material_0p5m.tif"
    if not p.exists():
        return None
    a = grid.read(p).astype(np.float32)
    seen = (a[5] >= 50) & (a[0] != 255)
    f = a[:5] / np.clip(a[:5].sum(0), 1, None)
    f[:, ~seen] = np.nan
    return f


def objects(mask, height, area_cell, grid, min_cells=4):
    lab, n = ndimage.label(mask)
    if not n:
        return []
    idx = np.arange(1, n + 1)
    size = ndimage.sum(mask, lab, idx)
    med = ndimage.median(np.nan_to_num(height, nan=0.0), lab, idx)
    com = ndimage.center_of_mass(mask, lab, idx)
    out = []
    for k, s, h, (r, c) in zip(idx, size, med, com):
        if s >= min_cells:
            x, y = grid.xy(r, c)
            out.append(dict(id=int(k), area_m2=round(float(s * area_cell), 1), median_height_m=round(float(h), 2),
                            E=round(float(x), 1), N=round(float(y), 1)))
    return sorted(out, key=lambda o: -o["area_m2"])


def precision_recall(date):
    if not BAKEOFF.exists():
        return None
    for r in json.loads(BAKEOFF.read_text())["results"]:
        if r["model"] == "segfly" and abs(r["gsd_cm"] - 2.5) < 1e-6 and date in r:
            m = np.array(r[date]["patch"]["confusion"], float)
            p = np.divide(np.diag(m), m.sum(0), out=np.full(5, np.nan), where=m.sum(0) > 0)
            q = np.divide(np.diag(m), m.sum(1), out=np.full(5, np.nan), where=m.sum(1) > 0)
            return {MATERIALS[i]: dict(precision=None if np.isnan(p[i]) else round(float(p[i]), 2),
                                       recall=None if np.isnan(q[i]) else round(float(q[i]), 2),
                                       ref_m2=round(float(m[i].sum() * 0.0025)), pred_m2=round(float(m[:, i].sum() * 0.0025)))
                    for i in range(5)}
    return None


def main():
    t0 = time.time()
    cfg = load_config(); grid = Grid.from_config(cfg); ca = grid.cell_area
    out = cfg.outputs_dir / "volumes" / f"run_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    model = build_model(design_io.load_design(cfg, grid), cfg)
    flights = {d: pc_io.load_flight(cfg, grid, d) for d in cfg.dates}
    masks = {d: machine_mask(cfg, grid, d, run=FUSION / f"latest_{d}") for d in cfg.dates}
    base = {d: clean_surface(flights[d], grid, cfg) for d in cfg.dates}
    sem = {d: clean_surface(flights[d], grid, cfg, extra_mask=masks[d]) if masks[d] is not None else base[d] for d in cfg.dates}
    bridge = flags.bridge_mask(model, grid, cfg, latest=base[cfg.dates[-1]])
    stable = stable_mask(model.work_area | bridge, grid, cfg)
    work = model.work_area & ~bridge
    print(f"surfaces ready {time.time() - t0:.0f}s")
    report = dict(created=datetime.now().isoformat(timespec="seconds"), machines={}, intervals={}, assumptions=["M8", "V4", "M1", "L1"])

    # --- 1a. are the detected machines real 3D objects?
    for d, m in masks.items():
        if m is None:
            report["machines"][d] = dict(available=False, note="no dated orthophoto fusion run")
            continue
        S0, S1 = base[d], sem[d]
        mw = m & work & np.isfinite(S0.z_raw)
        height = S0.z_raw - S1.z                       # raw mean height above the refilled ground
        new = mw & ~S0.rough
        objs = objects(mw, np.where(mw, height, np.nan), ca, grid)
        h_new = height[new]
        report["machines"][d] = dict(
            available=True, mask_m2=round(float(mw.sum() * ca)),
            already_rough_m2=round(float((mw & S0.rough).sum() * ca)), newly_masked_m2=round(float(new.sum() * ca)),
            new_cells_height_pct_m={p: round(float(np.percentile(h_new, p)), 2) for p in (5, 25, 50, 75, 95)} if h_new.size else None,
            objects=len(objs), objects_above_1m=sum(o["median_height_m"] >= 1.0 for o in objs),
            objects_below_0p3m=sum(o["median_height_m"] < 0.3 for o in objs), largest_objects=objs[:15])

    # --- 1b. intervals with and without the mask; 2. material attribution
    mat = {d: material_fractions(grid, d) for d in cfg.dates}
    for A, B in cfg.intervals():
        key = f"{A}->{B}"
        bias = vertical_bias(base[A], base[B], stable, grid, cfg)     # same bias for both variants
        it0, ex0 = quantities.interval(base[A], base[B], bias, model, bridge, grid, cfg)
        it1, ex1 = quantities.interval(sem[A], sem[B], bias, model, bridge, grid, cfg)
        rows = []
        for a, b in zip(it0, it1):
            if a["unit"] in ("m3", "t", "m2") and a["value"] is not None:
                dv = (b["value"] or 0) - a["value"]
                rows.append(dict(item=a["item"].strip(), unit=a["unit"], baseline=a["value"], machine_masked=b["value"], delta=round(dv, 1),
                                 delta_pct=round(100 * dv / a["value"], 2) if a["value"] else None,
                                 uncertainty=a["uncertainty"], delta_over_unc=round(abs(dv) / a["uncertainty"], 2) if a["uncertainty"] else None))
        # attribution on the masked variant
        r = ex1["rasters"]
        comp = {"fill": np.clip(np.nan_to_num(r["change_earthworks"]), 0, None), "cut": np.nan_to_num(r["cut_billable_depth"])}
        for k in ("change_unbound_base", "change_asphalt", "change_topsoil", "change_above_design"):
            comp[k] = np.clip(np.nan_to_num(r[k]), 0, None)
        billed = {i["item"].strip(): i["value"] for i in it1}
        recon = {"fill": billed["Earthworks fill (below design subgrade)"], "cut": billed["Earthworks cut – total"],
                 "change_unbound_base": billed["Unbound base placed"], "change_asphalt": billed["Asphalt placed"],
                 "change_topsoil": billed["Topsoil / shoulder material placed (sides)"],
                 "change_above_design": billed["Material placed ABOVE design surface"]}
        attrib = {}
        for k, (label, when) in COMPONENTS.items():
            v = comp[k]; total = float(v.sum() * ca)
            f = mat[B] if when == "end" else mat[A]
            entry = dict(label=label, total_m3=round(total), billed_m3=recon[k], by="end-date top" if when == "end" else "start-date top")
            if f is None:
                entry["by_material_m3"] = None; entry["note"] = f"no orthophoto for {B if when == 'end' else A}"
            else:
                seen = np.isfinite(f[0]) & (v > 0)
                entry["by_material_m3"] = {MATERIALS[i]: round(float((v * np.nan_to_num(f[i]))[seen].sum() * ca)) for i in range(5)}
                entry["unseen_m3"] = round(float(v[(v > 0) & ~seen].sum() * ca))
            if when == "start" and mat[B] is not None:   # what the cut exposed
                fe = mat[B]; seen = np.isfinite(fe[0]) & (v > 0)
                entry["exposed_after_cut_m3"] = {MATERIALS[i]: round(float((v * np.nan_to_num(fe[i]))[seen].sum() * ca)) for i in range(5)}
            attrib[k] = entry
        # above-design areas at the end date by material (explains vegetated slopes vs heaps)
        above = None
        if mat[B] is not None:
            st_added = quantities.above_design_split(np.where(work, sem[B].z, np.nan), sem[cfg.dates[0]].z, model)[1]
            heap = st_added > float(cfg["flags"]["above_design"]["margin_m"])
            f = mat[B]; seen = np.isfinite(f[0])
            sel = heap & seen
            above = {MATERIALS[i]: dict(area_m2=round(float(np.nan_to_num(f[i])[sel].sum() * ca)),
                                        volume_m3=round(float((st_added * np.nan_to_num(f[i]))[sel].sum() * ca)))
                     for i in range(5)}
        report["intervals"][key] = dict(bias_m=round(bias["bias_m"], 4), items=rows, attribution=attrib,
                                        added_above_design_at_end=above, patch_accuracy_end=precision_recall(B),
                                        patch_accuracy_start=precision_recall(A))
        print(f"{key}: done ({time.time() - t0:.0f}s)")
    (out / "volumes.json").write_text(json.dumps(report, indent=1, default=float))
    (out / "summary.md").write_text(summary_md(report))
    latest = out.parent / "latest"
    tmp = latest.with_name(".latest-tmp"); tmp.unlink(missing_ok=True)
    tmp.symlink_to(out.resolve(), target_is_directory=True); tmp.replace(latest)
    print((out / "summary.md").read_text())
    print(out)


def summary_md(rep):
    L = ["# Volumes with orthophoto help (M8 machine mask, V4 material attribution)", ""]
    for d, m in rep["machines"].items():
        if not m["available"]:
            L.append(f"- **{d}**: {m['note']}"); continue
        L.append(f"- **{d}** machine mask {m['mask_m2']} m² in the work area; already caught by roughness "
                 f"{m['already_rough_m2']} m²; newly masked {m['newly_masked_m2']} m². Objects {m['objects']} "
                 f"(median height ≥ 1 m: {m['objects_above_1m']}, < 0.3 m: {m['objects_below_0p3m']}). "
                 f"Height of newly masked cells above refilled ground, 5/50/95 %: "
                 f"{m['new_cells_height_pct_m'] and [m['new_cells_height_pct_m'][p] for p in (5, 50, 95)]} m")
    for k, v in rep["intervals"].items():
        L += ["", f"## {k}", "", "| Item | Unit | Baseline | Machine-masked | Δ | Δ % | Δ / ± |", "|---|---|---:|---:|---:|---:|---:|"]
        for r in v["items"]:
            if r["delta"] or r["unit"] != "m2":
                pct = "" if r["delta_pct"] is None else f"{r['delta_pct']:+.2f}"
                rel = "" if r["delta_over_unc"] is None else r["delta_over_unc"]
                L.append(f"| {r['item']} | {r['unit']} | {r['baseline']:,} | {r['machine_masked']:,} | {r['delta']:+,} | {pct} | {rel} |")
        L += ["", "| Component | Total m³ | Billed m³ | " + " | ".join(MATERIALS) + " | Attributed by |", "|---|---:|---:|" + "---:|" * 5 + "---|"]
        for a in v["attribution"].values():
            mm = a["by_material_m3"]
            L.append(f"| {a['label']} | {a['total_m3']:,} | {a['billed_m3']:,} | " +
                     (" | ".join(f"{mm[x]:,}" for x in MATERIALS) if mm else " | ".join("–" for _ in MATERIALS)) + f" | {a['by']} |")
        if v["added_above_design_at_end"]:
            L += ["", "Added above design at the end date (> flag margin), by visible material: " +
                  ", ".join(f"{x} {d['area_m2']:,} m² / {d['volume_m3']:,} m³" for x, d in v["added_above_design_at_end"].items())]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
