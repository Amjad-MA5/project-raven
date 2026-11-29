"""P1 pipeline: ingest -> clean surfaces -> alignment -> layer model -> quantities + flags -> outputs."""
from __future__ import annotations

import csv
import json
import logging
import platform
import subprocess
import time
from uuid import uuid4
from datetime import datetime
from pathlib import Path

import numpy as np

from raven import __version__
from raven.engine import flags, quantities
from raven.engine.align import stable_mask, vertical_bias
from raven.engine.layers import SIDE_STATES, build_model, road_state_names
from raven.engine.surface import clean_surface
from raven.grid import Grid
from raven.ingest import design as design_io
from raven.ingest import pointcloud as pc_io

log = logging.getLogger(__name__)


def ingest(cfg, force: bool = False) -> dict:
    grid = Grid.from_config(cfg)
    meta = {}
    for d in cfg.dates:
        if force or not pc_io.is_cached(cfg, d):
            meta[d] = pc_io.grid_pointcloud(cfg, grid, d)
        else:
            meta[d] = json.loads((pc_io.flight_dir(cfg, d) / "meta.json").read_text())
    if force or not design_io.is_cached(cfg):
        meta["design"] = design_io.build_design(cfg, grid)
    else:
        meta["design"] = json.loads((design_io.design_dir(cfg) / "meta.json").read_text())
    return meta


def _git_rev(root: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return None


def run(cfg, out_dir: Path | None = None, force_ingest: bool = False,
        with_validation: bool = False, coarse: bool = True, *, evidence_hook=None,
        publish_latest: bool = True) -> Path:
    t0 = time.time()
    grid = Grid.from_config(cfg)
    inputs = ingest(cfg, force=force_ingest)
    out = out_dir or cfg.outputs_dir / f"run_{datetime.now():%Y%m%d-%H%M%S-%f}"
    (out / "rasters").mkdir(parents=True, exist_ok=True); (out / "zones").mkdir(exist_ok=True)

    model = build_model(design_io.load_design(cfg, grid), cfg)
    from raven.surface_fusion import machine_mask   # M8: None unless masks.semantic_machines.enabled
    surfaces = {d: clean_surface(pc_io.load_flight(cfg, grid, d), grid, cfg, extra_mask=machine_mask(cfg, grid, d))
                for d in cfg.dates}
    bridge = flags.bridge_mask(model, grid, cfg, latest=surfaces[cfg.dates[-1]])
    stable = stable_mask(model.work_area | bridge, grid, cfg)
    log.info("surfaces ready (%.0fs)", time.time() - t0)

    report = dict(project=cfg["project"], engine_version=__version__, created=datetime.now().isoformat(timespec="seconds"),
                  grid=dict(res=grid.res, shape=grid.shape, crs=grid.crs),
                  design=dict(road_area_m2=round(float(model.road.sum() * grid.cell_area)),
                              side_area_m2=round(float(model.sides.sum() * grid.cell_area)),
                              bridge_masked_m2=round(float(bridge.sum() * grid.cell_area)),
                              layers=[dict(name=b.name, density=b.density) for b in model.bands],
                              road_state_names=road_state_names(model), side_state_names=SIDE_STATES),
                  flights={}, intervals={})
    # per flight: status vs design + above-design zones
    baseline = surfaces[cfg.dates[0]]
    for d, S in surfaces.items():
        status, st = quantities.flight_status(S, model, bridge, grid, baseline=baseline)
        z_above, _, excess = flags.above_design(S, baseline, model, bridge, grid, cfg)
        status["above_design_zones"] = len(z_above["features"])
        status["above_design_added_zones"] = sum(1 for f in z_above["features"] if f["properties"]["type"].startswith("added"))
        report["flights"][d] = status
        grid.write(out / "rasters" / f"state_{d}.tif", st, nodata=255)
        grid.write(out / "rasters" / f"above_design_{d}.tif", excess)
        (out / "zones" / f"above_design_{d}.geojson").write_text(json.dumps(z_above))
        log.info("flight %s: finished %.1f %%, above-design zones %d (%d added material)", d, status["road_finished_pct"] or 0,
                 status["above_design_zones"], status["above_design_added_zones"])
    # per interval: bias, quantities, outside-design zones
    rows = []
    for A, B in cfg.intervals():
        key = f"{A}->{B}"
        bias = vertical_bias(surfaces[A], surfaces[B], stable, grid, cfg)
        from raven.surface_fusion import paved_mask   # V6: None unless layers.visible_pavement.enabled
        items, extra = quantities.interval(surfaces[A], surfaces[B], bias, model, bridge, grid, cfg,
                                           export_breakdowns=evidence_hook is not None,
                                           paved_A=paved_mask(cfg, grid, A), paved_B=paved_mask(cfg, grid, B))
        from raven import road_area   # V7: orthophoto road area, skipped without a fusion run for B
        ra = road_area.interval_area(cfg, grid, model, surfaces, A, B, bridge)
        if ra is not None:
            road_area.finalize_finished(items, extra, ra, grid, model.finished_tol)
            items += ra["items"]
            ra["grid"].write(out / "rasters" / f"road_area_{A}_{B}.tif", ra["raster"], nodata=255,
                             classes=json.dumps(road_area.CLASS))
        z_out, _ = flags.outside_design(surfaces[A], surfaces[B], bias["bias_m"], model, grid, cfg)
        (out / "zones" / f"outside_design_{A}_{B}.geojson").write_text(json.dumps(z_out))
        for name, arr in extra["rasters"].items():
            nodata = 255 if arr.dtype == np.uint8 else None
            grid.write(out / "rasters" / f"{name}_{A}_{B}.tif", arr, nodata=nodata)
        od = z_out["features"]
        items.append(quantities.item("Change OUTSIDE design area – fill", "m3", sum(f["properties"]["fill_m3"] for f in od),
                                     billable=False, assumptions=["D3"], note=f"{len(od)} zones to review"))
        items.append(quantities.item("Change OUTSIDE design area – cut", "m3", sum(f["properties"]["cut_m3"] for f in od),
                                     billable=False, assumptions=["D3"]))
        report["intervals"][key] = dict(items=items, **extra["info"], outside_design_zones=len(od),
                                        road_area=None if ra is None else ra["info"])
        rows += [dict(interval=key, **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in it.items()}) for it in items]
        log.info("interval %s done: bias %.3f m", key, bias["bias_m"])
    if evidence_hook is not None:
        evidence_hook(cfg, grid, model, surfaces, bridge, stable, report, out)
    if with_validation:
        from raven import validate
        # Release full-size production arrays before building validation variants.
        del model, surfaces, stable, bridge, baseline, S, st, excess, extra
        checks = validate.run(cfg, out / "validation", coarse=coarse)
        report["validation"] = dict(report="validation/accuracy.md", data="validation/accuracy.json",
                                    injection=checks["injection"], finished_vs_design=checks["finished_vs_design"])
    report["earthwork_activity"] = quantities.earthwork_activity(report)
    report["inputs"] = inputs
    report["run"] = dict(seconds=round(time.time() - t0, 1), git=_git_rev(cfg.root), python=platform.python_version(),
                         config=cfg.raw)
    (out / "quantities.json").write_text(json.dumps(report, indent=1, default=float))
    with open(out / "quantities.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    (out / "summary.md").write_text(summary_md(report))
    from raven.qa import overview
    overview(out, grid, cfg.dates, report)
    from raven.field_report import write_field_report
    write_field_report(report, out, cfg)
    from raven.workbook import write_workbook
    write_workbook(report, out)
    if not publish_latest:
        return out
    latest = cfg.outputs_dir / "latest"
    pending = latest.with_name(f".latest-{uuid4().hex}")
    try:
        pending.symlink_to(out.resolve(), target_is_directory=True)
        pending.replace(latest)
    finally:
        pending.unlink(missing_ok=True)
    log.info("run finished in %.0fs -> %s", time.time() - t0, out)
    return out


def summary_md(r: dict) -> str:
    L = [f"# Quantities – {r['project']}", "",
         f"_Engine {r['engine_version']} · {r['created']} · grid {r['grid']['res']} m · "
         f"layers: {', '.join(l['name'] for l in r['design']['layers'])} (see ASSUMPTIONS.md)_", "",
         "## Status per flight (vs design)", "",
         "| Flight | Road finished | Fill still missing (to subgrade) | Cut still to do (above design) | " +
         " | ".join(f"{l['name']} missing" for l in r["design"]["layers"]) + " | Added above design (stock/preload) | Zones (added) |",
         "|---|---|---|---|" + "---|" * len(r["design"]["layers"]) + "---|---|"]
    for d, s in r["flights"].items():
        rem = s["remaining"]
        L.append(f"| {d} | {s['road_finished_pct']} % of {s['road_area_m2']:,} m² | {rem['earthworks_to_subgrade_m3']:,} m³ | "
                 f"{rem['cut_still_to_do_above_design_m3']:,} m³ | " +
                 " | ".join(f"{rem[l['name'] + '_missing_m3']:,} m³" for l in r["design"]["layers"]) +
                 f" | {rem['added_above_design_m3']:,} m³ | {s['above_design_zones']} ({s['above_design_added_zones']}) |")
    activity = r.get("earthwork_activity") or quantities.earthwork_activity(r)
    L += ["", "## Earthworks across surveys", "",
          "| Survey interval | Fill placed (m³) | Excavation (m³) | Cut + fill activity (m³) |",
          "|---|---:|---:|---:|"]
    for phase in activity["phases"]:
        L.append(f"| {phase['start']} → {phase['end']} | {phase['fill_m3']:,} | {phase['cut_m3']:,} | {phase['gross_activity_m3']:,} |")
    total = activity["totals"]
    L += [f"| **All measured phases** | **{total['fill_m3']:,}** | **{total['cut_m3']:,}** | **{total['gross_activity_m3']:,}** |",
          "", f"Excavation includes {total['cut_below_subgrade_m3']:,} m³ below design subgrade and "
          f"{total['cut_above_subgrade_m3']:,} m³ above it, where the removed material may include old pavement. "
          "The totals cover measured in-place work inside the design footprint. Material dug and placed elsewhere contributes "
          "to both operations. Work reversed between survey dates can be invisible."]
    for key, iv in r["intervals"].items():
        b = iv["bias"]
        L += ["", f"## Interval {key}", "",
              f"Vertical bias removed: {b['bias_m']*100:+.1f} cm (NMAD {b['nmad_m']*100:.1f} cm on {b['area_m2']/1e4:.1f} ha of hard stable "
              f"surface). Valid design area {iv['valid_area_m2']:,.0f} m²; bridges masked {iv['bridge_masked_m2']:,.0f} m²; "
              f"cells filled from nearby observations {iv['filled_vehicle_cells_m2']:,.0f} m².", "",
              "| Item | Quantity | ± | Range | Billable | Assumptions |", "|---|---|---|---|---|---|"]
        for it in iv["items"]:
            rng = f"{it['range'][0]:,} – {it['range'][1]:,}" if it["range"] else ""
            unc = f"{it['uncertainty']:,}" if it["uncertainty"] is not None else ""
            L.append(f"| {it['item']} | {it['value']:,} {it['unit']} | {unc} | {rng} | {'yes' if it['billable'] else 'no (flag)'} | "
                     f"{', '.join(it['assumptions'])} |")
    L += ["", "## Measurement accuracy", "",
          "Volume ± values combine a common vertical error over the item footprint with independent errors across spatial blocks (U1). "
          "Layer ranges vary assumed thickness. Area ranges shift the later flight vertically. "
          "The table below separately varies the allowable shortfall below the design surface on both dates.", "",
          "| Interval | Exterior block scale / height scatter | Common term | Road finished in both flights, median change | Newly finished road by shortfall |",
          "|---|---|---|---|---|"]
    for key, iv in r["intervals"].items():
        u = iv["bias"]["volume_uncertainty"]
        check = iv["finished_road_check"]
        median = f"{check['median_cm']:+.2f} cm over {check['area_m2']:,.0f} m²" if check["median_cm"] is not None else "No shared observed road"
        scenarios = ", ".join(f"{s['shortfall_m']*100:g} cm → {s['newly_finished_m2']:,.0f} m²" for s in iv["finished_sensitivity"])
        source = "fallback" if u["block_fallback"] else f"{u['n_reference_blocks']} blocks"
        L.append(f"| {key} | {u['block_size_m']:g} m / {u['block_sigma_m']*100:.2f} cm ({source}) | "
                 f"{u['common_sigma_m']*100:.2f} cm | {median} | {scenarios} |")
    L += ["", "The cause of the in-work-area road offset remains open (A3, L4, L5). "
          "Lowering beneath disappeared tall objects is held for site review. The earlier ground there was interpolated."]
    if "validation" in r:
        check = r["validation"]
        L += ["", f"The latest surface within 15 cm of design has a median offset of {check['finished_vs_design']['median_cm']:+.2f} cm.",
              "", "| Injection | Sites | Expected (m³) | Median recovered (m³) | 5th–95th percentile (m³) |",
              "|---|---:|---:|---:|---:|"]
        for name, sample in check["injection"].items():
            expected = sample["true_m3"] * sample["expected_fraction"]
            lo, hi = sample["recovered_p05_p95_m3"]
            L.append(f"| {name} | {sample['sites']} | {expected:g} | {sample['recovered_median_m3']:g} | {lo:g} … {hi:g} |")
        L += ["", "[Full accuracy checks and method sensitivity](validation/accuracy.md)"]
    L += ["", "[Printable site report](site_report.pdf) · [Quantity workbook](quantities.xlsx) · [Spatial overview](overview.png) · [100 m survey squares](survey_squares.geojson)"]
    L += ["", "_Exploration-grade engine output. Numbers depend on the open assumptions in ASSUMPTIONS.md "
          "(layer thickness L1, surface course L4, scope D3, measurement rules B2)._"]
    return "\n".join(L) + "\n"
