"""P1 pipeline: ingest -> clean surfaces -> alignment -> layer model -> quantities + flags -> outputs."""
from __future__ import annotations

import csv
import json
import logging
import platform
import subprocess
import time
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


def run(cfg, out_dir: Path | None = None, force_ingest: bool = False) -> Path:
    t0 = time.time()
    grid = Grid.from_config(cfg)
    inputs = ingest(cfg, force=force_ingest)
    out = out_dir or cfg.outputs_dir / f"run_{datetime.now():%Y%m%d-%H%M%S}"
    (out / "rasters").mkdir(parents=True, exist_ok=True); (out / "zones").mkdir(exist_ok=True)

    model = build_model(design_io.load_design(cfg, grid), cfg)
    surfaces = {d: clean_surface(pc_io.load_flight(cfg, grid, d), grid, cfg) for d in cfg.dates}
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
        items, extra = quantities.interval(surfaces[A], surfaces[B], bias, model, bridge, grid, cfg)
        z_out, _ = flags.outside_design(surfaces[A], surfaces[B], bias["bias_m"], model, grid, cfg)
        (out / "zones" / f"outside_design_{A}_{B}.geojson").write_text(json.dumps(z_out))
        for name, arr in extra["rasters"].items():
            grid.write(out / "rasters" / f"{name}_{A}_{B}.tif", arr)
        od = z_out["features"]
        items.append(quantities.item("Change OUTSIDE design area – fill", "m3", sum(f["properties"]["fill_m3"] for f in od),
                                     billable=False, assumptions=["D3"], note=f"{len(od)} zones to review"))
        items.append(quantities.item("Change OUTSIDE design area – cut", "m3", sum(f["properties"]["cut_m3"] for f in od),
                                     billable=False, assumptions=["D3"]))
        report["intervals"][key] = dict(items=items, **extra["info"], outside_design_zones=len(od))
        rows += [dict(interval=key, **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in it.items()}) for it in items]
        log.info("interval %s done: bias %.3f m", key, bias["bias_m"])
    report["inputs"] = inputs
    report["run"] = dict(seconds=round(time.time() - t0, 1), git=_git_rev(cfg.root), python=platform.python_version(),
                         config=cfg.raw)
    (out / "quantities.json").write_text(json.dumps(report, indent=1, default=float))
    with open(out / "quantities.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    (out / "summary.md").write_text(summary_md(report))
    from raven.qa import overview
    overview(out, grid, cfg.dates, report)
    latest = cfg.outputs_dir / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(out.resolve(), target_is_directory=True)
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
    for key, iv in r["intervals"].items():
        b = iv["bias"]
        L += ["", f"## Interval {key}", "",
              f"Vertical bias removed: {b['bias_m']*100:+.1f} cm (NMAD {b['nmad_m']*100:.1f} cm on {b['area_m2']/1e4:.1f} ha of hard stable "
              f"surface). Valid design area {iv['valid_area_m2']:,.0f} m²; bridges masked {iv['bridge_masked_m2']:,.0f} m²; "
              f"vehicle cells filled {iv['filled_vehicle_cells_m2']:,.0f} m².", "",
              "| Item | Quantity | ± | Range | Billable | Assumptions |", "|---|---|---|---|---|---|"]
        for it in iv["items"]:
            rng = f"{it['range'][0]:,} – {it['range'][1]:,}" if it["range"] else ""
            unc = f"{it['uncertainty']:,}" if it["uncertainty"] is not None else ""
            L.append(f"| {it['item']} | {it['value']:,} {it['unit']} | {unc} | {rng} | {'yes' if it['billable'] else 'no (flag)'} | "
                     f"{', '.join(it['assumptions'])} |")
    L += ["", "_Exploration-grade engine output. Numbers depend on the open assumptions in ASSUMPTIONS.md "
          "(layer thickness L1, surface course L4, scope D3, measurement rules B2)._"]
    return "\n".join(L) + "\n"
