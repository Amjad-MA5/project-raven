"""Compare the geometry-only layer model with the visible-pavement gate (V6) on both intervals.

Asphalt and 'finished' count only where the dated orthophoto (SegFly, raven fuse) shows pavement; a rise into
the asphalt band elsewhere is unbound base. Reports item deltas, where the January asphalt that survives the gate
lies (connected areas, to review phantom asphalt), and writes outputs/volumes/pavement_gate.json.

    .pixi/envs/default/bin/python -m scripts.validate_pavement_gate
"""
from __future__ import annotations

import json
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
from raven.surface_fusion import paved_mask

FUSION = Path("outputs/surface_fusion")


def main():
    cfg = load_config(); grid = Grid.from_config(cfg); ca = grid.cell_area
    model = build_model(design_io.load_design(cfg, grid), cfg)
    S = {d: clean_surface(pc_io.load_flight(cfg, grid, d), grid, cfg) for d in cfg.dates}
    bridge = flags.bridge_mask(model, grid, cfg, latest=S[cfg.dates[-1]])
    stable = stable_mask(model.work_area | bridge, grid, cfg)
    paved = {d: paved_mask(cfg, grid, d, run=FUSION / f"latest_{d}") for d in cfg.dates}
    out = dict(paved_m2={d: None if p is None else round(float((p & model.road & ~bridge).sum() * ca)) for d, p in paved.items()},
               intervals={})
    for A, B in cfg.intervals():
        bias = vertical_bias(S[A], S[B], stable, grid, cfg)
        it0, ex0 = quantities.interval(S[A], S[B], bias, model, bridge, grid, cfg)
        it1, ex1 = quantities.interval(S[A], S[B], bias, model, bridge, grid, cfg, paved_A=paved[A], paved_B=paved[B])
        v0 = {i["item"].strip(): i for i in it0}
        rows = []
        for i in it1:
            name = i["item"].strip(); a = v0.get(name)
            base = a["value"] if a else None
            rows.append(dict(item=name, unit=i["unit"], geometry_only=base, gated=i["value"],
                             delta=None if base is None or i["value"] is None else round(i["value"] - base, 1),
                             range=i["range"], uncertainty=i["uncertainty"]))
        # where does gated asphalt remain? connected areas, largest first (review list for phantom asphalt)
        asph = np.nan_to_num(ex1["rasters"]["change_asphalt"]) > 0.01
        lab, n = ndimage.label(ndimage.binary_closing(asph, iterations=2))
        idx = np.arange(1, n + 1)
        area = ndimage.sum(asph, lab, idx) * ca
        vol = ndimage.sum(np.nan_to_num(ex1["rasters"]["change_asphalt"]), lab, idx) * ca
        com = ndimage.center_of_mass(asph, lab, idx)
        order = np.argsort(-vol)
        zones = [dict(E=round(float(grid.xy(*com[k])[0])), N=round(float(grid.xy(*com[k])[1])),
                      area_m2=round(float(area[k])), asphalt_m3=round(float(vol[k]))) for k in order[:10]]
        total = float(vol.sum())
        out["intervals"][f"{A}->{B}"] = dict(items=rows, asphalt_zones=zones,
                                              largest_zone_share=round(float(vol[order[0]] / total), 3) if n else None)
        print(f"\n## {A} -> {B}   (paved masks: start {'yes' if paved[A] is not None else 'none'}, end {'yes' if paved[B] is not None else 'none'})")
        for r in rows:
            if r["unit"] in ("m3", "t", "m2") and (r["delta"] or "of which" in r["item"]):
                g0 = "–" if r["geometry_only"] is None else f"{r['geometry_only']:,}"
                d = "" if r["delta"] is None else f"{r['delta']:+,}"
                print(f"  {r['item'][:68]:68s} {r['unit']:3s} {g0:>10s} -> {r['gated']:>10,} {d:>9s}")
        print("  asphalt kept, largest areas:", zones[:5])
    Path("outputs/volumes").mkdir(parents=True, exist_ok=True)
    (Path("outputs/volumes") / "pavement_gate.json").write_text(json.dumps(out, indent=1, default=float))
    print("\npaved road m2 per date:", out["paved_m2"])


if __name__ == "__main__":
    main()
