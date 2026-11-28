"""Compare reference asphalt packages and directly observed earthworks for a frozen Raven run."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from raven.config import Config
from raven.engine.surface import clean_surface
from raven.grid import Grid
from raven.ingest.design import load_design
from raven.ingest.pointcloud import load_flight


def compare(run):
    report = json.loads((run / "quantities.json").read_text())
    cfg = Config(report["run"]["config"], Path(__file__).resolve().parents[1])
    grid = Grid.from_config(cfg)
    rasters = run / "rasters"
    design = load_design(cfg, grid)
    work = np.isfinite(design["subgrade"])
    ep = design["subgrade"][work]
    top = design["finished"][work]
    asphalt = cfg["layers"]["stack"][0]
    if asphalt["name"] != "asphalt":
        raise ValueError("This comparison requires asphalt as the top design band.")
    density = asphalt["density_t_m3"]
    baseline = float(asphalt["thickness"])
    # Example packages from the B85 Mönlas public design, Unterlage 14.3, pp. 9 and 15.
    thicknesses = sorted({0.22, 0.26, baseline})

    surfaces = {}
    for date in cfg.dates:
        surface = clean_surface(load_flight(cfg, grid, date), grid, cfg)
        state = grid.read(rasters / f"state_{date}.tif")[work]
        surfaces[date] = surface.z[work], ~surface.filled[work], state != 255
        del surface

    for start, end in cfg.intervals():
        interval = report["intervals"][f"{start}->{end}"]
        reference = {item["item"]: item["value"] for item in interval["items"]}
        a, direct_a, valid_a = surfaces[start]
        b, direct_b, valid_b = surfaces[end]
        b = b - interval["bias"]["bias_m"]
        valid = valid_a & valid_b
        direct = direct_a & direct_b
        gone = grid.read(rasters / f"disappeared_tall_objects_{start}_{end}.tif")[work] == 1
        depths = {
            "Earthworks fill (below design subgrade)": np.maximum(np.minimum(b, ep) - np.minimum(a, ep), 0),
            "Earthworks cut – total": np.where(gone, 0, np.maximum(a - b, 0)),
        }
        for label, depth in depths.items():
            total = depth[valid].sum(dtype=float) * grid.cell_area
            observed = depth[valid & direct].sum(dtype=float) * grid.cell_area
            if abs(total - reference[label]) > 1:
                raise ValueError(f"{label} does not reconcile to the frozen report for {start} to {end}")
            yield start, end, label, "", round(total, 2), "", round(observed, 2)

        road = valid & np.isfinite(top)
        for thickness in thicknesses:
            floor = np.maximum(ep[road], top[road] - thickness)
            # Difference between amounts of the design band occupied at each date.
            occupied_a = np.clip(a[road], floor, top[road])
            occupied_b = np.clip(b[road], floor, top[road])
            placed = np.maximum(occupied_b - occupied_a, 0)
            volume = placed.sum(dtype=float) * grid.cell_area
            mass = volume * density
            if thickness == baseline and (abs(volume - reference["Asphalt placed"]) > 1 or
                                          abs(mass - reference["Asphalt placed (mass)"]) > 1):
                raise ValueError(f"Configured asphalt band does not reconcile for {start} to {end}")
            observed = placed[direct[road]].sum(dtype=float) * grid.cell_area
            yield start, end, "Asphalt placed", thickness, round(volume, 2), round(mass, 2), round(observed, 2)


if __name__ == "__main__":
    run = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/latest").resolve()
    rows = list(compare(run))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("start", "end", "item", "asphalt_package_m", "total_m3", "estimated_t", "direct_both_dates_m3"))
    writer.writerows(rows)
