"""QA overview image for a run: build state per flight + flagged zones, and change per interval."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from shapely.geometry import shape

from raven.grid import Grid

ROAD_COLS = [(0.78, 0.2, 0.2), (0.91, 0.55, 0.2), (0.87, 0.77, 0.55), (0.16, 0.16, 0.18), (0.55, 0.31, 0.8)]
SIDE_COLS = [(0.95, 0.75, 0.75), (0.96, 0.87, 0.7), (0.6, 0.8, 0.55), (0.75, 0.6, 0.9)]


def _outline(ax, geojson: Path, color):
    if not geojson.exists():
        return
    for f in json.loads(geojson.read_text())["features"]:
        g = shape(f["geometry"])
        for p in getattr(g, "geoms", [g]):
            x, y = p.exterior.xy
            ax.plot(x, y, color=color, lw=0.8)


def overview(run_dir: Path, grid: Grid, dates: list, report: dict, view=(389700, 391750, 5881800, 5884350)):
    names = report["design"]["road_state_names"]
    ncol = len(dates)
    fig, ax = plt.subplots(2, ncol, figsize=(9 * ncol, 22))
    ext = [grid.bounds[0], grid.bounds[2], grid.bounds[1], grid.bounds[3]]
    for j, d in enumerate(dates):
        st = grid.read(run_dir / "rasters" / f"state_{d}.tif")
        img = np.ones(st.shape + (3,))
        for k in range(len(names)):
            img[st == k] = ROAD_COLS[min(k, len(ROAD_COLS) - 1)] if k < len(names) - 2 else (ROAD_COLS[3] if k == len(names) - 2 else ROAD_COLS[4])
        for k in range(4):
            img[st == 100 + k] = SIDE_COLS[k]
        a = ax[0, j]
        a.imshow(img[::2, ::2], extent=ext)
        _outline(a, run_dir / "zones" / f"above_design_{d}.geojson", "magenta")
        s = report["flights"][d]
        a.set_title(f"{d}: road finished {s['road_finished_pct']} % · added above design {s['remaining']['added_above_design_m3']:,} m³", fontsize=12)
        a.set_xlim(view[:2]); a.set_ylim(view[2:]); a.ticklabel_format(useOffset=False, style="plain")
    legend = [Patch(color=ROAD_COLS[0], label="road: below subgrade"), Patch(color=ROAD_COLS[1], label="road: subgrade reached"),
              Patch(color=ROAD_COLS[2], label="road: base complete"), Patch(color=ROAD_COLS[3], label="road: finished"),
              Patch(color=ROAD_COLS[4], label="road: above design"), Patch(color=SIDE_COLS[0], label="sides: below subgrade"),
              Patch(color=SIDE_COLS[1], label="sides: at subgrade"), Patch(color=SIDE_COLS[2], label="sides: topsoil"),
              Patch(edgecolor="magenta", fill=False, label="above-design zone")]
    ax[0, -1].legend(handles=legend, loc="upper right", fontsize=10)
    for j in range(ncol):
        if j >= len(dates) - 1:
            ax[1, j].axis("off"); continue
        A, B = dates[j], dates[j + 1]
        e = grid.read(run_dir / "rasters" / f"change_earthworks_{A}_{B}.tif")
        a = ax[1, j]
        im = a.imshow(e[::2, ::2], cmap="RdBu_r", vmin=-3, vmax=3, extent=ext)
        _outline(a, run_dir / "zones" / f"outside_design_{A}_{B}.geojson", "darkorange")
        it = {i["item"]: i for i in report["intervals"][f"{A}->{B}"]["items"]}
        a.set_title(f"{A} → {B}: earthworks change (m) · fill {it['Earthworks fill (below design subgrade)']['value']:,} m³\n"
                    f"orange = change OUTSIDE design ({report['intervals'][f'{A}->{B}']['outside_design_zones']} zones)", fontsize=12)
        a.set_xlim(view[:2]); a.set_ylim(view[2:]); a.ticklabel_format(useOffset=False, style="plain")
        plt.colorbar(im, ax=a, fraction=0.035)
    fig.tight_layout()
    fig.savefig(run_dir / "overview.png", dpi=60)
    plt.close(fig)
