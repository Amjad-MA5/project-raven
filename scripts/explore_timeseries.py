"""Object-level view of the same places on all 3 dates (point-cloud colour at 0.1 m) + the 2026-11-05 ortho,
and registration check ortho <-> point cloud (2026-11-05) by phase correlation at 0.1 m.
Outputs: explore/figs/timeseries_<box>.png, explore/ortho_pc_registration.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from scipy import ndimage
from skimage.registration import phase_cross_correlation

ORTHO = "data/raw/challenges/eyes-in-the-sky/orthophotos/K158_2026-11-05.tif"
BOXES = ["junction_nw", "interchange_n_terminal", "interchange_s_terminal", "road_mid"]
DATES = ["2025-01-22", "2026-01-15", "2026-11-05"]
C = Path("explore/cache")


def fill(a):
    m = ~np.isfinite(a)
    if m.any():
        a = a[tuple(ndimage.distance_transform_edt(m, return_distances=False, return_indices=True))]
    return a


def main():
    reg = {}
    with rasterio.open(ORTHO) as src:
        for bx in BOXES:
            t = {d: np.load(C / f"tile_{bx}_{d}.npz") for d in DATES}
            x0, y0, x1, y1 = t[DATES[0]]["box"]; r = float(t[DATES[0]]["res"])
            H, W = t[DATES[0]]["z"].shape
            o = src.read((1, 2, 3), window=from_bounds(x0, y0, x1, y1, transform=src.transform),
                         out_shape=(3, H, W), resampling=Resampling.average)
            # registration: ortho gray vs point-cloud gray (same date)
            pc = t["2026-11-05"]["rgb"].astype(float).mean(0); pc[t["2026-11-05"]["count"] == 0] = np.nan
            og = o.astype(float).mean(0)
            res = []
            for i in range(2):
                for j in range(2):
                    sl = (slice(i * H // 2, (i + 1) * H // 2), slice(j * W // 2, (j + 1) * W // 2))
                    a_ = fill(pc[sl]); b_ = og[sl]
                    a_ = a_ - ndimage.gaussian_filter(a_, 15); b_ = b_ - ndimage.gaussian_filter(b_, 15)
                    sh, err, _ = phase_cross_correlation(a_, b_, upsample_factor=20, normalization=None)
                    res.append((round(float(-sh[1] * r), 3), round(float(sh[0] * r), 3)))
            dE = np.median([v[0] for v in res]); dN = np.median([v[1] for v in res])
            reg[bx] = dict(quadrant_shifts_dE_dN_m=res, median_dE_m=float(dE), median_dN_m=float(dN))
            # figure
            fig, ax = plt.subplots(1, 5, figsize=(30, 6.6))
            for a_, d in zip(ax, DATES):
                a_.imshow(np.moveaxis(t[d]["rgb"], 0, -1), extent=[x0, x1, y0, y1]); a_.set_title(f"{d} – point-cloud colour (10 cm)")
            ax[3].imshow(np.moveaxis(o, 0, -1), extent=[x0, x1, y0, y1]); ax[3].set_title("2026-11-05 – ORTHO resampled to 10 cm")
            dz = t["2026-11-05"]["z"] - t["2026-01-15"]["z"]
            im = ax[4].imshow(dz, cmap="RdBu_r", vmin=-1, vmax=1, extent=[x0, x1, y0, y1]); plt.colorbar(im, ax=ax[4], fraction=0.04)
            ax[4].set_title("height change 2026-01-15 → 2026-11-05 [m]")
            for a_ in ax:
                a_.ticklabel_format(useOffset=False, style="plain"); a_.tick_params(labelsize=7)
            fig.suptitle(f"{bx}: same 200 m × 200 m on all dates · ortho↔PC shift median dE {dE*100:.1f} cm, dN {dN*100:.1f} cm")
            fig.tight_layout(); fig.savefig(f"explore/figs/timeseries_{bx}.png", dpi=60); plt.close(fig)
            print(bx, reg[bx], flush=True)
    Path("explore/ortho_pc_registration.json").write_text(json.dumps(reg, indent=1))


if __name__ == "__main__":
    main()
