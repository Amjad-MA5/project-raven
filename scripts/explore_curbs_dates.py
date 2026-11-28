"""Curb candidates from the point cloud on ALL dates (10 cm tiles of 4 boxes), restricted to design road footprint + 2 m.
Step detector: height range over 0.3 m in [6, 25] cm AND that step is most of the range over 1.1 m (=step, not slope).
Skeleton length ≈ curb length (both curb faces may count -> upper bound). EXPLORATION ONLY.
Output: explore/figs/curbs_dates.png, explore/curbs_dates.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage
from skimage.morphology import remove_small_objects, skeletonize

C = Path("explore/cache")
BOXES = ["junction_nw", "interchange_n_terminal", "interchange_s_terminal", "road_mid"]
DATES = ["2025-01-22", "2026-01-15", "2026-11-05"]


def road_mask(box, shape, res):
    with rasterio.open(C / "design_OKD_0.5m.tif") as s:
        okd = s.read(1); src_tr = s.transform; crs = s.crs
    m = np.isfinite(okd).astype(np.uint8)
    m = ndimage.binary_dilation(m, iterations=4).astype(np.uint8)  # +2 m
    dst = np.zeros(shape, np.uint8)
    reproject(m, dst, src_transform=src_tr, src_crs=crs, dst_transform=from_origin(box[0], box[3], res, res), dst_crs=crs,
              resampling=Resampling.nearest)
    return dst.astype(bool)


def detect(z):
    zf = np.where(np.isfinite(z), z, np.nan)
    zf = ndimage.generic_filter(zf, np.nanmedian, size=3, mode="nearest") if np.isnan(zf).mean() > 0.3 else ndimage.median_filter(np.nan_to_num(zf, nan=np.nanmedian(zf)), 3)
    small = ndimage.maximum_filter(zf, 3) - ndimage.minimum_filter(zf, 3)
    large = ndimage.maximum_filter(zf, 11) - ndimage.minimum_filter(zf, 11)
    m = (small >= 0.06) & (small <= 0.25) & (small > 0.6 * large)
    m = remove_small_objects(m, 40)
    return skeletonize(m)


def main():
    out = {}
    fig, ax = plt.subplots(len(BOXES), 3, figsize=(21, 7 * len(BOXES)))
    for i, bx in enumerate(BOXES):
        for j, d in enumerate(DATES):
            t = np.load(C / f"tile_{bx}_{d}.npz"); z = t["z"]; box = t["box"]; res = float(t["res"])
            rm = road_mask(box, z.shape, res)
            sk = detect(z) & rm
            L = float(sk.sum() * res * 1.1)  # ~ length (diagonal steps ×1.1)
            out.setdefault(bx, {})[d] = round(L)
            a_ = ax[i, j]
            a_.imshow(np.moveaxis(t["rgb"], 0, -1), extent=[box[0], box[2], box[1], box[3]])
            yy, xx = np.nonzero(sk)
            a_.scatter(box[0] + xx * res, box[3] - yy * res, s=0.3, c="red")
            a_.set_title(f"{bx} {d}: step-line length ≈ {L:.0f} m (inside road+2 m)", fontsize=10); a_.tick_params(labelsize=7)
            a_.ticklabel_format(useOffset=False, style="plain")
        print(bx, out[bx], flush=True)
    fig.tight_layout(); fig.savefig("explore/figs/curbs_dates.png", dpi=55); plt.close(fig)
    Path("explore/curbs_dates.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
