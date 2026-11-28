"""Tile the orthophoto along the road corridor (OKD + 2 m) for labelling / detection.
Writes out/tiles.csv (all corridor tiles) and out/tiles/*.png + out/tiles_sheet.png (a random sample on road edges).
Usage: python ortho_tiles.py <ortho.tif> [n_sample]"""
import sys, csv, pathlib, numpy as np, rasterio
from rasterio.windows import from_bounds
from scipy import ndimage
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORTHO, NS = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16
OUT = pathlib.Path(__file__).parent / "out"; TD = OUT / "tiles"; TD.mkdir(exist_ok=True)
d = np.load(OUT / "design_rasters.npz"); X0, Y0 = d["grid"][:2]
okd = np.isfinite(d["okd"])
corr = ndimage.binary_dilation(okd, iterations=2)          # road top + 2 m buffer (1 m cells)
edge = okd & ~ndimage.binary_erosion(okd)                   # road outline = kerb / gully line
T = 16                                                      # 16 m tile ~ 643 px at 2.49 cm

rows = []
ys, xs = np.where(corr)
for r0 in range(ys.min() // T * T, ys.max() + 1, T):
    for c0 in range(xs.min() // T * T, xs.max() + 1, T):
        n = corr[r0:r0 + T, c0:c0 + T].sum()
        if n: rows.append((len(rows), X0 + c0, Y0 + r0, int(n), int(edge[r0:r0 + T, c0:c0 + T].sum())))
with open(OUT / "tiles.csv", "w", newline="") as f:
    csv.writer(f).writerows([("tile_id", "x_min", "y_min", "corridor_m2", "edge_m2"), *rows])
print(f"corridor {corr.sum()/1e4:.2f} ha -> {len(rows)} tiles of {T} m; {sum(r[4] > 0 for r in rows)} touch the road edge")

rng = np.random.default_rng(0)
pick = rng.choice([r for r in rows if r[4] > 20], NS, replace=False)
fig, axes = plt.subplots(4, int(np.ceil(NS / 4)), figsize=(16, 16))
with rasterio.open(ORTHO) as s:
    for ax, (tid, x, y, _, _) in zip(axes.flat, pick):
        a = s.read(window=from_bounds(x, y, x + T, y + T, s.transform))  # RGBA, full resolution
        rgb = np.moveaxis(a[:3], 0, -1)
        plt.imsave(TD / f"tile_{int(tid):05d}.png", rgb)
        ax.imshow(rgb); ax.set_title(f"{int(tid)}  E{x:.0f} N{y:.0f}  alpha0 {np.mean(a[3] == 0):.0%}", fontsize=8); ax.set_axis_off()
fig.savefig(OUT / "tiles_sheet.png", dpi=80, bbox_inches="tight")
print(f"sample tile shape {rgb.shape}")
