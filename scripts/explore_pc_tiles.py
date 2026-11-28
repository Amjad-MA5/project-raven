"""Extract native-ish resolution tiles (default 0.1 m) from point clouds for named boxes.
Saves explore/cache/tile_<name>_<date>.npz (z mean, z min, rgb, count) and explore/figs/tile_<name>_<date>.png
Usage: python scripts/explore_pc_tiles.py <date> [res]
"""
import sys
from pathlib import Path

import laspy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource

BOXES = {  # name: (xmin, ymin, xmax, ymax)
    "junction_nw": (390050, 5883000, 390250, 5883200),
    "interchange_n_terminal": (390960, 5882560, 391160, 5882760),
    "interchange_s_terminal": (391150, 5882230, 391350, 5882430),
    "road_mid": (390450, 5882760, 390650, 5882960),
}
C = Path("explore/cache"); F = Path("explore/figs")


def main(date, res=0.1):
    acc = {}
    for k, (x0, y0, x1, y1) in BOXES.items():
        W, H = int((x1 - x0) / res), int((y1 - y0) / res)
        acc[k] = dict(W=W, H=H, z=np.zeros(W * H), zmin=np.full(W * H, np.inf, np.float32), c=np.zeros(W * H),
                      rgb=np.zeros((3, W * H)))
    with laspy.open(f"data/raw/challenges/eyes-in-the-sky/pointclouds/K158_{date}.laz",
                    laz_backend=laspy.LazBackend.LazrsParallel) as f:
        for ch in f.chunk_iterator(10_000_000):
            x, y = np.asarray(ch.x), np.asarray(ch.y)
            for k, (x0, y0, x1, y1) in BOXES.items():
                s = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
                if not s.any():
                    continue
                a = acc[k]
                idx = ((y1 - y[s]) / res).astype(int).clip(0, a["H"] - 1) * a["W"] + ((x[s] - x0) / res).astype(int).clip(0, a["W"] - 1)
                zz = np.asarray(ch.z)[s]
                a["z"] += np.bincount(idx, weights=zz, minlength=a["W"] * a["H"])
                np.minimum.at(a["zmin"], idx, zz.astype(np.float32))
                a["c"] += np.bincount(idx, minlength=a["W"] * a["H"])
                for j, cname in enumerate(("red", "green", "blue")):
                    a["rgb"][j] += np.bincount(idx, weights=np.asarray(getattr(ch, cname))[s], minlength=a["W"] * a["H"])
    ls = LightSource(315, 45)
    for k, a in acc.items():
        H, W = a["H"], a["W"]
        c = a["c"]; v = c > 0
        z = np.full(H * W, np.nan, np.float32); z[v] = a["z"][v] / c[v]
        zmin = np.where(v, a["zmin"], np.nan)
        rgb = np.zeros((3, H * W), np.uint8); rgb[:, v] = np.clip(a["rgb"][:, v] / c[v] / 257, 0, 255)
        z = z.reshape(H, W); rgb = rgb.reshape(3, H, W)
        np.savez_compressed(C / f"tile_{k}_{date}.npz", z=z, zmin=zmin.reshape(H, W), rgb=rgb, count=c.reshape(H, W),
                            box=np.array(BOXES[k]), res=res)
        x0, y0, x1, y1 = BOXES[k]
        fig, ax = plt.subplots(1, 2, figsize=(22, 11))
        ax[0].imshow(np.moveaxis(rgb, 0, -1), extent=[x0, x1, y0, y1]); ax[0].set_title(f"{k} {date} – RGB {res} m")
        zf = np.where(np.isfinite(z), z, np.nanmedian(z))
        ax[1].imshow(ls.hillshade(zf, vert_exag=4, dx=res, dy=res), cmap="gray", extent=[x0, x1, y0, y1])
        ax[1].set_title(f"{k} {date} – hillshade ×4 ({res} m)  pts/cell median {np.median(c[v]):.0f}")
        for a_ in ax:
            a_.ticklabel_format(useOffset=False, style="plain"); a_.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(F / f"tile_{k}_{date}.png", dpi=90); plt.close(fig)
        print("saved", k, date, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.1)
