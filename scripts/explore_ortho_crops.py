"""Step 7 – browse full-resolution ortho crops to find target objects.
Mode 'grid':  random crops inside the design road area (OKD) + junction -> contact sheets explore/figs/browse_<i>.png
Mode 'crop':  python scripts/explore_ortho_crops.py crop <name> <E> <N> <size_m> [class]
              -> explore/samples/<class>/<name>.png and prints pixel size
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.windows import from_bounds

sys.path.insert(0, "scripts")
from explore_ortho import open_ortho  # noqa: E402


def read(src, E, N, size):
    h = size / 2
    w = from_bounds(E - h, N - h, E + h, N + h, transform=src.transform)
    a = src.read(window=w, boundless=True, fill_value=0)
    return np.moveaxis(a[:3], 0, -1)


def grid(n_sheets=3, per=25, size=12.0, seed=1):
    with rasterio.open("explore/cache/design_OKD_0.5m.tif") as d:
        okd = d.read(1); tr = d.transform
    with rasterio.open("explore/cache/grid_2026-11-05_0.5m_count.tif") as d:
        cov = d.read(1) > 0
    rr, cc = np.nonzero(np.isfinite(okd) & cov)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(rr), n_sheets * per, replace=False)
    pts = [(tr.c + (cc[i] + 0.5) * 0.5, tr.f - (rr[i] + 0.5) * 0.5) for i in pick]
    src, _ = open_ortho()
    k = int(np.sqrt(per))
    for s in range(n_sheets):
        fig, ax = plt.subplots(k, k, figsize=(4 * k, 4 * k))
        for a, (E, N) in zip(ax.ravel(), pts[s * per:(s + 1) * per]):
            a.imshow(read(src, E, N, size)); a.set_title(f"{E:.0f} {N:.0f}", fontsize=8); a.axis("off")
        fig.suptitle(f"Ortho browse – random {size:.0f} m crops on design road (OKD) – sheet {s}")
        fig.tight_layout(); fig.savefig(f"explore/figs/browse_{s}.png", dpi=70); plt.close(fig)
        print("sheet", s, flush=True)


def crop(name, E, N, size, cls="misc"):
    src, _ = open_ortho()
    img = read(src, float(E), float(N), float(size))
    out = Path("explore/samples") / cls; out.mkdir(parents=True, exist_ok=True)
    plt.imsave(out / f"{name}.png", img)
    print(name, img.shape, "px; GSD", src.res[0])


if __name__ == "__main__":
    if sys.argv[1] == "grid":
        grid()
    else:
        crop(*sys.argv[2:])
