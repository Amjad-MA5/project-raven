"""Step 2/3 visuals from the common 0.5 m grids:
  explore/figs/pc_<date>_top.png      RGB | hillshade+height | point count
  explore/figs/dsm_<date>_thumb.png   hillshade + colour-mapped height
  explore/figs/footprints.png         coverage of all flights + design EP outline, overlap areas
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import LightSource

sys.path.insert(0, "scripts")
C = Path("explore/cache"); F = Path("explore/figs")
DATES = ["2025-01-22", "2026-01-15", "2026-11-05"]
RES = "0.5m"
DESIGN = "data/raw/challenges/eyes-in-the-sky/design/K158N-DGM-EP-V31.xml"


def rd(date, name, dec=1):
    with rasterio.open(C / f"grid_{date}_{RES}_{name}.tif") as s:
        out = (s.count, s.height // dec, s.width // dec)
        a = s.read(out_shape=out, resampling=rasterio.enums.Resampling.nearest)
        return (a[0] if s.count == 1 else a), s.bounds


def hillshade(z, res):
    zf = np.where(np.isfinite(z), z, np.nanmedian(z))
    return LightSource(azdeg=315, altdeg=45).hillshade(zf, vert_exag=3, dx=res, dy=res)


def main():
    dec = 2  # 1 m display pixels
    masks = {}
    from explore_design import parse
    _, surf = parse(DESIGN)
    bnds = surf[0][3]
    for d in DATES:
        rgb, b = rd(d, "rgb", dec); z, _ = rd(d, "zmax", dec); cnt, _ = rd(d, "count", dec)
        ext = [b.left, b.right, b.bottom, b.top]
        valid = np.isfinite(z); masks[d] = valid
        lo, hi = np.nanpercentile(z, [1, 99])
        fig, ax = plt.subplots(1, 3, figsize=(27, 10))
        ax[0].imshow(np.moveaxis(rgb, 0, -1), extent=ext); ax[0].set_title(f"{d} – point colour (1 m)")
        hs = hillshade(z, 0.5 * dec)
        ax[1].imshow(hs, cmap="gray", extent=ext)
        im = ax[1].imshow(np.ma.masked_invalid(z), cmap="terrain", vmin=lo, vmax=hi, alpha=0.55, extent=ext)
        plt.colorbar(im, ax=ax[1], fraction=0.04, label="z max [m]"); ax[1].set_title(f"{d} – DSM (z max) hillshade")
        im = ax[2].imshow(np.ma.masked_equal(cnt, 0) * 4, cmap="viridis", vmax=np.percentile(cnt[cnt > 0] * 4, 99), extent=ext)
        plt.colorbar(im, ax=ax[2], fraction=0.04, label="pts / m² (from 0.5 m cells)"); ax[2].set_title(f"{d} – point density")
        for a in ax:
            for _, bb in bnds:
                a.plot(bb[:, 0], bb[:, 1], "r-", lw=0.6)
            a.set_aspect("equal"); a.ticklabel_format(useOffset=False, style="plain")
        fig.tight_layout(); fig.savefig(F / f"pc_{d}_top.png", dpi=110); plt.close(fig)
        # standalone dsm thumb
        fig, a = plt.subplots(figsize=(12, 12))
        a.imshow(hs, cmap="gray", extent=ext)
        im = a.imshow(np.ma.masked_invalid(z), cmap="terrain", vmin=lo, vmax=hi, alpha=0.55, extent=ext)
        plt.colorbar(im, ax=a, fraction=0.04, label="z [m]"); a.set_title(f"DSM {d} (from point cloud, z max, 1 m)")
        a.ticklabel_format(useOffset=False, style="plain"); fig.tight_layout()
        fig.savefig(F / f"dsm_{d}_thumb.png", dpi=110); plt.close(fig)
        print("done", d, flush=True)

    # footprints / overlap
    px = (0.5 * dec) ** 2
    stats = {d: float(m.sum() * px) for d, m in masks.items()}
    pairs = {}
    for i, a in enumerate(DATES):
        for bb in DATES[i + 1:]:
            pairs[f"{a}&{bb}"] = float((masks[a] & masks[bb]).sum() * px)
    pairs["all3"] = float((masks[DATES[0]] & masks[DATES[1]] & masks[DATES[2]]).sum() * px)
    fig, a = plt.subplots(figsize=(12, 12))
    cols = ["tab:blue", "tab:orange", "tab:green"]
    for d, c in zip(DATES, cols):
        a.contour(masks[d].astype(float), levels=[0.5], colors=[c], extent=ext, origin="upper", linewidths=0.8)
        a.plot([], [], color=c, label=f"{d}: {stats[d]/1e6:.3f} km²")
    for _, bb in bnds:
        a.plot(bb[:, 0], bb[:, 1], "r-", lw=0.6)
    a.plot([], [], "r-", label="design EP boundary")
    a.legend(loc="upper right"); a.set_aspect("equal"); a.ticklabel_format(useOffset=False, style="plain")
    a.set_title("Flight coverage footprints\n" + ", ".join(f"{k}: {v/1e6:.3f} km²" for k, v in pairs.items()), fontsize=9)
    fig.tight_layout(); fig.savefig(F / "footprints.png", dpi=120); plt.close(fig)
    out = dict(coverage_m2=stats, overlap_m2=pairs)
    Path("explore/footprints.json").write_text(json.dumps(out, indent=1)); print(out)


if __name__ == "__main__":
    main()
