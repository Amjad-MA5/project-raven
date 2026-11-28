"""Full-data pass on the LOCAL orthophoto.
 1) valid coverage (alpha) at ~20 cm; compare with point-cloud coverage + design EP area
 2) ortho resampled onto the COMMON 0.5 m point-cloud grid -> explore/cache/ortho_0.5m_rgba.tif (pixel-aligned with grids)
 3) tile counts (640 px native tiles, 0 % and 20 % overlap) for whole ortho / valid / road corridor
 4) sharpness sample (Laplacian variance) on random native tiles inside the corridor
Outputs: explore/ortho_full.json, explore/figs/ortho_coverage.png, explore/figs/ortho_sharpness.png
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.windows import Window, from_bounds
from shapely.geometry import Polygon
from shapely.ops import unary_union

sys.path.insert(0, "scripts")
from explore_design import parse  # noqa: E402

ORTHO = "data/raw/challenges/eyes-in-the-sky/orthophotos/K158_2026-11-05.tif"
DESIGN = "data/raw/challenges/eyes-in-the-sky/design/"
GX0, GY0, GX1, GY1 = 389098.0, 5881754.0, 391740.0, 5884564.0  # common 0.5 m grid
C = Path("explore/cache"); F = Path("explore/figs")


def polys(xml, buf=0.0):
    _, surf = parse(DESIGN + xml)
    return unary_union([Polygon(b[:, :2]).buffer(0).buffer(buf) for t, b in surf[0][3] if t == "outer"])


def block_sums(mask, k, stride):
    """sum of mask over k×k blocks at given stride (integral image)"""
    ii = np.pad(mask.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    r = np.arange(0, mask.shape[0] - k + 1, stride); c = np.arange(0, mask.shape[1] - k + 1, stride)
    R, Cc = np.meshgrid(r, c, indexing="ij")
    return ii[R + k, Cc + k] - ii[R, Cc + k] - ii[R + k, Cc] + ii[R, Cc]


def main():
    out = {}
    ep = polys("K158N-DGM-EP-V31.xml"); okd = polys("K158N-DGM-OKD-V2.xml")
    corridor = ep.buffer(10)
    with rasterio.open(ORTHO) as src:
        res = src.res[0]
        out["native"] = dict(width=src.width, height=src.height, gsd_m=res, gigapixels=src.width * src.height / 1e9)
        # 1) alpha at 1/8 (~20 cm)
        D = 8
        H8, W8 = src.height // D, src.width // D
        alpha = src.read(4, out_shape=(H8, W8), resampling=Resampling.nearest)
        tr8 = src.transform * Affine.scale(src.width / W8, src.height / H8)
        valid = alpha > 0
        px8 = (res * src.width / W8) ** 2
        out["valid_area_km2"] = float(valid.sum() * px8 / 1e6)
        out["valid_gigapixels_native"] = float(valid.sum() * D * D / 1e9)
        corr = rasterize([(corridor, 1)], out_shape=(H8, W8), transform=tr8).astype(bool)
        epm = rasterize([(ep, 1)], out_shape=(H8, W8), transform=tr8).astype(bool)
        okm = rasterize([(okd, 1)], out_shape=(H8, W8), transform=tr8).astype(bool)
        out["design_EP_area_km2"] = float(epm.sum() * px8 / 1e6)
        out["EP_covered_by_ortho_pct"] = float((epm & valid).sum() / epm.sum() * 100)
        out["OKD_covered_by_ortho_pct"] = float((okm & valid).sum() / okm.sum() * 100)
        # 3) tile counts: 640 px native = 80 px at 1/8
        k = 640 // D
        tiles = {}
        for name, stride in (("no_overlap", k), ("overlap20", int(k * 0.8))):
            vs = block_sums(valid, k, stride) / (k * k)
            cs = block_sums(corr & valid, k, stride) / (k * k)
            tiles[name] = dict(grid_total=int(vs.size), valid_ge_5pct=int((vs >= 0.05).sum()),
                               valid_ge_50pct=int((vs >= 0.5).sum()), corridor_ge_5pct=int((cs >= 0.05).sum()))
        out["tiles_640px"] = tiles
        out["tile_640px_size_m"] = 640 * res
        # 2) ortho on the common 0.5 m grid
        H, W = int(round((GY1 - GY0) / 0.5)), int(round((GX1 - GX0) / 0.5))
        win = from_bounds(GX0, GY0, GX1, GY1, transform=src.transform)
        g = src.read(window=win, out_shape=(4, H, W), resampling=Resampling.average)
        prof = dict(driver="GTiff", width=W, height=H, count=4, dtype="uint8", crs=src.crs,
                    transform=from_bounds_transform(), compress="deflate", tiled=True)
        with rasterio.open(C / "ortho_0.5m_rgba.tif", "w", **prof) as d:
            d.write(g)
        with rasterio.open(C / "grid_2026-11-05_0.5m_count.tif") as s:
            pcv = s.read(1) > 0
        ov = g[3] > 127
        out["ortho_vs_pc_2026-11-05_on_0.5m_grid_km2"] = dict(
            ortho_only=float((ov & ~pcv).sum() * 0.25 / 1e6), pc_only=float((~ov & pcv).sum() * 0.25 / 1e6),
            both=float((ov & pcv).sum() * 0.25 / 1e6))
        # 4) sharpness on random native tiles in corridor
        rng = np.random.default_rng(0)
        vs = block_sums(corr & valid, k, k) / (k * k)
        rr, cc = np.nonzero(vs >= 0.99)
        pick = rng.choice(len(rr), min(200, len(rr)), replace=False)
        sharp = []
        for i in pick:
            r0, c0 = rr[i] * k * D, cc[i] * k * D
            a = src.read((1, 2, 3), window=Window(c0, r0, 640, 640))
            gry = cv2.cvtColor(np.moveaxis(a, 0, -1), cv2.COLOR_RGB2GRAY)
            lv = cv2.Laplacian(gry, cv2.CV_64F).var()
            half = cv2.resize(cv2.resize(gry, (320, 320), interpolation=cv2.INTER_AREA), (640, 640), interpolation=cv2.INTER_LINEAR)
            # energy lost by halving the resolution: ~0 means the image is no sharper than 5 cm
            hf = float(np.mean((gry.astype(float) - half) ** 2) / (gry.var() + 1e-9))
            E, N = src.xy(r0 + 320, c0 + 320)
            sharp.append((lv, hf, E, N, np.moveaxis(a, 0, -1)))
        lvs = np.array([s[0] for s in sharp]); hfs = np.array([s[1] for s in sharp])
        out["sharpness"] = dict(n=len(sharp), laplacian_var_p10_p50_p90=[float(v) for v in np.percentile(lvs, [10, 50, 90])],
                                hf_energy_share_p10_p50_p90=[float(v) for v in np.percentile(hfs, [10, 50, 90])])
        order = np.argsort(lvs)
        fig, ax = plt.subplots(2, 5, figsize=(20, 8.5))
        for a_, j in zip(ax[0], order[:5]):
            a_.imshow(sharp[j][4]); a_.set_title(f"BLURRIEST lapvar {sharp[j][0]:.0f}\n{sharp[j][2]:.0f} {sharp[j][3]:.0f}", fontsize=8); a_.axis("off")
        for a_, j in zip(ax[1], order[-5:]):
            a_.imshow(sharp[j][4]); a_.set_title(f"SHARPEST lapvar {sharp[j][0]:.0f}\n{sharp[j][2]:.0f} {sharp[j][3]:.0f}", fontsize=8); a_.axis("off")
        fig.suptitle("Ortho sharpness – random 640 px native tiles (16 m) in the corridor"); fig.tight_layout()
        fig.savefig(F / "ortho_sharpness.png", dpi=70); plt.close(fig)
        # coverage figure
        b = src.bounds
        fig, a_ = plt.subplots(figsize=(11, 11))
        show = np.zeros((H8, W8, 3), np.uint8); show[valid] = (90, 90, 90); show[valid & corr] = (40, 120, 200); show[valid & okm] = (240, 200, 40)
        a_.imshow(show[::2, ::2], extent=[b.left, b.right, b.bottom, b.top])
        a_.set_title(f"Ortho valid {out['valid_area_km2']:.2f} km² (grey) · corridor = EP+10 m (blue) · design road OKD (yellow)\n"
                     f"640 px tiles: {tiles['no_overlap']['valid_ge_5pct']} valid, {tiles['no_overlap']['corridor_ge_5pct']} in corridor (no overlap)", fontsize=10)
        a_.ticklabel_format(useOffset=False, style="plain"); fig.tight_layout(); fig.savefig(F / "ortho_coverage.png", dpi=90); plt.close(fig)
    Path("explore/ortho_full.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def from_bounds_transform():
    from rasterio.transform import from_origin
    return from_origin(GX0, GY1, 0.5, 0.5)


if __name__ == "__main__":
    main()
