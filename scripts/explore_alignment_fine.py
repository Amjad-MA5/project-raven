"""Step 6b – refined alignment.
(1) Vertical on HARD stable surfaces: outside work area, smooth in both flights (zmax-zmin < 8 cm per 0.5 m cell),
    low slope, |dz| < 0.3 m  -> median / NMAD / per-block medians.
(2) Horizontal at 0.1 m: pick ~10 textured stable windows (60 m), extract raw points from every flight
    (one chunked pass each), rasterise at 0.1 m, phase-correlate hillshade + gray.
Outputs: explore/alignment_fine.json, explore/figs/alignment_fine_windows.png, explore/figs/align_win_<i>.png
"""
import json
import sys
from pathlib import Path

import laspy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import LightSource
from rasterio.features import rasterize
from scipy import ndimage
from shapely.geometry import Polygon
from skimage.registration import phase_cross_correlation

sys.path.insert(0, "scripts")
from explore_design import parse  # noqa: E402

C = Path("explore/cache"); F = Path("explore/figs"); PC = Path("data/raw/challenges/eyes-in-the-sky/pointclouds")
DATES = ["2025-01-22", "2026-01-15", "2026-11-05"]
RES = 0.5; FINE = 0.1; WIN_M = 60.0
DESIGN = "data/raw/challenges/eyes-in-the-sky/design/K158N-DGM-EP-V31.xml"


def nmad(d):
    d = np.asarray(d); return float(1.4826 * np.median(np.abs(d - np.median(d))))


def rd(date, name):
    with rasterio.open(C / f"grid_{date}_0.5m_{name}.tif") as s:
        return s.read(1), s.transform, s.bounds


def main():
    zmean, rough = {}, {}
    for d in DATES:
        zmean[d], tr, b = rd(d, "zmean")
        rough[d] = rd(d, "zmax")[0] - rd(d, "zmin")[0]
    H, W = zmean[DATES[0]].shape
    _, surf = parse(DESIGN)
    polys = [Polygon(bb[:, :2]).buffer(0) for t, bb in surf[0][3] if t == "outer"]
    work = rasterize([(p.buffer(25), 1) for p in polys], out_shape=(H, W), transform=tr).astype(bool)
    hard_all = ~work
    for d in DATES:
        gy, gx = np.gradient(np.nan_to_num(zmean[d], nan=0), RES)
        hard_all &= np.isfinite(zmean[d]) & (rough[d] < 0.08) & (np.hypot(gx, gy) < 0.05)
    out = {"vertical_hard": {}, "horizontal_fine": {}}
    for i, A in enumerate(DATES):
        for B in DATES[i + 1:]:
            diff = zmean[B] - zmean[A]
            m = hard_all & (np.abs(diff) < 0.3)
            d = diff[m]
            blk, bm = 400, []
            for r0 in range(0, H, blk):
                for c0 in range(0, W, blk):
                    s_ = m[r0:r0 + blk, c0:c0 + blk]
                    if s_.sum() > 2000:
                        bm.append(round(float(np.median(diff[r0:r0 + blk, c0:c0 + blk][s_])), 3))
            out["vertical_hard"][f"{A}->{B}"] = dict(n_cells=int(m.sum()), area_m2=float(m.sum() * RES * RES),
                                                     median_dz_m=float(np.median(d)), nmad_dz_m=nmad(d),
                                                     block200m_medians=bm, block_spread_m=float(np.ptp(bm)) if bm else None)
            print(A, B, out["vertical_hard"][f"{A}->{B}"], flush=True)

    # choose windows: textured (zmax edges) & mostly stable outside work, valid in all flights
    win = int(WIN_M / RES)
    z26 = rd("2026-11-05", "zmax")[0]
    edge = np.hypot(*np.gradient(np.nan_to_num(z26, nan=0)))
    ok_all = ~work
    for d in DATES:
        ok_all &= np.isfinite(zmean[d])
    cands = []
    for r0 in range(0, H - win, win // 2):
        for c0 in range(0, W - win, win // 2):
            if ok_all[r0:r0 + win, c0:c0 + win].mean() > 0.95:
                cands.append((float(np.percentile(edge[r0:r0 + win, c0:c0 + win], 95)), r0, c0))
    cands.sort(reverse=True)
    chosen = []
    for tex, r0, c0 in cands:
        if all(abs(r0 - r) >= 4 * win or abs(c0 - c) >= 4 * win for _, r, c in chosen):
            chosen.append((tex, r0, c0))
        if len(chosen) >= 10:
            break
    boxes = [(b.left + c0 * RES, b.top - (r0 + win) * RES, b.left + (c0 + win) * RES, b.top - r0 * RES) for _, r0, c0 in chosen]
    n = int(WIN_M / FINE)
    rasters = {d: [] for d in DATES}
    for d in DATES:
        acc = [dict(z=np.zeros(n * n), c=np.zeros(n * n), g=np.zeros(n * n)) for _ in boxes]
        with laspy.open(PC / f"K158_{d}.laz", laz_backend=laspy.LazBackend.LazrsParallel) as f:
            for ch in f.chunk_iterator(10_000_000):
                x, y = np.asarray(ch.x), np.asarray(ch.y)
                for k, (x0, y0, x1, y1) in enumerate(boxes):
                    sel = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
                    if not sel.any():
                        continue
                    col = ((x[sel] - x0) / FINE).astype(int); row = ((y1 - y[sel]) / FINE).astype(int)
                    idx = np.clip(row, 0, n - 1) * n + np.clip(col, 0, n - 1)
                    acc[k]["z"] += np.bincount(idx, weights=np.asarray(ch.z)[sel], minlength=n * n)
                    acc[k]["c"] += np.bincount(idx, minlength=n * n)
                    gray = (np.asarray(ch.red)[sel].astype(float) + ch.green[sel] + ch.blue[sel]) / 3
                    acc[k]["g"] += np.bincount(idx, weights=gray, minlength=n * n)
        for a in acc:
            c = a["c"].reshape(n, n); v = c > 0
            z = np.full((n, n), np.nan); z[v] = a["z"].reshape(n, n)[v] / c[v]
            g = np.full((n, n), np.nan); g[v] = a["g"].reshape(n, n)[v] / c[v]
            rasters[d].append((z, g, float(v.mean())))
        print("extracted", d, flush=True)
    ls = LightSource(315, 45)

    def fill(a):
        a = a.copy(); m = ~np.isfinite(a)
        if m.any():
            idx = ndimage.distance_transform_edt(m, return_distances=False, return_indices=True)
            a = a[tuple(idx)]
        return a

    for i, A in enumerate(DATES):
        for B in DATES[i + 1:]:
            per = []
            for k, box in enumerate(boxes):
                (za, ga, fa), (zb, gb, fb) = rasters[A][k], rasters[B][k]
                rec = dict(E=round((box[0] + box[2]) / 2), N=round((box[1] + box[3]) / 2), fill=(round(fa, 2), round(fb, 2)))
                for name, ia, ib in [("hillshade", ls.hillshade(fill(za), vert_exag=3, dx=FINE, dy=FINE), ls.hillshade(fill(zb), vert_exag=3, dx=FINE, dy=FINE)),
                                     ("gray", fill(ga), fill(gb))]:
                    ia = ia - ndimage.gaussian_filter(ia, 20); ib = ib - ndimage.gaussian_filter(ib, 20)
                    sh, err, _ = phase_cross_correlation(ia, ib, upsample_factor=10, normalization=None)
                    rec[name] = (round(float(-sh[1] * FINE), 3), round(float(sh[0] * FINE), 3), round(float(err), 3))
                per.append(rec)
            summ = {}
            for name in ("hillshade", "gray"):
                dE = np.array([p[name][0] for p in per]); dN = np.array([p[name][1] for p in per])
                good = (np.abs(dE) < 1) & (np.abs(dN) < 1)
                summ[name] = dict(median_dE_m=float(np.median(dE[good])), median_dN_m=float(np.median(dN[good])),
                                  nmad_dE_m=nmad(dE[good]), nmad_dN_m=nmad(dN[good]), n_good=int(good.sum()), n=len(dE))
            out["horizontal_fine"][f"{A}->{B}"] = dict(summary=summ, windows=per)
            print(A, B, json.dumps(summ), flush=True)
    # figures: window map + first 4 windows side by side
    g26 = rd("2026-11-05", "zmax")[0]
    fig, a_ = plt.subplots(figsize=(10, 10))
    ext = [b.left, b.right, b.bottom, b.top]
    a_.imshow(ls.hillshade(np.nan_to_num(g26, nan=0)[::2, ::2], vert_exag=3), cmap="gray", extent=ext)
    a_.imshow(np.ma.masked_where(~hard_all[::2, ::2], hard_all[::2, ::2]), cmap="cool", alpha=0.6, extent=ext)
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        a_.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="red", lw=1)); a_.text(x0, y1, str(k), color="red")
    a_.set_title("Hard stable cells (magenta) and fine alignment windows (red)"); a_.ticklabel_format(useOffset=False, style="plain")
    fig.tight_layout(); fig.savefig(F / "alignment_fine_windows.png", dpi=110); plt.close(fig)
    fig, ax = plt.subplots(min(4, len(boxes)), 3, figsize=(15, 5 * min(4, len(boxes))))
    for k in range(min(4, len(boxes))):
        for j, d in enumerate(DATES):
            z, g, _ = rasters[d][k]
            ax[k, j].imshow(g, cmap="gray"); ax[k, j].set_title(f"win {k} {d} gray 0.1 m"); ax[k, j].axis("off")
    fig.tight_layout(); fig.savefig(F / "alignment_fine_examples.png", dpi=90); plt.close(fig)
    Path("explore/alignment_fine.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
