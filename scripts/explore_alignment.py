"""Step 6 – alignment between flights (from the common 0.5 m point-cloud grids).
Vertical: DSM(B) - DSM(A) on stable areas (outside design EP boundary + 25 m buffer, |diff| < 0.5 m)
          -> median, NMAD, robust plane fit (tilt), histogram, difference map.
Horizontal: phase correlation of hillshade + grayscale colour in stable 128 m windows.
Outputs: explore/alignment.json, explore/figs/dsm_diff_<A>_<B>.png, dsm_diff_hist.png, alignment_windows.png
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
from rasterio.features import rasterize
from scipy import ndimage
from shapely.geometry import Polygon
from skimage.registration import phase_cross_correlation

sys.path.insert(0, "scripts")
from explore_design import parse  # noqa: E402

C = Path("explore/cache"); F = Path("explore/figs")
RES = 0.5
PAIRS = [("2025-01-22", "2026-01-15"), ("2026-01-15", "2026-11-05"), ("2025-01-22", "2026-11-05")]
DESIGN = "data/raw/challenges/eyes-in-the-sky/design/K158N-DGM-EP-V31.xml"


def rd(date, name):
    with rasterio.open(C / f"grid_{date}_0.5m_{name}.tif") as s:
        return s.read(), s.transform, s.bounds


def nmad(d):
    return float(1.4826 * np.median(np.abs(d - np.median(d))))


def main():
    z = {}; rgb = {}
    for d in {p for pair in PAIRS for p in pair}:
        a, tr, b = rd(d, "zmean"); z[d] = a[0]
        rgb[d] = rd(d, "rgb")[0].astype(np.float32).mean(0)
    H, W = next(iter(z.values())).shape
    ext = [b.left, b.right, b.bottom, b.top]
    _, surf = parse(DESIGN)
    polys = [Polygon(bb[:, :2]).buffer(0) for t, bb in surf[0][3] if t == "outer"]
    work = rasterize([(p.buffer(25), 1) for p in polys], out_shape=(H, W), transform=tr).astype(bool)
    yy, xx = np.mgrid[0:H, 0:W]
    X = ext[0] + (xx + 0.5) * RES; Y = ext[3] - (yy + 0.5) * RES
    results = {}
    fig_h, ax_h = plt.subplots(1, len(PAIRS), figsize=(6 * len(PAIRS), 4.5))
    for k, (A, B) in enumerate(PAIRS):
        diff = z[B] - z[A]
        both = np.isfinite(diff)
        stable = both & ~work & (np.abs(diff) < 0.5)
        d = diff[stable]
        # robust plane fit dz = a + b*(x-xm) + c*(y-ym) on stable cells (subsample)
        idx = np.flatnonzero(stable.ravel()); idx = idx[:: max(1, len(idx) // 400_000)]
        xm, ym = X.ravel()[idx].mean(), Y.ravel()[idx].mean()
        Am = np.column_stack([np.ones(len(idx)), (X.ravel()[idx] - xm) / 1000, (Y.ravel()[idx] - ym) / 1000])
        bz = diff.ravel()[idx]
        w = np.ones(len(idx))
        for _ in range(5):  # IRLS (Huber-ish)
            coef, *_ = np.linalg.lstsq(Am * w[:, None], bz * w, rcond=None)
            r = bz - Am @ coef; s = nmad(r) or 1e-3
            w = np.sqrt(np.clip(1.5 * s / np.maximum(np.abs(r), 1e-9), 0, 1))
        resid_nmad = nmad(bz - Am @ coef)
        # spatial check: median offset per 250 m block
        blk = 500
        bm = []
        for r0 in range(0, H, blk):
            for c0 in range(0, W, blk):
                s_ = stable[r0:r0 + blk, c0:c0 + blk]
                if s_.sum() > 5000:
                    bm.append(float(np.median(diff[r0:r0 + blk, c0:c0 + blk][s_])))
        res = dict(
            n_overlap_cells=int(both.sum()), n_stable_cells=int(stable.sum()),
            stable_area_m2=float(stable.sum() * RES * RES),
            median_dz_m=float(np.median(d)), nmad_dz_m=nmad(d), mean_dz_m=float(d.mean()),
            p5_p95_dz_m=[float(v) for v in np.percentile(d, [5, 95])],
            plane_offset_m=float(coef[0]), plane_tilt_m_per_km_E=float(coef[1]), plane_tilt_m_per_km_N=float(coef[2]),
            plane_resid_nmad_m=resid_nmad,
            block_medians_250m=[round(v, 3) for v in bm],
            block_median_spread_m=float(np.ptp(bm)) if bm else None,
            # work-area change (raw, uncorrected): net volume of change inside design area
            work_area_overlap_m2=float((both & work).sum() * RES * RES),
        )
        ax_h[k].hist(diff[both & ~work].clip(-1, 1), bins=200, color="0.6", label="outside work area")
        ax_h[k].hist(d, bins=200, color="tab:blue", label="stable (|dz|<0.5)")
        ax_h[k].axvline(res["median_dz_m"], color="r")
        ax_h[k].set_title(f"{B} − {A}\nmedian {res['median_dz_m']*100:.1f} cm, NMAD {res['nmad_dz_m']*100:.1f} cm", fontsize=9)
        ax_h[k].set_xlabel("dz [m]"); ax_h[k].legend(fontsize=7)
        # diff map
        fig, ax = plt.subplots(1, 2, figsize=(22, 11))
        ls = LightSource(315, 45)
        zz = np.where(np.isfinite(z[B]), z[B], np.nanmedian(z[B]))
        for a_, lim, ttl in [(ax[0], 2.0, "full range ±2 m"), (ax[1], 0.2, "stable-area check ±0.2 m")]:
            a_.imshow(ls.hillshade(zz, vert_exag=3, dx=RES, dy=RES)[::2, ::2], cmap="gray", extent=ext)
            im = a_.imshow(np.ma.masked_invalid(diff)[::2, ::2], cmap="RdBu_r", vmin=-lim, vmax=lim, extent=ext, alpha=0.85)
            plt.colorbar(im, ax=a_, fraction=0.04, label=f"z({B}) − z({A}) [m]  red=raised/fill, blue=lowered/cut")
            for p in polys:
                xx_, yy_ = p.exterior.xy; a_.plot(xx_, yy_, "k-", lw=0.4)
            a_.set_title(f"DSM difference {B} − {A} – {ttl}"); a_.set_aspect("equal"); a_.ticklabel_format(useOffset=False, style="plain")
        fig.tight_layout(); fig.savefig(F / f"dsm_diff_{A}_{B}.png", dpi=110); plt.close(fig)

        # horizontal: phase correlation in stable windows
        win = 256  # px = 128 m
        cands = []
        for r0 in range(0, H - win, win // 2):
            for c0 in range(0, W - win, win // 2):
                s_ = (~work[r0:r0 + win, c0:c0 + win]) & np.isfinite(z[A][r0:r0 + win, c0:c0 + win]) & np.isfinite(z[B][r0:r0 + win, c0:c0 + win])
                if s_.mean() > 0.9:
                    tex = np.nanstd(np.diff(z[A][r0:r0 + win, c0:c0 + win], axis=1))
                    cands.append((tex, r0, c0))
        cands.sort(reverse=True)
        chosen = []
        for tex, r0, c0 in cands:
            if all(abs(r0 - r) >= win or abs(c0 - c) >= win for _, r, c in chosen):
                chosen.append((tex, r0, c0))
            if len(chosen) >= 10:
                break
        shifts = []
        for _, r0, c0 in chosen:
            sl = (slice(r0, r0 + win), slice(c0, c0 + win))
            out = {}
            for name, src in [("hillshade", None), ("gray", rgb)]:
                if src is None:
                    ia = ls.hillshade(np.nan_to_num(z[A][sl], nan=np.nanmedian(z[A][sl])), vert_exag=5, dx=RES, dy=RES)
                    ib = ls.hillshade(np.nan_to_num(z[B][sl], nan=np.nanmedian(z[B][sl])), vert_exag=5, dx=RES, dy=RES)
                else:
                    ia, ib = src[A][sl], src[B][sl]
                ia = ia - ndimage.gaussian_filter(ia, 8); ib = ib - ndimage.gaussian_filter(ib, 8)
                sh, err, _ = phase_cross_correlation(ia, ib, upsample_factor=20, normalization=None)
                # shift to register B onto A (rows down = -N)
                out[name] = dict(dE_m=float(-sh[1] * RES), dN_m=float(sh[0] * RES), err=float(err))
            cx, cy = ext[0] + (c0 + win / 2) * RES, ext[3] - (r0 + win / 2) * RES
            shifts.append(dict(E=cx, N=cy, **out))
        for name in ("hillshade", "gray"):
            dE = np.array([s[name]["dE_m"] for s in shifts]); dN = np.array([s[name]["dN_m"] for s in shifts])
            res[f"hshift_{name}"] = dict(median_dE_m=float(np.median(dE)), median_dN_m=float(np.median(dN)),
                                         nmad_dE_m=nmad(dE), nmad_dN_m=nmad(dN),
                                         per_window=[(round(a, 3), round(b, 3)) for a, b in zip(dE, dN)])
        res["windows"] = [(round(s["E"]), round(s["N"])) for s in shifts]
        results[f"{A}->{B}"] = res
        print(A, B, json.dumps({k_: v for k_, v in res.items() if k_ not in ("windows",)}, indent=1), flush=True)
    fig_h.tight_layout(); fig_h.savefig(F / "dsm_diff_hist.png", dpi=120); plt.close(fig_h)
    # window locations figure (last pair)
    fig, a_ = plt.subplots(figsize=(10, 10))
    a_.imshow(rgb["2026-11-05"][::2, ::2], cmap="gray", extent=ext)
    a_.imshow(np.ma.masked_where(~work[::2, ::2], work[::2, ::2]), cmap="autumn", alpha=0.3, extent=ext)
    for key, r in results.items():
        for E, N in r["windows"]:
            a_.add_patch(plt.Rectangle((E - 64, N - 64), 128, 128, fill=False, ec="cyan", lw=0.8))
    a_.set_title("Alignment windows (cyan) – stable areas outside work area (orange)")
    a_.ticklabel_format(useOffset=False, style="plain"); fig.tight_layout(); fig.savefig(F / "alignment_windows.png", dpi=110)
    Path("explore/alignment.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
