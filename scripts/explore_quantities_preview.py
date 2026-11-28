"""PREVIEW of a layer-cake quantity engine (exploration, NOT validated, assumptions marked).
For each interval A->B and each 0.5 m cell inside the design EP footprint:
   earthworks (below EP):        min(zB,EP) − min(zA,EP)            (+ fill / − cut)
   unbound base (EP .. OKD−t_a): overlap of [zA,zB] with that band   (OKD footprint only)
   asphalt (OKD−t_a .. OKD):     overlap of [zA,zB] with that band   (OKD footprint only)
   outside OKD (slopes, ditches, shoulders): change above EP reported separately
Assumption t_a = 0.29 m = depth of the gravel-top peak seen on 2026-01-15 (to be replaced by Bunte's cross-section).
Masks: rough cells (zmax−zmin ≥ 0.15 m: vehicles, vegetation), bridge zones (z or design jumps > 1.5 m vs neighbours).
Vertical bias per pair (hard surfaces, explore/alignment_fine.json) is subtracted from zB.
Output: explore/quantities_preview.json, explore/figs/quantities_preview_maps.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from scipy import ndimage

C = Path("explore/cache"); F = Path("explore/figs")
DATES = ["2025-01-22", "2026-01-15", "2026-11-05"]
T_ASPH = 0.29
RHO_ASPH = 2.45  # t/m³ typical compacted asphalt
CELL = 0.25


def rd(n):
    with rasterio.open(C / n) as s:
        return s.read(1), s.transform


def main():
    ep, tr = rd("design_EP_0.5m.tif"); okd, _ = rd("design_OKD_0.5m.tif")
    z, rough = {}, {}
    for d in DATES:
        zz = rd(f"grid_{d}_0.5m_zmean.tif")[0]
        r = rd(f"grid_{d}_0.5m_zmax.tif")[0] - rd(f"grid_{d}_0.5m_zmin.tif")[0]
        gy, gx = np.gradient(np.nan_to_num(zz, nan=np.nanmedian(zz)), 0.5)
        rough[d] = r - np.hypot(gx, gy) * 0.71           # slope-corrected roughness (cell diagonal 0.71 m)
        bad = ~np.isfinite(zz) | (rough[d] >= 0.15)
        # fill vehicles / gaps from nearest valid neighbour instead of dropping area
        idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
        zf = zz[tuple(idx)]
        dist = ndimage.distance_transform_edt(bad)
        zf[dist > 10] = np.nan                            # do not invent data > 5 m away from real points
        z[d] = zf
        out_fill = out_fill if "out_fill" in dir() else {}
        out_fill[d] = float((bad & np.isfinite(zf)).sum() * CELL)
    bias = {k: v["median_dz_m"] for k, v in json.loads(Path("explore/alignment_fine.json").read_text())["vertical_hard"].items()}
    inEP = np.isfinite(ep); inOKD = inEP & np.isfinite(okd)
    # bridge zones: large local jumps in the design or as-built (multi-level structures)
    jump = ndimage.maximum_filter(np.nan_to_num(ep, nan=0), 7) - ndimage.minimum_filter(np.nan_to_num(ep, nan=0), 7)
    bridge = ndimage.binary_dilation(inEP & (jump > 3.0), iterations=6)
    out = {"assumptions": dict(asphalt_thickness_m=T_ASPH, asphalt_density_t_m3=RHO_ASPH, grid_m=0.5,
                               note="exploration preview – thicknesses & masks to be confirmed; not billing values"),
           "masked_bridge_m2": float((bridge & inEP).sum() * CELL),
           "filled_rough_or_gap_m2_whole_grid": out_fill}
    maps = {}
    for A, B in [(DATES[0], DATES[1]), (DATES[1], DATES[2]), (DATES[0], DATES[2])]:
        b = bias.get(f"{A}->{B}", 0.0)
        zA, zB = z[A], z[B] - b
        ok = inEP & np.isfinite(zA) & np.isfinite(zB) & ~bridge
        earth = np.minimum(zB, ep) - np.minimum(zA, ep)
        lo, hi = np.minimum(zA, zB), np.maximum(zA, zB); sgn = np.sign(zB - zA)

        def band(b0, b1):
            return sgn * np.clip(np.minimum(hi, b1) - np.maximum(lo, b0), 0, None)
        base = band(ep, okd - T_ASPH); asph = band(okd - T_ASPH, okd + 0.05)
        above_okd = band(okd + 0.05, np.full_like(okd, 99.0))
        slopes = np.maximum(zB, ep) - np.maximum(zA, ep)  # above-EP change outside the paved footprint
        mO = ok & inOKD; mS = ok & inEP & ~np.isfinite(okd)
        # areas reaching a state for the first time (OKD footprint)
        dA, dB = okd - zA, okd - zB
        reached_asph = mO & (dB <= 0.12) & (dA > 0.12)
        reached_base = mO & (dB <= 0.40) & (dA > 0.40)
        reached_sub = ok & inEP & (zB - ep >= -0.10) & (zA - ep < -0.10)
        q = dict(
            vertical_bias_removed_m=b,
            valid_area_m2=float(ok.sum() * CELL), no_data_m2=float((inEP & ~ok & ~bridge).sum() * CELL),
            filled_cells_in_EP_m2=float((ok & ((rough[A] >= 0.15) | (rough[B] >= 0.15))).sum() * CELL),
            earthworks_fill_m3=float(earth[ok & (earth > 0)].sum() * CELL), earthworks_cut_m3=float(-earth[ok & (earth < 0)].sum() * CELL),
            unbound_base_placed_m3=float(base[mO & (base > 0)].sum() * CELL), unbound_base_removed_m3=float(-base[mO & (base < 0)].sum() * CELL),
            asphalt_placed_m3=float(asph[mO & (asph > 0)].sum() * CELL),
            asphalt_placed_t=float(asph[mO & (asph > 0)].sum() * CELL * RHO_ASPH),
            above_design_change_m3=float(above_okd[mO].sum() * CELL),
            slopes_shoulders_above_EP_net_m3=float(slopes[mS].sum() * CELL),
            area_reached_subgrade_m2=float(reached_sub.sum() * CELL),
            area_reached_base_m2=float(reached_base.sum() * CELL),
            area_reached_asphalt_level_m2=float(reached_asph.sum() * CELL),
            uncertainty_bias_1cm_m3_per_layer_area=float(ok.sum() * CELL * 0.01),
        )
        out[f"{A}->{B}"] = {k: (round(v, 3) if isinstance(v, float) and abs(v) < 10 else round(v)) for k, v in q.items()}
        maps[(A, B)] = (np.where(ok, earth, np.nan), np.where(mO, base, np.nan), np.where(mO, asph, np.nan))
    # closure check: direct 25->26-11 vs sum of the two intervals
    k1, k2, k3 = f"{DATES[0]}->{DATES[1]}", f"{DATES[1]}->{DATES[2]}", f"{DATES[0]}->{DATES[2]}"
    out["closure_check"] = {q: dict(direct=out[k3][q], sum_of_intervals=out[k1][q] + out[k2][q])
                            for q in ("earthworks_fill_m3", "earthworks_cut_m3", "unbound_base_placed_m3", "asphalt_placed_m3")}
    Path("explore/quantities_preview.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    # maps for the main interval
    e, bs, a = maps[(DATES[1], DATES[2])]
    ext = [tr.c, tr.c + tr.a * ep.shape[1], tr.f + tr.e * ep.shape[0], tr.f]
    fig, ax = plt.subplots(1, 3, figsize=(27, 11))
    for a_, arr, ttl, lim in [(ax[0], e, "earthworks below EP (m, +fill/−cut)", 3), (ax[1], bs, "unbound base placed (m)", 0.3),
                              (ax[2], a, f"asphalt placed (m, band OKD−{T_ASPH}..OKD)", 0.3)]:
        im = a_.imshow(arr[::2, ::2], cmap="RdBu_r", vmin=-lim, vmax=lim, extent=ext)
        plt.colorbar(im, ax=a_, fraction=0.04); a_.set_title(f"{DATES[1]} → {DATES[2]}: {ttl}")
        a_.set_xlim(389750, 391700); a_.set_ylim(5881850, 5884300); a_.ticklabel_format(useOffset=False, style="plain")
    fig.tight_layout(); fig.savefig(F / "quantities_preview_maps.png", dpi=70); plt.close(fig)


if __name__ == "__main__":
    main()
