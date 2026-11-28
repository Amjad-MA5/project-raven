"""Road-layer state vs design (EXPLORATION). Inside the design road surface (OKD footprint):
  depth below finished surface  d = OKD − z   (0 = finished asphalt, ≈0.50 = subgrade EP)
Histograms per date reveal which layer tops are exposed (peaks) -> layer thicknesses + area per state per date.
Also: cross-sections (3 dates + EP + OKD) at a few stations.
Outputs: explore/layers.json, explore/figs/layers_hist.png, explore/figs/layers_state_maps.png, explore/figs/cross_sections.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from scipy import ndimage

C = Path("explore/cache"); F = Path("explore/figs")
DATES = ["2025-01-22", "2026-01-15", "2026-11-05"]
COL = {"2025-01-22": "tab:green", "2026-01-15": "tab:orange", "2026-11-05": "tab:blue"}


def rd(name):
    with rasterio.open(C / name) as s:
        return s.read(1), s.transform


def main(states=None):
    ep, tr = rd("design_EP_0.5m.tif"); okd, _ = rd("design_OKD_0.5m.tif")
    z, rough = {}, {}
    for d in DATES:
        z[d] = rd(f"grid_{d}_0.5m_zmean.tif")[0]
        rough[d] = rd(f"grid_{d}_0.5m_zmax.tif")[0] - rd(f"grid_{d}_0.5m_zmin.tif")[0]
    thick = okd - ep
    road = np.isfinite(okd) & np.isfinite(ep)
    core = road & (thick > 0.45)
    out = {"design": dict(okd_area_m2=float(np.isfinite(okd).sum() * 0.25), okd_with_ep_m2=float(road.sum() * 0.25),
                          core_carriageway_m2=float(core.sum() * 0.25),
                          thickness_p5_p50_p95=[float(v) for v in np.nanpercentile(thick[road], [5, 50, 95])])}
    fig, ax = plt.subplots(2, 1, figsize=(14, 9))
    bins = np.arange(-0.3, 1.5, 0.01)
    for d in DATES:
        ok = core & np.isfinite(z[d]) & (rough[d] < 0.15)
        dd = (okd - z[d])[ok]
        h, _ = np.histogram(dd, bins=bins)
        ax[0].plot(bins[:-1] + 0.005, h * 0.25, color=COL[d], label=f"{d} (n={ok.sum()*0.25/1e3:.0f}k m²)")
        # peaks
        hs = ndimage.gaussian_filter1d(h.astype(float), 1.5)
        pk = [i for i in range(2, len(hs) - 2) if hs[i] == hs[i - 2:i + 3].max() and hs[i] > 0.02 * hs.max()]
        out.setdefault("peaks_depth_below_OKD_m", {})[d] = [(round(float(bins[i] + 0.005), 3), round(float(hs[i] * 0.25))) for i in pk]
        ok2 = road & np.isfinite(z[d]) & (rough[d] < 0.15)
        h2, _ = np.histogram((z[d] - ep)[ok2], bins=np.arange(-1.5, 1.0, 0.01))
        ax[1].plot(np.arange(-1.5, 1.0, 0.01)[:-1] + 0.005, h2 * 0.25, color=COL[d], label=d)
    ax[0].set_xlabel("depth below design asphalt top OKD [m]   (0 = finished, ≈0.5 = subgrade)"); ax[0].set_ylabel("area per 1 cm bin [m²]")
    ax[0].set_title("Core carriageway (design structure > 45 cm): how deep below the finished surface is the as-built surface?")
    ax[0].axvline(0, color="k", lw=0.6); ax[0].axvline(np.nanmedian(thick[core]), color="k", ls="--", lw=0.6)
    ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].set_xlabel("as-built − design subgrade EP [m]"); ax[1].set_ylabel("m² per 1 cm"); ax[1].legend(); ax[1].grid(alpha=0.3)
    ax[1].set_title("Whole design road footprint: height above subgrade")
    fig.tight_layout(); fig.savefig(F / "layers_hist.png", dpi=100); plt.close(fig)

    # state classes (tolerances refined after looking at the histogram peaks)
    S = states or [("finished (asphalt top, |d|≤3 cm)", -0.03, 0.03), ("asphalt lower layers (3–12 cm below)", 0.03, 0.12),
                   ("unbound base / gravel (12–40 cm below)", 0.12, 0.40), ("around subgrade (40–60 cm below)", 0.40, 0.60),
                   ("below subgrade (>60 cm)", 0.60, 99), ("above design (>3 cm)", -99, -0.03)]
    out["state_defs"] = [(n, lo, hi) for n, lo, hi in S]
    cls = {}
    for d in DATES:
        dd = okd - z[d]
        c = np.full(dd.shape, -1, np.int8)
        for k, (_, lo, hi) in enumerate(S):
            c[road & np.isfinite(dd) & (dd > lo) & (dd <= hi)] = k
        c[road & (rough[d] >= 0.15)] = 98  # vehicles / rough
        c[road & ~np.isfinite(z[d])] = 99   # no data
        cls[d] = c
        out.setdefault("state_area_m2", {})[d] = {n: float((c == k).sum() * 0.25) for k, (n, _, _) in enumerate(S)} | {
            "rough/vehicle": float((c == 98).sum() * 0.25), "no data": float((c == 99).sum() * 0.25)}
    # transitions between consecutive flights
    for A, B in [(DATES[0], DATES[1]), (DATES[1], DATES[2])]:
        T = {}
        for i, (ni, _, _) in enumerate(S):
            for j, (nj, _, _) in enumerate(S):
                a = float(((cls[A] == i) & (cls[B] == j)).sum() * 0.25)
                if a > 200:
                    T[f"{ni.split(' (')[0]} -> {nj.split(' (')[0]}"] = round(a)
        out.setdefault("transitions_m2", {})[f"{A}->{B}"] = dict(sorted(T.items(), key=lambda kv: -kv[1]))
    # state maps
    cols = np.array([[0.15, 0.15, 0.17], [0.45, 0.45, 0.5], [0.85, 0.75, 0.55], [0.9, 0.55, 0.2], [0.75, 0.2, 0.2], [0.55, 0.3, 0.8]])
    fig, ax = plt.subplots(1, 3, figsize=(27, 11))
    ext = [tr.c, tr.c + tr.a * okd.shape[1], tr.f + tr.e * okd.shape[0], tr.f]
    for a_, d in zip(ax, DATES):
        img = np.ones(okd.shape + (3,)) * 0.97
        for k in range(len(S)):
            img[cls[d] == k] = cols[k]
        img[cls[d] == 98] = (0.2, 0.8, 0.9); img[cls[d] == 99] = (1, 1, 1)
        a_.imshow(img[::2, ::2], extent=ext); a_.set_xlim(389750, 391700); a_.set_ylim(5881850, 5884300)
        a_.set_title(d); a_.ticklabel_format(useOffset=False, style="plain")
    from matplotlib.patches import Patch
    ax[2].legend(handles=[Patch(color=cols[k], label=n) for k, (n, _, _) in enumerate(S)] + [Patch(color=(0.2, 0.8, 0.9), label="rough/vehicle")],
                 loc="upper right", fontsize=9)
    fig.suptitle("Road layer state inside design road footprint (OKD), from point cloud vs design", fontsize=14)
    fig.tight_layout(); fig.savefig(F / "layers_state_maps.png", dpi=70); plt.close(fig)
    Path("explore/layers.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return z, ep, okd, tr


def cross_sections(z, ep, okd, tr):
    """stations picked automatically: places on the core carriageway with the largest A->B change of each interval"""
    H, W = okd.shape
    core = np.isfinite(okd) & np.isfinite(ep) & (okd - ep > 0.45)
    picks = []
    for A, B, lab in [(DATES[0], DATES[1], "big fill 01/25→01/26"), (DATES[1], DATES[2], "paving 01/26→11/26")]:
        dz = ndimage.uniform_filter(np.nan_to_num(z[B] - z[A]), 41)
        dz[~core] = -9
        r, c = np.unravel_index(np.argmax(dz), dz.shape)
        picks.append((r, c, lab))
    rr, cc = np.nonzero(core)
    mid = np.argsort(np.abs(cc - np.median(cc)))[0]
    picks.append((rr[mid], cc[mid], "middle of corridor"))
    fig, ax = plt.subplots(len(picks), 1, figsize=(13, 4.2 * len(picks)))
    for a_, (r, c, lab) in zip(ax, picks):
        win = core[max(0, r - 40):r + 41, max(0, c - 40):c + 41]
        yy, xx = np.nonzero(win)
        cov = np.cov(np.vstack([xx, yy]))
        ev, evec = np.linalg.eigh(cov); u = evec[:, 1]  # road direction (cols, rows)
        n = np.array([-u[1], u[0]])
        s = np.arange(-30, 30.01, 0.5)
        cols_ = c + n[0] * s / 0.5; rows_ = r + n[1] * s / 0.5
        samp = lambda a: ndimage.map_coordinates(np.nan_to_num(a, nan=np.nan), [rows_, cols_], order=0, cval=np.nan)
        for d in DATES:
            a_.plot(s, samp(z[d]), color=COL[d], label=d)
        a_.plot(s, samp(ep), "k--", lw=1, label="design EP (subgrade)")
        a_.plot(s, samp(okd), "k-", lw=1.2, label="design OKD (asphalt top)")
        E = tr.c + (c + 0.5) * 0.5; N = tr.f - (r + 0.5) * 0.5
        a_.set_title(f"Cross-section at E {E:.0f} N {N:.0f} – {lab}"); a_.set_xlabel("offset across road [m]"); a_.set_ylabel("z [m]")
        a_.grid(alpha=0.3); a_.legend(fontsize=8, ncol=5)
    fig.tight_layout(); fig.savefig(F / "cross_sections.png", dpi=95); plt.close(fig)


if __name__ == "__main__":
    z, ep, okd, tr = main()
    cross_sections(z, ep, okd, tr)
