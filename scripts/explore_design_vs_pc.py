"""Exploration: as-built (point-cloud grids) vs design surfaces + rough volume indicators.
NOT the volume pipeline – zmean grids at 0.5 m incl. machines/vegetation, no masking.
Outputs: explore/design_vs_pc.json, explore/figs/design_vs_<date>.png, explore/cache/design_{EP,OKD}_0.5m.tif
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.features import rasterize
from scipy.interpolate import LinearNDInterpolator
from shapely.geometry import Polygon

sys.path.insert(0, "scripts")
from explore_design import parse  # noqa: E402

C = Path("explore/cache"); F = Path("explore/figs")
D = "data/raw/challenges/eyes-in-the-sky/design/"
DATES = ["2025-01-22", "2026-01-15", "2026-11-05"]
RES = 0.5


def design_grid(xml, tr, H, W, name):
    out = C / f"design_{name}_0.5m.tif"
    if out.exists():
        with rasterio.open(out) as s:
            return s.read(1)
    _, surf = parse(xml)
    sd, pts, faces, bnds, _ = surf[0]
    u = np.unique(np.round(pts, 3), axis=0)
    outer = [Polygon(b[:, :2]).buffer(0) for t, b in bnds if t == "outer"]
    void = [Polygon(b[:, :2]).buffer(0) for t, b in bnds if t == "void"]
    m = rasterize([(p, 1) for p in outer], out_shape=(H, W), transform=tr).astype(bool)
    if void:
        m &= ~rasterize([(p, 1) for p in void], out_shape=(H, W), transform=tr).astype(bool)
    rr, cc = np.nonzero(m)
    xs = tr.c + (cc + 0.5) * RES; ys = tr.f - (rr + 0.5) * RES
    z = np.full((H, W), np.nan, np.float32)
    z[rr, cc] = LinearNDInterpolator(u[:, :2], u[:, 2])(np.column_stack([xs, ys]))
    with rasterio.open(out, "w", driver="GTiff", width=W, height=H, count=1, dtype="float32", crs="EPSG:25832",
                       transform=tr, nodata=np.nan, compress="deflate", tiled=True) as d:
        d.write(z, 1)
    return z


def main():
    z = {}
    for d in DATES:
        with rasterio.open(C / f"grid_{d}_0.5m_zmean.tif") as s:
            z[d] = s.read(1); tr = s.transform; b = s.bounds; H, W = s.shape
    ep = design_grid(D + "K158N-DGM-EP-V31.xml", tr, H, W, "EP")
    okd = design_grid(D + "K158N-DGM-OKD-V2.xml", tr, H, W, "OKD")
    res = {}
    cell = RES * RES
    for d in DATES:
        r = {}
        for name, dz in [("EP", ep), ("OKD", okd)]:
            diff = z[d] - dz
            v = np.isfinite(diff)
            dd = diff[v]
            r[name] = dict(
                covered_design_area_m2=float(v.sum() * cell),
                design_area_m2=float(np.isfinite(dz).sum() * cell),
                median_m=float(np.median(dd)), p10_p90_m=[float(x) for x in np.percentile(dd, [10, 90])],
                frac_within_5cm=float((np.abs(dd) < 0.05).mean()), frac_within_10cm=float((np.abs(dd) < 0.10).mean()),
                frac_below_design_gt10cm=float((dd < -0.10).mean()), frac_above_design_gt10cm=float((dd > 0.10).mean()),
                volume_below_design_m3=float(-dd[dd < 0].sum() * cell),  # "still to fill" (if design is above)
                volume_above_design_m3=float(dd[dd > 0].sum() * cell),   # "to cut" / or pavement/machines on top
            )
        res[d] = r
    # rough change volumes inside EP footprint (+25 m not used here – strict EP area)
    inside = np.isfinite(ep)
    for i, A in enumerate(DATES):
        for B in DATES[i + 1:]:
            dz = z[B] - z[A]
            v = inside & np.isfinite(dz)
            dd = dz[v]
            res[f"change_{A}->{B}_in_EP"] = dict(area_m2=float(v.sum() * cell), fill_m3=float(dd[dd > 0.05].sum() * cell),
                                                cut_m3=float(-dd[dd < -0.05].sum() * cell), net_m3=float(dd.sum() * cell))
    Path("explore/design_vs_pc.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    ext = [b.left, b.right, b.bottom, b.top]
    fig, ax = plt.subplots(2, 3, figsize=(27, 18))
    for j, d in enumerate(DATES):
        for i, (name, dz) in enumerate([("EP", ep), ("OKD", okd)]):
            a = ax[i, j]
            im = a.imshow(np.ma.masked_invalid(z[d] - dz)[::2, ::2], cmap="RdBu_r", vmin=-1, vmax=1, extent=ext)
            plt.colorbar(im, ax=a, fraction=0.04, label=f"as-built {d} − design {name} [m]")
            a.set_title(f"{d} − {name}  (blue = below design / still to build)")
            a.set_xlim(389700, 391750); a.set_ylim(5881800, 5884350); a.ticklabel_format(useOffset=False, style="plain")
    fig.tight_layout(); fig.savefig(F / "design_vs_asbuilt.png", dpi=90); plt.close(fig)
    # zoom on interchange
    fig, ax = plt.subplots(2, 3, figsize=(24, 15))
    for j, d in enumerate(DATES):
        for i, (name, dz) in enumerate([("EP", ep), ("OKD", okd)]):
            a = ax[i, j]
            im = a.imshow(np.ma.masked_invalid(z[d] - dz), cmap="RdBu_r", vmin=-1, vmax=1, extent=ext)
            plt.colorbar(im, ax=a, fraction=0.04); a.set_title(f"{d} − {name} (interchange)")
            a.set_xlim(390850, 391400); a.set_ylim(5882200, 5882700); a.ticklabel_format(useOffset=False, style="plain")
    fig.tight_layout(); fig.savefig(F / "design_vs_asbuilt_interchange.png", dpi=90); plt.close(fig)


if __name__ == "__main__":
    main()
