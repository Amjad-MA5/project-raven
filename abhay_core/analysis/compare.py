"""Design rasters (EP, OKD) vs 1 m flight grids: datum check, progress states, remaining and moved volumes, maps.
Run after grid_clouds.py:  python compare.py <eyes-in-the-sky dir>"""
import sys, pathlib, numpy as np, xml.etree.ElementTree as ET
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

D = pathlib.Path(sys.argv[1]) / "design"
OUT = pathlib.Path(__file__).parent / "out"
NS = {"l": "http://www.landxml.org/schema/LandXML-1.2"}
TOL, LOD, MINPTS = 0.05, 0.10, 4  # on-grade tolerance, change detection threshold (m), min points per 1 m cell


def surface(path):
    s = ET.parse(path).getroot().find(".//l:Surface", NS)
    P = s.findall(".//l:Pnts/l:P", NS)
    ids = np.array([int(p.get("id")) for p in P])
    ne = np.array([[float(v) for v in p.text.split()] for p in P])
    lut = np.full(ids.max() + 1, -1); lut[ids] = np.arange(len(ids))
    F = lut[np.array([[int(v) for v in f.text.split()] for f in s.iterfind(".//l:Faces/l:F", NS) if f.get("i") != "1"])]
    nbrk = len(s.findall(".//l:Breakline", NS))
    return np.c_[ne[:, 1], ne[:, 0], ne[:, 2]], F, nbrk  # LandXML stores N,E,Z -> x=E, y=N


def raster(pts, F, X0, Y0, NX, NY):
    """Barycentric rasterisation of the real TIN faces at 1 m cell centres (NaN outside the design)."""
    Z = np.full((NY, NX), np.nan)
    for a, b, c in F:
        (xa, ya, za), (xb, yb, zb), (xc, yc, zc) = pts[a], pts[b], pts[c]
        i0, i1 = max(int(min(xa, xb, xc) - X0), 0), min(int(max(xa, xb, xc) - X0) + 1, NX)
        j0, j1 = max(int(min(ya, yb, yc) - Y0), 0), min(int(max(ya, yb, yc) - Y0) + 1, NY)
        det = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
        if i1 <= i0 or j1 <= j0 or abs(det) < 1e-9: continue
        gx, gy = np.meshgrid(X0 + np.arange(i0, i1) + 0.5, Y0 + np.arange(j0, j1) + 0.5)
        l1 = ((yb - yc) * (gx - xc) + (xc - xb) * (gy - yc)) / det
        l2 = ((yc - ya) * (gx - xc) + (xa - xc) * (gy - yc)) / det
        l3 = 1 - l1 - l2
        m = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        Z[j0:j1, i0:i1][m] = (l1 * za + l2 * zb + l3 * zc)[m]
    return Z


def components(F, n):
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [0, 2]]]
    k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    used = np.unique(F)
    return np.unique(lab[used]).size


grids = {f.stem.split("_")[1]: np.load(f) for f in sorted(OUT.glob("K158_*.npz"))}
X0, Y0, NX, NY = grids[next(iter(grids))]["grid"]; NX, NY = int(NX), int(NY)

design = {}
for name in ("OKD-V2", "EP-V31"):
    pts, F, nbrk = surface(D / f"K158N-DGM-{name}.xml")
    design[name[:-3].rstrip("-")] = raster(pts, F, X0, Y0, NX, NY)
    print(f"{name}: {len(F)} faces, {components(F, len(pts))} separate TIN patches, {nbrk} breaklines, "
          f"rasterised footprint {np.isfinite(design[name[:-3].rstrip('-')]).sum()/1e4:.2f} ha")
okd, ep = design["OKD"], design["EP"]
np.savez_compressed(OUT / "design_rasters.npz", okd=okd, ep=ep, grid=np.array([X0, Y0, NX, NY]))
both = np.isfinite(okd) & np.isfinite(ep)
th = (okd - ep)[both]
print(f"OKD-EP build-up where both exist ({both.sum()/1e4:.2f} ha): p5 {np.percentile(th,5):.2f} "
      f"median {np.median(th):.2f} p95 {np.percentile(th,95):.2f} m -> design pavement volume {th[th>0].sum():,.0f} m3")

Z = {}
for d, g in grids.items():
    cnt = g["cnt"]; Z[d] = np.where(cnt >= MINPTS, g["sumz"] / np.maximum(cnt, 1), np.nan)

target = np.where(np.isfinite(okd), okd, ep)  # final surface: road top where road, earthworks level elsewhere
foot = np.isfinite(ep) | np.isfinite(okd)
STATES = ["at road top OKD", "pavement layers (EP..OKD)", "at subgrade EP", "above design (cut left / stockpile / machine)",
          "below EP (fill left)", "no data"]
cmap = ListedColormap(["#2b2b2b", "#7f7f7f", "#e0a526", "#c0392b", "#2e86c1", "#ffffff"])
ys, xs = np.where(foot); win = (slice(ys.min() - 50, ys.max() + 50), slice(xs.min() - 50, xs.max() + 50))
fig, axes = plt.subplots(1, len(Z), figsize=(6 * len(Z), 7))

for ax, (d, z) in zip(np.atleast_1d(axes), Z.items()):
    v = foot & np.isfinite(z)
    dk = z - okd
    print(f"\n== {d}: flight covers {v.sum()/foot.sum():.0%} of design footprint")
    if np.isfinite(dk[v]).any():
        k = dk[v & np.isfinite(okd)]
        print(f"  cloud - OKD on road area: median {np.median(k):+.3f} m, |dz|<5cm {np.mean(np.abs(k)<TOL):.0%}, <10cm {np.mean(np.abs(k)<0.10):.0%}")
    st = np.full(z.shape, 5)
    has_okd = np.isfinite(okd)
    st[v & (z < ep - TOL)] = 4
    st[v & (z > target + TOL)] = 3
    st[v & (np.abs(z - ep) <= TOL)] = 2
    st[v & has_okd & (z > ep + TOL) & (z < okd - TOL)] = 1
    st[v & has_okd & (np.abs(z - okd) <= TOL)] = 0
    st[~foot] = 5
    for s, name in enumerate(STATES[:-1]):
        print(f"  {name:48s} {np.sum(st == s)/1e4:7.2f} ha")
    r = np.where(v, z - target, 0); r[np.abs(r) < TOL] = 0
    print(f"  remaining to design: cut {r[r>0].sum():,.0f} m3, fill {-r[r<0].sum():,.0f} m3 (raw, incl. machines/stockpiles/vegetation)")
    ax.imshow(np.ma.masked_where(st == 5, st)[win], origin="lower", cmap=cmap, vmin=0, vmax=5, interpolation="nearest")
    ax.set_title(f"Design state {d}"); ax.set_axis_off()
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=cmap(i)) for i in range(5)], labels=STATES[:5], loc="lower center", ncol=3)
fig.savefig(OUT / "progress_states.png", dpi=110, bbox_inches="tight"); plt.close(fig)

dates = list(Z)
fig, axes = plt.subplots(1, len(dates) - 1, figsize=(7 * (len(dates) - 1), 7))
for ax, (a, b) in zip(np.atleast_1d(axes), zip(dates, dates[1:])):
    dz = Z[b] - Z[a]; v = np.isfinite(dz)
    out = v & ~foot
    stable = out & (np.abs(dz) < 0.5)
    bias = np.median(dz[stable])
    print(f"\n== change {a} -> {b}: overlap {v.sum()/1e6:.2f} km2")
    print(f"  outside design (stable-ish, |dz|<0.5): median bias {bias:+.3f} m, NMAD {1.4826*np.median(np.abs(dz[stable]-bias)):.3f} m")
    dzc = dz - bias
    inn = v & foot
    m = inn & (np.abs(dzc) > LOD)
    print(f"  inside design footprint (bias-corrected, LoD {LOD} m): cut {-dzc[m & (dzc<0)].sum():,.0f} m3, "
          f"fill {dzc[m & (dzc>0)].sum():,.0f} m3 over {m.sum()/1e4:.2f} ha changed")
    m2 = out & (np.abs(dzc) > LOD)
    print(f"  outside footprint (should be ~0; fields, vegetation, vehicles): cut {-dzc[m2 & (dzc<0)].sum():,.0f} m3, fill {dzc[m2 & (dzc>0)].sum():,.0f} m3")
    im = ax.imshow(np.where(v, dzc, np.nan)[win], origin="lower", cmap="RdBu", vmin=-2, vmax=2, interpolation="nearest")
    ax.contour(foot[win].astype(float), levels=[0.5], colors="k", linewidths=0.4)
    ax.set_title(f"Height change {a} -> {b} (m, red = cut)"); ax.set_axis_off()
fig.colorbar(im, ax=axes, shrink=0.6)
fig.savefig(OUT / "height_change.png", dpi=110, bbox_inches="tight"); plt.close(fig)
