"""SAM 2 (facebook/sam2.1-hiera-small, no training) for road-curve measurement on the K158 orthophoto.
Design centreline of the north leg (one road, above the first junction) from the OKD footprint (1 m grid, compare.py).
SAM 2 is prompted with points on it (positive) and 15 m to either side (negative) in 200 m windows at 10 cm.
Built (SAM mask) and design (OKD mask) centrelines = midpoint of the road edges at 1 m stations; curvature from
local quadratic fits over 80 m of the 11 m-smoothed centreline.
Usage: try_sam2_curve.py <orthophoto.tif>          sharpest bend only -> out/sam2_curve/{curve.png, radii.csv}
       try_sam2_curve.py <orthophoto.tif> --leg    whole north leg    -> out/sam2_curve/{leg.png, leg.csv}"""
import csv, sys
from pathlib import Path
import numpy as np, rasterio, torch
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from scipy import ndimage
from transformers import Sam2Model, Sam2Processor
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "out"; SO = OUT / "sam2_curve"; SO.mkdir(exist_ok=True)
WIN_M, PX_M, FIT_M, STRIDE_M = 200.0, 0.10, 80.0, 150.0
d = np.load(OUT / "design_rasters.npz"); X0, Y0 = d["grid"][:2]
okd = np.isfinite(d["okd"])
smooth = lambda cl: ndimage.uniform_filter1d(cl, 11, axis=0, mode="nearest")      # 11 m, removes edge jitter
stations = lambda cl: np.r_[0, np.cumsum(np.hypot(*np.diff(cl, axis=0).T))]
nearest = lambda p, q: np.argmin(np.hypot(*(p[:, None] - q[None]).transpose(2, 0, 1)), axis=1)


def centreline(xy, step=1.0):
    """Road centreline of a point set (mask pixels in metres): bin along its main axis, midpoint of the two edges.
    Returns centreline, width, and the two edge lines."""
    c = xy.mean(0); ax = np.linalg.svd(xy - c, full_matrices=False)[2]
    s, t = (xy - c) @ ax[0], (xy - c) @ ax[1]
    out = []
    for b in np.arange(s.min(), s.max(), step):
        m = (s >= b) & (s < b + step)
        if m.sum() > 5:
            out.append((b + step / 2, t[m].min(), t[m].max()))
    o = np.array(out)
    line = lambda tt: c + np.outer(o[:, 0], ax[0]) + np.outer(tt, ax[1])
    return line((o[:, 1] + o[:, 2]) / 2), o[:, 2] - o[:, 1], line(o[:, 1]), line(o[:, 2])


def curvature(cl, half=FIT_M / 2):
    """|curvature| (1/m) at each point: quadratic fit in the local main-axis frame over +-half metres.
    Well-conditioned on near-straight road, unlike a circle fit."""
    st = stations(cl)
    k = np.full(len(st), np.nan)
    for i, s0 in enumerate(st):
        p = cl[np.abs(st - s0) <= half]
        if len(p) < 8: continue
        c = p.mean(0); ax = np.linalg.svd(p - c, full_matrices=False)[2]
        a, b, _ = np.polyfit((p - c) @ ax[0], (p - c) @ ax[1], 2)
        k[i] = abs(2 * a) / (1 + (2 * a * ((cl[i] - c) @ ax[0]) + b) ** 2) ** 1.5
    return st, k


def design_leg():
    """North-leg design centreline (median easting per 5 m of northing) and a 'plain road' flag per 5 m bin."""
    ys, xs = np.where(okd); P = np.c_[X0 + xs + 0.5, Y0 + ys + 0.5]
    ylo = P[:, 1].max() - 0.45 * np.ptp(P[:, 1])                      # ponytail: fixed to K158's layout
    cl, ok = [], []
    for b in np.arange(P[:, 1].max(), ylo, -5.0):                      # north -> south
        m = (P[:, 1] >= b - 5) & (P[:, 1] < b)
        if m.sum() < 10: continue
        q = np.percentile(P[m, 0], [5, 50, 95])
        cl.append((q[1], b - 2.5)); ok.append(q[2] - q[0] < 25)
    return ndimage.uniform_filter1d(np.array(cl), 3, axis=0, mode="nearest"), np.array(ok)


def segment(ds, proc, model, xc, yc, leg):
    """SAM 2 road mask and design road-top mask on a WIN_M window centred at (xc, yc), both on the 10 cm grid."""
    n = int(WIN_M / PX_M); x0, ytop = xc - WIN_M / 2, yc + WIN_M / 2
    a = ds.read([1, 2, 3, 4], window=from_bounds(x0, ytop - WIN_M, x0 + WIN_M, ytop, ds.transform),
                out_shape=(4, n, n), resampling=Resampling.average, boundless=True, fill_value=0)
    rgb = np.ascontiguousarray(a[:3].transpose(1, 2, 0))
    to_px = lambda p: np.c_[(p[:, 0] - x0) / PX_M, (ytop - p[:, 1]) / PX_M]
    pos = leg[(np.abs(leg[:, 0] - xc) < WIN_M / 2 - 10) & (np.abs(leg[:, 1] - yc) < WIN_M / 2 - 10)][::3]
    nrm = np.gradient(pos, axis=0); nrm = np.c_[-nrm[:, 1], nrm[:, 0]] / np.hypot(*nrm.T)[:, None]
    neg = np.r_[pos + 15 * nrm, pos - 15 * nrm]
    pts = np.r_[to_px(pos), to_px(neg)]; lab = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
    inp = proc(images=rgb, input_points=[[pts.tolist()]], input_labels=[[lab.tolist()]], return_tensors="pt")
    with torch.no_grad():
        o = model(**inp, multimask_output=True)
    masks = proc.post_process_masks(o.pred_masks, inp["original_sizes"])[0][0].numpy().astype(bool)
    r, c = np.mgrid[0:n, 0:n]
    gx = np.clip(np.floor(x0 + (c + 0.5) * PX_M - X0).astype(int), 0, okd.shape[1] - 1)
    gy = np.clip(np.floor(ytop - (r + 0.5) * PX_M - Y0).astype(int), 0, okd.shape[0] - 1)
    dmask = okd[gy, gx]
    # of SAM's 3 candidates take the one closest to the design road top, so every window measures the same
    # surface (lanes only vs lanes + side strip would otherwise flip between windows and fake curves at the seams)
    k = int(np.argmax([(m & dmask).sum() / max((m | dmask).sum(), 1) for m in masks])); mask = masks[k]
    lab_, nl = ndimage.label(mask)
    if nl: mask = lab_ == np.argmax(np.bincount(lab_.ravel())[1:]) + 1
    to_m = lambda m: np.c_[x0 + (np.where(m)[1] + 0.5) * PX_M, ytop - (np.where(m)[0] + 0.5) * PX_M]
    return dict(rgb=rgb, mask=mask, dmask=dmask, to_px=to_px, pos=pos, neg=neg, score=float(o.iou_scores[0, 0, k]),
                iou=(mask & dmask).sum() / max((mask | dmask).sum(), 1),
                cl_s=centreline(to_m(mask)), cl_d=centreline(to_m(dmask)))


leg, ok = design_leg(); st_leg = stations(leg)
proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-small")
model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-small").eval()
ds = rasterio.open(sys.argv[1])

if "--leg" not in sys.argv:
    # sharpest plain-road bend of the north leg (+-60 m of one narrow road band)
    _, k = curvature(leg, half=60)
    valid = np.array([12 <= i < len(leg) - 12 and ok[i - 12:i + 13].all() for i in range(len(leg))])
    best = int(np.nanargmax(np.where(valid, k, np.nan))); xc, yc = leg[best]
    print(f"sharpest plain-road bend of the design: E{xc:.0f} N{yc:.0f}, rough R {1 / k[best]:.0f} m")
    w = segment(ds, proc, model, xc, yc, leg)
    (cl_s, w_s), (cl_d, w_d) = w["cl_s"][:2], w["cl_d"][:2]
    st_s, k_s = curvature(smooth(cl_s)); st_d, k_d = curvature(smooth(cl_d))
    R_s, R_d = 1 / np.maximum(k_s, 1e-6), 1 / np.maximum(k_d, 1e-6)
    core = lambda st: (st > FIT_M / 2) & (st < st.max() - FIT_M / 2)
    off = np.hypot(*(cl_s - cl_d[nearest(cl_s, cl_d)]).T)
    arc = lambda cl_: 1 / curvature(smooth(cl_), 1e9)[1][len(cl_) // 2]
    print(f"SAM 2: {len(w['pos'])} positive / {len(w['neg'])} negative points, IoU score {w['score']:.2f}")
    print(f"mask IoU vs design road top: {w['iou']:.2f}")
    print(f"centreline offset SAM vs design: median {np.median(off):.2f} m, p95 {np.percentile(off, 95):.2f} m")
    print(f"road width: SAM median {np.median(w_s):.1f} m, design median {np.median(w_d):.1f} m")
    print(f"radius ({FIT_M:.0f} m fits, interior): SAM median {np.median(R_s[core(st_s)]):.0f} m "
          f"(min {R_s[core(st_s)].min():.0f}), design median {np.median(R_d[core(st_d)]):.0f} m "
          f"(min {R_d[core(st_d)].min():.0f}); whole-window arc: SAM {arc(cl_s):.0f} m, design {arc(cl_d):.0f} m")
    with open(SO / "radii.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["station_m", "R_sam_m", "R_design_m"]] + [[round(a, 1), round(b, 1), round(c, 1)]
                                 for a, b, c in zip(st_s, R_s, np.interp(st_s, st_d, R_d))])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 8))
    a1.imshow(w["rgb"]); a1.imshow(np.ma.masked_where(~w["mask"], w["mask"]), cmap="autumn", alpha=0.35)
    a1.contour(w["dmask"], levels=[0.5], colors="cyan", linewidths=1)
    for p_, col in ((cl_s, "yellow"), (cl_d, "cyan")):
        q = w["to_px"](p_); a1.plot(q[:, 0], q[:, 1], color=col, lw=1)
    a1.scatter(*w["to_px"](w["pos"]).T, c="lime", s=18, marker="+"); a1.scatter(*w["to_px"](w["neg"]).T, c="red", s=18, marker="x")
    a1.set_title(f"SAM 2 mask (orange) vs design road top OKD (cyan), IoU {w['iou']:.2f}\n"
                 f"E{xc:.0f} N{yc:.0f}, {WIN_M:.0f} m window at 10 cm"); a1.set_axis_off()
    a2.plot(st_s[core(st_s)], 1000 * k_s[core(st_s)], label="built (SAM 2 centreline)", color="darkorange")
    a2.plot(st_d[core(st_d)], 1000 * k_d[core(st_d)], label="design (OKD centreline)", color="teal")
    a2.set_xlabel("station along window (m)"); a2.set_ylabel(f"curvature 1000/R (1/km), {FIT_M:.0f} m fits")
    a2.legend(); a2.grid(alpha=0.3); a2.set_title("Curvature along the road (0 = straight; 5 = R 200 m)")
    fig.savefig(SO / "curve.png", dpi=90, bbox_inches="tight")
    print("wrote", SO / "curve.png")
    sys.exit()

# whole north leg: overlapping windows, keep each window's middle STRIDE_M, stitch by design-leg station.
# Edges are split into left / right of the direction of travel (north -> south); curvature is measured on the edge
# whose distance to the design edge stays steady, so a side strip that starts or stops cannot fake a bend.
tan = np.gradient(leg, axis=0)
parts = {(k_, e): [] for k_ in "sd" for e in ("c", "L", "R")}; done, skipped = [], []
for s0 in np.arange(WIN_M / 2, st_leg[-1] - WIN_M / 2 + STRIDE_M / 2, STRIDE_M):
    i = int(np.argmin(np.abs(st_leg - s0))); j0, j1 = max(0, i - 20), min(len(ok), i + 21)
    if not ok[j0:j1].mean() > 0.9:                                      # junction or several roads in the window
        skipped.append(s0); continue
    w = segment(ds, proc, model, *leg[i], leg)
    for key in "sd":
        cl_, wd_, e1, e2 = w[f"cl_{key}"]
        for e, p, extra in (("c", cl_, wd_), ("e", np.r_[e1, e2], None)):
            j = nearest(p, leg); sl = st_leg[j]
            m = (sl >= s0 - STRIDE_M / 2) & (sl < s0 + STRIDE_M / 2)
            if e == "c":
                parts[(key, "c")].append(np.c_[sl[m], p[m], extra[m]]); continue
            left = (tan[j, 0] * (p[:, 1] - leg[j, 1]) - tan[j, 1] * (p[:, 0] - leg[j, 0])) > 0
            parts[(key, "L")].append(np.c_[sl[m & left], p[m & left]])
            parts[(key, "R")].append(np.c_[sl[m & ~left], p[m & ~left]])
    done.append((s0, w["iou"], w["score"]))
    print(f"window at station {s0:5.0f} m: SAM IoU score {w['score']:.2f}, mask IoU vs design {w['iou']:.2f}", flush=True)

prof = {}
for (key, e), lst in parts.items():
    a = np.concatenate(lst); a = a[np.argsort(a[:, 0])]
    _, k = curvature(smooth(a[:, 1:3]))
    prof[(key, e)] = dict(st=a[:, 0], p=a[:, 1:3], k=k, w=a[:, 3] if e == "c" else None)
eoff = {e: np.hypot(*(prof[("s", e)]["p"] - prof[("d", e)]["p"][nearest(prof[("s", e)]["p"], prof[("d", e)]["p"])]).T)
        for e in "LR"}
E = min("LR", key=lambda e: np.std(eoff[e]))                            # the steady edge
S, D = prof[("s", E)], prof[("d", E)]
off = eoff[E]
kd_at = np.interp(S["st"], D["st"], np.nan_to_num(D["k"]))
SC, DC = prof[("s", "c")], prof[("d", "c")]
edge = (S["st"] > S["st"][0] + FIT_M / 2) & (S["st"] < S["st"][-1] - FIT_M / 2)   # full fit window only
side = {"L": "left (east, for north->south travel)", "R": "right (west)"}
print(f"\nnorth leg: {st_leg[-1]:.0f} m of design centreline, {len(done)} windows, {len(skipped)} skipped "
      f"(junction / several roads) at stations {[int(s) for s in skipped]}")
print(f"stitched over {S['st'][-1] - S['st'][0]:.0f} m; mask IoU vs design per window: "
      f"median {np.median([x[1] for x in done]):.2f}, min {min(x[1] for x in done):.2f}")
for e in "LR":
    print(f"{side[e]:38s} edge, built vs design: median {np.median(eoff[e]):.2f} m, std {np.std(eoff[e]):.2f} m, "
          f"p95 {np.percentile(eoff[e], 95):.2f} m")
print(f"-> curvature measured on the {side[E]} edge")
print(f"road width: built median {np.median(SC['w']):.1f} m, design median {np.median(DC['w']):.1f} m")
curve = edge & ((1000 * S["k"] > 0.4) | (1000 * kd_at > 0.4))            # R < 2500 m counts as a curve
runs = np.split(np.where(curve)[0], np.where(np.diff(np.where(curve)[0]) > 5)[0] + 1)
for r_ in [r_ for r_ in runs if len(r_) > 30]:
    print(f"  curve {S['st'][r_[0]]:5.0f}-{S['st'][r_[-1]]:5.0f} m: built min R {1 / np.nanmax(S['k'][r_]):5.0f} m, "
          f"design min R {1 / np.nanmax(kd_at[r_]):5.0f} m, built mean R {1 / np.nanmean(S['k'][r_]):5.0f} m, "
          f"design mean R {1 / np.nanmean(kd_at[r_]):5.0f} m")
wb_at = np.interp(S["st"], SC["st"], SC["w"]); wd_at = np.interp(S["st"], DC["st"], DC["w"])
with open(SO / "leg.csv", "w", newline="") as fh:
    csv.writer(fh).writerows([["station_m", "R_built_m", "R_design_m", "edge_offset_m", "width_built_m", "width_design_m"]] +
                             [[round(s, 1), round(1 / max(k, 1e-6)), round(1 / max(kd, 1e-6)), round(o, 2), round(w1, 1),
                               round(w2, 1)] for s, k, kd, o, w1, w2 in
                              zip(S["st"], np.nan_to_num(S["k"]), kd_at, off, wb_at, wd_at)])

fig = plt.figure(figsize=(18, 10)); g = fig.add_gridspec(3, 2, width_ratios=[1, 2.2])
a0 = fig.add_subplot(g[:, 0]); a0.imshow(np.ma.masked_where(~okd, okd), origin="lower", cmap="Greys", vmin=0, vmax=1.5,
                                          extent=(X0, X0 + okd.shape[1], Y0, Y0 + okd.shape[0]))
a0.plot(leg[:, 0], leg[:, 1], color="teal", lw=1)
sc = a0.scatter(S["p"][::5, 0], S["p"][::5, 1], c=1000 * np.nan_to_num(S["k"][::5]), cmap="plasma", s=6, vmin=0, vmax=3)
fig.colorbar(sc, ax=a0, shrink=0.5, label="built curvature 1000/R (1/km)")
a0.set_xlim(leg[:, 0].min() - 150, leg[:, 0].max() + 150); a0.set_ylim(leg[:, 1].min() - 100, leg[:, 1].max() + 100)
a0.set_aspect("equal"); a0.set_title(f"North leg: design road top (grey), built {E} edge coloured by curvature")
a1, a2, a3 = (fig.add_subplot(g[i, 1]) for i in range(3))
a1.plot(S["st"][edge], 1000 * S["k"][edge], color="darkorange", label="built (SAM 2)")
a1.plot(D["st"], 1000 * D["k"], color="teal", label="design (OKD)"); a1.set_ylim(0, 4)
a1.set_ylabel("curvature 1000/R (1/km)"); a1.legend(); a1.grid(alpha=0.3)
a1.set_title(f"Curvature of the {side[E]} road edge (1 = R 1000 m, 2 = R 500 m)")
for e, col in (("L", "purple"), ("R", "grey")):
    a2.plot(prof[("s", e)]["st"], eoff[e], color=col, lw=0.8, label=f"{e} edge" + (" (used)" if e == E else ""))
a2.set_ylabel("built vs design edge (m)"); a2.legend(); a2.grid(alpha=0.3)
a3.plot(SC["st"], SC["w"], color="darkorange", label="built (SAM 2)"); a3.plot(DC["st"], DC["w"], color="teal", label="design (OKD)")
a3.set_ylabel("road width (m)"); a3.set_xlabel("station along north leg from its north end (m)"); a3.legend(); a3.grid(alpha=0.3)
for a_ in (a1, a2, a3):
    for s in skipped: a_.axvspan(s - STRIDE_M / 2, s + STRIDE_M / 2, color="grey", alpha=0.15)
fig.savefig(SO / "leg.png", dpi=85, bbox_inches="tight")
print("wrote", SO / "leg.png")
