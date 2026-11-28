"""Build the labelling pack for the 2D change-method experiment.

    pixi run python -m raven.experiment.pack [--config config/experiment.yaml] [--preview]

Reads only the selected tile windows. Per tile it aligns both orthophotos on a common 5 cm grid, measures
phase-correlation shifts on stable textured windows, extracts heights relative to the design, runs SLIC per
date and half, samples left-half label points and writes label_points.gpkg, gt_patches.gpkg, contact sheets
and picks.png. --preview only renders picks.png (tile check) without alignment, SLIC or GeoPackages.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import yaml
from affine import Affine
from PIL import Image, ImageDraw, ImageFont
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds
from scipy import ndimage as ndi
from shapely.geometry import Point, box
from skimage.color import rgb2lab
from skimage.registration import phase_cross_correlation
from skimage.segmentation import slic

ROOT = Path(__file__).resolve().parents[2]
CRS = "EPSG:25832"
TILE_M = 50.0
HALF_M = 25.0
POINT_LAYER = "label_points"
PATCH_LAYER = "patches"


def gt_layer(date: str) -> str:
    return "gt_" + {"2026-01-15": "jan", "2026-11-05": "nov"}.get(date, "d") + "_" + date.replace("-", "")


def load(path="config/experiment.yaml") -> dict:
    cfg = yaml.safe_load((ROOT / path).read_text())
    cfg["out"] = ROOT / cfg["out_dir"]
    return cfg


def tile_geometry(t: dict) -> dict:
    x0, y0 = float(t["x0"]), float(t["y0"])
    px0 = x0 + HALF_M
    py0 = y0 + HALF_M if t["patch"] == "top" else y0
    return dict(tile=(x0, y0, x0 + TILE_M, y0 + TILE_M), left=(x0, y0, x0 + HALF_M, y0 + TILE_M),
                right=(px0, y0, x0 + TILE_M, y0 + TILE_M), patch=(px0, py0, px0 + HALF_M, py0 + HALF_M))


def grid_transform(bounds, res):
    return Affine(res, 0, bounds[0], 0, -res, bounds[3])


def read_ortho(path, bounds, res, shift=(0.0, 0.0)):
    """Resample an orthophoto window onto a north-up grid. shift = (east, north) metres of this date's image
    relative to the reference date; it is removed by translating the source georeference."""
    W = int(round((bounds[2] - bounds[0]) / res)); H = int(round((bounds[3] - bounds[1]) / res))
    dst = np.zeros((4, H, W), np.uint8)
    with rasterio.open(path) as s:
        pad = 1.0 + abs(shift[0]) + abs(shift[1])
        win = from_bounds(bounds[0] - pad + shift[0], bounds[1] - pad + shift[1],
                          bounds[2] + pad + shift[0], bounds[3] + pad + shift[1], transform=s.transform)
        win = win.round_offsets().round_lengths().intersection(Window(0, 0, s.width, s.height))
        src = s.read(window=win)
        st = Affine.translation(-shift[0], -shift[1]) * s.window_transform(win)
        for b in range(4):
            reproject(src[b], dst[b], src_transform=st, src_crs=s.crs, dst_transform=grid_transform(bounds, res),
                      dst_crs=s.crs, resampling=Resampling.average)
    dst[3] = np.where(dst[3] >= 250, 255, 0)
    dst[:3, dst[3] == 0] = 0
    return np.moveaxis(dst, 0, -1)


def read_grid(path, bounds):
    """Window of a 0.5 m engine raster (native resolution preserved)."""
    with rasterio.open(path) as s:
        w = from_bounds(*bounds, transform=s.transform).round_offsets().round_lengths()
        return s.read(1, window=w, boundless=True, fill_value=s.nodata if s.nodata is not None else 0), s.window_transform(w), s.res[0]


def gray(rgb):
    return rgb[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


# ----------------------------------------------------------------------------------------------- alignment
def stable_dz(cfg, bounds, dates):
    h = cfg["heights"]
    zs = []
    for d in dates:
        z, tr, res = read_grid(ROOT / h["flights"] / d / "zmean.tif", bounds)
        c, _, _ = read_grid(ROOT / h["flights"] / d / "count.tif", bounds)
        zs.append(np.where(c > 0, z, np.nan))
    return zs[1] - zs[0], tr, res


def measure_alignment(cfg, ext_bounds, ref_img, mov_img, dz, dz_tr, dz_res):
    a = cfg["alignment"]; res = cfg["grid_res"]
    w, step = a["window_px"], a["stride_px"]
    g_ref, g_mov = gray(ref_img), gray(mov_img)
    valid = (ref_img[..., 3] == 255) & (mov_img[..., 3] == 255)
    gy, gx = np.gradient(ndi.gaussian_filter(g_ref, 1.0))
    tex = np.hypot(gx, gy)
    H, W = g_ref.shape
    cands = []
    k = int(round(dz_res / res))
    for r in range(0, H - w + 1, step):
        for c in range(0, W - w + 1, step):
            if not valid[r:r + w, c:c + w].all():
                continue
            x0 = ext_bounds[0] + c * res; y1 = ext_bounds[3] - r * res
            cr, cc = int((dz_tr.f - y1) / dz_res), int((x0 - dz_tr.c) / dz_res)
            sub = dz[max(cr, 0):cr + w // k, max(cc, 0):cc + w // k]
            if sub.size == 0 or np.mean(np.isfinite(sub) & (np.abs(sub) < a["stable_dz_m"])) < a["stable_fraction"]:
                continue
            cands.append((float(np.median(tex[r:r + w, c:c + w])), r, c))
    cands.sort(reverse=True)
    sep = a["min_separation_m"] / res
    chosen = []
    for t, r, c in cands:
        if all(max(abs(r - r2), abs(c - c2)) >= sep for _, r2, c2 in chosen):
            chosen.append((t, r, c))
        if len(chosen) >= a["max_windows"]:
            break
    windows = []
    for t, r, c in chosen:
        ref = g_ref[r:r + w, c:c + w]; mov = g_mov[r:r + w, c:c + w]
        shift, err, _ = phase_cross_correlation(ref, mov, upsample_factor=a["upsample"])
        before = ncc(ref[16:-16, 16:-16], mov[16:-16, 16:-16])
        moved = ndi.shift(mov, shift, order=1, mode="nearest")
        after = ncc(ref[16:-16, 16:-16], moved[16:-16, 16:-16])
        # moving content sits at reference position minus shift -> its displacement is -shift (rows point south)
        east, north = -shift[1] * res, shift[0] * res
        reliable = after >= a["min_ncc"] and np.hypot(east, north) <= a["max_shift_m"]
        windows.append(dict(x=round(ext_bounds[0] + (c + w / 2) * res, 2), y=round(ext_bounds[3] - (r + w / 2) * res, 2),
                            size_m=w * res, texture=round(t, 2), east_cm=round(east * 100, 2), north_cm=round(north * 100, 2),
                            ncc_before=round(before, 3), ncc_after=round(after, 3), pc_error=round(float(err), 4),
                            reliable=bool(reliable)))
    rel = [x for x in windows if x["reliable"]]
    out = dict(windows=windows, n_candidates=len(cands), n_reliable=len(rel))
    if len(rel) < a["min_reliable"]:
        out.update(status="unresolved", east_cm=0.0, north_cm=0.0, applied=False)
        return out
    e = float(np.median([x["east_cm"] for x in rel])); n = float(np.median([x["north_cm"] for x in rel]))
    dev = [np.hypot(x["east_cm"] - e, x["north_cm"] - n) for x in rel]
    n_far = int(sum(d > a["variable_threshold_m"] * 100 for d in dev))
    out.update(east_cm=round(e, 2), north_cm=round(n, 2), applied=True, n_deviating=n_far,
               max_deviation_cm=round(max(dev), 2),
               status="spatially_variable" if n_far >= a["variable_min_windows"] else "constant")
    return out


# ------------------------------------------------------------------------------------------------- heights
def heights(cfg, t_bounds, dates):
    h = cfg["heights"]
    out, meta = {}, {}
    ep, tr, res = read_grid(ROOT / h["design"] / "subgrade.tif", t_bounds)
    okd, _, _ = read_grid(ROOT / h["design"] / "finished.tif", t_bounds)
    out["ep"], out["okd"] = ep.astype(np.float32), okd.astype(np.float32)
    out["ep_valid"], out["okd_valid"] = np.isfinite(ep), np.isfinite(okd)
    zs = {}
    for d in dates:
        z, _, _ = read_grid(ROOT / h["flights"] / d / "zmean.tif", t_bounds)
        c, _, _ = read_grid(ROOT / h["flights"] / d / "count.tif", t_bounds)
        v = (c > 0) & np.isfinite(z)
        z = np.where(v, z, np.nan).astype(np.float32); zs[d] = z
        key = d.replace("-", "")
        gy, gx = np.gradient(z, res)
        out[f"z_{key}"], out[f"valid_{key}"], out[f"count_{key}"] = z, v, c.astype(np.uint32)
        out[f"z_minus_okd_{key}"] = (z - okd).astype(np.float32)
        out[f"z_minus_ep_{key}"] = (z - ep).astype(np.float32)
        out[f"slope_{key}"] = np.hypot(gx, gy).astype(np.float32)
    d0, d1 = dates
    out["dz"] = (zs[d1] - zs[d0]).astype(np.float32)
    nf = ROOT / h["change_rasters"] / f"newly_finished_road_{d0}_{d1}.tif"
    if nf.exists():
        m, _, _ = read_grid(nf, t_bounds); out["saved_newly_finished"] = m.astype(np.uint8)
    meta = dict(source_res_m=res, transform=list(tr)[:6], shape=list(ep.shape),
                z_source="engine zmean grid (raw, uncleaned) per flight; valid where point count > 0",
                design="EP = subgrade TIN, OKD = asphalt top TIN; NaN outside each footprint (missing-design indicator kept)",
                dz=f"z({d1}) - z({d0}), raw grids, engine bias for the pair ~0",
                slope="|grad z| from each date's 0.5 m grid (m/m)",
                saved_newly_finished=str(nf.relative_to(ROOT)) if nf.exists() else None,
                upsampling="use nearest neighbour to reach the 5 cm image grid (10 x 10 px per height cell)")
    return out, meta


# ----------------------------------------------------------------------------------------- slic + sampling
def run_slic(cfg, img):
    s = cfg["slic"]; res = cfg["grid_res"]
    H, W = img.shape[:2]; half = W // 2
    labels = np.zeros((H, W), np.int32)
    offset = 0
    for c0, c1 in ((0, half), (half, W)):
        part = img[:, c0:c1]
        mask = part[..., 3] == 255
        n = int(round(part.shape[0] * part.shape[1] * res * res / s["superpixel_m"] ** 2))
        if mask.sum() == 0:
            continue
        lab = slic(part[..., :3], n_segments=n, compactness=s["compactness"], sigma=s["sigma"], start_label=1,
                   mask=mask, channel_axis=-1, convert2lab=True)
        lab = np.where(lab > 0, lab + offset, 0)
        labels[:, c0:c1] = lab
        offset = int(labels.max())
    return labels


def sample_points(cfg, img, labels, tile_id, key, t_bounds, rng):
    sp = cfg["sampling"]; res = cfg["grid_res"]
    H, W = labels.shape; half = W // 2
    left = labels[:, :half]
    lab = rgb2lab(img[:, :half, :3])
    valid = img[:, :half, 3] == 255
    ids = np.unique(left[left > 0])
    idx = np.arange(1, int(left.max()) + 1)
    cnt = ndi.sum(np.ones_like(left), left, idx); inv = ndi.sum(~valid, left, idx)
    means = [ndi.mean(lab[..., i], left, idx) for i in range(3)]
    rr, cc = np.indices(left.shape)
    cy = ndi.mean(rr, left, idx); cx = ndi.mean(cc, left, idx)
    m = int(round(sp["edge_margin_m"] / res))
    objs = ndi.find_objects(left)
    rows = []
    for i in ids:
        j = i - 1
        if cnt[j] < sp["min_superpixel_px"] or inv[j] > 0 or objs[j] is None:
            continue
        sl = objs[j]
        sub = left[sl] == i
        pr, pc = np.nonzero(sub)
        pr = pr + sl[0].start; pc = pc + sl[1].start
        k = np.argmin((pr - cy[j]) ** 2 + (pc - cx[j]) ** 2)   # member pixel closest to the centroid
        r, c = int(pr[k]), int(pc[k])
        if not (m <= r < H - m and m <= c < half - m):
            continue
        L, a, b = means[0][j], means[1][j], means[2][j]
        rows.append(dict(sp=int(i), r=r, c=c, L=L, a=a, b=b, C=float(np.hypot(a, b))))
    df = pd.DataFrame(rows)
    qs = np.quantile(df.L, np.linspace(0, 1, sp["lightness_strata"] + 1)[1:-1])
    df["Lq"] = np.searchsorted(qs, df.L)
    df["col"] = np.where(df.C < sp["neutral_chroma"], "neutral", np.where(df.a < 0, "green", "warm"))
    df["stratum"] = "L" + (df.Lq + 1).astype(str) + "-" + df.col
    groups = {k: g.sample(frac=1, random_state=int(rng.integers(1 << 31))) for k, g in df.groupby("stratum")}
    sizes = {k: len(g) for k, g in groups.items()}
    n = sp["points_per_tile_date"]; spacing = sp["min_spacing_m"] / res
    chosen, pos = [], {k: 0 for k in groups}
    alloc = {k: 0 for k in groups}
    while len(chosen) < n:
        progressed = False
        for k in sorted(groups, key=lambda k: (alloc[k], k)):   # equal allocation, round robin
            g = groups[k]
            while pos[k] < len(g):
                row = g.iloc[pos[k]]; pos[k] += 1
                if all((row.r - o.r) ** 2 + (row.c - o.c) ** 2 >= spacing ** 2 for o in chosen):
                    chosen.append(row); alloc[k] += 1; progressed = True
                    break
            if len(chosen) >= n:
                break
        if not progressed:
            break
    order = rng.permutation(len(chosen))
    pts = []
    for num, oi in enumerate(order, 1):
        row = chosen[oi]
        x = t_bounds[0] + (row.c + 0.5) * res; y = t_bounds[3] - (row.r + 0.5) * res
        pts.append(dict(point_id=f"{tile_id}-{key}{num:02d}", tile_id=tile_id, row=int(row.r), col=int(row.c), x=round(x, 3),
                        y=round(y, 3), superpixel_id=int(row.sp), stratum=row.stratum, stratum_size=sizes[row.stratum],
                        stratum_allocated=alloc[row.stratum],
                        sample_weight=round(sizes[row.stratum] / alloc[row.stratum], 3)))
    return pts


# ----------------------------------------------------------------------------------------------- rendering
def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


def marker(d, cx, cy, s, gap):
    for col, wdt in (((0, 0, 0), 4), ((255, 40, 40), 2)):
        d.line([(cx - s, cy), (cx - gap, cy)], fill=col, width=wdt); d.line([(cx + gap, cy), (cx + s, cy)], fill=col, width=wdt)
        d.line([(cx, cy - s), (cx, cy - gap)], fill=col, width=wdt); d.line([(cx, cy + gap), (cx, cy + s)], fill=col, width=wdt)


def crop_png(img, r, c, half_px, scale):
    pad = np.pad(img, ((half_px, half_px), (half_px, half_px), (0, 0)))
    sub = pad[r:r + 2 * half_px, c:c + 2 * half_px, :3]
    return Image.fromarray(sub).resize((2 * half_px * scale,) * 2, Image.NEAREST)


def contact_sheet(img, pts, title, path, res):
    half_px = int(round(1.5 / res)); scale = 3; cell = 2 * half_px * scale
    cols = 7; rows = int(np.ceil(len(pts) / cols)); head = 34; lab_h = 24
    sheet = Image.new("RGB", (cols * (cell + 8) + 8, head + rows * (cell + lab_h + 8) + 8), (245, 245, 245))
    d = ImageDraw.Draw(sheet); d.text((8, 6), title, fill=(0, 0, 0), font=font(18))
    for i, p in enumerate(sorted(pts, key=lambda p: p["point_id"])):
        x = 8 + (i % cols) * (cell + 8); y = head + (i // cols) * (cell + lab_h + 8)
        d.text((x, y + 2), p["point_id"], fill=(0, 0, 0), font=font(16))
        im = crop_png(img, p["row"], p["col"], half_px, scale)
        marker(ImageDraw.Draw(im), cell // 2, cell // 2, 22, 6)
        sheet.paste(im, (x, y + lab_h))
    sheet.save(path)


def picks_figure(cfg, tiles, path):
    res = 0.1; th = 400
    rows = []
    for t in tiles:
        g = t["geom"]; b = g["tile"]
        pair = []
        for di, d in enumerate(cfg["dates"]):
            img = t.get("tile_imgs", {}).get(d["date"])
            if img is None:
                img = read_ortho(ROOT / d["ortho"], b, res, t.get("shift_m", {}).get(d["date"], (0.0, 0.0)))
            im = Image.fromarray(img[..., :3]).resize((th, th), Image.LANCZOS)
            dr = ImageDraw.Draw(im); sc = th / TILE_M
            dr.line([(th / 2, 0), (th / 2, th)], fill=(255, 255, 0), width=2)
            p = g["patch"]
            dr.rectangle([(p[0] - b[0]) * sc, (b[3] - p[3]) * sc, (p[2] - b[0]) * sc - 1, (b[3] - p[1]) * sc - 1], outline=(0, 220, 255), width=3)
            for w in (t.get("alignment") or {}).get("windows", []):
                X, Y = (w["x"] - b[0]) * sc, (b[3] - w["y"]) * sc
                if 0 <= X <= th and 0 <= Y <= th:
                    col = (60, 255, 60) if w["reliable"] else (255, 60, 60)
                    dr.rectangle([X - 4 * sc, Y - 4 * sc, X + 4 * sc, Y + 4 * sc], outline=col, width=1)
                    dr.line([(X, Y), (X + w["east_cm"] * 2, Y - w["north_cm"] * 2)], fill=col, width=3)
            dr.rectangle([0, 0, th, 22], fill=(0, 0, 0)); dr.text((4, 3), f"{t['id']}  {d['date']}", fill=(255, 255, 255), font=font(15))
            pair.append(im)
        rows.append(pair)
    gap = 10; tw = 2 * th + gap
    fig = Image.new("RGB", (len(rows) * (tw + 3 * gap), th + 70), "white")
    d = ImageDraw.Draw(fig)
    for i, (t, pair) in enumerate(zip(tiles, rows)):
        x = i * (tw + 3 * gap)
        fig.paste(pair[0], (x, 0)); fig.paste(pair[1], (x + th + gap, 0))
        al = t.get("alignment")
        note = f"{t['id']} {t['geom']['tile'][0]:.0f},{t['geom']['tile'][1]:.0f}  " + (
            f"align {al['status']}: E {al['east_cm']:+.1f} cm N {al['north_cm']:+.1f} cm ({al['n_reliable']} reliable)" if al else "preview")
        d.text((x, th + 6), note, fill=(0, 0, 0), font=font(14))
        d.text((x, th + 26), t["target"][:95], fill=(60, 60, 60), font=font(12))
    d.text((4, th + 48), "yellow = train|test split, cyan = test patch, arrows = Jan shift vs Nov (x20, green reliable, red rejected)",
           fill=(60, 60, 60), font=font(12))
    fig.save(path)


# --------------------------------------------------------------------------------------------------- build
def write_gpkgs(cfg, out, tiles, points):
    pts = gpd.GeoDataFrame(points, geometry=[Point(p["x"], p["y"]) for p in points], crs=CRS)
    for col, dt in (("class", "string"), ("note", "string"), ("labeller", "string"), ("labelled_at", "string")):
        pts[col] = pd.Series([None] * len(pts), dtype=dt)
    pts["needs_review"] = np.zeros(len(pts), np.int32)
    pts["label_source"] = "human"
    pts = pts.drop(columns=["row", "col"])
    pyogrio.write_dataframe(pts, out / "label_points.gpkg", layer=POINT_LAYER)
    patches = gpd.GeoDataFrame(
        [dict(patch_id=f"{t['id']}-P", tile_id=t["id"], x0=t["geom"]["patch"][0], y0=t["geom"]["patch"][1],
              x1=t["geom"]["patch"][2], y1=t["geom"]["patch"][3]) for t in tiles],
        geometry=[box(*t["geom"]["patch"]) for t in tiles], crs=CRS)
    gp = out / "gt_patches.gpkg"
    pyogrio.write_dataframe(patches, gp, layer=PATCH_LAYER)
    empty = gpd.GeoDataFrame({c: pd.Series([], dtype=dt) for c, dt in GT_SCHEMA}, geometry=gpd.GeoSeries([], crs=CRS), crs=CRS)
    for d in cfg["dates"]:
        pyogrio.write_dataframe(empty, gp, layer=gt_layer(d["date"]), geometry_type="Polygon")


GT_SCHEMA = [("patch_id", "string"), ("date", "string"), ("class", "string"), ("needs_review", "int32"),
             ("note", "string"), ("label_source", "string"), ("labeller", "string"), ("updated_at", "string")]


def build(cfg, preview=False, force=False):
    out = cfg["out"]; res = cfg["grid_res"]
    (out / "pack").mkdir(parents=True, exist_ok=True)
    tiles = [dict(t, geom=tile_geometry(t)) for t in cfg["tiles"]]
    for i, a in enumerate(tiles):
        for b in tiles[i + 1:]:
            if box(*a["geom"]["tile"]).intersects(box(*b["geom"]["tile"])) and box(*a["geom"]["tile"]).intersection(box(*b["geom"]["tile"])).area > 0:
                raise ValueError(f"tiles {a['id']} and {b['id']} overlap")
    if preview:
        picks_figure(cfg, tiles, out / "picks.png")
        return out / "picks.png"
    for f in ("label_points.gpkg", "gt_patches.gpkg"):
        if (out / f).exists() and not force:
            raise SystemExit(f"{out / f} exists; it may hold labels. Re-run with --force to rebuild the pack.")
    ref = next(d for d in cfg["dates"] if d.get("reference"))
    dates = [d["date"] for d in cfg["dates"]]
    rng_root = np.random.default_rng(cfg["seed"])
    all_points, manifest = [], dict(seed=cfg["seed"], grid_res_m=res, crs=CRS, created=time.strftime("%Y-%m-%dT%H:%M:%S"),
                                    classes=cfg["classes"], dates=cfg["dates"], tiles=[], timings_s={})
    t_all = time.time()
    for t in tiles:
        t0 = time.time()
        g = t["geom"]; m = cfg["context_margin_m"]
        ext = (g["tile"][0] - m, g["tile"][1] - m, g["tile"][2] + m, g["tile"][3] + m)
        ref_ext = read_ortho(ROOT / ref["ortho"], ext, res)
        dz, dz_tr, dz_res = stable_dz(cfg, ext, dates)
        t["shift_m"], t["alignment"] = {ref["date"]: (0.0, 0.0)}, None
        imgs_ext = {ref["date"]: ref_ext}
        for d in cfg["dates"]:
            if d.get("reference"):
                continue
            raw = read_ortho(ROOT / d["ortho"], ext, res)
            al = measure_alignment(cfg, ext, ref_ext, raw, dz, dz_tr, dz_res)
            if al["applied"]:
                sh = (al["east_cm"] / 100, al["north_cm"] / 100)
                fixed = read_ortho(ROOT / d["ortho"], ext, res, sh)
                chk = measure_alignment(cfg, ext, ref_ext, fixed, dz, dz_tr, dz_res)
                al["residual_after_correction"] = dict(east_cm=chk["east_cm"], north_cm=chk["north_cm"], status=chk["status"],
                                                       n_reliable=chk["n_reliable"])
            else:
                sh, fixed = (0.0, 0.0), raw
            al["date"], al["reference_date"] = d["date"], ref["date"]
            t["shift_m"][d["date"]] = sh; t["alignment"] = al; imgs_ext[d["date"]] = fixed
        m_px = int(round(m / res)); n_px = int(round(TILE_M / res))
        t["tile_imgs"] = {k: v[m_px:m_px + n_px, m_px:m_px + n_px] for k, v in imgs_ext.items()}
        t_align = time.time() - t0
        hz, hmeta = heights(cfg, g["tile"], dates)
        np.savez_compressed(out / "pack" / f"heights_{t['id']}.npz", **hz)
        tile_entry = dict(id=t["id"], target=t["target"], bounds=g, alignment=t["alignment"],
                          shift_applied_m={k: list(v) for k, v in t["shift_m"].items()}, heights=hmeta, files={})
        t_slic = 0.0
        for d in cfg["dates"]:
            dd, key = d["date"], d["key"]
            img = t["tile_imgs"][dd]
            Image.fromarray(img).save(out / "pack" / f"tile_{t['id']}_{dd}.png")
            Image.fromarray(imgs_ext[dd][..., :3]).save(out / "pack" / f"context_{t['id']}_{dd}.jpg", quality=90)
            with rasterio.open(out / "pack" / f"tile_{t['id']}_{dd}.tif", "w", driver="GTiff", width=img.shape[1], height=img.shape[0],
                               count=4, dtype="uint8", crs=CRS, transform=grid_transform(g["tile"], res), compress="deflate") as dst:
                dst.write(np.moveaxis(img, -1, 0))
            ts = time.time()
            labels = run_slic(cfg, img)
            t_slic += time.time() - ts
            with rasterio.open(out / "pack" / f"slic_{t['id']}_{dd}.tif", "w", driver="GTiff", width=labels.shape[1], height=labels.shape[0],
                               count=1, dtype="int32", crs=CRS, transform=grid_transform(g["tile"], res), compress="deflate", nodata=0) as dst:
                dst.write(labels, 1)
            pts = sample_points(cfg, img, labels, t["id"], key, g["tile"], np.random.default_rng(rng_root.integers(1 << 63)))
            for p in pts:
                p.update(date=dd, half="left")
            contact_sheet(img, pts, f"{t['id']}  {dd}  - label the surface under the centre of each cross (3 x 3 m crops)",
                          out / f"contact_{t['id']}_{dd}.png", res)
            all_points += pts
            tile_entry["files"][dd] = dict(tile=f"pack/tile_{t['id']}_{dd}.png", context=f"pack/context_{t['id']}_{dd}.jpg",
                                           geotiff=f"pack/tile_{t['id']}_{dd}.tif", slic=f"pack/slic_{t['id']}_{dd}.tif",
                                           contact_sheet=f"contact_{t['id']}_{dd}.png", context_bounds=list(ext),
                                           n_superpixels_left=int(len(np.unique(labels[:, :labels.shape[1] // 2])) - 1),
                                           n_superpixels_right=int(len(np.unique(labels[:, labels.shape[1] // 2:])) - 1),
                                           n_points=len(pts))
        tile_entry["files"]["heights"] = f"pack/heights_{t['id']}.npz"
        manifest["timings_s"][t["id"]] = dict(read_align=round(t_align, 1), slic=round(t_slic, 1), total=round(time.time() - t0, 1))
        manifest["tiles"].append(tile_entry)
        print(f"{t['id']}: {manifest['timings_s'][t['id']]}  alignment {t['alignment']['status']} "
              f"E {t['alignment']['east_cm']:+.2f} N {t['alignment']['north_cm']:+.2f} cm, {t['alignment']['n_reliable']} reliable", flush=True)
    manifest["timings_s"]["pack_total"] = round(time.time() - t_all, 1)
    manifest["slic"] = cfg["slic"]; manifest["sampling"] = cfg["sampling"]; manifest["alignment_settings"] = cfg["alignment"]
    picks_figure(cfg, tiles, out / "picks.png")
    write_gpkgs(cfg, out, tiles, all_points)
    manifest["points"] = {p["point_id"]: dict(tile=p["tile_id"], date=p["date"], row=p["row"], col=p["col"]) for p in all_points}
    (out / "pack.json").write_text(json.dumps(manifest, indent=1))
    return out / "pack.json"


def main():
    ap = argparse.ArgumentParser(prog="raven.experiment.pack")
    ap.add_argument("--config", default="config/experiment.yaml")
    ap.add_argument("--preview", action="store_true", help="only render picks.png for a tile check")
    ap.add_argument("--force", action="store_true", help="overwrite existing GeoPackages (destroys labels)")
    a = ap.parse_args()
    print(build(load(a.config), preview=a.preview, force=a.force))


if __name__ == "__main__":
    main()
