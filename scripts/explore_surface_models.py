"""Bake-off of zero-shot surface models (V4) on the private references, plus the height veto (V5).

References (all local, git-ignored):
  - outputs/experiment/gt_patches.gpkg   right-half 25 m patches of T1-T3, both dates, five materials
  - outputs/experiment/label_points.gpkg 210 human points (left halves)
  - data/labels/pavement/review.gpkg     six held-out November test sections, binary pavement, 0.25 m cells
Selection rule (fixed before the run): pooled IoU on the November test sections, tie-break November patch
macro F1. January is reported, not used to choose.

    pixi run -e detect python -m scripts.explore_surface_models [--runs segfly:0.025,0.05 segformer:0.05,0.1]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import torch
from rasterio.features import rasterize

from raven.config import load_config
from raven.engine.layers import SIDE_STATES, build_model, road_state_names
from raven.grid import Grid
from raven.ingest import design as design_io
from raven.surface_fusion import (MATERIALS, PAVED, fuse, heights, implied_material, load_models, orthophoto,
                                  predict, read_rgb)

EXP = Path("outputs/experiment")
DATES = ["2026-01-15", "2026-11-05"]
TILES = ["T1", "T2", "T3"]
DEFAULT_RUNS = ["segfly:0.025,0.05", "segformer:0.025,0.05,0.1,0.2,0.4", "ensemble:0.025,0.05"]
COLORS = np.array([[60, 60, 60], [200, 200, 200], [150, 90, 40], [40, 170, 40], [230, 40, 230], [0, 0, 0]], np.uint8)


def f1(m):
    d = np.diag(m); den = m.sum(0) + m.sum(1)
    return np.divide(2 * d, den, where=den > 0, out=np.full(len(d), np.nan))


def summary(cm):
    a_ref, a_pred = cm[0].sum() * 0.0025, cm[:, 0].sum() * 0.0025
    return dict(macro_F1=round(float(np.nanmean(f1(cm))), 3), acc=round(float(np.trace(cm) / cm.sum()), 3),
                per_class_F1=[None if np.isnan(v) else round(float(v), 3) for v in f1(cm)],
                asphalt_m2_pred=round(a_pred, 1), asphalt_m2_ref=round(a_ref, 1),
                asphalt_err_pct=round(100 * (a_pred - a_ref) / a_ref, 1) if a_ref else None, confusion=cm.tolist())


class Heights:
    """Per-date cleaned surface, geometric state and occlusion on the common grid, sampled at world points."""

    def __init__(self, cfg):
        self.grid = Grid.from_config(cfg)
        self.lm = build_model(design_io.load_design(cfg, self.grid), cfg)
        self.d = {}
        for date in DATES:
            S, geo, occ = heights(cfg, self.grid, date, self.lm)
            self.d[date] = (S.z, geo, occ)

    def sample(self, date, x, y):
        r, c, ok = self.grid.index(x, y)
        r, c = np.clip(r, 0, self.grid.height - 1), np.clip(c, 0, self.grid.width - 1)
        z, geo, occ = self.d[date]
        return z[r, c], geo[r, c], occ[r, c], self.lm.bands[0].bottom[r, c]

    def fuse(self, date, material, x, y):
        z, geo, occ, base = self.sample(date, x, y)
        return fuse(material, geo, z, base, self.lm.top_tol, occ, road_state_names(self.lm), SIDE_STATES)


def tile_pixels(ttr, shape):
    xs = ttr.c + (np.arange(shape[1]) + 0.5) * ttr.a
    ys = ttr.f + (np.arange(shape[0]) + 0.5) * ttr.e
    return np.meshgrid(xs, ys)


def experiment(cfg, models, gsd, device, H, ctx, sheet):
    gtl = {d: gpd.read_file(EXP / "gt_patches.gpkg", layer=l) for d, l in zip(DATES, ("jan", "nov"))}
    pts = gpd.read_file(EXP / "label_points.gpkg", layer="label_points")
    pts = pts[pts["class"].isin(MATERIALS)]
    out = {}
    for date in DATES:
        cm, cmf, pm = (np.zeros((5, 5), np.int64) for _ in range(3))
        for tile in TILES:
            with rasterio.open(EXP / tile / f"{date}_rgb.tif") as s:
                tb, tshape, ttr = s.bounds, s.shape, s.transform
            b = (tb.left - ctx, tb.bottom - ctx, tb.right + ctx, tb.top + ctx)
            rgb, valid = read_rgb(orthophoto(cfg, date), b, gsd)
            mat = predict(models, rgb, device).argmax(0).cpu().numpy()
            rows = np.clip(((b[3] - (tb.top - (np.arange(tshape[0]) + 0.5) * 0.05)) / gsd).astype(int), 0, mat.shape[0] - 1)
            cols = np.clip((((tb.left + (np.arange(tshape[1]) + 0.5) * 0.05) - b[0]) / gsd).astype(int), 0, mat.shape[1] - 1)
            m_t, ok_t = mat[np.ix_(rows, cols)], valid[np.ix_(rows, cols)]
            X, Y = tile_pixels(ttr, tshape)
            m_f = implied_material(m_t, H.fuse(date, m_t, X, Y))
            parts = gtl[date][gtl[date].tile == tile]
            gt = rasterize([(g, MATERIALS.index(k) + 1) for g, k in zip(parts.geometry, parts["class"])],
                           out_shape=tshape, transform=ttr, dtype="uint8")
            sel = (gt > 0) & ok_t
            np.add.at(cm, (gt[sel] - 1, m_t[sel]), 1)
            np.add.at(cmf, (gt[sel] - 1, m_f[sel]), 1)
            p = pts[(pts.tile == tile) & (pts.date == date)]
            for geom, k in zip(p.geometry, p["class"]):
                r, c = rasterio.transform.rowcol(ttr, geom.x, geom.y)
                pm[MATERIALS.index(k), m_t[r, c]] += 1
            step = max(1, int(round(0.1 / gsd)))
            sheet.append(np.concatenate([rgb[::step, ::step], COLORS[np.where(valid, mat, 5)][::step, ::step]], 1))
        out[date] = dict(patch=summary(cm), patch_height_veto=summary(cmf),
                         points=dict(n=int(pm.sum()), acc=round(float(np.trace(pm) / pm.sum()), 3),
                                     macro_F1=round(float(np.nanmean(f1(pm))), 3), confusion=pm.tolist()))
    return out


def sections(cfg, models, gsd, device, ctx, cell=0.25):
    review = Path("data/labels/pavement/review.gpkg")
    secs = gpd.read_file(review, layer="sections")
    groups = {n: gpd.read_file(review, layer=n) for n in ("pavement", "ignore")}
    rows, pooled = [], np.zeros(3, np.int64)
    ortho = orthophoto(cfg, "2026-11-05")
    for s in secs[secs.split == "test"].itertuples():
        x0, y0, x1, y1 = s.geometry.bounds
        shape = (int(round((y1 - y0) / cell)), int(round((x1 - x0) / cell)))
        tr = rasterio.transform.from_origin(x0, y1, cell, cell)
        truth = np.zeros(shape, np.uint8)
        for name, v in (("pavement", 1), ("ignore", 255)):
            g = groups[name].loc[groups[name].section == s.section, "geometry"]
            if len(g):
                truth[rasterize(g, out_shape=shape, transform=tr) == 1] = v
        b = (x0 - ctx, y0 - ctx, x1 + ctx, y1 + ctx)
        rgb, valid = read_rgb(ortho, b, gsd)
        mat = predict(models, rgb, device).argmax(0).cpu().numpy()
        rr = ((b[3] - (y1 - (np.arange(shape[0]) + 0.5) * cell)) / gsd).astype(int)
        cc = (((x0 + (np.arange(shape[1]) + 0.5) * cell) - b[0]) / gsd).astype(int)
        pred = mat[np.ix_(rr, cc)] == PAVED; ok = (truth != 255) & valid[np.ix_(rr, cc)]
        t = truth == 1
        tp, fp, fn = int((pred & t & ok).sum()), int((pred & ~t & ok).sum()), int((~pred & t & ok).sum())
        pooled += (tp, fp, fn)
        rows.append(dict(section=s.section, iou=round(tp / (tp + fp + fn), 3) if tp + fp + fn else None, tp=tp, fp=fp, fn=fn))
    tp, fp, fn = (int(v) for v in pooled)
    return dict(pooled=dict(iou=round(tp / (tp + fp + fn), 3), precision=round(tp / (tp + fp), 3),
                            recall=round(tp / (tp + fn), 3), extra_m2=fp * cell ** 2, missed_m2=fn * cell ** 2),
                sections=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, help="model:gsd,gsd,...")
    ap.add_argument("--context-m", type=float, default=16.0)
    ap.add_argument("--out", type=Path, default=Path("outputs/segfly/bakeoff"))
    a = ap.parse_args()
    cfg = load_config()
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(cfg["surface_fusion"]["model_dir"])
    loaded = {n: load_models(n, root, device)[0] for n in ("segfly", "segformer")}
    t0 = time.time(); H = Heights(cfg); print(f"heights ready {time.time() - t0:.0f}s")
    results = []
    from PIL import Image
    for run in a.runs:
        name, gsds = run.split(":")
        models = list(loaded.values()) if name == "ensemble" else [loaded[name]]
        for gsd in map(float, gsds.split(",")):
            t0 = time.time(); sheet = []
            r = dict(model=name, gsd_cm=round(gsd * 100, 1),
                     **experiment(cfg, models, gsd, device, H, a.context_m, sheet),
                     sections_nov=sections(cfg, models, gsd, device, a.context_m), seconds=round(time.time() - t0, 1))
            results.append(r)
            n, j = r["2026-11-05"], r["2026-01-15"]
            print(f"{name:9s} {gsd*100:4.1f} cm | Nov sections IoU {r['sections_nov']['pooled']['iou']:.3f} | "
                  f"Nov patch F1 {n['patch']['macro_F1']:.3f} asph {n['patch']['asphalt_err_pct']}% veto F1 {n['patch_height_veto']['macro_F1']:.3f} | "
                  f"Jan patch F1 {j['patch']['macro_F1']:.3f} acc {j['patch']['acc']:.3f} asph {j['patch']['asphalt_m2_pred']} m2 "
                  f"-> veto F1 {j['patch_height_veto']['macro_F1']:.3f} acc {j['patch_height_veto']['acc']:.3f} asph {j['patch_height_veto']['asphalt_m2_pred']} m2 | {r['seconds']}s", flush=True)
            h = max(s.shape[0] for s in sheet); w = max(s.shape[1] for s in sheet)
            canvas = np.zeros((h * 3, w * 2, 3), np.uint8)
            for k, s in enumerate(sheet):          # columns: dates; rows: tiles
                d, t = divmod(k, 3); canvas[t * h:t * h + s.shape[0], d * w:d * w + s.shape[1]] = s
            Image.fromarray(canvas).save(a.out / f"sheet_{name}_{int(round(gsd * 1000))}mm.jpg", quality=85)
            (a.out / "results.json").write_text(json.dumps(dict(materials=MATERIALS, rows="reference", results=results), indent=1))
    best = max(results, key=lambda r: (r["sections_nov"]["pooled"]["iou"], r["2026-11-05"]["patch"]["macro_F1"]))
    print(f"selected by the fixed rule: {best['model']} at {best['gsd_cm']} cm")


if __name__ == "__main__":
    main()
