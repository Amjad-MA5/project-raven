"""Render images + data.js for the local data viewer (explore/viewer/index.html).
All map layers share ONE extent so they can be swiped/overlaid pixel-exact.
Run in env `raven`:  python scripts/make_viewer.py
"""
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import LightSource
from PIL import Image
from scipy import ndimage
from shapely.geometry import Polygon

sys.path.insert(0, "scripts")
from explore_design import parse  # noqa: E402

C = Path("explore/cache"); OUT = Path("explore/viewer"); IMG = OUT / "img"
IMG.mkdir(parents=True, exist_ok=True)
DATES = ["2025-01-22", "2026-01-15", "2026-11-05"]
X0, X1, Y0, Y1 = 389700.0, 391740.0, 5881754.0, 5884564.0   # corridor extent (inside common grid)
DEC = 3                                                      # 0.5 m grid -> 1.5 m px
BG = (17, 19, 24)


def rd(name):
    with rasterio.open(C / name) as s:
        c0, c1 = int((X0 - s.bounds.left) / 0.5), int((X1 - s.bounds.left) / 0.5)
        r0, r1 = int((s.bounds.top - Y1) / 0.5), int((s.bounds.top - Y0) / 0.5)
        a = s.read()[:, r0:r1, c0:c1]
    a = a[:, ::DEC, ::DEC]
    return a[0] if a.shape[0] == 1 else a


def save(rgb, valid, name):
    out = np.empty(rgb.shape, np.uint8); out[:] = BG
    out[valid] = rgb[valid]
    Image.fromarray(out).save(IMG / name, quality=86)


def cmap_rgb(v, cmap, lo, hi):
    return (plt.get_cmap(cmap)(np.clip((v - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)


def main():
    ls = LightSource(315, 45)
    z, valid = {}, {}
    for d in DATES:
        rgb = np.moveaxis(rd(f"grid_{d}_0.5m_rgb.tif"), 0, -1)
        z[d] = rd(f"grid_{d}_0.5m_zmean.tif"); valid[d] = np.isfinite(z[d])
        save(rgb, valid[d], f"colour_{d}.jpg")
        zf = np.where(valid[d], z[d], 0)
        hs = ls.hillshade(zf, vert_exag=4, dx=0.5 * DEC, dy=0.5 * DEC)
        col = cmap_rgb(z[d], "terrain", -1, 12).astype(float)
        save((col * (0.45 + 0.55 * hs[..., None])).astype(np.uint8), valid[d], f"height_{d}.jpg")
    gray = {d: np.where(valid[d], ls.hillshade(np.where(valid[d], z[d], 0), vert_exag=4, dx=1.5, dy=1.5), 0) for d in DATES}
    # change vs previous flight
    for A, B in [(DATES[0], DATES[1]), (DATES[1], DATES[2])]:
        dz = z[B] - z[A]; v = np.isfinite(dz)
        col = cmap_rgb(dz, "RdBu_r", -2, 2).astype(float)
        base = (gray[B][..., None] * 255 * 0.5 + 60)
        a = np.clip(np.abs(dz) / 0.3, 0, 1)[..., None]  # fade small changes into grey
        mix = np.nan_to_num(col * a + base * (1 - a)).astype(np.uint8)
        save(mix, v | valid[B], f"change_{B}.jpg")
    # difference to design EP (earthworks) and OKD (pavement)
    ep = rd("design_EP_0.5m.tif"); okd = rd("design_OKD_0.5m.tif")
    for d in DATES:
        base = np.repeat((gray[d][..., None] * 255 * 0.55 + 50), 3, axis=2)
        for name, dz_ in (("EP", ep), ("OKD", okd)):
            diff = z[d] - dz_; v = np.isfinite(diff)
            col = cmap_rgb(diff, "RdBu_r", -1, 1)
            mix = base.copy(); mix[v] = col[v]
            save(mix.astype(np.uint8), valid[d], f"design{name}_{d}.jpg")
    # road build state (depth below design asphalt top, inside design road footprint) – see scripts/explore_layers.py
    STATES = [("asphalt", -0.05, 0.12, (40, 40, 46)), ("upper base", 0.12, 0.22, (120, 120, 132)),
              ("gravel top", 0.22, 0.40, (222, 196, 140)), ("subgrade", 0.40, 0.60, (232, 140, 50)),
              ("below subgrade", 0.60, 99, (200, 50, 50)), ("above design", -99, -0.05, (140, 80, 205))]
    road = np.isfinite(okd) & np.isfinite(ep)
    state_area = {}
    for d in DATES:
        base = np.repeat((gray[d][..., None] * 255 * 0.35 + 130), 3, axis=2)
        dd = okd - z[d]
        img = base.copy()
        state_area[d] = {}
        for n, lo, hi, c in STATES:
            m = road & np.isfinite(dd) & (dd > lo) & (dd <= hi)
            img[ndimage.binary_dilation(m, iterations=1)] = c
            state_area[d][n] = round(float(m.sum() * (0.5 * DEC) ** 2))
        save(img.astype(np.uint8), valid[d], f"state_{d}.jpg")
    # design outlines in pixel coords of the viewer images
    H, W = z[DATES[0]].shape
    _, surf = parse("data/raw/challenges/eyes-in-the-sky/design/K158N-DGM-EP-V31.xml")
    polys = []
    for t, b in surf[0][3]:
        if t != "outer":
            continue
        p = Polygon(b[:, :2]).buffer(0).simplify(1.0)
        geoms = getattr(p, "geoms", [p])
        for g in geoms:
            xy = np.asarray(g.exterior.coords)
            polys.append([[round((x - X0) / (X1 - X0) * W, 1), round((Y1 - y) / (Y1 - Y0) * H, 1)] for x, y in xy])
    # stats for the cards
    pcs = {d: json.loads((C / f"pcstats_{d}.json").read_text()) for d in DATES}
    dvp = json.loads(Path("explore/design_vs_pc.json").read_text())
    fine = json.loads(Path("explore/alignment_fine.json").read_text())["vertical_hard"]
    data = dict(
        extent=[X0, X1, Y0, Y1], size=[W, H], px_m=0.5 * DEC, dates=DATES, outlines=polys,
        flights={d: dict(points=pcs[d]["points"], area_km2=round(pcs[d]["covered_area_m2"] / 1e6, 3),
                         density=round(pcs[d]["density_pts_m2_on_covered"]),
                         okd_within5=round(dvp[d]["OKD"]["frac_within_5cm"] * 100),
                         below_ep_m3=round(dvp[d]["EP"]["volume_below_design_m3"]),
                         okd_median=round(dvp[d]["OKD"]["median_m"], 2), states=state_area[d]) for d in DATES},
        quantities=json.loads(Path("explore/quantities_preview.json").read_text()) if Path("explore/quantities_preview.json").exists() else None,
        change={k.split("_")[1]: dict(fill=round(v["fill_m3"]), cut=round(v["cut_m3"]), net=round(v["net_m3"]))
                for k, v in dvp.items() if k.startswith("change_")},
        align={k: dict(median_cm=round(v["median_dz_m"] * 100, 1), nmad_cm=round(v["nmad_dz_m"] * 100, 1)) for k, v in fine.items()},
    )
    (OUT / "data.js").write_text("window.RAVEN = " + json.dumps(data) + ";\n")
    # ortho gallery: copy sample crops + area views
    g = IMG / "ortho"; g.mkdir(exist_ok=True)
    for p in Path("explore/samples").rglob("*.png"):
        Image.open(p).convert("RGB").save(g / f"{p.parent.name}__{p.stem}.jpg", quality=88)
    for p in ["ortho_2026-11-05_thumb.png", "curb_profiles.png", "design_K158N-DGM-EP-V31.png"]:
        shutil.copy(Path("explore/figs") / p, IMG / p)
    th = np.load(C / "ortho_thumb.npy")
    Image.fromarray(np.moveaxis(th[:3], 0, -1)).save(IMG / "ortho_overview.jpg", quality=85)
    print("viewer images:", W, "x", H, "px;", len(polys), "outline polygons")


if __name__ == "__main__":
    main()
