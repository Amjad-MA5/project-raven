"""Corridor-wide candidate scan for small construction objects (manholes, gullies, covers) – EXPLORATION ONLY.
Goal: estimate HOW MANY such objects exist, to decide whether counting is worth building.
  export  (env raven, GDAL):   12 m tiles (482 px, 1 m overlap) over design EP area + 3 m -> explore/cache/scan_tiles/
  detect  (env with torch):    OWLv2 on all tiles -> explore/scan_detections.csv
  review  (env raven):         merge duplicates, crop top candidates from the ortho -> explore/figs/scan_review_<k>.png
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

ORTHO = "data/raw/challenges/eyes-in-the-sky/orthophotos/K158_2026-11-05.tif"
DESIGN = "data/raw/challenges/eyes-in-the-sky/design/"
TD = Path("explore/cache/scan_tiles"); IDX = TD / "index.csv"; DET = Path("explore/scan_detections.csv")
TILE_M, STEP_M = 12.0, 11.0
PROMPTS = ["a manhole cover", "a storm drain grate", "a round metal lid on the ground",
           "a rectangular utility cover", "a concrete pipe"]


def export():
    import rasterio
    from PIL import Image
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union
    sys.path.insert(0, "scripts")
    from explore_design import parse
    _, surf = parse(DESIGN + "K158N-DGM-EP-V31.xml")
    corr = unary_union([Polygon(b[:, :2]).buffer(0) for t, b in surf[0][3] if t == "outer"]).buffer(3)
    TD.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = corr.bounds
    n = 0
    with rasterio.open(ORTHO) as src, open(IDX, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["name", "x0", "y0", "x1", "y1", "valid"])
        px = int(round(TILE_M / src.res[0]))
        for yy in np.arange(y1, y0 - TILE_M, -STEP_M):
            for xx in np.arange(x0, x1, STEP_M):
                b = box(xx, yy - TILE_M, xx + TILE_M, yy)
                if not b.intersects(corr):
                    continue
                win = from_bounds(xx, yy - TILE_M, xx + TILE_M, yy, transform=src.transform)
                a = src.read(window=win, out_shape=(4, px, px), boundless=True, fill_value=0, resampling=Resampling.bilinear)
                v = float((a[3] > 0).mean())
                if v < 0.2:
                    continue
                name = f"t_{int(xx)}_{int(yy)}"
                Image.fromarray(np.moveaxis(a[:3], 0, -1)).save(TD / f"{name}.jpg", quality=92)
                w.writerow([name, xx, yy - TILE_M, xx + TILE_M, yy, round(v, 3)]); n += 1
    print("exported", n, "tiles of", px, "px")


def detect(batch=4, thr=0.08):
    import torch
    from PIL import Image
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    proc = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
    model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").to(dev).eval()
    rows = list(csv.DictReader(open(IDX)))
    t0 = time.time()
    with open(DET, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["tile", "label", "score", "E", "N", "w_m", "h_m"])
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            ims = [Image.open(TD / f"{r['name']}.jpg").convert("RGB") for r in chunk]
            inp = proc(text=[PROMPTS] * len(ims), images=ims, return_tensors="pt").to(dev)
            with torch.no_grad():
                out = model(**inp)
            sz = torch.tensor([[im.size[1], im.size[0]] for im in ims])
            dets = proc.post_process_object_detection(out, threshold=thr, target_sizes=sz)
            for r, im, d in zip(chunk, ims, dets):
                s = TILE_M / im.size[0]
                for bb, sc, lb in zip(d["boxes"].cpu().numpy(), d["scores"].cpu().numpy(), d["labels"].cpu().numpy()):
                    wm, hm = (bb[2] - bb[0]) * s, (bb[3] - bb[1]) * s
                    if not (0.2 <= wm <= 3.0 and 0.2 <= hm <= 3.0):
                        continue
                    E = float(r["x0"]) + (bb[0] + bb[2]) / 2 * s
                    N = float(r["y1"]) - (bb[1] + bb[3]) / 2 * s
                    w.writerow([r["name"], PROMPTS[lb], round(float(sc), 4), round(E, 2), round(N, 2), round(wm, 2), round(hm, 2)])
            if (i // batch) % 25 == 0:
                el = time.time() - t0
                print(f"{i + len(chunk)}/{len(rows)} tiles  {el:.0f}s  eta {el / (i + len(chunk)) * (len(rows) - i - len(chunk)):.0f}s", flush=True)
    print("done", time.time() - t0, "s")


def review(top=60):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import rasterio
    from rasterio.windows import from_bounds
    d = pd.read_csv(DET)
    print("raw detections:", len(d)); print(d.groupby("label")["score"].describe())
    # merge duplicates (overlapping tiles / multiple prompts): greedy by score within 0.6 m
    d = d.sort_values("score", ascending=False).reset_index(drop=True)
    keep, used = [], np.zeros(len(d), bool)
    xy = d[["E", "N"]].to_numpy()
    for i in range(len(d)):
        if used[i]:
            continue
        m = np.hypot(*(xy - xy[i]).T) < 0.6
        used |= m
        keep.append(dict(d.loc[i], n_hits=int(m.sum()), labels="|".join(sorted(set(d.loc[m, "label"].str.replace("a ", ""))))))
    u = pd.DataFrame(keep)
    u.to_csv("explore/scan_candidates.csv", index=False)
    print("unique candidates:", len(u), " score>=0.15:", int((u.score >= 0.15).sum()), " >=0.2:", int((u.score >= 0.2).sum()))
    sel = u.head(top)
    with rasterio.open(ORTHO) as src:
        k = 0
        for s in range(0, len(sel), 30):
            part = sel.iloc[s:s + 30]
            fig, ax = plt.subplots(5, 6, figsize=(18, 16))
            for a_, (_, r) in zip(ax.ravel(), part.iterrows()):
                h = 1.6
                win = from_bounds(r.E - h, r.N - h, r.E + h, r.N + h, transform=src.transform)
                im = np.moveaxis(src.read((1, 2, 3), window=win, boundless=True, fill_value=0), 0, -1)
                a_.imshow(im); a_.axis("off")
                a_.set_title(f"#{s + list(part.index).index(r.name)} {r.score:.2f} {r.labels[:28]}\n{r.E:.1f} {r.N:.1f} ({r.w_m:.1f}×{r.h_m:.1f} m)", fontsize=7)
            for a_ in ax.ravel()[len(part):]:
                a_.axis("off")
            fig.suptitle(f"Corridor scan – top candidates {s}–{s + len(part) - 1} (3.2 m crops, ortho 2.5 cm)")
            fig.tight_layout(); fig.savefig(f"explore/figs/scan_review_{k}.png", dpi=70); plt.close(fig); k += 1


if __name__ == "__main__":
    {"export": export, "detect": detect, "review": review}[sys.argv[1]]()
