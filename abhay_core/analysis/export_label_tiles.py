"""Export every corridor tile from tiles.csv at native 2.49 cm (16 m = 643 px) as JPEG for labelling,
split train / val / test by road section (never randomly, so neighbouring tiles cannot leak between splits).
Sections: tile centres projected on the corridor's main axis, cut into 10 equal-count bands;
band 3 -> val, band 7 -> test, the rest -> train. Tiles less than 20 % covered by image data are skipped.
Usage: export_label_tiles.py <orthophoto.tif>  ->  analysis/out/label_tiles/{train,val,test}/, split.csv"""
import csv, sys
from pathlib import Path
import numpy as np, rasterio
from rasterio.windows import from_bounds
from PIL import Image

OUT = Path(__file__).parent / "out"; L = OUT / "label_tiles"
TILE_M, TILE_PX, SECTIONS, VAL, TEST = 16.0, 643, 10, 3, 7
rows = list(csv.DictReader(open(OUT / "tiles.csv")))
xy = np.array([[float(r["x_min"]) + TILE_M / 2, float(r["y_min"]) + TILE_M / 2] for r in rows])
c = xy - xy.mean(0)
axis = np.linalg.svd(c, full_matrices=False)[2][0]                 # main direction of the corridor
rank = np.argsort(np.argsort(c @ axis))
section = rank * SECTIONS // len(rows)
split = np.where(section == VAL, "val", np.where(section == TEST, "test", "train"))

for s in ("train", "val", "test"):
    (L / s).mkdir(parents=True, exist_ok=True)
kept = []
with rasterio.open(sys.argv[1]) as ds:
    for r, sec, sp in zip(rows, section, split):
        x0, y0 = float(r["x_min"]), float(r["y_min"])
        a = ds.read([1, 2, 3, 4], window=from_bounds(x0, y0, x0 + TILE_M, y0 + TILE_M, ds.transform),
                    out_shape=(4, TILE_PX, TILE_PX), boundless=True, fill_value=0)
        if (a[3] > 0).mean() < 0.2:
            continue
        Image.fromarray(np.ascontiguousarray(a[:3].transpose(1, 2, 0))).save(
            L / sp / f"tile_{int(r['tile_id']):05d}.jpg", quality=92)
        kept.append([r["tile_id"], r["x_min"], r["y_min"], int(sec), sp])
with open(L / "split.csv", "w", newline="") as fh:
    csv.writer(fh).writerows([["tile_id", "x_min", "y_min", "section", "split"]] + kept)
for sp in ("train", "val", "test"):
    print(sp, sum(k[4] == sp for k in kept))
print("skipped (mostly no-data):", len(rows) - len(kept))
