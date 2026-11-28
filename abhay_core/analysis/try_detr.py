"""Try DETR (facebook/detr-resnet-50, COCO classes) on the K158 orthophoto, without training.
Same inputs as try_pretrained.py: 24 corridor windows at 10 cm/px and the 16 native 2.49 cm sample tiles.
Usage: try_detr.py <orthophoto.tif>    ->  analysis/out/pretrained/detr_*"""
import csv, sys
from pathlib import Path
import numpy as np, rasterio, torch
from rasterio.windows import from_bounds
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, AutoModelForObjectDetection

OUT = Path(__file__).parent / "out"; P = OUT / "pretrained"; P.mkdir(exist_ok=True)
tiles = {int(r["tile_id"]): r for r in csv.DictReader(open(OUT / "tiles.csv"))}
MID = "facebook/detr-resnet-50"
proc = AutoImageProcessor.from_pretrained(MID)
model = AutoModelForObjectDetection.from_pretrained(MID).eval()

def images():
    """yield (name, PIL image, left, top, metres per pixel)"""
    ids = sorted(i for i, r in tiles.items() if int(r["corridor_m2"]) > 150)
    with rasterio.open(sys.argv[1]) as ds:
        for i in ids[:: max(1, len(ids) // 24)][:24]:        # same windows as try_pretrained.py
            cx, cy = float(tiles[i]["x_min"]) + 8, float(tiles[i]["y_min"]) + 8
            left, top = cx - 32, cy + 32
            a = ds.read([1, 2, 3, 4], window=from_bounds(left, top - 64, left + 64, top, ds.transform),
                        out_shape=(4, 640, 640), boundless=True, fill_value=0)
            if (a[3] > 0).mean() >= 0.5:
                yield f"win_{i:05d}", Image.fromarray(np.ascontiguousarray(a[:3].transpose(1, 2, 0))), left, top, 0.1
    for f in sorted((OUT / "tiles").glob("tile_*.png")):
        t = tiles[int(f.stem.split("_")[1])]
        yield f.stem, Image.open(f).convert("RGB"), float(t["x_min"]), float(t["y_min"]) + 16, 16 / 643

rows, shots = [], {"win": [], "tile": []}
for name, im, left, top, gsd in images():
    inp = proc(images=im, return_tensors="pt")
    with torch.no_grad():
        o = model(**inp)
    r = proc.post_process_object_detection(o, threshold=0.5, target_sizes=[im.size[::-1]])[0]
    d = ImageDraw.Draw(im)
    for b, s, l in zip(r["boxes"].tolist(), r["scores"].tolist(), r["labels"].tolist()):
        lab = model.config.id2label[l]
        d.rectangle(b, outline=(255, 60, 0), width=3); d.text((b[0] + 3, b[1] + 2), f"{lab} {s:.2f}", fill=(255, 255, 0))
        rows.append([name, lab, round(s, 3), round(left + (b[0] + b[2]) / 2 * gsd, 2), round(top - (b[1] + b[3]) / 2 * gsd, 2),
                     round((b[2] - b[0]) * gsd, 2), round((b[3] - b[1]) * gsd, 2)])
    f = P / f"detr_{name}.png"; im.save(f); shots[name.split("_")[0]].append(f)

with open(P / "detr.csv", "w", newline="") as fh:
    csv.writer(fh).writerows([["source", "label", "score", "x_utm", "y_utm", "w_m", "h_m"]] + rows)
for kind, cols, size in (("win", 6, 400), ("tile", 4, 480)):
    ps = shots[kind]; s = Image.new("RGB", (cols * size, -(-len(ps) // cols) * size), "white")
    for i, p in enumerate(ps):
        s.paste(Image.open(p).resize((size, size)), (i % cols * size, i // cols * size))
    s.save(P / f"detr_{kind}_sheet.png")
print(f"DETR: {len(shots['win'])} windows + {len(shots['tile'])} tiles, {len(rows)} detections")
for lab in sorted({r[1] for r in rows}):
    print(f"  {lab}: win {sum(r[1] == lab and r[0].startswith('win') for r in rows)}, "
          f"tile {sum(r[1] == lab and r[0].startswith('tile') for r in rows)}")
