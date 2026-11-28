"""Try two off-the-shelf detectors on the K158 orthophoto, without any training.
  1. Ultralytics YOLOv8s-OBB (trained on DOTA aerial imagery) on 64 m corridor windows read at 10 cm/px.
  2. Grounding DINO tiny (text prompts) on the 16 native 2.49 cm sample tiles from ortho_tiles.py.
Usage: try_pretrained.py <orthophoto.tif>    ->  analysis/out/pretrained/"""
import csv, sys
from pathlib import Path
import numpy as np, rasterio, torch
from rasterio.windows import from_bounds
from PIL import Image, ImageDraw

OUT = Path(__file__).parent / "out"; P = OUT / "pretrained"; P.mkdir(exist_ok=True)
TIF = sys.argv[1]
TILE_M, TILE_PX = 16.0, 643
tiles = {int(r["tile_id"]): r for r in csv.DictReader(open(OUT / "tiles.csv"))}

def sheet(paths, name, cols=4, size=480):
    rows = -(-len(paths) // cols)
    s = Image.new("RGB", (cols * size, rows * size), "white")
    for i, p in enumerate(paths):
        s.paste(Image.open(p).convert("RGB").resize((size, size)), (i % cols * size, i // cols * size))
    s.save(P / name)

# ---- 1. aerial vehicle model, 10 cm/px windows along the corridor -------------------------------------------
from ultralytics import YOLO
WIN_M, WIN_PX = 64.0, 640
GSD = WIN_M / WIN_PX
ids = sorted(i for i, r in tiles.items() if int(r["corridor_m2"]) > 150)
pick = ids[:: max(1, len(ids) // 24)][:24]
obb = YOLO("yolov8s-obb.pt")
veh_rows, veh_imgs = [], []
with rasterio.open(TIF) as ds:
    for i in pick:
        cx, cy = float(tiles[i]["x_min"]) + TILE_M / 2, float(tiles[i]["y_min"]) + TILE_M / 2
        left, top = cx - WIN_M / 2, cy + WIN_M / 2
        win = from_bounds(left, top - WIN_M, left + WIN_M, top, ds.transform)
        a = ds.read([1, 2, 3, 4], window=win, out_shape=(4, WIN_PX, WIN_PX), boundless=True, fill_value=0)
        if (a[3] > 0).mean() < 0.5:
            continue
        rgb = np.ascontiguousarray(a[:3].transpose(1, 2, 0))
        r = obb.predict(rgb[..., ::-1], imgsz=WIN_PX, conf=0.25, verbose=False)[0]   # numpy input is BGR
        f = P / f"veh_{i:05d}.png"; Image.fromarray(r.plot()[..., ::-1]).save(f); veh_imgs.append(f)
        for c, s, (x, y, w, h, _) in zip(r.obb.cls.tolist(), r.obb.conf.tolist(), r.obb.xywhr.tolist()):
            veh_rows.append([f"win_{i}", r.names[int(c)], round(s, 3), round(left + x * GSD, 2), round(top - y * GSD, 2),
                             round(w * GSD, 2), round(h * GSD, 2)])
with open(P / "vehicles_obb.csv", "w", newline="") as fh:
    csv.writer(fh).writerows([["source", "label", "score", "x_utm", "y_utm", "w_m", "h_m"]] + veh_rows)
sheet(veh_imgs, "vehicles_sheet.png", cols=6, size=400)
print(f"OBB: {len(veh_imgs)} windows, {len(veh_rows)} detections")
for lab in sorted({r[1] for r in veh_rows}):
    print(f"  {lab}: {sum(r[1] == lab for r in veh_rows)}")

# ---- 2. Grounding DINO, text prompts, native 2.49 cm tiles ------------------------------------------------
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
MID = "IDEA-Research/grounding-dino-tiny"
proc = AutoProcessor.from_pretrained(MID)
dino = AutoModelForZeroShotObjectDetection.from_pretrained(MID).eval()
TEXT = "manhole cover. drain grate. delineator post. checkerboard target. car. road marking."
px = TILE_M / TILE_PX
dino_rows, dino_imgs = [], []
for f in sorted((OUT / "tiles").glob("tile_*.png")):
    tid = int(f.stem.split("_")[1]); t = tiles[tid]
    im = Image.open(f).convert("RGB")
    inp = proc(images=im, text=TEXT, return_tensors="pt")
    with torch.no_grad():
        o = dino(**inp)
    r = proc.post_process_grounded_object_detection(o, inp.input_ids, threshold=0.3, text_threshold=0.25,
                                                    target_sizes=[im.size[::-1]])[0]
    labels = r.get("text_labels", r.get("labels"))
    d = ImageDraw.Draw(im)
    for b, s, lab in zip(r["boxes"].tolist(), r["scores"].tolist(), labels):
        d.rectangle(b, outline=(255, 60, 0), width=3); d.text((b[0] + 3, b[1] + 2), f"{lab} {s:.2f}", fill=(255, 255, 0))
        mx, my = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        dino_rows.append([f.stem, lab, round(s, 3), round(float(t["x_min"]) + mx * px, 2),
                          round(float(t["y_min"]) + TILE_M - my * px, 2), round((b[2] - b[0]) * px, 2), round((b[3] - b[1]) * px, 2)])
    g = P / f"dino_{f.stem}.png"; im.save(g); dino_imgs.append(g)
with open(P / "dino.csv", "w", newline="") as fh:
    csv.writer(fh).writerows([["source", "label", "score", "x_utm", "y_utm", "w_m", "h_m"]] + dino_rows)
sheet(dino_imgs, "dino_sheet.png")
print(f"DINO: {len(dino_imgs)} tiles, {len(dino_rows)} detections")
for lab in sorted({r[1] for r in dino_rows}):
    print(f"  {lab}: {sum(r[1] == lab for r in dino_rows)}")
