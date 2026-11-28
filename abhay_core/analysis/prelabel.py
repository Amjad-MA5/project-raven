"""Draft boxes (Label Studio predictions) for the K158 tiles, for people to check and correct.
Sources: DETR (facebook/detr-resnet-50) for cars; Grounding DINO tiny for AeroPoints, delineator posts and
construction machines. Every box must also fit the class's real size at 2.49 cm/px, then boxes of the same
label overlapping > 50 % are merged. Manholes / gullies get no drafts: every DINO box for them was wrong.
Usage: prelabel.py <split> [<split> ...]      (needs the local Label Studio running, see labelstudio_setup.py)"""
import csv, sys
from pathlib import Path
import requests, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection, AutoProcessor, AutoModelForZeroShotObjectDetection

ROOT = Path(__file__).resolve().parents[1]
TILES = ROOT / "analysis" / "out" / "label_tiles"
URL, MODEL_VERSION = "http://127.0.0.1:8080", "prelabel-detr-dino-v1"
PX_M = 16.0 / 643                                                  # metres per pixel
# label: (min long side m, max long side m, max aspect ratio)
SIZE = {"car": (3.0, 7.0, 3.5), "aeropoint": (0.4, 1.2, 1.6), "delineator_post": (0.3, 4.0, 12.0),
        "construction_machine": (3.0, 14.0, 4.0)}
DINO_TEXT = "checkerboard target. delineator post. excavator. road roller. construction machine."
DINO_MAP = {"checkerboard": "aeropoint", "delineator": "delineator_post", "post": "delineator_post",
            "excavator": "construction_machine", "roller": "construction_machine", "machine": "construction_machine"}

token = (ROOT / "tools" / "labelstudio" / ".k158_admin").read_text().split()[2]
s = requests.Session(); s.headers["Authorization"] = f"Token {token}"
def call(method, path, **kw):
    r = s.request(method, URL + path, **kw); r.raise_for_status(); return r.json()

detr_p = AutoImageProcessor.from_pretrained("facebook/detr-resnet-50")
detr = AutoModelForObjectDetection.from_pretrained("facebook/detr-resnet-50").eval()
dino_p = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
dino = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny").eval()

def fits(label, b):
    w, h = (b[2] - b[0]) * PX_M, (b[3] - b[1]) * PX_M
    lo, hi, ar = SIZE[label]
    return lo <= max(w, h) <= hi and max(w, h) / max(min(w, h), 1e-6) <= ar

def iou(a, b):
    ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)

def detect(im):
    out = []
    with torch.no_grad():
        i = detr_p(images=im, return_tensors="pt")
        r = detr_p.post_process_object_detection(detr(**i), threshold=0.7, target_sizes=[im.size[::-1]])[0]
    for b, sc, l in zip(r["boxes"].tolist(), r["scores"].tolist(), r["labels"].tolist()):
        if detr.config.id2label[l] in ("car", "truck", "bus") and fits("car", b):
            out.append(("car", sc, "detr", b))
    with torch.no_grad():
        i = dino_p(images=im, text=DINO_TEXT, return_tensors="pt")
        r = dino_p.post_process_grounded_object_detection(dino(**i), i.input_ids, threshold=0.3, text_threshold=0.25,
                                                          target_sizes=[im.size[::-1]])[0]
    for b, sc, t in zip(r["boxes"].tolist(), r["scores"].tolist(), r.get("text_labels", r.get("labels"))):
        label = next((v for k, v in DINO_MAP.items() if k in t), None)
        if label and fits(label, b):
            out.append((label, sc, "dino", b))
    keep = []                                                       # merge same-label overlaps, best score wins
    for d in sorted(out, key=lambda d: -d[1]):
        if all(k[0] != d[0] or iou(k[3], d[3]) <= 0.5 for k in keep):
            keep.append(d)
    return keep

def to_result(label, sc, b, W, H):
    b = [max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])]
    v = {"x": 100 * b[0] / W, "y": 100 * b[1] / H, "width": 100 * (b[2] - b[0]) / W,
         "height": 100 * (b[3] - b[1]) / H, "rotation": 0, "rectanglelabels": [label]}
    return {"from_name": "label", "to_name": "image", "type": "rectanglelabels",
            "original_width": W, "original_height": H, "value": v, "score": round(sc, 3)}

projects = {p["title"]: p["id"] for p in call("GET", "/api/projects", params={"page_size": 100})["results"]}
for split in sys.argv[1:]:
    pid = projects[f"K158 {split}"]
    d = call("GET", "/api/tasks", params={"project": pid, "page_size": 2000})
    tasks = {t["data"]["image"].split("%5C")[-1].split("\\")[-1]: t for t in (d["tasks"] if isinstance(d, dict) else d)}
    rows, n_boxes = [], 0
    for name, t in sorted(tasks.items()):
        if t.get("total_predictions"):
            continue                                                # already pre-labelled
        im = Image.open(TILES / split / name).convert("RGB"); W, H = im.size
        found = detect(im)
        call("POST", "/api/predictions", json={
            "task": t["id"], "model_version": MODEL_VERSION,
            "score": round(min((f[1] for f in found), default=1.0), 3),
            "result": [to_result(l, sc, b, W, H) for l, sc, _, b in found]})
        n_boxes += len(found)
        rows += [[name, l, round(sc, 3), src, round(b[0] * PX_M, 2), round(b[1] * PX_M, 2),
                  round((b[2] - b[0]) * PX_M, 2), round((b[3] - b[1]) * PX_M, 2)] for l, sc, src, b in found]
    call("PATCH", f"/api/projects/{pid}", json={"model_version": MODEL_VERSION, "show_collab_predictions": True})
    with open(ROOT / "analysis" / "out" / f"prelabel_{split}.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["tile", "label", "score", "source", "x_m", "y_m", "w_m", "h_m"]] + rows)
    print(f"{split}: {len(tasks)} tiles, {n_boxes} draft boxes", flush=True)
    for lab in SIZE:
        print(f"  {lab}: {sum(r[1] == lab for r in rows)}", flush=True)
