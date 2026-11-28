"""Turn a label backup (backup_labels.py) into a YOLO detection dataset.
Images are hard-linked (no extra disk), labels are YOLO txt (class cx cy w h, 0-1), tiles without boxes get an
empty txt so they train as background. Class order = Label Studio config (labelstudio_setup.py).
Usage: make_yolo_dataset.py <backup/labels_...>   ->  analysis/out/yolo/{images,labels}/<split>/, data.yaml"""
import json, os, random, sys
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

CLASSES = ["delineator_post", "aeropoint", "manhole_cover", "gully_grate", "construction_machine", "car"]
B = Path(sys.argv[1]); Y = Path(__file__).parent / "out" / "yolo"
for split in ("train", "val", "test"):
    (Y / "images" / split).mkdir(parents=True, exist_ok=True); (Y / "labels" / split).mkdir(parents=True, exist_ok=True)
    n = Counter()
    for t in json.loads((B / "export" / f"{split}.json").read_text(encoding="utf-8")):
        anns = [a for a in t.get("annotations", []) if not a.get("was_cancelled")]
        if not anns: continue
        name = Path(unquote(t["data"]["image"].split("?d=")[-1]).replace("\\", "/")).name
        img = Y / "images" / split / name
        if not img.exists(): os.link(B / "images" / split / name, img)
        lines = []
        for r in anns[-1]["result"]:
            if r.get("type") != "rectanglelabels": continue
            v = r["value"]; c = CLASSES.index(v["rectanglelabels"][0]); n[CLASSES[c]] += 1
            lines.append(f"{c} {(v['x'] + v['width'] / 2) / 100:.6f} {(v['y'] + v['height'] / 2) / 100:.6f} "
                         f"{v['width'] / 100:.6f} {v['height'] / 100:.6f}")
        (Y / "labels" / split / f"{Path(name).stem}.txt").write_text("\n".join(lines))
        n["_tiles"] += 1; n["_empty"] += not lines
    print(split, dict(n))
# train list: every tile with boxes + as many random empty tiles (Ultralytics advises few background images;
# all 625 empty train tiles would make each CPU epoch 3.5x slower for little gain)
lab = sorted((Y / "labels" / "train").glob("*.txt"))
pos = [p for p in lab if p.stat().st_size]; neg = [p for p in lab if not p.stat().st_size]
neg = [neg[i] for i in random.Random(0).sample(range(len(neg)), min(len(pos), len(neg)))]
(Y / "train_list.txt").write_text("".join(f"./images/train/{p.stem}.jpg\n" for p in sorted(pos + neg)))
print(f"train list: {len(pos)} tiles with boxes + {len(neg)} empty tiles")
(Y / "data.yaml").write_text(f"path: {Y.as_posix()}\ntrain: train_list.txt\nval: images/val\ntest: images/test\n"
                             f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
print("wrote", Y / "data.yaml")
