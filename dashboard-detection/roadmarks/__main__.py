"""roadmarks CLI: dataset | train | detect | evaluate.  Run ``python -m roadmarks <command> -h``."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from .boxes import load_annotator
from .geo import OrthoTiler, Roi, Tile


def _tiling_args(p):
    p.add_argument("--ortho", required=True, type=Path, help="orthophoto GeoTIFF")
    p.add_argument("--roi", required=True, type=Path, help="road map: raster mask (>0 = road) or polygon file")
    p.add_argument("--roi-buffer", type=float, default=1.5, help="grow the road map by this many metres")
    p.add_argument("--scale", type=float, default=2.0, help="downsampling factor (2 = half resolution)")
    p.add_argument("--tile", type=int, default=640, help="tile size in model pixels")
    p.add_argument("--overlap", type=int, default=128, help="tile overlap in model pixels")
    p.add_argument("--min-roi", type=float, default=0.005, help="skip tiles with less road than this fraction")


def _tiler(a):
    import rasterio
    with rasterio.open(a.ortho) as s:
        crs = s.crs
    roi = Roi.from_file(a.roi, crs=crs, buffer_m=a.roi_buffer)
    return OrthoTiler(a.ortho, roi, scale=a.scale, tile=a.tile, overlap=a.overlap, min_roi_fraction=a.min_roi)


def _progress(label):
    t0 = time.time()

    def show(done, total):
        if done == total or done % 200 == 0:
            print(f"{label}: {done}/{total} tiles ({time.time() - t0:.0f} s)", flush=True)
    return show


def cmd_dataset(a):
    from .dataset import build
    with _tiler(a) as tiler:
        boxes = load_annotator(a.labels, a.classes)
        m = build(tiler, boxes, a.out, a.classes, block_m=a.block, fractions=tuple(a.split), seed=a.seed,
                  min_visible=a.min_visible, progress=_progress("dataset"))
    m["labels"] = str(a.labels)
    m["roi"], m["roi_buffer"], m["overlap"] = str(a.roi), a.roi_buffer, a.overlap
    (Path(a.out) / "manifest.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(m["summary"], indent=1))


def cmd_train(a):
    from .detector import disable_ultralytics_telemetry
    disable_ultralytics_telemetry()
    from ultralytics import YOLO
    model = YOLO(a.model)
    data = Path(a.data) / "data.yaml"
    if a.pos_repeat != 1 or a.neg_keep < 1 or a.synthetic:
        data = balanced_data(Path(a.data), Path(a.project) / a.name, a.pos_repeat, a.neg_keep, a.seed, a.synthetic)
    model.train(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                project=str(Path(a.project).resolve()), name=a.name, seed=a.seed, deterministic=True,
                patience=a.patience, workers=a.workers, exist_ok=True, plots=True, cache="ram",
                degrees=10.0, flipud=0.5, fliplr=0.5, mosaic=1.0, close_mosaic=10, hsv_h=0.01)
    print("weights:", Path(a.project).resolve() / a.name / "weights" / "best.pt")


def balanced_data(data: Path, run: Path, pos_repeat: int, neg_keep: float, seed: int, use_syn: bool = False) -> Path:
    """Training list with tiles containing objects repeated and a sample of empty tiles (val/test unchanged)."""
    import random
    rng = random.Random(seed)
    images = sorted((data / "images" / "train").glob("*.png"))
    pos = [p for p in images if (data / "labels" / "train" / (p.stem + ".txt")).read_text().strip()]
    neg = [p for p in images if p not in set(pos)]
    keep = rng.sample(neg, int(round(len(neg) * neg_keep)))
    run.mkdir(parents=True, exist_ok=True)
    listing = run / "train_list.txt"
    syn = sorted((data / "images" / "train_syn").glob("*.png")) if use_syn else []
    listing.write_text("".join(f"{p.resolve()}\n" for p in pos * pos_repeat + keep + syn))
    yaml = (data / "data.yaml").read_text().replace("train: images/train", f"train: {listing.resolve()}")
    out = run / "data.yaml"
    out.write_text(yaml)
    print(f"balanced train list: {len(pos)} positive tiles x{pos_repeat} + {len(keep)} of {len(neg)} empty tiles"
          f" + {len(syn)} copy-paste tiles")
    return out


def cmd_augment(a):
    from .augment import copy_paste
    print(json.dumps(copy_paste(a.data, n_images=a.images, per_image=(1, a.max_per_image), seed=a.seed), indent=1))


def cmd_detect(a):
    from .detector import YoloDetector, scan
    from .export import write_all
    with _tiler(a) as tiler:
        det = YoloDetector(a.weights, conf=a.conf, imgsz=a.tile, device=a.device)
        t0 = time.time()
        tiles = tiler.tiles()
        boxes = scan(tiler, det, tiles, batch=a.batch, progress=_progress("detect"))
        image = json.loads(Path(a.annotator_image).read_text())["image"] if a.annotator_image else None
        paths = write_all(boxes, a.out, tiler.transform, tiler.src.crs, image)
    print(f"{len(boxes)} detections from {len(tiles)} tiles in {time.time() - t0:.0f} s")
    for p in paths:
        print(" ", p)


def cmd_evaluate(a):
    from .detector import YoloDetector, scan
    from .evaluate import inside, score
    data = Path(a.data)
    man = json.loads((data / "manifest.json").read_text())
    for k in ("ortho", "roi"):
        setattr(a, k, Path(man[k]))
    a.roi_buffer, a.scale, a.tile, a.overlap, a.min_roi = (man["roi_buffer"], man["scale"], man["tile"],
                                                           man["overlap"], man["min_roi_fraction"])
    rows = list(csv.DictReader((data / "tiles.csv").open()))
    truth_all = load_annotator(man["labels"], man["classes"])
    report = {"weights": str(a.weights), "dataset": str(data), "splits": {}}
    with _tiler(a) as tiler:
        det = YoloDetector(a.weights, conf=0.05, imgsz=a.tile, device=a.device)
        rank = {"test": 2, "val": 1, "train": 0}
        squares = {s: [(int(r["native_col"]), int(r["native_row"]), int(r["native_size"])) for r in rows
                       if r["split"] == s] for s in rank}

        def owner(b):
            """Strictest split whose tiles contain the box centre (that split owns those pixels)."""
            hits = [s for s in rank if inside(b, squares[s])]
            return max(hits, key=rank.get) if hits else None

        for split in a.splits:
            tiles = [Tile(c, r, s, a.tile) for c, r, s in squares[split]]
            t0 = time.time()
            preds = [b for b in scan(tiler, det, tiles, batch=a.batch) if owner(b) == split]
            secs = time.time() - t0
            truth = [b for b in truth_all if owner(b) == split]
            res = score(preds, truth, iou_thr=a.iou)
            res.update(tiles=len(tiles), seconds=round(secs, 1))
            report["splits"][split] = res
            best = max(res["by_conf"], key=lambda r: r["f1"])
            print(f"{split:5s} tiles {len(tiles):4d} truth {res['truth']:3d} AP@{a.iou} {res['ap']:.3f} | best conf "
                  f"{best['conf']}: P {best['precision']:.2f} R {best['recall']:.2f} F1 {best['f1']:.2f} "
                  f"(TP {best['true_pos']}, FP {best['false_pos']}, FN {best['missed']}) {secs:.0f} s")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("report:", out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="roadmarks", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("dataset", help="tiles + YOLO/COCO/VOC labels from annotator boxes")
    _tiling_args(p)
    p.add_argument("--labels", required=True, type=Path, help="TIFF-annotator JSON with boxes in native pixels")
    p.add_argument("--classes", nargs="+", default=["Arrows"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--block", type=float, default=64.0, help="spatial split block size in metres")
    p.add_argument("--split", type=float, nargs=3, default=[0.7, 0.15, 0.15], metavar=("TRAIN", "VAL", "TEST"))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--min-visible", type=float, default=0.5)
    p.set_defaults(func=cmd_dataset)

    p = sub.add_parser("train", help="fine-tune an Ultralytics YOLO model on a dataset")
    p.add_argument("--data", required=True, type=Path, help="dataset folder (with data.yaml)")
    p.add_argument("--model", default="yolo11n.pt", help="starting weights, e.g. yolo11n.pt / yolo11s.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pos-repeat", type=int, default=1, help="repeat tiles containing objects this many times")
    p.add_argument("--neg-keep", type=float, default=1.0, help="fraction of empty tiles to keep")
    p.add_argument("--synthetic", action="store_true", help="add images/train_syn (from the augment command)")
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default="arrows")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("augment", help="copy-paste labelled markings onto empty training road tiles")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--images", type=int, default=400)
    p.add_argument("--max-per-image", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_augment)

    p = sub.add_parser("detect", help="scan an orthophoto inside a road map; boxes in native pixels")
    _tiling_args(p)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="output prefix (writes .json .geojson .csv)")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None)
    p.add_argument("--annotator-image", type=Path, help="annotator label JSON: also write .annotator.json boxes")
    p.set_defaults(func=cmd_detect)

    p = sub.add_parser("evaluate", help="scene-level precision/recall per dataset split")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--iou", type=float, default=0.3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None)
    p.add_argument("--out", required=True, type=Path)
    p.set_defaults(func=cmd_evaluate)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
