"""Command-line tools for the K158 road-marking experiments."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import yaml

from tif_loader import TifSource

from .labels import read_labels
from .evaluation import choose_threshold, evaluate, load_regions
from .manifest import build_manifest, write_manifest
from .postprocess import merge_detections, read_raw_detections, write_geojson
from .runner import Sam3ObjectDetector, infer_chips, infer_label_chips
from .tiling import Coverage, chips_for_bbox


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TIFF = REPO_ROOT / "data/bunte-geotiff/24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
DEFAULT_LABELS = REPO_ROOT / "annotation-tool/labels/24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N-f157029a83fbd9cb.json"
ARROW_LABELS = REPO_ROOT / "annotation-tool/labels/Arrows_labels.json"
RESULTS_DIR = REPO_ROOT / "sam-improve-obj-detection/results"
DEFAULT_CONFIG = REPO_ROOT / "sam-improve-obj-detection/configs/classes.yaml"


def _class_spec(config_path: Path, class_name: str) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if class_name not in config:
        raise ValueError(f"no config found for class {class_name!r} in {config_path}")
    return config[class_name]


def _source_labels(args):
    source = TifSource(args.tiff)
    label_path = args.labels or (ARROW_LABELS if args.class_name == "Arrows" else DEFAULT_LABELS)
    document, labels = read_labels(
        label_path, source, args.class_name, annotation_image_name=args.annotation_image_name,
    )
    return source, document, labels


def cmd_labels(args) -> int:
    source, document, labels = _source_labels(args)
    print(json.dumps({
        "source": str(source.path), "crs": str(source.crs),
        "raster_size": [source.width, source.height],
        "annotation_image_id": document["image"]["id"],
        "class": args.class_name, "label_count": len(labels),
        "labels": [label.to_dict() for label in labels],
        "exhaustive_regions": 0,
        "evaluation_status": "not measurable: labels are sparse examples, not exhaustive regions",
    }, indent=2))
    return 0


def _inference_output(args):
    if args.out is not None:
        return args.out
    if args.class_name == "Arrows":
        return RESULTS_DIR / "arrows" / f"{args.command}-{args.mode}"
    return RESULTS_DIR / "phase1/exploration"


def _prompt(args, spec) -> str | None:
    if args.mode == "box":
        return None
    if args.text:
        return args.text
    prompts = spec.get("prompts", [])
    return prompts[0] if prompts else args.class_name.replace("-", " ")


def _chip_summary(result: dict) -> dict:
    return {key: result.get(key) for key in (
        "chip_id", "level", "mode", "text", "exemplar_label_ids", "config_hash",
        "model_id", "seconds", "preview", "raw_path",
    )} | {"detection_count": len(result.get("detections", []))}


def cmd_infer_label_chips(args) -> int:
    source, document, labels = _source_labels(args)
    if not labels:
        raise ValueError(f"no labels found for class {args.class_name!r}")
    spec = _class_spec(args.config, args.class_name)
    detector = Sam3ObjectDetector(args.model_id, args.device)
    print(detector.load(), flush=True)
    out = _inference_output(args)
    results = infer_label_chips(
        source, labels, detector, out, level=args.level or int(spec.get("default_level", 1)),
        mode=args.mode, text=_prompt(args, spec), floor=args.floor,
    )
    summary = {"source": str(source.path), "annotation_image_id": document["image"]["id"],
               "class": args.class_name, "mode": args.mode,
               "note": "exploratory label-centred chips; not an exhaustive evaluation",
               "chips": [_chip_summary(result) for result in results]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(summary['chips'])} chip results to {out}")
    return 0


def cmd_infer_bbox(args) -> int:
    source, document, labels = _source_labels(args)
    spec = _class_spec(args.config, args.class_name)
    bbox = tuple(args.bbox)
    coverage = Coverage.from_source(source)
    chips = chips_for_bbox(bbox, args.level or int(spec.get("default_level", 1)),
                           source.width, source.height, coverage)
    chips = chips[args.start:]
    if args.limit is not None:
        chips = chips[:args.limit]
    if not chips:
        print("No chips with valid raster pixels intersect that bbox.")
        return 0
    detector = Sam3ObjectDetector(args.model_id, args.device)
    print(f"{detector.load()}; running {len(chips)} chips", flush=True)
    out = _inference_output(args)
    results = [_chip_summary(result) for result in infer_chips(
        source, chips, labels, detector, out,
        mode=args.mode, text=_prompt(args, spec), floor=args.floor)]
    summary = {"source": str(source.path), "annotation_image_id": document["image"]["id"],
               "bbox_raster_px": bbox, "class": args.class_name, "mode": args.mode,
               "note": "detections outside exhaustive labelled regions are proposals, not scored results",
               "chips": results}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(summary['chips'])} chip results to {out}")
    return 0


def cmd_merge(args) -> int:
    spec = _class_spec(args.config, args.class_name)
    nominal_size = float(spec["nominal_size_m"])
    detections = read_raw_detections(args.raw)
    merged, counts = merge_detections(
        detections, score_threshold=args.score, nominal_size_m=nominal_size,
        duplicate_radius_factor=args.duplicate_radius_factor,
        min_long_m=args.min_long, max_long_m=args.max_long,
        min_short_m=args.min_short, max_short_m=args.max_short,
        core_only=not args.keep_margin,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "detections.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    write_geojson(merged, args.out / "detections.geojson")
    summary = {"class": args.class_name, "kind": spec["kind"], "unit": spec["unit"],
               "score_threshold": args.score, "nominal_size_m": nominal_size,
               "filters": {"min_long_m": args.min_long, "max_long_m": args.max_long,
                           "min_short_m": args.min_short, "max_short_m": args.max_short,
                           "duplicate_radius_factor": args.duplicate_radius_factor,
                           "core_only": not args.keep_margin},
               "counts": counts, "detections": str(args.out / "detections.geojson")}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def cmd_build_manifest(args) -> int:
    source, document, labels = _source_labels(args)
    manifest, splits = build_manifest(source, labels, args.regions,
                                      levels=tuple(args.levels))
    out = args.out or (RESULTS_DIR / "arrows/wp1" if args.class_name == "Arrows" else RESULTS_DIR / "wp1")
    write_manifest(manifest, splits, out)
    print(json.dumps({"chips": len(manifest), "splits": splits["splits"],
                      "annotation_image_id": document["image"]["id"],
                      "manifest": str(out / "manifest.json"),
                      "splits_file": str(out / "splits.json")}, indent=2))
    return 0


def cmd_evaluate(args) -> int:
    source, document, labels = _source_labels(args)
    spec = _class_spec(args.config, args.class_name)
    regions = [region for region in load_regions(args.regions, target_crs=str(source.crs))
               if region["split"] == args.split]
    if not regions:
        raise ValueError(f"no {args.split!r} regions found in {args.regions}")
    detections = json.loads(args.detections.read_text(encoding="utf-8"))
    if args.choose_threshold:
        if args.split != "val":
            raise ValueError("threshold selection is allowed on validation regions only")
        threshold, metrics = choose_threshold(
            detections, labels, regions, kind=spec["kind"],
            nominal_size_m=float(spec["nominal_size_m"]), min_precision=args.min_precision,
        )
    else:
        if args.threshold is None:
            raise ValueError("pass --threshold; only --choose-threshold on val can select one")
        threshold = args.threshold
        metrics = evaluate(detections, labels, regions, threshold=threshold,
                           kind=spec["kind"], nominal_size_m=float(spec["nominal_size_m"]))
    gt_count = sum(row["n_gt"] for row in metrics["block_rows"])
    metrics.update({"class": args.class_name, "split": args.split,
                    "annotation_image_id": document["image"]["id"],
                    "label_count_in_regions": gt_count,
                    "label_budget_status": "below proposed budget" if gt_count < (50 if args.split == "val" else 100)
                    else "meets proposed instance budget",
                    "regions": [region["id"] for region in regions]})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"threshold={threshold:.3f}; precision={metrics['precision']:.3f}; "
          f"recall={metrics['recall']:.3f}; F1={metrics['f1']:.3f}; wrote {args.out}")
    return 0


def _common(parser):
    parser.add_argument("--tiff", type=Path, default=DEFAULT_TIFF)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--annotation-image-name",
                        help="expected label image name when the TIFF was renamed")
    parser.add_argument("--class", dest="class_name", default="broken-white-line")


def build_parser():
    parser = argparse.ArgumentParser(prog="sam-improve", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    labels = subparsers.add_parser("labels", help="inspect annotation boxes and world geometry")
    _common(labels)
    labels.set_defaults(func=cmd_labels)

    label_chips = subparsers.add_parser("infer-label-chips", help="explore chips around labelled objects")
    _common(label_chips)
    label_chips.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    label_chips.add_argument("--model-id", default="facebook/sam3")
    label_chips.add_argument("--device")
    label_chips.add_argument("--level", type=int)
    label_chips.add_argument("--mode", choices=("text", "box", "text-box"), default="text-box")
    label_chips.add_argument("--text", help="prompt phrase; defaults to the first class-registry phrase")
    label_chips.add_argument("--floor", type=float, default=0.05)
    label_chips.add_argument("--out", type=Path)
    label_chips.set_defaults(func=cmd_infer_label_chips)

    bbox = subparsers.add_parser("infer-bbox", help="scan selected raster-pixel bounds")
    _common(bbox)
    bbox.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("X0", "Y0", "X1", "Y1"),
                      help="raster pixel bounds; whole TIFF can be requested as 0 0 width height")
    bbox.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    bbox.add_argument("--model-id", default="facebook/sam3")
    bbox.add_argument("--device")
    bbox.add_argument("--level", type=int)
    bbox.add_argument("--mode", choices=("text", "box", "text-box"), default="text")
    bbox.add_argument("--text", help="prompt phrase; defaults to the first class-registry phrase")
    bbox.add_argument("--floor", type=float, default=0.05)
    bbox.add_argument("--limit", type=int, help="optional chip limit, useful for a small pilot")
    bbox.add_argument("--start", type=int, default=0, help="skip this many chips to split a large bbox scan")
    bbox.add_argument("--out", type=Path)
    bbox.set_defaults(func=cmd_infer_bbox)

    merge = subparsers.add_parser("merge", help="filter and deduplicate cached chip proposals")
    merge.add_argument("--raw", type=Path, required=True, help="inference output directory containing raw/")
    merge.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    merge.add_argument("--class", dest="class_name", default="broken-white-line")
    merge.add_argument("--score", type=float, default=0.5)
    merge.add_argument("--duplicate-radius-factor", type=float, default=0.5)
    merge.add_argument("--min-long", type=float)
    merge.add_argument("--max-long", type=float)
    merge.add_argument("--min-short", type=float)
    merge.add_argument("--max-short", type=float)
    merge.add_argument("--keep-margin", action="store_true")
    merge.add_argument("--out", type=Path, required=True)
    merge.set_defaults(func=cmd_merge)

    manifest = subparsers.add_parser("build-manifest", help="tile exhaustive train/val/test regions")
    _common(manifest)
    manifest.add_argument("--regions", type=Path, required=True)
    manifest.add_argument("--levels", type=int, nargs="+", default=(1, 2, 4))
    manifest.add_argument("--out", type=Path)
    manifest.set_defaults(func=cmd_build_manifest)

    evaluate_parser = subparsers.add_parser("evaluate", help="score merged detections on exhaustive regions")
    _common(evaluate_parser)
    evaluate_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    evaluate_parser.add_argument("--regions", type=Path, required=True)
    evaluate_parser.add_argument("--detections", type=Path, required=True, help="detections.json from `merge`")
    evaluate_parser.add_argument("--split", choices=("val", "test"), required=True)
    evaluate_parser.add_argument("--threshold", type=float)
    evaluate_parser.add_argument("--choose-threshold", action="store_true")
    evaluate_parser.add_argument("--min-precision", type=float, default=0.95)
    evaluate_parser.add_argument("--out", type=Path, required=True)
    evaluate_parser.set_defaults(func=cmd_evaluate)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "out", None) is not None:
        args.out = args.out.resolve()
    if hasattr(args, "config"):
        args.config = args.config.resolve()
    return args.func(args)

