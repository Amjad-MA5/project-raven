"""CLI:  python -m raven ingest [--force] | run [--out DIR] [--force-ingest] | validate [--out DIR] [--no-coarse] | precision [--out DIR] | segment [--out DIR] | fuse [--model M] [--date D]"""
import argparse
import logging
from pathlib import Path

from raven.config import load_config
from raven import pipeline


def main():
    ap = argparse.ArgumentParser(prog="raven")
    ap.add_argument("command", choices=["ingest", "run", "validate", "precision", "segment", "analyze", "review-apply", "export", "segment-native", "surface-score", "fuse"])
    ap.add_argument("--config", default="config/raven.yaml")
    ap.add_argument("--force", "--force-ingest", dest="force", action="store_true", help="rebuild cached grids")
    ap.add_argument("--out", default=None, help="output directory (default outputs/run_<timestamp>)")
    ap.add_argument("--no-coarse", action="store_true", help="validate: skip the 1.0 m grid variant")
    ap.add_argument("--validate", action="store_true", help="run: include full same-run accuracy checks")
    ap.add_argument("--run", help="published backend run directory")
    ap.add_argument("--revision", help="committed revision ID for export")
    ap.add_argument("--decisions", help="review batch JSON file")
    ap.add_argument("--dry-run", action="store_true", help="review-apply: print a proposed diff without saving")
    ap.add_argument("--labels", help="returned copy of the native blind review GeoPackage")
    ap.add_argument("--model", help="fuse: segfly | segformer | ensemble (default from config)")
    ap.add_argument("--date", help="fuse: flight date (default the latest)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    if a.command in ("segment-native", "surface-score"):
        from raven.native_delivery import score_returned, segment_native
        if not a.run or (a.command == "surface-score" and not a.labels):
            ap.error("Provide --run and, for surface-score, --labels")
        print(segment_native(a.run,a.config) if a.command=="segment-native" else score_returned(a.run,a.labels))
        return
    if a.command in ("analyze", "review-apply", "export"):
        from raven import backend
        if a.command == "analyze":
            result = backend.analyze(a.config, a.out)
        elif not a.run:
            ap.error("--run is required")
        elif a.command == "export":
            result = backend.export(a.run, a.revision)
        elif a.decisions:
            result = backend.review_apply(a.run, a.decisions, dry_run=a.dry_run)
            if a.dry_run:
                import json
                result = json.dumps(result, ensure_ascii=False, allow_nan=False)
        else:
            ap.error("--decisions is required")
        print(result)
        return
    cfg = load_config(a.config)
    if a.command == "ingest":
        pipeline.ingest(cfg, force=a.force)
    elif a.command == "fuse":
        from raven import surface_fusion
        print(surface_fusion.run(cfg, a.model, a.date, a.out) / "fused.json")
    elif a.command == "segment":
        from raven import segmentation
        out = Path(a.out) if a.out else cfg.outputs_dir / "segmentation"
        print(segmentation.run(cfg, out) / "segmentation.json")
    elif a.command == "precision":
        from raven import precision
        out = Path(a.out) if a.out else cfg.outputs_dir / "precision"
        completed = precision.run(cfg, out)
        print(completed / "precision.md")
    elif a.command == "validate":
        from raven import validate
        out = Path(a.out) if a.out else cfg.outputs_dir / "validation"
        validate.run(cfg, out, coarse=not a.no_coarse)
        print(out / "accuracy.md")
    else:
        out = pipeline.run(cfg, out_dir=Path(a.out) if a.out else None, force_ingest=a.force,
                           with_validation=a.validate, coarse=not a.no_coarse)
        print(out)


if __name__ == "__main__":
    main()
