"""CLI:  python -m raven ingest [--force]   |   python -m raven run [--out DIR] [--force-ingest]"""
import argparse
import logging

from raven.config import load_config
from raven import pipeline


def main():
    ap = argparse.ArgumentParser(prog="raven")
    ap.add_argument("command", choices=["ingest", "run"])
    ap.add_argument("--config", default="config/raven.yaml")
    ap.add_argument("--force", "--force-ingest", dest="force", action="store_true", help="rebuild cached grids")
    ap.add_argument("--out", default=None, help="output directory (default outputs/run_<timestamp>)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(a.config)
    if a.command == "ingest":
        pipeline.ingest(cfg, force=a.force)
    else:
        from pathlib import Path
        out = pipeline.run(cfg, out_dir=Path(a.out) if a.out else None, force_ingest=a.force)
        print(out)


if __name__ == "__main__":
    main()
