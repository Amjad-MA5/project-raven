"""``python -m annotation_tool [raster.tif] [--before TIFF] [--labels-dir DIR] [--port 8098]``"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import rasterio
from tif_loader import TifSource

from .analyzer import Analyzer
from .annotations import AnnotationStore
from .comparison import SurveyComparison
from .detector import Sam3Road
from .grid import Coverage
from .server import TILE, Tiles, make_server

DEFAULT_PORT = 8097
K158 = (Path(__file__).resolve().parents[2]
        / "data/hackathon-2026/challenges/eyes-in-the-sky/orthophotos/K158_2026-11-05.tif")


def main(argv=None, *, annotate=False) -> int:
    name = "annotate" if annotate else "dashboard"
    parser = argparse.ArgumentParser(prog=name, description="Label bounding boxes on a GeoTIFF." if annotate
                                     else "Navigate a GeoTIFF in the browser while SAM 3 segments the road.")
    parser.add_argument("src", nargs="?", default=str(K158), help="GeoTIFF (default: the K158 orthophoto in data/)")
    parser.add_argument("--port", type=int, default=8098 if annotate else DEFAULT_PORT)
    if annotate:
        parser.add_argument("--before", type=Path, metavar="OLDER_TIFF",
                            help="compare an earlier georeferenced survey with the primary TIFF")
        parser.add_argument("--labels-dir", type=Path, default=Path(__file__).resolve().parents[1] / "labels",
                            help="directory for per-image annotation JSON files (default: annotation-tool/labels)")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        source = TifSource(args.src, keep_open=4)
        print(f"reading the coverage of {source.path.name} …", flush=True)
        coverage = Coverage.from_source(source)
        tiles = Tiles(source, coverage)
        segmenter = None if annotate else Sam3Road()
        disabled_message = "Road segmentation is disabled in the annotation tool" if annotate else None
        analyzer = Analyzer(source, coverage, segmenter, disabled_message=disabled_message)
        annotations = AnnotationStore(source, args.labels_dir) if annotate else None
        comparison = None
        if annotate and args.before:
            earlier = TifSource(args.before)
            comparison = SurveyComparison(source, earlier, TILE)
            print(f"comparing {earlier.path.name} with {source.path.name}", flush=True)
        server = make_server(source, tiles, analyzer, args.port, annotations=annotations, comparison=comparison)
        if annotations:
            print(f"labels: {annotations.path}", flush=True)
    except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    analyzer.start()                              # the annotator skips segmentation; dashboard loads SAM 3 in background
    print(f"{name}: http://127.0.0.1:{args.port}/   (forward this port to open it remotely; Ctrl-C stops)",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopping")
    finally:
        server.server_close()
        analyzer.stop()
        source.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(annotate=True))
