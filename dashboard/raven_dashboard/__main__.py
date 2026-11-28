"""``python -m raven_dashboard [raster.tif] [--port 8097]``"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import rasterio
from tif_loader import TifSource

from .analyzer import Analyzer
from .detector import Sam3Detector
from .grid import Coverage
from .server import Tiles, make_server

DEFAULT_PORT = 8097
K158 = (Path(__file__).resolve().parents[2]
        / "data/hackathon-2026/challenges/eyes-in-the-sky/orthophotos/K158_2026-11-05.tif")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="dashboard",
                                     description="Navigate a GeoTIFF in the browser while SAM 3 marks things of interest.")
    parser.add_argument("src", nargs="?", default=str(K158), help="GeoTIFF (default: the K158 orthophoto in data/)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        source = TifSource(args.src, keep_open=4)
        print(f"reading the coverage of {source.path.name} …", flush=True)
        coverage = Coverage.from_source(source)
        tiles = Tiles(source, coverage)
        analyzer = Analyzer(source, coverage, Sam3Detector())
        server = make_server(source, tiles, analyzer, args.port)
    except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    analyzer.start()                              # loads SAM 3 in the background; the map is usable at once
    print(f"dashboard: http://127.0.0.1:{args.port}/   (forward this port to open it remotely; Ctrl-C stops)",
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
    raise SystemExit(main())
