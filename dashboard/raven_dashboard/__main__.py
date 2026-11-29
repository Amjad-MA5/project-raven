"""``python -m raven_dashboard [raster.tif] [--design surface.xml] [--port 8097]``"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import rasterio
from tif_loader import TifSource

from .analyzer import Analyzer
from .design import load_lines
from .detector import Sam3Road
from .grid import Coverage
from .server import Tiles, make_server

DEFAULT_PORT = 8097
DATA = Path(__file__).resolve().parents[2] / "data/bunte-geotiff"
K158 = DATA / "24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
K158_EARLIER = DATA / "24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
K158_OKD = DATA / "K158N-DGM-OKD-V2.xml"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="dashboard",
                                     description="Navigate a GeoTIFF in the browser while SAM 3 segments the road.")
    parser.add_argument("src", nargs="?", default=str(K158), help="GeoTIFF (default: the 2026-11-05 K158 orthophoto in data/bunte-geotiff/)")
    parser.add_argument("--before", help="earlier georeferenced TIFF to compare with the primary raster (defaults to the 2026-01-15 K158 survey when using the default raster)")
    parser.add_argument("--design", help="LandXML surface whose lines are drawn on the map "
                                         "(default with the default orthophoto: the OKD file, if present)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        source = TifSource(args.src, keep_open=4)
        before_path = args.before
        if before_path is None and source.path == K158.resolve() and K158_EARLIER.is_file():
            before_path = str(K158_EARLIER)
        comparison = None
        earlier = None
        if before_path:
            from .comparison import SurveyComparison
            earlier = TifSource(before_path)
            comparison = SurveyComparison(source, earlier, 256)
            print(f"comparing {earlier.path.name} with {source.path.name}", flush=True)
        print(f"reading the coverage of {source.path.name} …", flush=True)
        coverage = Coverage.from_source(source)
        tiles = Tiles(source, coverage)
        analyzer = Analyzer(source, coverage, Sam3Road())
        design_path = Path(args.design).expanduser() if args.design else None
        if design_path is None and source.path == K158.resolve() and K158_OKD.is_file():
            design_path = K158_OKD
        design = None
        if design_path is not None:
            design = {"name": design_path.name, "lines": load_lines(design_path, source)}
            print(f"design lines: {len(design['lines'])} from {design_path.name}", flush=True)
        server = make_server(source, tiles, analyzer, args.port, design, comparison)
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
        if earlier:
            earlier.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
