"""``python -m raven_dashboard [raster.tif] [--before earlier.tif] [--design surface.xml] [--roads folder]
[--raven /path/to/project-raven [--raven-date YYYY-MM-DD]] [--port 8097]``"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import rasterio
from tif_loader import TifSource

from .road_tracking.analyzer import Analyzer
from .design import load_lines
from .road_tracking.detector import OpenAIVisionRoad, Sam3Road
from .road_tracking.grid import Coverage
from .road_tracking.segfly3d import SegFly3DRoad
from .server import Tiles, make_server

DEFAULT_PORT = 8097
DATA = Path(__file__).resolve().parents[2] / "data/bunte-geotiff"
K158 = DATA / "24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
K158_EARLIER = DATA / "24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="dashboard",
                                     description="Navigate the two default K158 orthophotos while segmenting roads.")
    parser.add_argument("src", nargs="?", default=str(K158), help="GeoTIFF (default: the 2026-11-05 K158 orthophoto in data/bunte-geotiff/)")
    parser.add_argument("--before", help="earlier georeferenced TIFF to compare with the primary raster (defaults to the 2026-01-15 K158 survey)")
    parser.add_argument("--design", help="optional LandXML surface whose lines are drawn on the map")
    parser.add_argument("--roads", help="folder of a precomputed road graph; an OSM graph also guides SAM 3")
    parser.add_argument("--raven", help="raven checkout (branch danny) for the SegFly + 3D model; makes it the default "
                                        "model (also read from RAVEN_ROOT)")
    parser.add_argument("--raven-config", help="raven config for SegFly + 3D (default: <raven>/config/raven.yaml)")
    parser.add_argument("--raven-date", help="flight date whose heights SegFly + 3D uses (default: from the raster's "
                                             "file name)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        source = TifSource(args.src, keep_open=4)
        before_path = args.before
        if before_path is None and source.path == K158.resolve():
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
        roads = None
        if args.roads:
            from .roadgraph import RoadGraph
            roads = RoadGraph.load(args.roads)
            print(f"road graph: {roads.summary()['count']} stretches from {args.roads}", flush=True)
        osm_guide = None
        sam3 = Sam3Road(detect_vehicles=roads is not None and roads.osm is not None)
        if roads is not None and roads.osm is not None:
            from .road_tracking.osm_guide import OsmRoadGuide
            osm_guide = OsmRoadGuide(roads, source.info["transform"])
            sam3.display_name = "SAM 3 with OSM guide"
        segfly3d = SegFly3DRoad(args.raven, config=args.raven_config, date=args.raven_date, source=source)
        prefer = "segfly3d" if args.raven else None   # explicitly asked for: listed first and loaded at start
        analyzer = Analyzer(source, coverage, sam3,
                            segmenters={"openai": OpenAIVisionRoad(), "segfly3d": segfly3d}, osm_guide=osm_guide,
                            preload=prefer or "sam3")
        design_path = Path(args.design).expanduser() if args.design else None
        design = None
        if design_path is not None:
            design = {"name": design_path.name, "lines": load_lines(design_path, source)}
            print(f"design lines: {len(design['lines'])} from {design_path.name}", flush=True)
        server = make_server(source, tiles, analyzer, args.port, design, comparison, roads, prefer=prefer)
    except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    analyzer.start()                              # loads the first model in the background; the map is usable at once
    print(f"dashboard: http://127.0.0.1:{args.port}/   (forward this port to open it remotely; Ctrl-C stops)",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopping")
    finally:
        server.server_close()
        analyzer.stop()
        if roads:
            roads.close()
        source.close()
        if earlier:
            earlier.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
