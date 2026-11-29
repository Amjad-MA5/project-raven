"""``python -m raven_dashboard [raster.tif] [--before earlier.tif] [--design surface.xml] [--roads folder] [--port 8097]``"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import rasterio
from tif_loader import TifSource

from .road_tracking.analyzer import Analyzer
from .area import RoadAreaCalculation
from .design import load_lines
from .road_tracking.detector import OpenAIVisionRoad, Sam3Road
from .road_tracking.grid import Coverage
from .server import Tiles, make_server

DEFAULT_PORT = 8097
DATA = Path(__file__).resolve().parents[2] / "data/bunte-geotiff"
K158 = DATA / "24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
K158_EARLIER = DATA / "24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
K158_ROADS = Path(__file__).resolve().parents[2] / "data/roadgraph"


def register_segmenters(*, osm_guided: bool = False) -> dict:
    """Built-in provider registry. Add a method here and expose its metadata on the provider."""
    return {
        "sam3": Sam3Road(detect_vehicles=osm_guided),
        "openai": OpenAIVisionRoad(),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="dashboard",
                                     description="Navigate the K158 orthophoto while segmenting asphalt roads.")
    parser.add_argument("src", nargs="?", default=str(K158), help="GeoTIFF (default: the 2026-11-05 K158 orthophoto in data/bunte-geotiff/)")
    parser.add_argument("--before", help="earlier georeferenced TIFF to compare with the primary raster (defaults to the 2026-01-15 K158 survey)")
    parser.add_argument("--before-mask", help="road_mask.tif built from the earlier survey")
    parser.add_argument("--after-mask", help="road_mask.tif built from the latest survey")
    parser.add_argument("--design", help="optional LandXML surface whose lines are drawn on the map")
    parser.add_argument("--roads", help="folder of a precomputed road graph; an OSM graph guides visible segmentation")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        source = TifSource(args.src, keep_open=4)
        before_path = args.before
        if before_path is None and source.path == K158.resolve():
            before_path = str(K158_EARLIER)
        if source.path == K158.resolve() and before_path and Path(before_path).resolve() == K158_EARLIER.resolve():
            default_before_mask = K158_ROADS / "k158-260115/road_mask.tif"
            default_after_mask = K158_ROADS / "k158-261105/road_mask.tif"
            if default_before_mask.is_file() and default_after_mask.is_file():
                args.before_mask = args.before_mask or str(default_before_mask)
                args.after_mask = args.after_mask or str(default_after_mask)
        if (args.before_mask or args.after_mask) and not (before_path and args.before_mask and args.after_mask):
            parser.error("road change measurement requires both masks and an earlier survey")
        comparison = None
        earlier = None
        if before_path:
            from .comparison import SurveyComparison
            earlier = TifSource(before_path)
            comparison = SurveyComparison(source, earlier, 256)
            print(f"comparing {earlier.path.name} with {source.path.name}", flush=True)
            if args.before_mask:
                print("measuring newly detected road …", flush=True)
                comparison.measure_roads(args.before_mask, args.after_mask)
        print(f"reading the coverage of {source.path.name} …", flush=True)
        coverage = Coverage.from_source(source)
        tiles = Tiles(source, coverage)
        roads = None
        if args.roads:
            from .roadgraph import RoadGraph
            roads = RoadGraph.load(args.roads)
            print(f"road graph: {roads.summary()['count']} stretches from {args.roads}", flush=True)
        osm_guide = None
        if roads is not None and roads.osm is not None:
            from .road_tracking.osm_guide import OsmRoadGuide
            osm_guide = OsmRoadGuide(roads, source.info["transform"])
        segmenters = register_segmenters(osm_guided=osm_guide is not None)
        analyzer = Analyzer(source, coverage, segmenters=segmenters,
                            split_turns=False, osm_guide=osm_guide)
        area_calculation = RoadAreaCalculation(comparison, earlier, source, analyzer) if comparison else None
        design_path = Path(args.design).expanduser() if args.design else None
        design = None
        if design_path is not None:
            design = {"name": design_path.name, "lines": load_lines(design_path, source)}
            print(f"design lines: {len(design['lines'])} from {design_path.name}", flush=True)
        server = make_server(source, tiles, analyzer, args.port, design, comparison, roads, area_calculation)
    except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    analyzer.start()                              # loads the default method in the background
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
