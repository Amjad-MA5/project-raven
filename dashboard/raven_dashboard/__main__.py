"""``python -m raven_dashboard [raster.tif] [--before earlier.tif] [--design surface.xml] [--roads folder]
[--marks-weights best.pt --marks-roi road.tif [--marks-roi-earlier road.tif] --roadmarks detection/] [--port 8097]``"""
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
    marks = parser.add_argument_group("road-marking detector (always runs in the background when weights are given)")
    marks.add_argument("--marks-weights", help="YOLO weights of the roadmarks detector (e.g. v2_n_bal/weights/best.pt)")
    marks.add_argument("--marks-roi", default="live",
                       help="road map the detector scans: 'live' (default) = the road the dashboard's selected "
                            "segmentation model has found so far, or a raster (>0 = road) / polygon file")
    marks.add_argument("--marks-roi-earlier", help="road map of the earlier survey (default: the latest one's)")
    marks.add_argument("--marks-roi-score", type=float, default=0.5,
                       help="live road map: lowest segmentation score that counts as road (default 0.5)")
    marks.add_argument("--roadmarks", help="folder that contains the roadmarks package (default: detection/ in this repository)")
    marks.add_argument("--marks-scale", type=float, default=2.0,
                       help="downsampling of every raster, as in training and the batch runs (default 2)")
    marks.add_argument("--marks-gsd", type=float,
                       help="instead of --marks-scale: read each raster at this many metres per model pixel "
                            "(0.05 = training resolution)")
    marks.add_argument("--marks-conf", type=float, default=0.25, help="lowest detection score kept")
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
        analyzer = Analyzer(source, coverage, sam3,
                            segmenters={"openai": OpenAIVisionRoad()}, osm_guide=osm_guide)
        design_path = Path(args.design).expanduser() if args.design else None
        design = None
        if design_path is not None:
            design = {"name": design_path.name, "lines": load_lines(design_path, source)}
            print(f"design lines: {len(design['lines'])} from {design_path.name}", flush=True)
        detector = None
        if args.marks_weights:
            from .live_roi import LiveRoadMap
            from .marks import LIVE, MarkingDetector
            surveys = {"latest": (source.path, args.marks_roi, source.path.name)}
            if earlier is not None:
                surveys["earlier"] = (earlier.path, args.marks_roi_earlier or args.marks_roi, earlier.path.name)
            live = None
            if LIVE in (spec[1] for spec in surveys.values()):
                live = LiveRoadMap(analyzer, source.info["transform"], source.crs, source.width, source.height,
                                   threshold=args.marks_roi_score)
            detector = MarkingDetector(surveys, args.marks_weights, roadmarks_path=args.roadmarks,
                                       scale=args.marks_scale, gsd=args.marks_gsd, conf=args.marks_conf, live=live)
        server = make_server(source, tiles, analyzer, args.port, design, comparison, roads, marks=detector)
    except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    analyzer.start()                              # loads SAM 3 in the background; the map is usable at once
    if detector is not None:
        detector.start()                          # scans every survey's road map in the background, view first
    print(f"dashboard: http://127.0.0.1:{args.port}/   (forward this port to open it remotely; Ctrl-C stops)",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopping")
    finally:
        server.server_close()
        analyzer.stop()
        if detector is not None:
            detector.stop()
        if roads:
            roads.close()
        source.close()
        if earlier:
            earlier.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
