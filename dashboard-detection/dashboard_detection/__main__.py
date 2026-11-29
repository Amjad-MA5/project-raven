"""``python -m dashboard_detection [raster.tif] [--before earlier.tif] [--marks-weights best.pt] [--marks-roi road.tif]
[--design surface.xml] [--roads folder] [--port 8097]``"""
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
# road maps of the K158 site: one built here with ``roadgraph build`` wins over the one in the dataset
K158_ROIS = (DATA.parent / "roadgraph/k158-261105/road_mask.tif", DATA / "roadgraph/k158_261105/road_mask.tif")
WEIGHTS = DATA.parent / "detection/weights/best.pt"


def default_road_map() -> Path:
    """The road map the K158 surveys are searched in: the first that exists, else the dataset's (to be named)."""
    return next((path for path in K158_ROIS if path.is_file()), K158_ROIS[-1])
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="dashboard-detection",
                                     description="Navigate the K158 orthophotos with road-marking detections.")
    parser.add_argument("src", nargs="?", default=str(K158), help="GeoTIFF (default: the 2026-11-05 K158 orthophoto in data/bunte-geotiff/)")
    parser.add_argument("--before", help="earlier georeferenced TIFF to compare with the primary raster (defaults to the 2026-01-15 K158 survey)")
    parser.add_argument("--design", help="optional LandXML surface whose lines are drawn on the map")
    parser.add_argument("--roads", help="folder of a precomputed road graph; an OSM graph also guides SAM 3")
    marks = parser.add_argument_group("road-marking detector (runs in the background)")
    marks.add_argument("--marks-weights", help=f"YOLO weights of the roadmarks detector (default: {WEIGHTS})")
    marks.add_argument("--marks-roi", help="road map of the latest survey: raster (>0 = road) or polygons "
                       "(default for K158: road_mask.tif under data/); needed to detect on any other raster")
    marks.add_argument("--marks-roi-earlier", help="road map of the earlier survey (default: the latest one's)")
    marks.add_argument("--marks-gsd", type=float, default=0.05,
                       help="metres per model pixel the detector was trained at; each raster is downsampled to it")
    marks.add_argument("--marks-scale", type=float, help="fixed downsampling for every raster instead of --marks-gsd")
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
        marks_roi = args.marks_roi or (str(default_road_map()) if source.path == K158.resolve() else None)
        if marks_roi or args.marks_weights:
            from .marks import MarkingDetector
            surveys = {"latest": (source.path, marks_roi, source.path.name)}
            if earlier is not None:
                surveys["earlier"] = (earlier.path, args.marks_roi_earlier or marks_roi, earlier.path.name)
            detector = MarkingDetector(surveys, args.marks_weights or WEIGHTS, scale=args.marks_scale,
                                       gsd=args.marks_gsd, conf=args.marks_conf)
        else:
            print("no road-marking detection: pass --marks-roi for this raster", flush=True)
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
