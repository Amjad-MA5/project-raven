"""``python -m raven_dashboard [raster.tif] [--before earlier.tif] [--design surface.xml] [--roads folder] [--osm-xml extract.osm] [--contract bill.X86] [--port 8097]``"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
from raven_api.boq import read_boq
from raven_api.catalog import date_from_name
from tif_loader import TifSource

from .road_tracking.analyzer import Analyzer
from .area import RoadAreaCalculation
from .design import load_lines
from .invoicing import EXAMPLE_CONTRACT, Invoicing
from .road_tracking.detector import OpenAIVisionRoad, Sam3Road, StrictOpenAIVisionRoad
from .road_tracking.grid import Coverage
from .server import Tiles, make_server

DEFAULT_PORT = 8097
DATA = Path(__file__).resolve().parents[2] / "data/bunte-geotiff"
K158 = DATA / "24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
K158_EARLIER = DATA / "24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
K158_ROADS = Path(__file__).resolve().parents[2] / "data/roadgraph"


def register_segmenters() -> dict:
    """Built-in provider registry. Add a method here and expose its metadata on the provider."""
    sam3 = Sam3Road(detect_vehicles=True)         # the OSM guide fills the road gaps that vehicles leave
    sam3.display_name = "SAM 3 with OSM guide"
    sam3.description = "Segments the asphalt road surface locally, guided by OpenStreetMap roads."
    return {
        "sam3": sam3,
        "openai": OpenAIVisionRoad(sam3),
        "openai-strict": StrictOpenAIVisionRoad(sam3),
    }


def osm_folder(source) -> Path:
    """Where the OpenStreetMap guide of a raster is kept; the dataset ships those of the two K158 surveys."""
    for raster, name in ((K158, "k158_261105_osm"), (K158_EARLIER, "k158_260115_osm")):
        if source.path == raster.resolve():
            return DATA / "roadgraph" / name
    return K158_ROADS / "osm" / source.path.stem


def load_osm_graph(source, folder: Path, osm_xml=None):
    """The OpenStreetMap graph of ``source``: read from ``folder``, or built there if absent or made for another grid."""
    from .roadgraph import RoadGraph
    if osm_xml is None and (folder / "graph.json").is_file():
        graph = RoadGraph.load(folder)
        if graph.osm is None:
            graph.close()
            raise ValueError(f"{folder} holds a segmented road graph, not an OpenStreetMap one; move it elsewhere")
        if ((graph.source["width"], graph.source["height"]) == (source.width, source.height)
                and np.allclose(graph.source["transform"], source.info["transform"][:6])):
            return graph
    print(f"building the OpenStreetMap guide in {folder} …", flush=True)
    try:
        from .roadgraph.osm import build
        build(source.path, folder, osm_xml=osm_xml)
    except Exception as exc:
        raise ValueError(f"could not build the OpenStreetMap guide ({type(exc).__name__}: {exc}). "
                         "If OpenStreetMap cannot be reached, pass --osm-xml with a saved extract") from exc
    return RoadGraph.load(folder)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="dashboard",
                                     description="Navigate the K158 orthophoto while segmenting asphalt roads.")
    parser.add_argument("src", nargs="?", default=str(K158), help="GeoTIFF (default: the 2026-11-05 K158 orthophoto in data/bunte-geotiff/)")
    parser.add_argument("--before", help="earlier georeferenced TIFF to compare with the primary raster (defaults to the 2026-01-15 K158 survey)")
    parser.add_argument("--before-mask", help="road_mask.tif built from the earlier survey")
    parser.add_argument("--after-mask", help="road_mask.tif built from the latest survey")
    parser.add_argument("--design", help="optional LandXML surface whose lines are drawn on the map")
    parser.add_argument("--roads", help="folder of a precomputed road graph to show, or of an OSM graph to use as the guide")
    parser.add_argument("--osm-xml", help="rebuild the OSM guide from this saved extract instead of the cached or downloaded roads")
    parser.add_argument("--contract", help="GAEB contract bill (X83, X84, X86) that prices invoices for measured areas "
                                           "(default for the K158 survey: the example bill with invented prices)")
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
        if roads is not None and roads.osm is not None:
            if args.osm_xml:
                parser.error("--osm-xml cannot be combined with an OpenStreetMap graph in --roads")
            osm_graph = roads
        else:
            osm_graph = load_osm_graph(source, osm_folder(source), args.osm_xml)
            roads = roads or osm_graph
        print(f"OpenStreetMap guide: {osm_graph.summary()['count']} mapped road edges from {osm_graph.folder}", flush=True)
        from .road_tracking.osm_guide import OsmRoadGuide
        osm_guide = OsmRoadGuide(osm_graph, source.info["transform"])
        analyzer = Analyzer(source, coverage, segmenters=register_segmenters(),
                            split_turns=False, osm_guide=osm_guide)
        earlier_analyzer = None
        if comparison:
            from .comparison import AlignedEarlierSource
            aligned = AlignedEarlierSource(comparison)
            earlier_analyzer = Analyzer(aligned, Coverage.from_source(aligned),
                                        segmenters=analyzer.segmenters, default_model=analyzer.default_model,
                                        split_turns=False, osm_guide=osm_guide)
        area_calculation = RoadAreaCalculation(comparison, earlier, source, analyzer) if comparison else None
        invoicing = None
        contract = args.contract or (EXAMPLE_CONTRACT if source.path == K158.resolve() else None)
        if args.contract and area_calculation is None:
            parser.error("--contract needs area measurement, which needs an earlier survey (--before)")
        if contract and area_calculation:
            invoicing = Invoicing(read_boq(contract), area_calculation, date_from_name(earlier.path.name),
                                  date_from_name(source.path.name))
            print(f"invoices: contract {invoicing.boq.source}"
                  f"{' (EXAMPLE with invented prices; pass --contract for yours)' if invoicing.example else ''}",
                  flush=True)
        design_path = Path(args.design).expanduser() if args.design else None
        design = None
        if design_path is not None:
            design = {"name": design_path.name, "lines": load_lines(design_path, source)}
            print(f"design lines: {len(design['lines'])} from {design_path.name}", flush=True)
        server = make_server(source, tiles, analyzer, args.port, design, comparison, roads, area_calculation,
                             osm_guided=True, earlier_analyzer=earlier_analyzer, invoicing=invoicing)
    except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    analyzer.start()                              # loads the default method in the background
    if earlier_analyzer:
        earlier_analyzer.start()
    print(f"dashboard: http://127.0.0.1:{args.port}/   (forward this port to open it remotely; Ctrl-C stops)",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopping")
    finally:
        server.server_close()
        if earlier_analyzer:
            earlier_analyzer.stop()
        analyzer.stop()
        if roads:
            roads.close()
        source.close()
        if earlier:
            earlier.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
