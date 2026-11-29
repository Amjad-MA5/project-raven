"""``python -m dashboard_detection [raster.tif] [--before earlier.tif] [--roi road.tif] [--weights ID=FILE]
[--design surface.xml] [--contract bill.X86] [--port 8097]``"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import rasterio
from affine import Affine
from raven_api.boq import read_boq
from raven_api.catalog import date_from_name
from tif_loader import TifSource

from .coverage import Coverage
from .design import load_lines
from .invoicing import EXAMPLE_CONTRACT, Invoicing
from .object_detection.analyzer import Analyzer, Survey
from .object_detection.detector import YoloModel
from .object_detection.openai_vision import DEFAULT_MODEL, OpenAIVisionArrows
from .server import Tiles, make_server

DEFAULT_PORT = 8097
DATA = Path(__file__).resolve().parents[2] / "data/bunte-geotiff"
K158 = DATA / "24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
K158_EARLIER = DATA / "24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
# road maps of the K158 site: one built here with ``roadgraph build`` wins over the one in the dataset
K158_ROIS = (DATA.parent / "roadgraph/k158-261105/road_mask.tif", DATA / "roadgraph/k158_261105/road_mask.tif")
ARROWS_WEIGHTS = DATA / "best.pt"                    # run v2_n_bal, from the dataset
WEIGHTS = DATA.parent / "detection/weights"          # weights that are not in the dataset: <method id>.pt


def register_detectors(weights: dict | None = None, *, openai_model: str | None = None) -> dict:
    """Built-in method registry. Add a method here and expose its metadata on the model.

    ``weights`` maps method ids to weight files that replace the default ones.
    """
    chosen = dict(weights or {})

    def file(method: str, default: Path | None = None) -> Path:
        return Path(chosen.pop(method, None) or default or WEIGHTS / f"{method}.pt")

    detectors = {
        "arrows-v2": YoloModel(file("arrows-v2", ARROWS_WEIGHTS), display_name="Arrows · YOLO11n, 5 cm", gsd=0.05,
                               description="Road arrows, trained on audited K158 labels (run v2_n_bal)."),
    }
    if chosen:
        raise ValueError(f"unknown detection method: {', '.join(chosen)} (registered: {', '.join(detectors)})")
    if openai_model is not None:
        detectors["arrows-openai"] = OpenAIVisionArrows(openai_model)
    return detectors


def default_road_map() -> Path:
    """The road map the K158 surveys are searched in: the first that exists, else the dataset's (to be named)."""
    return next((path for path in K158_ROIS if path.is_file()), K158_ROIS[-1])


def parse_weights(values) -> dict:
    """``{method id: file}`` from repeated ``ID=FILE`` arguments."""
    weights = {}
    for value in values or []:
        method, separator, path = value.partition("=")
        if not (method and separator and path):
            raise ValueError(f"--weights takes ID=FILE, got {value!r}")
        weights[method] = path
    return weights


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="dashboard-detection",
                                     description="Navigate the K158 orthophoto while detecting objects on the road.")
    parser.add_argument("src", nargs="?", default=str(K158), help="GeoTIFF (default: the 2026-11-05 K158 orthophoto in data/bunte-geotiff/)")
    parser.add_argument("--before", help="earlier georeferenced TIFF to compare with the primary raster (defaults to the 2026-01-15 K158 survey)")
    parser.add_argument("--roi", help="road map to detect in: raster (>0 = road) or polygons (default for K158: "
                                      "road_mask.tif under data/); needed for any other raster")
    parser.add_argument("--roi-earlier", help="road map of the earlier survey (default: the latest one's)")
    parser.add_argument("--weights", action="append", metavar="ID=FILE",
                        help=f"weight file of a method, repeatable (default: {ARROWS_WEIGHTS} for arrows-v2, "
                             f"{WEIGHTS}/<ID>.pt for others)")
    parser.add_argument("--openai-vision", nargs="?", const=DEFAULT_MODEL, metavar="MODEL",
                        help="offer OpenAI Vision for authorized imagery (sends masked asphalt tiles when selected)")
    parser.add_argument("--design", help="optional LandXML surface whose lines are drawn on the map")
    parser.add_argument("--contract", help="GAEB contract bill (X83, X84, X86) that prices invoices for counted objects "
                                           "(default for the K158 survey: the example bill with invented prices)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        detectors = register_detectors(parse_weights(args.weights), openai_model=args.openai_vision)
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
        roi = args.roi or (str(default_road_map()) if source.path == K158.resolve() else None)
        if roi is None:
            print("no road map: pass --roi to detect on this raster", flush=True)
        surveys = {"latest": Survey(source.path, roi, source.path.name)}
        if earlier is not None:
            surveys["earlier"] = Survey(earlier.path, args.roi_earlier or roi, earlier.path.name)
        analyzer = Analyzer(surveys, detectors)
        design_path = Path(args.design).expanduser() if args.design else None
        design = None
        if design_path is not None:
            design = {"name": design_path.name, "lines": load_lines(design_path, source)}
            print(f"design lines: {len(design['lines'])} from {design_path.name}", flush=True)
        invoicing = None
        contract = args.contract or (EXAMPLE_CONTRACT if source.path == K158.resolve() else None)
        if contract:
            invoicing = Invoicing(read_boq(contract), analyzer, Affine(*source.info["transform"][:6]),
                                  source.info["crs"], date_from_name(earlier.path.name) if earlier else "",
                                  date_from_name(source.path.name))
            print(f"invoices: contract {invoicing.boq.source}"
                  f"{' (EXAMPLE with invented prices; pass --contract for yours)' if invoicing.example else ''}",
                  flush=True)
        server = make_server(source, tiles, analyzer, args.port, design, comparison, invoicing)
    except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    analyzer.start()                              # loads the default method and starts detecting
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
