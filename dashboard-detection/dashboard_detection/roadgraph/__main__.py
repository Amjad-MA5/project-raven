"""``pixi run -e detect python -m dashboard_detection.roadgraph build <ortho.tif> --out data/roadgraph/<name>``

Prints ``DONE`` or ``FAILED`` as its last line, so a detached run can be polled from its log.
"""
from __future__ import annotations

import argparse
import sys
import traceback

from ..road_tracking.turns import TurnConfig
from .trace import TraceConfig


def _numbers(text: str, count: int | None = None, kind=float) -> list:
    try:
        values = [kind(v) for v in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"comma-separated numbers expected, got {text!r}") from None
    if count and len(values) != count:
        raise argparse.ArgumentTypeError(f"{count} numbers expected, got {text!r}")
    return values


def parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser(prog="roadgraph", description="Build one road graph for a whole orthophoto.")
    commands = main.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="run the model over the orthophoto and write the graph")
    build.add_argument("src", help="GeoTIFF orthophoto")
    build.add_argument("--out", required=True, help="output folder, e.g. data/roadgraph/k158")
    build.add_argument("--levels", type=lambda t: _numbers(t, kind=int), default=[16, 4],
                       help="coarse and fine levels (raster pixels per model pixel), default 16,4")
    build.add_argument("--level", type=int, choices=(2, 4, 8), help="the fine level (replaces the finest of --levels)")
    build.add_argument("--threshold", type=float, default=0.5, help="road confidence threshold at the fine level")
    build.add_argument("--t-coarse-low", type=float, default=0.25, help="coarse support a fine road pixel needs")
    build.add_argument("--veto", choices=("pixel", "component", "none"), default="pixel",
                       help="how coarse support filters fine road: per pixel (default), per connected piece, or not")
    build.add_argument("--buffer-m", type=float, default=30.0, help="how far around coarse roads the fine chips run")
    build.add_argument("--single-pass", action="store_true", help="one chip grid only (half the inference)")
    build.add_argument("--window", type=lambda t: _numbers(t, 4), metavar="x0,y0,x1,y1",
                       help="limit to these raster pixels")
    build.add_argument("--min-area-m2", type=float, default=50)
    build.add_argument("--min-width-m", type=float, default=1.5)
    build.add_argument("--close-m", type=float, default=1.0)
    build.add_argument("--hole-m2", type=float, default=200)
    build.add_argument("--turn-deg", type=float, default=30.0, help="heading change that starts a new stretch")
    build.add_argument("--trace", action=argparse.BooleanOptionalAction, default=True,
                       help="follow roads from open ends (default: on)")
    build.add_argument("--trace-max-chips", type=int, default=500)
    build.add_argument("--trace-gap-m", type=float, default=25.0, help="longest gap that may be bridged")
    build.add_argument("--trace-edge-margin-m", type=float, default=10.0,
                       help="ends this close to missing imagery are not followed")
    build.add_argument("--resume", action="store_true", help="continue an interrupted run with the same settings")
    build.add_argument("--ram-gb", type=float, help="memory budget (default: what is available now)")
    build.add_argument("--design", help="LandXML mesh of the finished pavement: record how the roads relate to it")
    build.add_argument("--clip-to", help="LandXML mesh: keep only road within its footprint (project quantities)")
    build.add_argument("--clip-buffer-m", type=float, default=2.0, help="growth of the --clip-to footprint")
    design = commands.add_parser("design", help="compare an already built graph with a design (no model needed)")
    design.add_argument("src", help="the orthophoto the graph was built from")
    design.add_argument("graph", help="road graph folder")
    design.add_argument("--design", required=True, help="LandXML mesh of the finished pavement")
    osm = commands.add_parser("osm", help="build a mapped road graph with OpenStreetMap and OSMnx")
    osm.add_argument("src", help="GeoTIFF defining the graph extent and CRS")
    osm.add_argument("--out", required=True, help="output folder for graph.json")
    osm.add_argument("--osm-xml", help="use a local OSM XML extract instead of Overpass")
    return main


def _design(args) -> int:
    import json

    from tif_loader import TifSource

    from .planned import annotate
    try:
        source = TifSource(args.src)
        totals = annotate(args.graph, source, args.design, progress=lambda message: print(message, flush=True))
    except Exception as exc:
        traceback.print_exc()
        print(f"FAILED: {exc}", flush=True)
        return 1
    print(json.dumps(totals, indent=2))
    print("DONE", flush=True)
    return 0


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if args.command == "design":
        return _design(args)
    if args.command == "osm":
        from .osm import build

        try:
            edges, nodes = build(args.src, args.out, osm_xml=args.osm_xml)
        except Exception as exc:
            traceback.print_exc()
            print(f"FAILED: {exc}", flush=True)
            return 1
        print(f"{edges} mapped road edges, {nodes} nodes in {args.out}\nDONE", flush=True)
        return 0
    levels = list(args.levels)
    if args.level:
        levels = [v for v in levels if v > args.level and v != min(levels)] + [args.level]
    from .pipeline import build
    try:
        build(args.src, args.out, levels=levels, threshold=args.threshold, t_coarse_low=args.t_coarse_low,
              veto=args.veto, buffer_m=args.buffer_m, offsets=((0, 0),) if args.single_pass else ((0, 0), (0.5, 0.5)),
              window=args.window, min_area_m2=args.min_area_m2, min_width_m=args.min_width_m, close_m=args.close_m,
              hole_m2=args.hole_m2, turn=TurnConfig(turn_deg=args.turn_deg), trace=args.trace,
              trace_config=TraceConfig(threshold=args.threshold, turn_deg=args.turn_deg, max_chips=args.trace_max_chips,
                                       gap_max_m=args.trace_gap_m, edge_margin_m=args.trace_edge_margin_m),
              resume=args.resume, ram_gb=args.ram_gb, design=args.design, clip_to=args.clip_to,
              clip_buffer_m=args.clip_buffer_m,
              progress=lambda message: print(message, flush=True))
    except KeyboardInterrupt:
        print("FAILED: interrupted (continue with --resume)", flush=True)
        return 130
    except Exception as exc:
        traceback.print_exc()
        print(f"FAILED: {exc}", flush=True)
        return 1
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
