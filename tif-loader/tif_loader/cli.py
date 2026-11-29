"""Command-line interface for tif-loader."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import rasterio

from .source import TifSource


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tif", description="Read large GeoTIFFs by geospatial windows or pixel tiles.")
    sub = p.add_subparsers(dest="command", required=True)
    info = sub.add_parser("info", help="show raster metadata")
    info.add_argument("src")
    win = sub.add_parser("window", help="read a coordinate window")
    win.add_argument("src")
    win.add_argument("--bounds", required=True, type=float, nargs=4, metavar=("XMIN", "YMIN", "XMAX", "YMAX"))
    win.add_argument("--out", help="optional GeoTIFF output")
    win.add_argument("--overwrite", action="store_true")
    tiles = sub.add_parser("tiles", help="walk raster tiles top row first")
    tiles.add_argument("src")
    tiles.add_argument("--size", type=int, default=2048, help="square tile edge in pixels (default: 2048)")
    tiles.add_argument("--limit", type=int, help="process at most this many tiles")
    tiles.add_argument("--out", help="optional directory for tile GeoTIFFs")
    tiles.add_argument("--overwrite", action="store_true")
    serve = sub.add_parser("serve", help="open the local windowed raster viewer")
    serve.add_argument("src")
    serve.add_argument("--port", type=int, default=8096)
    return p


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        src = TifSource(args.src)
        if args.command == "info":
            print(json.dumps(src.info, indent=2))
        elif args.command == "window":
            batch = src.window(args.bounds)
            print(f"window {batch.width}x{batch.height}, {batch.count} bands, {int(batch.mask.sum()):,} valid pixels")
            print(f"pixel window: {batch.info['pixel_window']}")
            if args.out:
                print(f"wrote {batch.save(args.out, overwrite=args.overwrite)}")
        elif args.command == "tiles":
            out = Path(args.out).expanduser() if args.out else None
            if out:
                out.mkdir(parents=True, exist_ok=True)
            done = 0
            for tile_id, batch in src.tiles(args.size, limit=args.limit):
                if out:
                    batch.save(out / f"{tile_id}.tif", overwrite=args.overwrite)
                print(f"{tile_id}: {batch.width}x{batch.height}, {int(batch.mask.sum()):,} valid pixels")
                done += 1
            print(f"processed {done} of {src.tile_count(args.size)} tiles")
        elif args.command == "serve":
            from .server import serve as serve_ui
            serve_ui(src, port=args.port)
        return 0
    except (OSError, ValueError, RuntimeError, rasterio.errors.RasterioError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
