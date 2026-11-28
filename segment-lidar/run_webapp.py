#!/usr/bin/env python
"""Run segment-lidar in a local browser UI over an indexed LAS/LAZ source.

Example from this checkout:
  python run_webapp.py --laz ../data/hackathon-2026/challenges/eyes-in-the-sky/pointclouds/K158_2026-11-05.laz --tile 2317

Build a chunk index once first with `pixi run ll index <file>` from the repo root,
or pass --build-index. Then open http://127.0.0.1:8766.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_LOADER = ROOT.parent / "laz-loader"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--laz", required=True, help="indexed LAS/LAZ source file")
parser.add_argument("--loader-dir", default=str(DEFAULT_LOADER), help="directory containing the laz_loader package")
parser.add_argument("--cache-dir", help="chunk index directory (defaults to laz-loader/.cache/index)")
parser.add_argument("--build-index", action="store_true", help="build a missing index before starting")
parser.add_argument("--tile-size", type=float, default=60.0, help="tile edge in metres (default: 60)")
parser.add_argument("--stride", type=float, default=50.0, help="tile spacing in metres (default: 50)")
parser.add_argument("--resolution", type=float, default=0.1, help="top-view pixel size in metres (default: 0.1)")
parser.add_argument("--tile", type=int, help="select this tile when the page opens")
parser.add_argument("--max-points", type=int, default=2_000_000, help="maximum points in a tile (default: 2,000,000)")
parser.add_argument("--output-dir", default=str(ROOT / "trial-results" / "webapp"), help="where result rasters, summaries, and segmented LAZ files are written")
parser.add_argument("--device", choices=("cpu", "cuda"), help="inference device; default is CUDA when available, otherwise CPU")
parser.add_argument("--port", type=int, default=8766)
parser.add_argument("--bind", default="127.0.0.1")
parser.add_argument("--allow-host", action="append", default=[], metavar="NAME", help="allow an additional forwarding Host name; repeat as needed")
args = parser.parse_args()

if args.bind not in ("127.0.0.1", "localhost", "::1"):
    parser.error("--bind must be a loopback address; use a local port forward to reach the app")
if not (0 < args.port < 65536):
    parser.error("--port must be between 1 and 65535")
if args.max_points <= 0:
    parser.error("--max-points must be positive")
if args.resolution <= 0:
    parser.error("--resolution must be positive")

sys.path.insert(0, str(Path(args.loader_dir).expanduser().resolve()))
try:
    from laz_loader import ChunkIndexError, LazSource
except ImportError as exc:
    parser.error(f"cannot import laz_loader from {args.loader_dir!r}: {exc}")

from segment_lidar.webapp import Backend, serve

source_path = Path(args.laz).expanduser().resolve()
if not source_path.is_file():
    parser.error(f"source file does not exist: {source_path}")

try:
    source = LazSource(source_path, cache_dir=args.cache_dir)
    indexed = source.index is not None
except ChunkIndexError as exc:
    parser.error(f"the chunk index does not match this source ({exc}); rebuild it with `pixi run ll index {source_path} --force`")
if not indexed:
    if not args.build_index:
        parser.error(f"{source_path.name} has no chunk index; run `pixi run ll index {source_path}` or restart with --build-index")
    print("Building the chunk index (one pass over the source)...", flush=True)
    source.build_index(log=lambda message: print(message, flush=True))

print(f"Chunk index: {source.index.n:,} chunks, {source.index.points:,} points", flush=True)
backend = Backend(
    source,
    args.output_dir,
    tile_size=args.tile_size,
    stride=args.stride,
    resolution=args.resolution,
    device=args.device,
    default_tile=args.tile,
    max_points=args.max_points,
)
server = serve(backend, args.port, args.bind, args.allow_host)
print(f"segment-lidar web app: http://{args.bind}:{args.port}", flush=True)
print(f"Source: {source_path.name}; output: {backend.output_dir}", flush=True)
print("The server binds to localhost only. Forward the port in VS Code or with ssh -L.", flush=True)
try:
    server.serve_forever()
except KeyboardInterrupt:
    print("\nStopping segment-lidar web app.", flush=True)
finally:
    server.server_close()
