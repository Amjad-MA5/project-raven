#!/usr/bin/env python
"""SNAP in the browser, fed by laz-loader.

  GPU box (real SNAP):   python run_webapp.py --laz K158.laz --snap-root ~/SNAP --ckpt ~/SNAP/checkpoints/SNAP_Aerial.pth
  no GPU (UI/API test):  python run_webapp.py --laz K158.laz --snap-root ~/SNAP --engine mock

The chunk index of the .laz is built ONCE and separately (about 50 s for a 108 M-point file; the app does not do it unless asked with --build-index):
  pixi run index /path/to/file.laz        (= python -m laz_loader index FILE; writes a ~0.2 MB sidecar in laz-loader/.cache/index/)

Then open http://127.0.0.1:8765 (on a remote box: ssh -L 8765:127.0.0.1:8765 <host>).
Needs on the Python path: laz-loader (`--loader-dir`, default ../laz-loader), and for the snap engine the SNAP repo's own requirements."""
import argparse
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--laz", required=True, help=".laz/.las file (indexed on first use, sidecar index next to it)")
ap.add_argument("--snap-root", required=True, help="clone of neu-3dvi/SNAP (its transforms define the input pipeline; the snap engine imports its model)")
ap.add_argument("--engine", choices=("snap", "mock"), default="snap")
ap.add_argument("--ckpt", help="SNAP checkpoint (SNAP_Aerial.pth); required for --engine snap")
ap.add_argument("--domain", default="Aerial", choices=("Aerial", "Outdoor", "Indoor"))
ap.add_argument("--loader-dir", default=str(Path(__file__).resolve().parent.parent / "laz-loader"), help="folder that contains the laz_loader package")
ap.add_argument("--tile", type=float, default=60.0, help="tile edge in metres (SNAP's example aerial tile is 70 m, DALES training tiles 50 m)")
ap.add_argument("--stride", type=float, default=50.0)
ap.add_argument("--grid", type=float, default=0.33, help="default voxel size in metres (SNAP Aerial default); the page can change it per tile")
ap.add_argument("--max-voxels", type=int, default=200_000, help="refuse tiles with more voxels than this (GPU memory guard)")
ap.add_argument("--label-template", default="segment {c}", help="class prompt wording; SNAP's training code uses 'segment {c}', its GUI 'a point cloud of a {c}'")
ap.add_argument("--no-flash", action="store_true", help="force PTv3 plain attention (T4 and older GPUs)")
ap.add_argument("--export-dir", default="exports")
ap.add_argument("--port", type=int, default=8765)
ap.add_argument("--bind", default="127.0.0.1")
ap.add_argument("--build-index", action="store_true", help="build the chunk index now if the file has none (otherwise the app stops and tells you to run `pixi run index FILE` first, as `ll serve` does)")
ap.add_argument("--cache-dir", help="where the chunk-index sidecars live (default: laz-loader/.cache/index or $LAZ_LOADER_CACHE)")
ap.add_argument("--allow-host", action="append", default=[], metavar="NAME", help="also answer requests addressed to this Host name (repeatable; a leading dot means any name ending with it, e.g. .devtunnels.ms): for port-forwarding services whose address is not localhost")
ap.add_argument("--allow-remote", action="store_true", help="accept any Host header and let --bind be non-loopback (no authentication exists: use a tunnel instead)")
a = ap.parse_args()

if a.bind not in ("127.0.0.1", "localhost", "::1") and not a.allow_remote:
    ap.error("--bind to a non-loopback address needs --allow-remote (there is no authentication; prefer an SSH tunnel)")
sys.path.insert(0, a.loader_dir); sys.path.insert(0, str(Path(__file__).resolve().parent))
from laz_loader import LazSource, ChunkIndexError
from snapweb.app import Backend
from snapweb.server import serve

# the index check comes first: it is cheap, and a missing index must not be found out after the model has been loaded
src = LazSource(a.laz, cache_dir=a.cache_dir)
try:
    has_index = src.index is not None
except ChunkIndexError as e:
    ap.error(f"the chunk index of {Path(a.laz).name} does not match the file ({e}). Rebuild it: pixi run index {a.laz} --force")
if not has_index:
    if not a.build_index:
        ap.error(f"{Path(a.laz).name} has no chunk index yet. Build it once with `pixi run index {a.laz}` (one streaming pass, about 50 s for 108 M points, a ~0.2 MB sidecar), or add --build-index to do it now.")
    print("building the chunk index (one streaming pass over the file, once)...", flush=True)
    src.build_index(log=lambda m: print(m, flush=True))
print(f"chunk index: {src.index.n:,} chunks, {src.index.points:,} points ({src.index_file})", flush=True)

if a.engine == "snap":
    if not a.ckpt:
        ap.error("--ckpt is required for --engine snap")
    from snapweb.engine_snap import SnapEngine
    engine = SnapEngine(a.snap_root, a.ckpt, a.domain, flash=False if a.no_flash else None, label_template=a.label_template)
else:
    from snapweb.engine_mock import MockEngine
    engine = MockEngine(a.domain, a.grid)
    print("MOCK ENGINE: geometric stand-in, not SNAP. Use it to test the interface only.")

backend = Backend(engine, src, a.snap_root, a.export_dir, grid_size=a.grid, tile_size=a.tile, stride=a.stride, label_template=a.label_template, max_voxels=a.max_voxels)
httpd = serve(backend, a.port, a.bind, a.allow_remote, quiet=False, allowed_hosts=a.allow_host)
print(f"SNAP web app on http://{a.bind}:{a.port}  (engine: {engine.name}, source: {Path(a.laz).name})", flush=True)
print("open it at http://localhost:%d in a browser that can reach this machine (forward the port: VS Code Ports tab or ssh -L %d:127.0.0.1:%d); a request that is not addressed to localhost is refused with a message here and in the browser%s" % (a.port, a.port, a.port, "; also allowed hosts: " + ", ".join(a.allow_host) if a.allow_host else ""), flush=True)
try:
    httpd.serve_forever()
except KeyboardInterrupt:
    pass
