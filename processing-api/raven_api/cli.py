"""Command line: ``python -m raven_api [--pipeline demo|k158] [--data DIR ...] [--port 8100]``."""
from __future__ import annotations

import argparse
import ipaddress
import os
import sys
from pathlib import Path

from .catalog import Catalog
from .jobs import JobManager
from .pipelines import PIPELINES
from .server import DEFAULT_ORIGINS, Service, make_server


def _loopback(bind: str) -> bool:
    try:
        return ipaddress.ip_address(bind).is_loopback
    except ValueError:
        return bind == "localhost"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="raven_api", description="Processing API for Raven (see processing-api/API.md).")
    ap.add_argument("--pipeline", choices=sorted(PIPELINES), default="demo",
                    help="what a job runs: demo (no GPU, prepared result) or k158 (roadmarks detection)")
    ap.add_argument("--config", help="pipeline configuration (JSON); see config.example.json")
    ap.add_argument("--data", action="append", type=Path,
                    help="folder searched for GeoTIFFs, repeatable (default: data/)")
    ap.add_argument("--jobs-dir", type=Path, default=Path("data/raven-api/jobs"),
                    help="where requests, status and results are kept (default: data/raven-api/jobs)")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--allow-origin", action="append", default=[],
                    help=f"extra web origin allowed to call the API (always: {', '.join(DEFAULT_ORIGINS)})")
    ap.add_argument("--allow-host", action="append", default=[],
                    help="extra Host name to answer, e.g. a tunnel's; needs a token")
    ap.add_argument("--demo-seconds", type=float, default=12.0, help="length of a demo job")
    ap.add_argument("--demo-result", help="measurement file the demo pipeline returns (default: examples/K158_Aufmass_Beispiel.json)")
    args = ap.parse_args(argv)

    token = os.environ.get("RAVEN_API_TOKEN", "")
    if (not _loopback(args.bind) or args.allow_host) and not token:
        ap.error("answering beyond localhost needs a token: set RAVEN_API_TOKEN")

    pipeline_cls = PIPELINES[args.pipeline]
    pipeline = pipeline_cls(config=args.config, seconds=args.demo_seconds, result_file=args.demo_result)
    catalog = Catalog(args.data or [Path("data")])
    rasters = catalog.refresh()
    manager = JobManager(pipeline, catalog, args.jobs_dir)
    service = Service(manager, catalog, allow_origins=(*DEFAULT_ORIGINS, *args.allow_origin),
                      allow_hosts=args.allow_host, token=token)
    server = make_server(service, args.bind, args.port)

    print(f"raven-api: pipeline {pipeline.id}, {len(rasters)} GeoTIFF(s) in {', '.join(map(str, catalog.roots))}",
          file=sys.stderr)
    for error in catalog.errors:
        print(f"  unreadable: {error}", file=sys.stderr)
    for problem in getattr(pipeline, "problems", lambda: [])():
        print(f"  pipeline problem: {problem}", file=sys.stderr)
    print(f"raven-api: http://{args.bind}:{args.port}/api/v1/health"
          f"{' (token required)' if token else ''}; forward this port to use it from Raven", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        manager.shutdown()
        server.server_close()
    return 0
