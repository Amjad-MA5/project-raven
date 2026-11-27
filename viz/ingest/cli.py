"""Command line: python -m viz.ingest {add,list,remove,status,verify,serve,info} ..."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import catalog, converter, pipeline, server, verify
from .config import DEFAULT_STORE, Store, check_id, default_id


def _store(args) -> Store:
    return Store.open(args.store)


def cmd_add(args) -> int:
    store = _store(args).ensure()
    dataset_id = check_id(args.id) if args.id else default_id(args.file)
    if args.detach:
        job = pipeline.Job(store, dataset_id)
        argv = [sys.executable, "-m", "viz.ingest", "--store", str(store.root), "add", str(args.file), "--id", dataset_id,
                "--encoding", args.encoding, "--job", job.name]
        for flag, on in (("--force", args.force), ("--verify", args.verify), ("--keep-work", args.keep_work)):
            if on:
                argv.append(flag)
        if args.title:
            argv += ["--title", args.title]
        err = open(store.jobs / f"{job.name}.stderr", "ab")
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err, start_new_session=True,
                                cwd=os.getcwd(), env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])})
        print(f"started job {job.name} (pid {proc.pid}); follow it with:\n  python -m viz.ingest status {job.name}")
        return 0
    job = pipeline.Job.attach(store, args.job) if args.job else None
    try:
        entry = pipeline.add(args.file, store, dataset_id=dataset_id, title=args.title, force=args.force, encoding=args.encoding,
                             verify=args.verify, keep_work=args.keep_work, job=job)
    except pipeline.IngestError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"ok: {entry['id']}  {entry['points']:,} points  {entry['octree_bytes'] / 1e9:.2f} GB octree  verify={entry['verify']['status']}")
    return 0


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.2f} {unit}"
        n /= 1000
    return f"{n:.1f} PB"


def cmd_list(args) -> int:
    data = catalog.load(_store(args))
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    rows = [("ID", "POINTS", "OCTREE", "CRS", "VERIFY", "CREATED", "SOURCE")]
    for d in data["datasets"]:
        rows.append((d["id"], f"{d['points']:,}", _human(d.get("octree_bytes", 0)), d.get("crs") or "-", d.get("verify", {}).get("status", "-"),
                     d.get("created", "-"), d.get("source", {}).get("name", "-")))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())
    if len(rows) == 1:
        print("(no datasets yet: python -m viz.ingest add <file.laz>)")
    return 0


def cmd_remove(args) -> int:
    store = _store(args)
    dataset_id = check_id(args.id)
    entry = catalog.get(store, dataset_id)
    ddir = store.dataset_dir(dataset_id)
    if entry is None and not ddir.exists():
        print(f"error: no dataset {dataset_id!r}", file=sys.stderr)
        return 1
    size = sum(p.stat().st_size for p in ddir.rglob("*") if p.is_file()) if ddir.exists() else 0
    if not args.yes:
        if not sys.stdin.isatty():
            print(f"error: refusing to delete {ddir} ({_human(size)}) without --yes in a non-interactive shell", file=sys.stderr)
            return 1
        if input(f"delete dataset {dataset_id!r} ({_human(size)}) from {store.root}? [y/N] ").strip().lower() != "y":
            print("cancelled")
            return 1
    catalog.remove(store, dataset_id)  # unregister first so the viewer stops listing it
    if ddir.exists():
        if store.datasets.resolve() not in ddir.resolve().parents:
            print(f"error: {ddir} is outside {store.datasets}; not deleting", file=sys.stderr)
            return 1
        shutil.rmtree(ddir)
    print(f"removed {dataset_id} ({_human(size)}); the source .laz was not touched")
    return 0


def cmd_status(args) -> int:
    store = _store(args)
    jobs = pipeline.list_jobs(store, limit=200)
    if args.job:
        match = [j for j in jobs if j["job"] == args.job] or [j for j in jobs if j["job"].startswith(args.job) or j["id"] == args.job]
        if not match:
            print(f"error: no job matching {args.job!r}", file=sys.stderr)
            return 1
        j = match[0]
        print(f"job {j['job']}: {j['state']}" + (f" (pid {j['pid']})" if j["state"] == "running" else "") + (f"  error: {j['error']}" if j.get("error") else ""))
        for line in pipeline.read_log_tail(store, j["job"], args.lines):
            print("  " + line)
        return 0 if j["state"] in ("done", "running") else 1
    for j in jobs[:10]:
        print(f"{j['state']:8s} {j['job']}  started {j['started']}" + (f"  error: {j['error']}" if j.get("error") else ""))
    if not jobs:
        print("(no jobs yet)")
    return 0


def cmd_verify(args) -> int:
    try:
        result = verify.verify_dataset(_store(args), check_id(args.id))
    except catalog.CatalogError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result["status"] in ("pass", "skipped") else 1


def cmd_serve(args) -> int:
    server.serve(_store(args), port=args.port, bind=args.bind, allow_remote=args.allow_remote, cors=args.cors)
    return 0


def cmd_info(args) -> int:
    store = _store(args)
    data = catalog.load(store) if store.catalog.exists() else {"datasets": []}
    conv = converter.converter_dir(store) / "PotreeConverter"
    print(f"store:      {store.root}  ({'exists' if store.root.exists() else 'not created yet'})")
    print(f"datasets:   {len(data['datasets'])}")
    print(f"converter:  {'PotreeConverter ' + converter.CONVERTER_VERSION + ' cached' if conv.is_file() else 'not downloaded yet (fetched on first add)'}")
    print(f"viewer libs:{' present' if (store.libs / 'potree' / 'potree.js').is_file() else ' not installed yet (installed on first add)'}")
    print(f"webapp:     {server.WEBAPP_DIR}  ({'found' if (server.WEBAPP_DIR / 'index.html').is_file() else 'index.html missing'})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m viz.ingest", description="Ingest .laz files into Potree octrees and serve a generic viewer.")
    p.add_argument("--store", help=f"store directory (default: $VIZ_STORE or {DEFAULT_STORE})")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add", help="convert a .laz/.las into an octree and register it")
    a.add_argument("file", type=Path)
    a.add_argument("--id", help="dataset id (default: derived from the file name)")
    a.add_argument("--title", help="display name (default: the id)")
    a.add_argument("--force", action="store_true", help="replace an existing dataset with the same id")
    a.add_argument("--encoding", choices=("UNCOMPRESSED", "BROTLI"), default="UNCOMPRESSED")
    a.add_argument("--verify", action="store_true", help="after converting, compare every point with the source (about as long again)")
    a.add_argument("--detach", action="store_true", help="run in the background; follow with `status`")
    a.add_argument("--keep-work", action="store_true", help="keep the temporary copy and output for debugging")
    a.add_argument("--job", help=argparse.SUPPRESS)
    a.set_defaults(fn=cmd_add)

    sub.add_parser("list", help="show registered datasets").set_defaults(fn=cmd_list)
    sub.choices["list"].add_argument("--json", action="store_true")

    r = sub.add_parser("remove", help="unregister a dataset and delete its octree (never the source .laz)")
    r.add_argument("id")
    r.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    r.set_defaults(fn=cmd_remove)

    s = sub.add_parser("status", help="show ingest jobs, or one job's state and log tail")
    s.add_argument("job", nargs="?", help="job name or dataset id")
    s.add_argument("--lines", type=int, default=8)
    s.set_defaults(fn=cmd_status)

    v = sub.add_parser("verify", help="check point by point that the octree equals the source .laz")
    v.add_argument("id")
    v.set_defaults(fn=cmd_verify)

    sv = sub.add_parser("serve", help="serve the viewer and the store (loopback only by default)")
    sv.add_argument("--port", type=int, default=8090)
    sv.add_argument("--bind", default="127.0.0.1")
    sv.add_argument("--allow-remote", action="store_true", help="allow binding to a non-loopback address (data leaves this machine!)")
    sv.add_argument("--cors", action="store_true", help="send Access-Control-Allow-Origin: * (needed only to embed this server in another origin)")
    sv.set_defaults(fn=cmd_serve)

    sub.add_parser("info", help="show store location and what is installed").set_defaults(fn=cmd_info)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (catalog.CatalogError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
