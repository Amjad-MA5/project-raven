"""Command line: python -m laz_loader {plan,crop,list,status,...} (verify, viewer, serve and run are added by later steps)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import crop as crop_mod
from . import jobs, plan as plan_mod, server as server_mod, verify as verify_mod, viewer as viewer_mod
from .lasio import LasError
from .viewer import ViewerError
from .config import CACHE, DEFAULT_BIN_M, DEFAULT_OUT, DEFAULT_PORT, ROOT, run_name


def _out(args, src=None) -> Path:
    if args.out:
        return Path(args.out).expanduser().resolve()
    if src is None:
        runs = sorted(p for p in DEFAULT_OUT.glob("*") if (p / "plan.json").is_file()) if DEFAULT_OUT.is_dir() else []
        if len(runs) == 1:
            return runs[0]
        raise SystemExit("error: give the run directory (--out) " + (f"(runs here: {', '.join(p.name for p in runs)})" if runs else "(no runs yet)"))
    return (DEFAULT_OUT / run_name(src)).resolve()


def cmd_plan(args) -> int:
    out = _out(args, args.src)
    if (out / "manifest.json").exists() and not args.force:
        print(f"error: {out} already has pieces (manifest.json); a new plan would orphan them. Use another --out, or --force.", file=sys.stderr)
        return 1
    plan = plan_mod.make_plan(args.src, axis=args.axis, max_points=args.max_points, height_m=args.height, bands=args.bands, bin_m=args.bin_m,
                              log=lambda m: print(m, flush=True))
    path = plan_mod.write_plan(plan, out)
    print(plan_mod.format_table(plan))
    print(f"plan written to {path}")
    return 0


def cmd_crop(args) -> int:
    out = _out(args, args.src)
    logs = out / "logs"
    if args.detach:
        if not (out / "plan.json").is_file():
            print(f"error: no plan in {out}; run `plan` first", file=sys.stderr)
            return 1
        job = jobs.Job(logs, "crop", args.pieces)
        argv = [sys.executable, "-m", "laz_loader", "crop", str(args.src), "--out", str(out), "--pieces", args.pieces, "--job", job.name]
        if args.force:
            argv.append("--force")
        err = open(logs / f"{job.name}.stderr", "ab")
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err, start_new_session=True, cwd=str(ROOT))
        print(f"started job {job.name} (pid {proc.pid}); follow it with:\n  python -m laz_loader status --out {out} {job.name}")
        return 0
    job = jobs.Job.attach(logs, args.job) if args.job else jobs.Job(logs, "crop", args.pieces)
    try:
        crop_mod.crop(args.src, out, pieces=args.pieces, force=args.force, log=job.log)
    except KeyboardInterrupt:
        job.fail("interrupted")
        raise
    except (crop_mod.CropError, plan_mod.PlanError, OSError) as e:
        job.fail(str(e))
        print(f"error: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # unexpected: keep the traceback in the log
        import traceback
        job.log("unexpected error:\n" + traceback.format_exc())
        job.fail(repr(e))
        return 1
    job.done()
    return 0


def cmd_verify(args) -> int:
    res = verify_mod.verify_run(_out(args), log=lambda m: print(m, flush=True))
    print(verify_mod.summarize(res))
    return 0 if res["status"] == "pass" else 1


def cmd_run(args) -> int:
    """plan (reusing an existing plan.json) -> crop -> verify, as one job. With --detach the WHOLE pipeline runs in the background."""
    out = _out(args, args.src)
    logs = out / "logs"
    if args.detach:
        job = jobs.Job(logs, "run", args.pieces)
        argv = [sys.executable, "-m", "laz_loader", "run", str(args.src), "--out", str(out), "--axis", args.axis, "--bin-m", str(args.bin_m),
                "--pieces", args.pieces, "--job", job.name]
        for flag, val in (("--max-points", args.max_points), ("--height", args.height), ("--bands", args.bands)):
            if val is not None:
                argv += [flag, str(val)]
        argv += [f for f, on in (("--force", args.force), ("--no-verify", args.no_verify)) if on]
        err = open(logs / f"{job.name}.stderr", "ab")
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err, start_new_session=True, cwd=str(ROOT))
        print(f"started job {job.name} (pid {proc.pid}); follow it with:\n  python -m laz_loader status --out {out} {job.name}")
        return 0
    job = jobs.Job.attach(logs, args.job) if args.job else None
    log = job.log if job else (lambda m: print(m, flush=True))
    try:
        if (out / "plan.json").is_file():
            log(f"using the existing plan in {out}")
        else:
            if (out / "manifest.json").exists() and not args.force:
                raise crop_mod.CropError(f"{out} already has pieces (manifest.json); use another --out, or --force")
            plan = plan_mod.make_plan(args.src, axis=args.axis, max_points=args.max_points, height_m=args.height, bands=args.bands,
                                      bin_m=args.bin_m, log=log)
            log(plan_mod.format_table(plan))
            log(f"plan written to {plan_mod.write_plan(plan, out)}")
        crop_mod.crop(args.src, out, pieces=args.pieces, force=args.force, log=log)
        if not args.no_verify:
            res = verify_mod.verify_run(out, log=log)
            log(verify_mod.summarize(res))
            if res["status"] != "pass":
                raise crop_mod.CropError(f"verify: {res['status']}")
    except KeyboardInterrupt:
        if job:
            job.fail("interrupted")
        raise
    except (plan_mod.PlanError, crop_mod.CropError, LasError, OSError) as e:
        if job:
            job.fail(str(e))
        print(f"error: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # unexpected: keep the traceback in the log
        import traceback
        log("unexpected error:\n" + traceback.format_exc())
        if job:
            job.fail(repr(e))
        return 1
    if job:
        job.done()
    return 0


def cmd_viewer(args) -> int:
    logs = CACHE / "logs"
    if args.action == "status":
        m = viewer_mod.status()
        if not m:
            print("viewer: not built yet (python -m laz_loader viewer setup)")
            return 1
        print(f"viewer: {m['viewer']['tag']} ({m['viewer']['commit'][:7]}), Node {m['node']['reported']}, built {m['built']}, "
              f"{m['dist']['files']} files / {m['dist']['bytes'] / 1e6:.1f} MB, ready={m['ready']}, licence {m['licence']}")
        return 0
    if args.detach:
        job = jobs.Job(logs, "viewer", "setup")
        argv = [sys.executable, "-m", "laz_loader", "viewer", "setup", "--attach-job", job.name] + (["--rebuild"] if args.rebuild else []) \
            + (["--use-system-node"] if args.use_system_node else [])
        err = open(logs / f"{job.name}.stderr", "ab")
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err, start_new_session=True, cwd=str(ROOT))
        print(f"started job {job.name} (pid {proc.pid}); follow it with:\n  python -m laz_loader viewer log {job.name}")
        return 0
    if args.action == "log":
        lp = logs / f"{args.job}.log" if args.job else None
        js = jobs.list_jobs(logs, 50) if logs.is_dir() else []
        j = next((x for x in js if x["job"].startswith(args.job or "viewer-")), None)
        if not j:
            print("(no viewer jobs)")
            return 1
        print(f"job {j['job']}: {j['state']}" + (f"  error: {j['error']}" if j.get("error") else ""))
        for line in (logs / f"{j['job']}.log").read_text().splitlines()[-args.lines:]:
            print("  " + line)
        return 0 if j["state"] in ("done", "running") else 1
    job = jobs.Job.attach(logs, args.attach_job) if args.attach_job else jobs.Job(logs, "viewer", "setup")
    try:
        viewer_mod.build(use_system_node=args.use_system_node, rebuild=args.rebuild, log=job.log)
    except KeyboardInterrupt:
        job.fail("interrupted")
        raise
    except Exception as e:
        job.fail(str(e).splitlines()[0] if str(e) else repr(e))
        print(f"error: {e}", file=sys.stderr)
        return 1
    job.done()
    return 0


def cmd_serve(args) -> int:
    from .ondemand import OnDemand
    from .road import RoadNavigator
    ondemand, out, ids = None, None, []
    if args.source:
        from .source import LazSource
        src = LazSource(args.source, cache_dir=args.cache_dir)
        if src.index is None:
            if not args.build_index:
                print(f"error: {src.path.name} has no chunk index yet: run `ll index {args.source}` once (about 50 s for 108 M points), or add --build-index", file=sys.stderr)
                return 1
            src.build_index(log=lambda m: print(m, flush=True))
        ondemand = OnDemand(src, {k: v for k, v in (("max_points", args.max_points), ("max_decode_points", args.max_decode_points)) if v})
    if args.out or not args.source:
        out = _out(args)
        man = crop_mod.load_manifest(out)
        if man is None or not man.get("pieces"):
            if ondemand is None:
                print(f"error: {out} has no pieces yet; run `crop` first", file=sys.stderr)
                return 1
            print(f"note: {out} has no pieces; serving batches from the source only")
            out = None
        else:
            ids = [e["id"] for e in man["pieces"]]
            print(f"pieces available: {', '.join(ids)}")
    if ondemand is not None:
        ov = ondemand.overview_json()
        k = max(range(len(ov["counts"])), key=ov["counts"].__getitem__)                 # the densest cell of the footprint map
        (x0, y0, x1, y1), (r, c) = ov["bounds"], divmod(k, ov["nx"])
        cx, cy = x0 + (c + 0.5) * (x1 - x0) / ov["nx"], y1 - (r + 0.5) * (y1 - y0) / ov["ny"]
        print(f"open  http://127.0.0.1:{args.port}/?center={cx:.1f},{cy:.1f}&size=100   (a 100 m square in the densest part; forward the port from a remote machine, do not bind wider)")
    elif ids:
        print(f"open  http://127.0.0.1:{args.port}/?piece={ids[0]}   (forward the port from a remote machine; do not bind wider)")
    road_navigator = RoadNavigator(ondemand) if ondemand is not None else None
    server_mod.serve(out, viewer_mod.paths()["dist"], port=args.port, bind=args.bind, allow_remote=args.allow_remote,
                     ondemand=ondemand, road_navigator=road_navigator)
    return 0


def cmd_info(args) -> int:
    from .index import ChunkIndexError
    from .source import LazSource
    src = LazSource(args.src, index="auto", cache_dir=args.cache_dir)
    i = src.info
    print(f"{i['name']}: LAS {i['las_version']}, point format {i['point_format']}, {i['points']:,} points, {i['bytes'] / 1e6:.1f} MB, CRS {i['crs']}")
    print(f"  scale {i['scale']}, offset {i['offset']}")
    print(f"  {'LAZ' if i['compressed'] else 'LAS'}, " + (f"chunks of {i['chunk_size']:,} points" if i["chunk_size"] else "no fixed chunk size"))
    try:
        idx = src.index
    except ChunkIndexError as e:
        print(f"  index: STALE: {e}")
        return 1
    if getattr(args, "pdal", False) or getattr(args, "pdal_stats", False):
        from .pdal_tools import pdal_info
        pi = pdal_info(args.src, stats=args.pdal_stats)
        print(f"  PDAL {pi['reader']}: {pi['num_points']:,} points, {len(pi['dimensions'])} dimensions ({', '.join(pi['dimensions'][:8])}, ...)")
        for k, s in (pi.get("stats") or {}).items():
            print(f"    {k:15s} min {s['minimum']:.4f}  max {s['maximum']:.4f}  mean {s['average']:.4f}  sd {s['stddev']:.4f}")
    if idx is None:
        print("  index: none yet (`index` builds it; windows are only fast with it)")
    else:
        x0, y0, x1, y1 = idx.bounds_m()
        print(f"  index: {idx.n:,} blocks, built {idx.meta['created']} in {idx.meta['build_seconds']} s, {src.index_file}")
        print(f"  extent from the index: X {x0:.2f} .. {x1:.2f}, Y {y0:.2f} .. {y1:.2f}")
    return 0


def cmd_copc(args) -> int:
    from .pdal_tools import build_copc
    build_copc(args.src, args.out, force=args.force, ignore_ram_guard=args.ignore_ram_guard, log=lambda m: print(m, flush=True))
    return 0


def cmd_index(args) -> int:
    from .source import LazSource
    src = LazSource(args.src, index="none", cache_dir=args.cache_dir)
    idx = src.build_index(force=args.force, log=lambda m: print(m, flush=True), sha256=not args.no_sha)
    print(f"index: {idx.n:,} blocks, {idx.points:,} points, {src.index_file} ({src.index_file.stat().st_size / 1e3:.0f} KB)")
    return 0


def cmd_batch(args) -> int:
    import time
    from .index import ChunkIndexError
    from .sampling import NoBatch
    from .source import LazSource
    src = LazSource(args.src, index="auto", cache_dir=args.cache_dir)
    if src.index is None:
        print(f"error: no index for {src.path.name}; run `index` first (windows and batches are only fast with it)", file=sys.stderr)
        return 1
    budget = dict(max_points=args.max_points, subsample=args.subsample if (args.max_points or args.subsample == "voxel") else None,
                  voxel=args.voxel, seed=args.seed, pdal=args.pdal or None)
    if args.window:
        box = tuple(float(v) for v in args.window.split(","))
        if len(box) != 4:
            print("error: --window needs x0,y0,x1,y1 in metres", file=sys.stderr)
            return 1
        def one():
            b = src.window(box)
            if args.pdal:
                b = b.pdal(args.pdal)
            return b.limit(args.max_points, budget["subsample"], args.voxel, "first", args.seed)
        gen = iter([one()])
    elif args.tiles:
        gen = src.tiles(args.tiles, args.stride, min_points=args.min_points, **budget)
    elif args.random is not None:
        gen = src.random(args.random, size=args.size, min_points=args.min_points, **budget)
    elif args.sequential:
        gen = src.sequential(args.blocks, **budget)
    else:
        gen = src.bands(args.height, **budget)
    limit = args.limit if args.limit else (1 if args.window else 10)
    print(f"{'#':>3} {'points':>10} {'X min':>12} {'X max':>12} {'Y min':>13} {'Y max':>13} {'blocks':>7} {'decoded':>10} {'seconds':>8}")
    total, n, t_all, first = 0, 0, time.monotonic(), None
    while n < limit:
        t = time.monotonic()
        try:
            b = next(gen)
        except StopIteration:
            break
        except NoBatch as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        dt = time.monotonic() - t
        first = first or b
        bx = b.bounds() if len(b) else (float("nan"),) * 6
        print(f"{n:>3} {len(b):>10,} {bx[0]:>12.2f} {bx[3]:>12.2f} {bx[1]:>13.2f} {bx[4]:>13.2f} {b.info.get('blocks_read', '-'):>7} "
              f"{b.info.get('points_decoded', 0):>10,} {dt:>8.2f}")
        total += len(b)
        n += 1
    print(f"{n} batch(es), {total:,} points, {time.monotonic() - t_all:.1f} s")
    if args.out:
        if n != 1:
            print("error: --out saves one batch; use --window, or --limit 1", file=sys.stderr)
            return 1
        print(f"saved {first.save(args.out)} ({Path(args.out).stat().st_size / 1e6:.1f} MB)  (explicit save: batches are otherwise never written to disk)")
    return 0


def cmd_list(args) -> int:
    out = _out(args)
    plan = plan_mod.load_plan(out)
    man = crop_mod.load_manifest(out)
    have = {e["id"]: e for e in (man["pieces"] if man and man.get("plan_hash") == plan["plan_hash"] else [])}
    s = plan["split"]
    rows = [("PIECE", f"{s['axis'].upper()} RANGE (m)", "POINTS", "FILE", "SIZE")]
    for p in plan["pieces"]:
        e = have.get(p["id"])
        rows.append((p["id"], f"{p['hi_m']:.2f} .. {p['lo_m']:.2f}", f"{p['points']:,}", e["file"] if e else "(not cropped yet)",
                     f"{e['bytes'] / 1e6:.1f} MB" if e else f"~{p['est_laz_mb']:.1f} MB"))
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip())
    print(f"{len(have)} of {len(plan['pieces'])} pieces on disk | source {plan['source']['name']} | plan {plan['plan_hash'][:12]} | {out}")
    return 0


def cmd_status(args) -> int:
    out = _out(args)
    logs = out / "logs"
    js = jobs.list_jobs(logs, 200) if logs.is_dir() else []
    if args.job:
        m = [j for j in js if j["job"] == args.job or j["job"].startswith(args.job)]
        if not m:
            print(f"error: no job matching {args.job!r}", file=sys.stderr)
            return 1
        j = m[0]
        print(f"job {j['job']}: {j['state']}" + (f"  error: {j['error']}" if j.get("error") else ""))
        lp = logs / f"{j['job']}.log"
        for line in (lp.read_text().splitlines()[-args.lines:] if lp.is_file() else []):
            print("  " + line)
        return 0 if j["state"] in ("done", "running") else 1
    for j in js[:10]:
        print(f"{j['state']:8s} {j['job']}  started {j['started']}" + (f"  error: {j['error']}" if j.get("error") else ""))
    if not js:
        print("(no jobs yet)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m laz_loader", description="Split a .laz into top-first bands and inject them into OpenLiDARViewer.")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("plan", help="density pass -> band edges -> plan.json")
    a.add_argument("src", type=Path)
    a.add_argument("--out", help="run directory (default: laz-loader/out/<source name>)")
    a.add_argument("--axis", choices=("y", "x", "auto"), default="y", help="y = horizontal bands (default), x = vertical bands, auto = longer extent")
    g = a.add_mutually_exclusive_group()
    g.add_argument("--max-points", type=int, help="largest piece in points (default 3,000,000)")
    g.add_argument("--height", type=float, help="band height in metres")
    g.add_argument("--bands", type=int, help="number of bands (of roughly equal point count)")
    a.add_argument("--bin-m", type=float, default=DEFAULT_BIN_M, help="histogram bin size in metres; band edges lie on this grid (default 1)")
    a.add_argument("--force", action="store_true", help="replace the plan of a run that already has pieces")
    a.set_defaults(fn=cmd_plan)

    c = sub.add_parser("crop", help="write the selected pieces in one streaming pass")
    c.add_argument("src", type=Path)
    c.add_argument("--out")
    c.add_argument("--pieces", default="all", help="e.g. 1, 1-3, 1,4,6-8 or all (default); 1 is the top piece")
    c.add_argument("--force", action="store_true", help="rewrite pieces that already exist / discard pieces of another plan")
    c.add_argument("--detach", action="store_true", help="run in the background; follow with `status`")
    c.add_argument("--job", help=argparse.SUPPRESS)
    c.set_defaults(fn=cmd_crop)

    v = sub.add_parser("verify", help="prove the pieces equal the source (checksum of every field of every point)")
    v.add_argument("--out")
    v.set_defaults(fn=cmd_verify)

    r = sub.add_parser("run", help="plan (if there is no plan yet) -> crop -> verify")
    r.add_argument("src", type=Path)
    r.add_argument("--out")
    r.add_argument("--axis", choices=("y", "x", "auto"), default="y")
    g2 = r.add_mutually_exclusive_group()
    g2.add_argument("--max-points", type=int)
    g2.add_argument("--height", type=float)
    g2.add_argument("--bands", type=int)
    r.add_argument("--bin-m", type=float, default=DEFAULT_BIN_M)
    r.add_argument("--pieces", default="1", help="which pieces to crop (default: 1, the top one)")
    r.add_argument("--force", action="store_true")
    r.add_argument("--detach", action="store_true")
    r.add_argument("--job", help=argparse.SUPPRESS)
    r.add_argument("--no-verify", action="store_true")
    r.set_defaults(fn=cmd_run)

    vw = sub.add_parser("viewer", help="build/inspect the pinned OpenLiDARViewer (needs network once)")
    vw.add_argument("action", choices=("setup", "status", "log"))
    vw.add_argument("job", nargs="?")
    vw.add_argument("--rebuild", action="store_true")
    vw.add_argument("--use-system-node", action="store_true", help="use `node` from PATH (>= 22.18) instead of the pinned download")
    vw.add_argument("--detach", action="store_true")
    vw.add_argument("--attach-job", help=argparse.SUPPRESS)
    vw.add_argument("--lines", type=int, default=12)
    vw.set_defaults(fn=cmd_viewer)

    sv = sub.add_parser("serve", help="serve the viewer, the launcher, a run's pieces and/or on-demand batches from a source (loopback only)")
    sv.add_argument("--out", help="a run directory (its pieces appear in the launcher)")
    sv.add_argument("--source", help="a .laz with a chunk index: batches are built in memory per request and sent to the viewer, never saved")
    sv.add_argument("--build-index", action="store_true", help="build the chunk index of --source if it has none")
    sv.add_argument("--cache-dir", help="where the chunk index sidecar lives")
    sv.add_argument("--max-points", type=int, help="server limit for one batch (default 3,000,000)")
    sv.add_argument("--max-decode-points", type=int, help="refuse windows whose blocks hold more points than this (default 24,000,000)")
    sv.add_argument("--port", type=int, default=DEFAULT_PORT)
    sv.add_argument("--bind", default="127.0.0.1")
    sv.add_argument("--allow-remote", action="store_true", help="allow a non-loopback address (the data leaves this machine!)")
    sv.set_defaults(fn=cmd_serve)

    ii = sub.add_parser("info", help="header facts of a .laz/.las and the state of its chunk index")
    ii.add_argument("src", type=Path)
    ii.add_argument("--cache-dir", help="where index sidecars live (default: laz-loader/.cache/index, or $LAZ_LOADER_CACHE)")
    ii.add_argument("--pdal", action="store_true", help="also show what PDAL reads from the header")
    ii.add_argument("--pdal-stats", action="store_true", help="also PDAL statistics per dimension (one streaming pass over the whole file)")
    ii.set_defaults(fn=cmd_info)

    cp = sub.add_parser("copc", help="write a COPC copy with PDAL (opt-in; refuses when the RAM estimate does not fit)")
    cp.add_argument("src", type=Path)
    cp.add_argument("--out", required=True, help="output path, must end in .copc.laz")
    cp.add_argument("--force", action="store_true")
    cp.add_argument("--ignore-ram-guard", action="store_true", help="build even if the estimate says it will not fit (can exhaust memory)")
    cp.set_defaults(fn=cmd_copc)

    ix = sub.add_parser("index", help="build the chunk index (one streaming pass; windows and batches need it to be fast)")
    ix.add_argument("src", type=Path)
    ix.add_argument("--force", action="store_true", help="rebuild even if a valid index exists")
    ix.add_argument("--no-sha", action="store_true", help="skip the full-file SHA-256 stored in the index (saves a few seconds)")
    ix.add_argument("--cache-dir")
    ix.set_defaults(fn=cmd_index)

    bt = sub.add_parser("batch", help="read batches from a source with a chunk index: window, tiles, random crops, consecutive blocks or bands")
    bt.add_argument("src", type=Path)
    g = bt.add_mutually_exclusive_group(required=True)
    g.add_argument("--window", help="x0,y0,x1,y1 in metres (half-open box in the file's CRS)")
    g.add_argument("--tiles", type=float, metavar="SIZE", help="regular grid of SIZE-metre tiles, top row first")
    g.add_argument("--random", type=int, metavar="N", help="N random crops centred on real points (seeded)")
    g.add_argument("--sequential", action="store_true", help="consecutive blocks in storage order")
    g.add_argument("--height", type=float, metavar="M", help="horizontal bands of M metres from the top")
    bt.add_argument("--stride", type=float, help="tile stride in metres (default = tile size, no overlap)")
    bt.add_argument("--size", type=float, default=100.0, help="random crop edge in metres (default 100)")
    bt.add_argument("--blocks", type=int, default=1, help="blocks per batch with --sequential")
    bt.add_argument("--max-points", type=int, help="point budget per batch")
    bt.add_argument("--subsample", choices=("random", "voxel"), default="random", help="how to meet the budget (voxel needs --voxel)")
    bt.add_argument("--voxel", type=float, help="voxel size in metres")
    bt.add_argument("--min-points", type=int, default=1, help="skip batches with fewer points")
    bt.add_argument("--pdal", action="append", metavar="PRESET", help="run a PDAL preset on every batch before the budget; repeatable: outlier, voxel:0.5, sample:1.0, ground, hag, normals")
    bt.add_argument("--seed", type=int, default=0)
    bt.add_argument("--limit", type=int, help="stop after this many batches (default 10; 1 for --window)")
    bt.add_argument("--out", help="explicitly save the single batch to this .laz/.las file")
    bt.add_argument("--cache-dir")
    bt.set_defaults(fn=cmd_batch)

    l = sub.add_parser("list", help="planned pieces and which are on disk")
    l.add_argument("--out")
    l.set_defaults(fn=cmd_list)

    s = sub.add_parser("status", help="jobs of a run, or one job's log tail")
    s.add_argument("job", nargs="?")
    s.add_argument("--out")
    s.add_argument("--lines", type=int, default=8)
    s.set_defaults(fn=cmd_status)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (plan_mod.PlanError, crop_mod.CropError, LasError, ViewerError, ValueError) as e:     # the tool's own errors: a message, not a traceback
        print(f"error: {e}", file=sys.stderr)
        return 1
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
