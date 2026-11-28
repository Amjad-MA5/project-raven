"""Command line: python -m directlaz {plan,crop,list,status,...} (verify, viewer, serve and run are added by later steps)."""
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
        argv = [sys.executable, "-m", "directlaz", "crop", str(args.src), "--out", str(out), "--pieces", args.pieces, "--job", job.name]
        if args.force:
            argv.append("--force")
        err = open(logs / f"{job.name}.stderr", "ab")
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err, start_new_session=True, cwd=str(ROOT))
        print(f"started job {job.name} (pid {proc.pid}); follow it with:\n  python -m directlaz status --out {out} {job.name}")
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
        argv = [sys.executable, "-m", "directlaz", "run", str(args.src), "--out", str(out), "--axis", args.axis, "--bin-m", str(args.bin_m),
                "--pieces", args.pieces, "--job", job.name]
        for flag, val in (("--max-points", args.max_points), ("--height", args.height), ("--bands", args.bands)):
            if val is not None:
                argv += [flag, str(val)]
        argv += [f for f, on in (("--force", args.force), ("--no-verify", args.no_verify)) if on]
        err = open(logs / f"{job.name}.stderr", "ab")
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err, start_new_session=True, cwd=str(ROOT))
        print(f"started job {job.name} (pid {proc.pid}); follow it with:\n  python -m directlaz status --out {out} {job.name}")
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
            print("viewer: not built yet (python -m directlaz viewer setup)")
            return 1
        print(f"viewer: {m['viewer']['tag']} ({m['viewer']['commit'][:7]}), Node {m['node']['reported']}, built {m['built']}, "
              f"{m['dist']['files']} files / {m['dist']['bytes'] / 1e6:.1f} MB, ready={m['ready']}, licence {m['licence']}")
        return 0
    if args.detach:
        job = jobs.Job(logs, "viewer", "setup")
        argv = [sys.executable, "-m", "directlaz", "viewer", "setup", "--attach-job", job.name] + (["--rebuild"] if args.rebuild else []) \
            + (["--use-system-node"] if args.use_system_node else [])
        err = open(logs / f"{job.name}.stderr", "ab")
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err, start_new_session=True, cwd=str(ROOT))
        print(f"started job {job.name} (pid {proc.pid}); follow it with:\n  python -m directlaz viewer log {job.name}")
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
    out = _out(args)
    man = crop_mod.load_manifest(out)
    if man is None or not man.get("pieces"):
        print(f"error: {out} has no pieces yet; run `crop` first", file=sys.stderr)
        return 1
    ids = [e["id"] for e in man["pieces"]]
    print(f"pieces available: {', '.join(ids)}")
    print(f"open  http://127.0.0.1:{args.port}/?piece={ids[0]}   (forward the port from a remote machine; do not bind wider)")
    server_mod.serve(out, viewer_mod.paths()["dist"], port=args.port, bind=args.bind, allow_remote=args.allow_remote)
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
    p = argparse.ArgumentParser(prog="python -m directlaz", description="Split a .laz into top-first bands and inject them into OpenLiDARViewer.")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("plan", help="density pass -> band edges -> plan.json")
    a.add_argument("src", type=Path)
    a.add_argument("--out", help="run directory (default: direct-laz/out/<source name>)")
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

    sv = sub.add_parser("serve", help="serve the viewer, the launcher and this run's pieces (loopback only)")
    sv.add_argument("--out")
    sv.add_argument("--port", type=int, default=DEFAULT_PORT)
    sv.add_argument("--bind", default="127.0.0.1")
    sv.add_argument("--allow-remote", action="store_true", help="allow a non-loopback address (the data leaves this machine!)")
    sv.set_defaults(fn=cmd_serve)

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
