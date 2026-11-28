"""Starts run_webapp.py (mock engine, synthetic scene) and runs test_ui.js (jsdom) against it.
   python tests/test_ui.py --loader <laz-loader dir> --snap <SNAP repo> --node <node binary> --node-modules <dir with jsdom> [--out ui_results.json]"""
import argparse, os, socket, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("loader", "snap", "node", "node-modules"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--out", default="ui_results.json")
a = ap.parse_args()
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here)); sys.path.insert(0, a.loader)
import synth_scene
tmp = Path(tempfile.mkdtemp()); laz = synth_scene.make(tmp / "scene.laz")
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
srv = subprocess.Popen([sys.executable, str(here.parent / "run_webapp.py"), "--laz", str(laz), "--snap-root", a.snap, "--engine", "mock", "--loader-dir", a.loader,
                        "--port", str(port), "--export-dir", str(tmp / "exports"), "--build-index", "--cache-dir", str(tmp / "idx")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    for _ in range(300):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/info", timeout=1); break
        except Exception:
            time.sleep(0.1)
    else:
        sys.exit("server did not start")
    env = {**os.environ, "NODE_PATH": str(Path(a.node_modules).resolve())}
    r1 = subprocess.run([a.node, str(here / "test_ui.js"), f"http://127.0.0.1:{port}", str(Path(a.out).resolve())], env=env, text=True)
    out2 = str(Path(a.out).resolve().with_name(Path(a.out).stem.replace("ui_results", "ui_failures_results") + ".json")) if "ui_results" in a.out else str(Path(a.out).resolve().with_name("ui_failures_results.json"))
    r2 = subprocess.run([a.node, str(here / "test_ui_failures.js"), f"http://127.0.0.1:{port}", out2], env=env, text=True)
    sys.exit(0 if r1.returncode == 0 and r2.returncode == 0 else 1)
finally:
    srv.terminate()
    try:
        out = srv.communicate(timeout=5)[0]
    except Exception:
        out = ""
    if "Traceback" in out:
        print("--- server log ---\n" + out[-2500:])
