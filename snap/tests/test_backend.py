"""Backend + HTTP tests with the MockEngine, the real laz_loader and SNAP's real transforms (no GPU).
   python tests/test_backend.py --loader <laz-loader dir> --snap <SNAP repo> [--out backend_results.json]"""
import argparse, base64, http.client, json, sys, tempfile, threading, time, urllib.request, urllib.error
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--loader", required=True); ap.add_argument("--snap", required=True); ap.add_argument("--out", default="backend_results.json")
a = ap.parse_args()
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, a.loader); sys.path.insert(0, str(root)); sys.path.insert(0, str(Path(__file__).parent))
import synth_scene as S
from laz_loader import LazSource
from snapweb.app import Backend
from snapweb.engine_mock import MockEngine
from snapweb.server import serve_in_thread

res = {}
def check(name, ok, detail=""):
    res[name] = dict(ok=bool(ok), detail=str(detail)); print(("PASS " if ok else "FAIL ") + name, detail)

tmp = Path(tempfile.mkdtemp()); laz = S.make(tmp / "scene.laz")
src = LazSource(laz); src.build_index()
backend = Backend(MockEngine("Aerial"), src, a.snap, tmp / "exports", tile_size=60.0, stride=50.0)
httpd = serve_in_thread(backend, 0, allow_remote=False)
base = f"http://127.0.0.1:{httpd.server_address[1]}"

def call(path, body=None, headers=None, method=None, raw=False, ctype="application/json"):
    h = dict(headers or {})
    data = None
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode(); h.setdefault("Content-Type", ctype)
    req = urllib.request.Request(base + path, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            b = r.read(); return r.status, (b if raw else json.loads(b))
    except urllib.error.HTTPError as e:
        b = e.read()
        try: return e.code, json.loads(b)
        except Exception: return e.code, b

def wait(job, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st, j = call(f"/api/job/{job}")
        if j["state"] != "running": return j
        time.sleep(0.05)
    raise TimeoutError(job)

def load(tile):
    st, r = call("/api/load", {"tile": tile}); assert st == 202, (st, r)
    j = wait(r["job"]); return j

def objs_idx(o): return np.frombuffer(base64.b64decode(o["idx"]), dtype="<i4")

# ---- static + security --------------------------------------------------------------------------------------------------------
st, html = call("/", raw=True); check("GET / serves the page", st == 200 and b"<" in html)
st, info = call("/api/info"); check("info: engine, labels, source", st == 200 and info["engine"] == "mock" and info["source"]["points"] == len(src) and "ground" in info["labels"], f"{info['source']['points']:,} points")
check("wrong Host header is refused (DNS rebinding)", call("/api/info", headers={"Host": "evil.example"})[0] == 403)
st_, body_ = call("/api/info", headers={"Host": "abc-8081.devtunnels.ms"})
check("a refused Host gets a readable 403 that names the host and the --allow-host fix", st_ == 403 and "abc-8081.devtunnels.ms" in body_["error"] and "--allow-host" in body_["error"], body_["error"][:110])
st_, html_ = call("/", headers={"Host": "abc-8081.devtunnels.ms", "Accept": "text/html"}, raw=True)
check("a browser (Accept: text/html) gets a page, not raw JSON, for a refused Host", st_ == 403 and b"<h2>Host not allowed</h2>" in html_ and b"--allow-host" in html_)
httpd2 = serve_in_thread(backend, 0, allow_remote=False, allowed_hosts=[".trusted.example", "Exact.Example"])
def call2(path, host, body=None):
    h = http.client.HTTPConnection("127.0.0.1", httpd2.server_address[1], timeout=10)
    h.putrequest("POST" if body is not None else "GET", path, skip_host=True); h.putheader("Host", host)
    if body is not None: h.putheader("Content-Type", "application/json"); h.putheader("Content-Length", str(len(body)))
    h.endheaders(body); r_ = h.getresponse(); r_.read(); h.close(); return r_.status
import http.client
codes2 = {h_: call2("/api/info", h_) for h_ in ("x.trusted.example:443", "deep.x.trusted.example", "exact.example", "trusted.example", "eviltrusted.example", "evil.example", "localhost:8081")}
check("--allow-host: exact names (any case) and .suffix names are accepted; the bare suffix, look-alike names and others are still refused; localhost still works",
      codes2 == {"x.trusted.example:443": 200, "deep.x.trusted.example": 200, "exact.example": 200, "trusted.example": 403, "eviltrusted.example": 403, "evil.example": 403, "localhost:8081": 200}, codes2)
check("an allowed host can POST (the same check applies to POST, and a bad sid is a 400, not a 403)", call2("/api/segment", "x.trusted.example", b'{"sid": "zz"}') == 400 and call2("/api/segment", "evil.example", b'{"sid": "zz"}') == 403)
httpd2.shutdown()
check("POST without application/json is refused", call("/api/segment", b"{}", ctype="text/plain")[0] == 415)
check("path traversal under /static and /exports gets 404", call("/static/../app.py", raw=True)[0] == 404 and call("/exports/../app.py")[0] == 404 and call("/exports/%2e%2e/app.py")[0] == 404)
import http.client
def raw(headers, body=b"", send_body=True):
    h = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10); h.putrequest("POST", "/api/segment")
    for k, v in headers.items(): h.putheader(k, v)
    h.endheaders()
    if send_body and body: h.send(body)
    r_ = h.getresponse(); out = (r_.status, r_.getheader("Connection")); h.close(); return out
st_hdr, conn_hdr = raw({"Content-Type": "application/json", "Content-Length": "2100000"}, send_body=False)
check("oversized Content-Length is answered 413 without waiting for the body, and the connection is closed", st_hdr == 413 and (conn_hdr or "").lower() == "close", f"{st_hdr}, Connection: {conn_hdr}")
codes = [call("/api/segment", b"{" + b" " * 2_100_000 + b"}")[0] for _ in range(25)]
check("oversized body sent in full is refused with 413 every time (25 of 25; it used to fail now and then with a broken pipe)", codes == [413] * 25, f"{codes.count(413)} of 25")
check("negative or malformed Content-Length is a 400", raw({"Content-Type": "application/json", "Content-Length": "-1"}, send_body=False)[0] == 400 and raw({"Content-Type": "application/json", "Content-Length": "abc"}, send_body=False)[0] == 400)
check("malformed sid is a 400, unknown sid a 404", call("/api/segment", {"sid": "zz", "sets": []})[0] == 400 and call("/api/segment", {"sid": "0123456789", "sets": []})[0] == 404)
st, e = call("/api/load", {"tile": "/etc/passwd"}); check("the API takes tile numbers, never file paths (a path is a 400)", st == 400, e.get("error", ""))

# ---- tiles ----------------------------------------------------------------------------------------------------------------------
st, ov = call("/api/overview"); check("overview: density grid sums to the file's points", sum(ov["counts"]) == len(src), f"{ov['nx']}x{ov['ny']} cells")
st, tl = call("/api/tiles?size=60&stride=50"); tiles = tl["tiles"]
check("tile list: 3 overlapping tiles with metre bounds", len(tiles) == 3 and abs(tiles[0]["x0"] - (S.OFFSET[0])) < 1 and abs((tiles[0]["x1"] - tiles[0]["x0"]) - 60) < 0.01, f"{[(t['n'], round(t['x0'] - S.OFFSET[0])) for t in tiles]}")
j = load(99); check("job error path: unknown tile -> state 'error' with message", j["state"] == "error" and "does not exist" in j["error"], j["error"])

# ---- load tile 0 (truck) --------------------------------------------------------------------------------------------------------
j = load(0); r = j["result"]; sid = r["sid"]
check("load: job done, log lines like the GUI console", j["state"] == "done" and any("voxels" in l for l in j["log"]) and any("features extracted" in l for l in j["log"]), f"{r['n_points']:,} points -> {r['n_voxels']:,} voxels")
st, xyz = call(f"/api/cloud/{sid}/xyz", raw=True); st2, rgb = call(f"/api/cloud/{sid}/rgb", raw=True)
check("cloud endpoints: float32 xyz and uint8 rgb, one row per voxel", len(xyz) == r["n_voxels"] * 12 and len(rgb) == r["n_voxels"] * 3)
P = np.frombuffer(xyz, dtype="<f4").reshape(-1, 3).astype(np.float64) + np.array(r["origin"]) - np.array(S.OFFSET)      # world frame relative to the scene offset
C = np.frombuffer(rgb, dtype=np.uint8).reshape(-1, 3)
tk = S.TRUCK
in_truck = (P[:, 0] > tk["x"][0] + .4) & (P[:, 0] < tk["x"][1] - .4) & (P[:, 1] > tk["y"][0] + .3) & (P[:, 1] < tk["y"][1] - .3)
top = np.flatnonzero(in_truck)[np.argmax(P[in_truck, 2])]
check("display colour round-trips (truck voxels are yellow-ish)", C[in_truck].mean(0)[0] > 180 and C[in_truck].mean(0)[2] < 80, f"mean rgb {C[in_truck].mean(0).round()}")

# ---- click prompt on the truck, on the road -------------------------------------------------------------------------------------
t0 = time.time(); st, seg = call("/api/segment", {"sid": sid, "sets": [[xyz_ for xyz_ in [(P[top] - np.array(r["origin"]) + np.array(S.OFFSET)).tolist()]]]})
o = seg["objects"][0]; idx = objs_idx(o)
inside = (P[idx, 0] > tk["x"][0] - .4) & (P[idx, 0] < tk["x"][1] + .4) & (P[idx, 1] > tk["y"][0] - .4) & (P[idx, 1] < tk["y"][1] + .4)
check("click on the truck: mask stays on the truck and is not the road", st == 200 and inside.mean() > 0.99 and 800 < o["n"] < 3000 and o["label"] == "vehicle", f"{o['n']} voxels, label {o['label']}, {inside.mean()*100:.1f}% inside truck footprint, {time.time()-t0:.2f} s")
ground_pt = (P[np.argmin(np.linalg.norm(P - np.array([5.0, 5.0, 0.2]), axis=1))] - np.array(r["origin"]) + np.array(S.OFFSET)).tolist()
st, seg2 = call("/api/segment", {"sid": sid, "sets": [[ground_pt]]}); g = seg2["objects"][0]; gi = objs_idx(g)
check("click on the road: large ground mask that excludes the truck top", g["label"] == "ground" and g["n"] > 20000 and top not in set(gi.tolist()), f"{g['n']} voxels, label {g['label']}")
# a set of two clicks on the truck is averaged to one prompt point (GUI behaviour)
p1 = (P[top] - np.array(r["origin"]) + np.array(S.OFFSET)); p2 = p1 + np.array([0.5, 0.2, 0.0])
st, seg3 = call("/api/segment", {"sid": sid, "sets": [[p1.tolist(), p2.tolist()], [ground_pt], []]})
check("click sets: two clicks are averaged to one prompt; the empty set is skipped; one object per non-empty set", len(seg3["objects"]) == 2 and np.allclose(seg3["objects"][0]["prompt"], (p1 + p2) / 2, atol=1e-3), f"{len(seg3['objects'])} objects, prompt {np.round(seg3['objects'][0]['prompt'], 2).tolist()}")

# ---- parallel requests ---------------------------------------------------------------------------------------------------------
outs = []
def worker(): outs.append(call("/api/segment", {"sid": sid, "sets": [[ground_pt], [(P[top] - np.array(r['origin']) + np.array(S.OFFSET)).tolist()]]})[1]["objects"])
ts = [threading.Thread(target=worker) for _ in range(8)]; [t.start() for t in ts]; [t.join() for t in ts]
check("8 parallel segment requests all succeed with identical masks", len(outs) == 8 and all([o_["n"] for o_ in oo] == [o_["n"] for o_ in outs[0]] for oo in outs), f"sizes {[o_['n'] for o_ in outs[0]]}")

# ---- segment everything + text -------------------------------------------------------------------------------------------------
st, r_ = call("/api/everything", {"sid": sid}); j = wait(r_["job"]); ev = j["result"]["objects"]
labels = sorted({o_["label"] for o_ in ev})
check("segment everything (GUI algorithm): job logs rounds, returns several masks incl. ground and vehicle", j["state"] == "done" and len(ev) >= 2 and "ground" in labels and "vehicle" in labels and any("round 1" in l for l in j["log"]) and any("NMS" in l for l in j["log"]), f"{len(ev)} masks, labels {labels}")
masks_ = np.zeros((len(ev), r["n_voxels"]), bool)
for k, o_ in enumerate(ev): masks_[k, objs_idx(o_)] = True
ov_ = (masks_.astype(np.float32) @ masks_.astype(np.float32).T); np.fill_diagonal(ov_, 0)
iou_max = (ov_ / (masks_.sum(1)[:, None] + masks_.sum(1)[None] - ov_)).max()
check("NMS at the GUI's 0.02 IoU leaves almost no overlap", iou_max <= 0.02 + 1e-6, f"max pairwise IoU {iou_max:.4f}")
st, tx = call("/api/text", {"sid": sid, "prompt": "a yellow truck"}); best = tx["results"][0]
check("text search ranks the vehicle mask first for 'a yellow truck'", st == 200 and best["label"] == "vehicle" and best["similarity"] > tx["results"][-1]["similarity"], f"{tx['results']}")
check("text search before any cache is a 409", call("/api/text", {"sid": load(1)["result"]["sid"], "prompt": "building"})[0] == 409)

# ---- export ---------------------------------------------------------------------------------------------------------------------
truck_obj = next(o_ for o_ in ev if o_["label"] == "vehicle")
st, ex = call("/api/export", {"sid": sid, "items": [{"id": o_["id"], "name": ("truck-1" if o_["id"] == truck_obj["id"] else None)} for o_ in ev], "name": "synthetic_export"})
npz = np.load(tmp / "exports" / ex["files"][0]); ids = npz["instance_id"]
import csv
rows = list(csv.DictReader(open(tmp / "exports" / ex["files"][1])))
k = int(next(r_["instance_id"] for r_ in rows if r_["name"] == "truck-1"))
tr = next(r_ for r_ in rows if r_["name"] == "truck-1")
check("export: one id per original point, ids 0..K, csv has one row per instance", st == 200 and len(ids) == r["n_points"] and ids.max() == len(ev) and len(rows) == len(ev), f"{len(ids):,} points, {len(ev)} instances, {ex['points_labelled']:,} labelled")
check("export: truck instance bbox in world (UTM) coordinates matches the synthetic truck", abs(float(tr["x_min"]) - (S.OFFSET[0] + tk["x"][0])) < 0.5 and abs(float(tr["x_max"]) - (S.OFFSET[0] + tk["x"][1])) < 0.5 and abs(float(tr["y_min"]) - (S.OFFSET[1] + tk["y"][0])) < 0.5 and abs(float(tr["y_max"]) - (S.OFFSET[1] + tk["y"][1])) < 0.5 and float(tr["z_max"]) > 2.5,
      f"x {float(tr['x_min'])-S.OFFSET[0]:.2f}..{float(tr['x_max'])-S.OFFSET[0]:.2f}, y {float(tr['y_min'])-S.OFFSET[1]:.2f}..{float(tr['y_max'])-S.OFFSET[1]:.2f}, z max {float(tr['z_max']):.2f}")
st, body = call("/exports/" + ex["files"][1], raw=True); check("export download works and only for exported files", st == 200 and body.startswith(b"instance_id") and call("/exports/unknown.csv")[0] == 404)
check("export: the original points of the truck (not just voxels) get the truck id", (ids == k).sum() > 0.5 * tk["n"], f"{(ids == k).sum():,} points labelled, truck has {tk['n']:,} points + ground below")

# ---- session swap -----------------------------------------------------------------------------------------------------------------
sid1 = load(1)["result"]["sid"]
st, seg4 = call("/api/segment", {"sid": sid, "sets": [[ground_pt]]})
check("segment on an older tile after loading another still works (features re-activated)", st == 200 and seg4["objects"][0]["n"] == g["n"] and backend.engine_sid == sid, f"{seg4['objects'][0]['n']} voxels")
st, ev1 = call("/api/everything", {"sid": sid1}); e1 = wait(ev1["job"])["result"]["objects"]
check("tile 1 (building): everything finds a building", "building" in {o_["label"] for o_ in e1}, f"labels {sorted({o_['label'] for o_ in e1})}")
st, tx1 = call("/api/text", {"sid": sid1, "prompt": "building"}); check("text search 'building' on tile 1", tx1["results"][0]["label"] == "building", f"{tx1['results'][:2]}")

# ---- run_webapp.py and the chunk index: built separately, never silently --------------------------------------------------------------------------------
import subprocess
def run_app(laz_path, cache):
    return subprocess.run([sys.executable, str(root / "run_webapp.py"), "--laz", str(laz_path), "--snap-root", a.snap, "--engine", "mock", "--loader-dir", a.loader,
                           "--port", "0", "--cache-dir", str(cache)], capture_output=True, text=True, timeout=60)
laz2 = S.make(tmp / "noindex.laz"); cache2 = tmp / "idx_none"; cache2.mkdir()
t0 = time.time(); r2 = run_app(laz2, cache2)
check("run_webapp without an index stops at once (exit 2), says how to build it, and builds nothing", r2.returncode == 2 and "no chunk index" in r2.stderr and "pixi run index" in r2.stderr and not list(cache2.iterdir()) and time.time() - t0 < 30,
      f"exit {r2.returncode}, {time.time() - t0:.1f} s, cache dir entries: {len(list(cache2.iterdir()))}")
LazSource(laz2, cache_dir=cache2).build_index()
old_sidecar = next(cache2.iterdir()); old_bytes = old_sidecar.read_bytes()
with open(laz2, "ab") as f_: f_.write(b"\0" * 10)                                    # the file changes after it was indexed
r3 = run_app(laz2, cache2)
check("a file that changed after indexing does not use the old sidecar (its name carries the file fingerprint): refused, says to build the index",
      r3.returncode == 2 and "no chunk index" in r3.stderr and old_sidecar.read_bytes() == old_bytes and len(list(cache2.iterdir())) == 1, f"exit {r3.returncode}; sidecars in the cache: {len(list(cache2.iterdir()))}")
from laz_loader.index import index_path
import shutil
shutil.copy(old_sidecar, index_path(laz2, cache2))                                    # a sidecar of ANOTHER state of the file placed under this file's sidecar name
r4 = run_app(laz2, cache2)
check("a sidecar that does not describe the file (copied under its name) is refused with the --force rebuild command", r4.returncode == 2 and "does not match" in r4.stderr and "--force" in r4.stderr, r4.stderr.strip()[-130:])

# ---- per-load voxel size and the voxel limit -------------------------------------------------------------------------------------------------
def load_with(**body):
    st_, r_ = call("/api/load", {"tile": 0, "size": 60.0, "stride": 50.0, **body}); assert st_ == 202, (st_, r_)
    return wait(r_["job"])
coarse = load_with(grid=0.33); fine = load_with(grid=0.25)
check("load: a finer voxel size per request gives more voxels and is reported back", coarse.get("state") == "done" and fine.get("state") == "done" and fine["result"]["n_voxels"] > coarse["result"]["n_voxels"] and abs(fine["result"]["grid"] - 0.25) < 1e-9, f"{(coarse.get('result') or {}).get('n_voxels')} -> {(fine.get('result') or {}).get('n_voxels')} voxels; errors: {coarse.get('error')} / {fine.get('error')}")
bad = load_with(grid=0.001)
check("load: a voxel size outside 0.02..1 m is refused with a readable message", bad.get("state") == "error" and "0.02" in str(bad.get("error")), str(bad.get("error"))[:100])
backend.max_voxels = 50
over = load_with(grid=0.25); backend.max_voxels = 200_000
check("load: more voxels than --max-voxels is refused before the model runs, naming the way out", over.get("state") == "error" and "smaller tile" in str(over.get("error")), str(over.get("error"))[:120])

httpd.shutdown()
json.dump(res, open(a.out, "w"), indent=1)
print(f"\n{sum(v['ok'] for v in res.values())}/{len(res)} checks passed")
sys.exit(0 if all(v["ok"] for v in res.values()) else 1)
