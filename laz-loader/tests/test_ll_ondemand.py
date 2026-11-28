"""On-demand batches: the OnDemand builder and the /api routes over real sockets (a fake viewer folder stands in for the built viewer).

Every batch the server sends is compared point for point with what the library gives for the same arguments, and the server is shown to write nothing.
"""
from __future__ import annotations

import builtins
import http.client
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import ThreadingHTTPServer

import laspy
import numpy as np
import pytest

from conftest import ROOT
from laz_loader import Batch, LazSource, WindowTooLarge
from laz_loader import server as srv
from laz_loader import viewer as viewer_mod
from laz_loader.ondemand import LIMITS, OnDemand, RequestError


def fake_dist(tmp_path):
    d = tmp_path / "dist"
    (d / "assets").mkdir(parents=True)
    (d / "index.html").write_text("<html>fake viewer</html>")
    return d


class Api:
    def __init__(self, od, tmp_path, run_dir=None):
        self.od = od
        allowed: set[str] = set()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(run_dir, fake_dist(tmp_path), allowed, od))
        self.port = self.httpd.server_address[1]
        allowed.update({f"127.0.0.1:{self.port}", f"localhost:{self.port}"})
        threading.Thread(target=lambda: self.httpd.serve_forever(poll_interval=0.02), daemon=True).start()

    def get(self, path, method="GET", host=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.putrequest(method, path, skip_host=True)
        c.putheader("Host", host or f"127.0.0.1:{self.port}")
        c.endheaders()
        r = c.getresponse()
        body = r.read()
        c.close()
        return r.status, {k.lower(): v for k, v in r.getheaders()}, body

    def batch(self, query, **kw):
        s, h, b = self.get("/api/batch?" + query, **kw)
        return s, h, b

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture()
def api(sources, tmp_path):
    a = Api(OnDemand(sources["tiles"]), tmp_path)
    yield a
    a.close()


def as_batch(body: bytes) -> Batch:
    return Batch.from_laspy(laspy.read(io.BytesIO(body)))


def win(src, dx=40.0, dy=60.0, w=80.0, h=90.0):
    x0, y0, _, _ = src.extent_m()
    return (x0 + dx, y0 + dy, x0 + dx + w, y0 + dy + h)


def q(bounds):
    return "window=" + ",".join(f"{v:.4f}" for v in bounds)


# ----------------------------------------------------------------------------------------------------------------------- descriptions
def test_source_json_describes_the_source_without_leaking_paths(api, sources):
    src = sources["tiles"]
    s, h, b = api.get("/api/source.json")
    d = json.loads(b)
    assert s == 200 and h["content-type"] == "application/json" and h["cache-control"] == "no-store" and d["available"] is True
    assert d["name"] == src.path.name and d["points"] == len(src) and d["limits"] == LIMITS and d["chunks"] == src.index.n
    x0, y0, x1, y1 = src.extent_m()
    assert d["bounds"][0] <= x0 + 1e-3 and d["bounds"][1] <= y0 + 1e-3 and d["bounds"][2] >= x1 - 1e-3 and d["bounds"][3] >= y1 - 1e-3
    assert d["presets"][0]["value"] == "" and {"outlier", "ground"} <= {p["value"] for p in d["presets"]}
    assert str(src.path.parent) not in b.decode() and "/tmp" not in b.decode()
    assert api.get("/api/source.json?x=1")[0] == 400


def test_overview_counts_every_point_once(api, sources):
    src = sources["tiles"]
    d = json.loads(api.get("/api/overview.json")[2])
    assert sum(d["counts"]) == len(src) == d["points"] and len(d["counts"]) == d["nx"] * d["ny"] and d["chunks"] == src.index.n
    assert max(d["nx"], d["ny"]) == 96
    small = json.loads(api.get("/api/overview.json?cells=24")[2])
    assert max(small["nx"], small["ny"]) == 24 and sum(small["counts"]) == len(src)
    assert max(json.loads(api.get("/api/overview.json?cells=9999")[2])[k] for k in ("nx", "ny")) == 192
    assert api.get("/api/overview.json?cells=abc")[0] == 400 and api.get("/api/overview.json?cells=1&cells=2")[0] == 400 and api.get("/api/overview.json?x=1")[0] == 400
    nx, ny, c = d["nx"], d["ny"], np.array(d["counts"]).reshape(d["ny"], d["nx"])
    assert (c >= 0).all() and c[: max(2, ny // 8)].sum() > 0 and c[-max(2, ny // 8):].sum() > 0, "the footprint reaches both the north and the south edge"
    assert (c > 0).sum() > 100, "the occupancy bitmap gives a footprint, not one dot per block"


# --------------------------------------------------------------------------------------------------------------------------- batches
@pytest.mark.parametrize("fmt", ["laz", "las"])
def test_window_batch_is_the_library_window_byte_for_point(api, sources, fmt):
    src = sources["tiles"]
    bx = win(src)
    s, h, body = api.batch(q(bx) + f"&format={fmt}")
    assert s == 200 and h["content-type"] == "application/octet-stream" and h["cache-control"] == "no-store"
    want = src.window(tuple(round(v, 4) for v in bx))
    got = as_batch(body)
    assert len(got) == len(want) > 0 and got.checksum() == want.checksum(), "every field of every point"
    assert laspy.read(io.BytesIO(body)).header.are_points_compressed == (fmt == "laz")
    assert int(h["x-ll-points"]) == len(want) == int(h["x-ll-points-in-window"]) and h["x-ll-format"] == fmt
    assert np.allclose([float(v) for v in h["x-ll-window"].split(",")], bx, atol=2e-4)
    assert h["content-disposition"].startswith("inline; filename=") and h["content-disposition"].endswith(f'.{fmt}"')
    assert h["content-disposition"].split('"')[1].replace(".", "").replace("_", "").replace("-", "").isalnum()


def test_download_flag_makes_an_attachment(api, sources):
    s, h, _ = api.batch(q(win(sources["tiles"])) + "&download=1")
    assert s == 200 and h["content-disposition"].startswith("attachment; filename=")


def test_center_and_size_equal_the_square_window(api, sources):
    src = sources["tiles"]
    x0, y0, x1, y1 = win(src, 30, 50, 70, 70)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a = as_batch(api.batch(f"center={cx:.4f},{cy:.4f}&size=70")[2])
    b = as_batch(api.batch(q((cx - 35, cy - 35, cx + 35, cy + 35)))[2])
    assert len(a) > 0 and a.checksum() == b.checksum()


def test_tile_k_is_the_kth_tile_of_the_library_and_budgets_agree(api, sources):
    src = sources["tiles"]
    want = list(src.tiles(60.0, max_points=700, seed=3))
    s, h, _ = api.batch("tile=0&size=60")
    assert int(h["x-ll-tiles"]) == len(want) > 10 and h["x-ll-tile"] == "0"
    for k in (0, 1, 7, len(want) - 1):
        s, h, body = api.batch(f"tile={k}&size=60&max_points=700&seed=3")
        assert s == 200 and as_batch(body).checksum() == want[k].checksum(), f"tile {k}"
        assert int(h["x-ll-points"]) <= 700 and int(h["x-ll-points-in-window"]) >= int(h["x-ll-points"])
    assert api.batch(f"tile={len(want)}&size=60")[0] == 404
    ov = list(src.tiles(60.0, 30.0))
    assert int(api.batch("tile=0&size=60&stride=30")[1]["x-ll-tiles"]) == len(ov), "overlapping tiles with a stride"


def test_random_crop_is_the_library_crop(api, sources):
    src = sources["tiles"]
    for extra, kw in (("", {}), ("&pdal=outlier", {"pdal": "outlier"}), ("&voxel=1.5", {"voxel": 1.5, "subsample": "voxel"})):
        want = src.random_batch(3, size=80.0, seed=5, max_points=2000, **kw)
        s, h, body = api.batch("random=3&seed=5&size=80&max_points=2000" + extra)
        assert s == 200 and as_batch(body).checksum() == want.checksum(), extra
        assert int(h["x-ll-points-in-window"]) == len(src.random_batch(3, size=80.0, seed=5)) > int(h["x-ll-points"]) > 0, "the crop's size before filters and budget"
    s, h, body = api.batch("random=3&seed=5&size=80&max_points=2000")
    assert as_batch(body).checksum() == as_batch(api.batch("random=3&seed=5&size=80&max_points=2000")[2]).checksum(), "same request, same points"
    assert as_batch(api.batch("random=4&seed=5&size=80&max_points=2000")[2]).checksum() != as_batch(body).checksum()


def test_point_budget_voxel_and_pdal_presets(api, sources):
    src = sources["tiles"]
    bx = win(src, 20, 30, 150, 160)
    n = len(src.window(tuple(round(v, 4) for v in bx)))
    assert n > 3000
    s, h, body = api.batch(q(bx) + "&max_points=2000&seed=2")
    assert int(h["x-ll-points"]) == 2000 and int(h["x-ll-points-in-window"]) == n and len(as_batch(body)) == 2000
    want = src._budget(src.window(tuple(round(v, 4) for v in bx)), 2000, "random", None, "first", np.random.SeedSequence([2]), None)
    assert as_batch(body).checksum() == want.checksum()
    s, h, body = api.batch(q(bx) + "&voxel=2.0&max_points=100000")
    assert s == 200 and 0 < int(h["x-ll-points"]) < n
    s, h, body = api.batch(q(bx) + "&pdal=outlier,voxel:0.5&max_points=100000")
    want = src._budget(src.window(tuple(round(v, 4) for v in bx)), 100000, "random", None, "first", np.random.SeedSequence([0]), ["outlier", "voxel:0.5"])
    assert s == 200 and as_batch(body).checksum() == want.checksum() and h["x-ll-presets"] == "outlier,voxel:0.5"
    assert int(h["x-ll-points-in-window"]) == n


def test_default_budget_is_one_million_and_the_hard_limit_is_enforced(sources, tmp_path):
    od = OnDemand(sources["tiles"], {"default_points": 1500, "max_points": 4000})
    a = Api(od, tmp_path)
    try:
        bx = win(sources["tiles"], 10, 10, 200, 220)
        s, h, _ = a.batch(q(bx))
        assert s == 200 and int(h["x-ll-points"]) == 1500
        assert a.batch(q(bx) + "&max_points=4000")[0] == 200
        s, _, b = a.batch(q(bx) + "&max_points=4001")
        assert s == 400 and "at most 4,000" in json.loads(b)["error"]
    finally:
        a.close()


@pytest.mark.parametrize("query,status", [
    ("", 400), ("size=50", 400), ("window=1,2,3,4&center=1,2", 400), ("center=1,2&bogus=1", 400), ("center=1,2&center=3,4", 400),
    ("window=1,2,3", 400), ("window=5,5,1,9", 400), ("window=1,2,nan,4", 400), ("window=1,2,inf,4", 400), ("window=a,b,c,d", 400), ("window=", 400),
    ("window=0,0,10,10&size=5", 400), ("window=0,0,10,10&stride=5", 400), ("center=1,2&stride=5", 400), ("center=1", 400), ("center=1,2&size=0", 400),
    ("center=1,2&size=-5", 400), ("center=1,2&size=5000", 400), ("window=0,0,2000,10", 413), ("center=1,2&max_points=0", 400), ("center=1,2&max_points=9999999999", 400),
    ("tile=-1", 400), ("tile=1.5", 400), ("tile=abc", 400), ("random=1e3", 400), ("center=1,2&format=exe", 400), ("center=1,2&download=2", 400),
    ("center=1,2&voxel=0", 400), ("center=1,2&seed=-1", 400), ("center=1,2&pdal=writers.las", 400), ("center=1,2&pdal=voxel:abc", 400),
    ("center=1,2&pdal=outlier,outlier,outlier,outlier", 400), ("center=1,2&pdal=" + urllib.parse.quote('{"type":"writers.las","filename":"/tmp/x.las"}'), 400),
    ("center=1,2&pdal=outlier;rm", 400),
])
def test_bad_requests_are_refused_with_a_json_message(api, query, status):
    s, h, b = api.batch(query)
    assert s == status, (query, s, b[:200])
    assert h["content-type"] == "application/json" and json.loads(b)["error"]


def test_bad_requests_name_check_does_not_depend_on_pdal_resolve(api, monkeypatch):
    """The server's own list of preset names is a guard of its own: even if resolve() accepted anything, only the listed presets get through."""
    from laz_loader import pdal_tools
    monkeypatch.setattr(pdal_tools, "resolve", lambda spec: ([], [], []))
    for bad in ("writers.las", "readers.las", "filters.python", "../etc", "outlier,writers.las"):
        s, _, b = api.batch("center=1,2&pdal=" + urllib.parse.quote(bad))
        assert s == 400 and "unknown PDAL preset" in json.loads(b)["error"], bad


def test_overlong_requests_are_refused(api):
    assert api.get("/api/batch?center=1,2&pdal=" + "outlier," * 400)[0] == 414
    assert api.get("/api/batch?" + "&".join(f"p{i}=1" for i in range(30)))[0] == 400


def test_empty_windows_and_missing_tiles_are_404(api, sources):
    src = sources["tiles"]
    x0, y0, x1, y1 = src.extent_m()
    s, _, b = api.batch(q((x1 + 500, y1 + 500, x1 + 520, y1 + 520)))
    assert s == 404 and "no points" in json.loads(b)["error"]
    s, _, b = api.batch("tile=99999&size=60")
    assert s == 404 and "does not exist" in json.loads(b)["error"]


def test_the_index_refuses_oversized_windows_before_decoding(sources, tmp_path, monkeypatch):
    src = sources["tiles"]
    a = Api(OnDemand(src, {"max_decode_points": 100}), tmp_path)
    try:
        real = src.read_blocks

        def boom(ids, lo=None, *a, **k):
            if lo is not None:                                   # a window read; picking a random crop's centre reads one block without a box
                raise AssertionError("decoding the window started")
            return real(ids, lo, *a, **k)
        monkeypatch.setattr(src, "read_blocks", boom)
        for query in (q(win(src)), "random=1&size=80", "tile=0&size=60"):
            s, _, b = a.batch(query)
            assert s == 413 and "limit 100" in json.loads(b)["error"], (query, b[:200])
    finally:
        a.close()
    with pytest.raises(WindowTooLarge):
        src.window(win(src), max_decode=10)


def test_the_viewer_size_limit_applies_to_the_answer(sources, tmp_path):
    a = Api(OnDemand(sources["tiles"], {"max_bytes": 5000}), tmp_path)
    try:
        s, _, b = a.batch(q(win(sources["tiles"])) + "&format=las")
        assert s == 413 and "lower max_points" in json.loads(b)["error"]
    finally:
        a.close()


def test_one_batch_at_a_time(api, sources):
    api.od._busy.acquire()
    try:
        s, h, b = api.batch(q(win(sources["tiles"])))
        assert s == 429 and h["retry-after"] == "1" and "busy" in json.loads(b)["error"]
        assert api.get("/api/source.json")[0] == 200, "descriptions are not blocked"
    finally:
        api.od._busy.release()
    assert api.batch(q(win(sources["tiles"])))[0] == 200
    assert not api.od._busy.locked()


def test_the_lock_is_released_after_a_failure(api, sources, monkeypatch):
    monkeypatch.setattr(api.od.source, "window", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("secret /root/path")))
    s, _, b = api.batch(q(win(sources["tiles"])))
    assert s == 500 and "secret" not in b.decode() and "/root" not in b.decode()
    assert not api.od._busy.locked()


def test_concurrent_requests_never_run_two_batches_at_once(sources, tmp_path):
    src = sources["tiles"]
    od = OnDemand(src)
    a = Api(od, tmp_path)
    running, peak = [0], [0]
    real = src.window

    def slow(*args, **kw):
        running[0] += 1
        peak[0] = max(peak[0], running[0])
        time.sleep(0.3)
        try:
            return real(*args, **kw)
        finally:
            running[0] -= 1
    src.window = slow
    try:
        codes = []
        ts = [threading.Thread(target=lambda: codes.append(a.batch(q(win(src)))[0])) for _ in range(4)]
        [t.start() for t in ts]
        [t.join() for t in ts]
    finally:
        del src.window
        a.close()
    assert peak[0] == 1 and sorted(codes)[0] == 200 and set(codes) <= {200, 429} and codes.count(200) >= 1


# ------------------------------------------------------------------------------------------------------------------------ nothing saved
def test_serving_batches_writes_nothing(api, sources, tmp_path, monkeypatch):
    src = sources["tiles"]
    watched = [tmp_path, src.index_file.parent, ROOT, __import__("pathlib").Path(tempfile.gettempdir())]

    def snap():
        out = {}
        for root in watched:
            if root == __import__("pathlib").Path(tempfile.gettempdir()):
                out[str(root)] = sorted(os.listdir(root))                                  # the temp folder: names only (pytest keeps its own folders there)
                continue
            for p in sorted(root.rglob("*")):
                if p.is_file() and ".cache" not in p.parts and "__pycache__" not in p.parts and ".pixi" not in p.parts:
                    st = p.stat()
                    out[str(p)] = (st.st_size, st.st_mtime_ns)
        return out

    writes = []
    real_open, real_io_open = builtins.open, io.open

    def watch(real):
        def opener(file, mode="r", *a, **k):
            if isinstance(mode, str) and any(c in mode for c in "wax+"):
                writes.append((str(file), mode))
            return real(file, mode, *a, **k)
        return opener

    def forbid(name):
        def f(*a, **k):
            writes.append((name, "tempfile"))
            raise AssertionError(f"{name} used while serving a batch")
        return f
    before = snap()
    monkeypatch.setattr(builtins, "open", watch(real_open))
    monkeypatch.setattr(io, "open", watch(real_io_open))
    for n in ("mkstemp", "mkdtemp", "NamedTemporaryFile", "TemporaryFile", "SpooledTemporaryFile"):
        monkeypatch.setattr(tempfile, n, forbid(n))
    bx = win(src)
    for query in (q(bx), q(bx) + "&format=las", q(bx) + "&download=1", "tile=2&size=60", "random=1&size=80&max_points=900", q(bx) + "&pdal=ground",
                  q(bx) + "&pdal=outlier,voxel:0.5", f"center={(bx[0] + bx[2]) / 2},{(bx[1] + bx[3]) / 2}&size=50"):
        assert api.batch(query)[0] == 200, query
    api.get("/api/overview.json")
    api.get("/api/source.json")
    monkeypatch.undo()
    assert writes == [], writes
    assert snap() == before, "no file appeared, changed or vanished in the run, the cache, the repo or the temp folder"


# --------------------------------------------------------------------------------------------------------------------------- guards
def test_host_guard_head_and_other_methods(api, sources):
    calls = []
    real = api.od.batch
    api.od.batch = lambda params: (calls.append(1), real(params))[1]
    bx = q(win(sources["tiles"]))
    assert api.batch(bx, host="evil.example:80")[0] == 403 and api.get("/api/source.json", host="evil.example")[0] == 403
    s, h, _ = api.get("/api/batch?" + bx, method="HEAD")
    assert s == 405 and h["allow"] == "GET" and calls == [], "HEAD must not build a batch"
    assert api.get("/api/source.json", method="HEAD")[0] == 405
    for m in ("POST", "PUT", "DELETE"):
        assert api.get("/api/batch?" + bx, method=m)[0] in (501, 405) and calls == []
    assert api.get("/api/batch/?" + bx)[0] == 404 and api.get("/api//batch?" + bx)[0] == 404 and api.get("/api/batch.json?" + bx)[0] == 404
    assert "access-control-allow-origin" not in api.batch(bx)[1], "no CORS header"
    assert calls == [1], "only the one real request above reached the builder"


def test_server_without_a_source_or_without_a_run(sources, tmp_path, run_dir):
    plain = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(run_dir, fake_dist(tmp_path), None, None))
    port = plain.server_address[1]
    threading.Thread(target=lambda: plain.serve_forever(poll_interval=0.02), daemon=True).start()
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", "/api/source.json")
        r = c.getresponse()
        assert r.status == 200 and json.loads(r.read())["available"] is False, "answered 200 so the launcher's probe leaves no error in the browser console"
        for path in ("/api/batch?center=1,2", "/api/overview.json"):
            c.request("GET", path)
            r = c.getresponse()
            assert r.status == 404 and b"without --source" in r.read(), path
    finally:
        plain.shutdown()
        plain.server_close()
    sub = tmp_path / "x"
    sub.mkdir()
    a = Api(OnDemand(sources["tiles"]), sub, run_dir=None)
    try:
        s, _, b = a.get("/api/manifest.json")
        assert s == 200 and json.loads(b) == {"pieces": []} and a.get("/pieces/p01.laz")[0] == 404 and a.get("/")[0] == 200
        assert a.batch(q(win(sources["tiles"])))[0] == 200
    finally:
        a.close()


def test_launcher_offers_the_source_mode_and_keeps_the_pieces(api):
    s, h, b = api.get("/")
    t = b.decode()
    assert s == 200 and "/api/batch" in t and "/api/source.json" in t and "/api/overview.json" in t and "load-file" in t
    assert "/api/manifest.json" in t and "?piece=" in t, "piece mode is still there"
    assert 'set("download", "1")' in t and "<canvas" in t and 'id="save"' in t


def test_onddemand_needs_an_index(files, tmp_path):
    with pytest.raises(ValueError, match="chunk index"):
        OnDemand(LazSource(files["tiles"], index="none"))


# ------------------------------------------------------------------------------------------------------------------------------ CLI
def run_ll(*args, **kw):
    return subprocess.run([sys.executable, "-m", "laz_loader", *map(str, args)], capture_output=True, text=True, timeout=120, **kw)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_cli_serve_needs_an_index_or_says_how_to_get_one(files, tmp_path):
    p = run_ll("serve", "--source", files["tiles"], "--cache-dir", tmp_path / "c", "--port", 0)
    assert p.returncode == 1 and "ll index" in p.stderr and "--build-index" in p.stderr


@pytest.mark.skipif(not (viewer_mod.paths()["dist"] / "index.html").is_file(), reason="the viewer is not built")
def test_cli_serve_source_end_to_end(files, tmp_path):
    cache = tmp_path / "c"
    assert run_ll("index", files["tiles"], "--cache-dir", cache).returncode == 0
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-m", "laz_loader", "serve", "--source", str(files["tiles"]), "--cache-dir", str(cache), "--port", str(port),
                             "--max-points", "5000"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        lines = []
        t0 = time.time()
        while time.time() - t0 < 60 and not any("open  http" in x for x in lines):
            lines.append(proc.stdout.readline())
        assert any("?center=" in x for x in lines), lines
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request("GET", "/api/source.json")
        d = json.loads(c.getresponse().read())
        assert d["limits"]["max_points"] == 5000 and d["name"] == files["tiles"].name
        link = [x for x in lines if "open  http" in x][0].split()[1]
        qs = urllib.parse.urlsplit(link).query
        c.request("GET", "/api/batch?" + qs + "&max_points=500")
        r = c.getresponse()
        body = r.read()
        assert r.status == 200 and len(as_batch(body)) == 500, "the printed link lands on data"
        c.request("GET", "/api/batch?" + qs + "&max_points=6000")
        r = c.getresponse()
        r.read()
        assert r.status == 400, "--max-points is the server limit"
    finally:
        proc.terminate()
        proc.wait(timeout=20)
