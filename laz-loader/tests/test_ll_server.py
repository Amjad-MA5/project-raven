"""Server: routes, range requests, and every guard, tested over real sockets against a fake viewer folder (the built viewer is not needed)."""
from __future__ import annotations

import hashlib
import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from laz_loader import server as srv


@pytest.fixture()
def site(tmp_path, run_dir):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>fake viewer</html>")
    (dist / "assets" / "app.js").write_text("console.log(1)")
    (tmp_path / "outside.txt").write_text("outside the viewer folder")
    allowed: set[str] = set()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(run_dir, dist, allowed))
    port = httpd.server_address[1]
    allowed.update({f"127.0.0.1:{port}", f"localhost:{port}"})
    t = threading.Thread(target=lambda: httpd.serve_forever(poll_interval=0.02), daemon=True)
    t.start()

    def get(path, method="GET", headers=None, host=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        h = dict(headers or {})
        c.putrequest(method, path, skip_host=True)                                       # the path goes out exactly as written (no normalising)
        c.putheader("Host", host or f"127.0.0.1:{port}")
        for k, v in h.items():
            c.putheader(k, v)
        c.endheaders()
        r = c.getresponse()
        body = r.read()
        c.close()
        return r.status, {k.lower(): v for k, v in r.getheaders()}, body

    yield get, run_dir, tmp_path
    httpd.shutdown()
    httpd.server_close()


def test_launcher_viewer_and_manifest(site):
    get, run, _ = site
    s, h, b = get("/")
    assert s == 200 and h["content-type"].startswith("text/html") and b"load-file" in b and h["cache-control"] == "no-store"
    assert get("/index.html")[0] == 200 and get("/?piece=p01")[0] == 200
    s, _, b = get("/viewer.html")
    assert s == 200 and b == b"<html>fake viewer</html>"
    assert get("/assets/app.js")[2] == b"console.log(1)"
    s, h, b = get("/api/manifest.json")
    assert s == 200 and json.loads(b) == json.loads((run / "manifest.json").read_text()) and h["cache-control"] == "no-store"


def test_pieces_are_served_byte_exact_with_range_support(site):
    get, run, _ = site
    man = json.loads((run / "manifest.json").read_text())
    for e in man["pieces"]:
        s, h, b = get(f"/pieces/{e['id']}.laz")
        assert s == 200 and len(b) == e["bytes"] and hashlib.sha256(b).hexdigest() == e["sha256"] and h["accept-ranges"] == "bytes"
    full = (run / "pieces" / "p01.laz").read_bytes()
    s, h, b = get("/pieces/p01.laz", headers={"Range": "bytes=10-99"})
    assert (s, b, h["content-range"]) == (206, full[10:100], f"bytes 10-99/{len(full)}")
    s, h, b = get("/pieces/p01.laz", headers={"Range": "bytes=-50"})
    assert s == 206 and b == full[-50:]
    s, h, b = get("/pieces/p01.laz", headers={"Range": f"bytes={len(full) - 5}-"})
    assert s == 206 and b == full[-5:]
    s, h, b = get("/pieces/p01.laz", headers={"Range": f"bytes={len(full) + 10}-"})
    assert s == 416 and h["content-range"] == f"bytes */{len(full)}"
    assert get("/pieces/p01.laz", method="HEAD")[0] == 200


@pytest.mark.parametrize("path", [
    "/pieces/p99.laz", "/pieces/", "/pieces", "/api/", "/api/plan.json", "/plan.json", "/verify.json", "/logs/", "/manifest.json",
    "/pieces/../manifest.json", "/pieces/%2e%2e/plan.json", "/pieces/..%2fplan.json", "/pieces/p01.laz/../p02.laz",
    "/assets/../../outside.txt", "/assets/%2e%2e/%2e%2e/outside.txt", "/%2e%2e/outside.txt", "/assets/..%5coutside.txt", "/assets/%00",
    "/..//..//etc/passwd", "/assets/", "/assets", "//etc/passwd",
])
def test_nothing_outside_the_whitelist_is_served(site, path):
    get, _, _ = site
    status, _, body = get(path)
    assert status in (301, 400, 404), (path, status)
    assert b"outside the viewer folder" not in body and b"root:" not in body


def test_dot_segments_are_refused_even_when_they_stay_inside_the_viewer_folder(site):
    get, _, _ = site
    assert get("/assets/app.js")[0] == 200
    for path in ("/assets/../assets/app.js", "/assets/./app.js", "/./assets/app.js", "/assets/%2e%2e/assets/app.js"):
        assert get(path)[0] == 404, path


def test_a_symlink_inside_the_viewer_folder_cannot_lead_outside_it(site):
    get, _, tmp = site
    (tmp / "dist" / "link.txt").symlink_to(tmp / "outside.txt")
    status, _, body = get("/link.txt")
    assert status == 404 and b"outside the viewer folder" not in body


def test_files_in_the_pieces_folder_but_not_in_the_manifest_are_not_served(site):
    get, run, _ = site
    (run / "pieces" / "secret.laz").write_bytes(b"x")
    (run / "pieces" / "p01.laz.part").write_bytes(b"x")
    assert get("/pieces/secret.laz")[0] == 404 and get("/pieces/p01.laz.part")[0] == 404


def test_new_pieces_appear_without_restarting(site):
    get, run, _ = site
    man = json.loads((run / "manifest.json").read_text())
    last = man["pieces"].pop()
    (run / "manifest.json").write_text(json.dumps(man))
    assert get(f"/pieces/{last['id']}.laz")[0] == 404
    man["pieces"].append(last)
    (run / "manifest.json").write_text(json.dumps(man))
    assert get(f"/pieces/{last['id']}.laz")[0] == 200


def test_foreign_host_header_is_refused_and_no_cors_headers_are_sent(site):
    get, _, _ = site
    for host in ("evil.example", "127.0.0.1", "localhost:1", "127.0.0.1.evil.example"):
        assert get("/api/manifest.json", host=host)[0] == 403, host
        assert get("/pieces/p01.laz", host=host)[0] == 403, host
    s, h, _ = get("/api/manifest.json", headers={"Origin": "http://evil.example"})
    assert s == 200 and not any(k.startswith("access-control") for k in h)
    assert h["x-content-type-options"] == "nosniff"


def test_only_get_and_head(site):
    get, _, _ = site
    for m in ("POST", "PUT", "DELETE"):
        assert get("/api/manifest.json", method=m)[0] in (501, 405)


def test_loopback_helper_and_refusal_to_bind_wide(tmp_path, monkeypatch):
    assert srv.is_loopback("127.0.0.1") and srv.is_loopback("::1") and srv.is_loopback("localhost")
    assert not srv.is_loopback("0.0.0.0") and not srv.is_loopback("192.168.1.5") and not srv.is_loopback("example.com")
    (tmp_path / "index.html").write_text("x")

    def must_not_be_reached(*_a, **_k):                                                  # if the guard regresses the test fails here instead of serving forever
        raise AssertionError("the server tried to bind a non-loopback address")
    monkeypatch.setattr(srv, "ThreadingHTTPServer", must_not_be_reached)
    for bind in ("0.0.0.0", "192.168.1.5", "::"):
        with pytest.raises(SystemExit, match="refusing"):
            srv.serve(tmp_path, tmp_path, port=0, bind=bind)


def test_serve_needs_a_built_viewer(tmp_path):
    with pytest.raises(SystemExit, match="not built"):
        srv.serve(tmp_path, tmp_path / "empty-dist", port=0)
