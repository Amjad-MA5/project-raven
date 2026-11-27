"""HTTP behaviour of viz.ingest.server against a real store."""
import http.client
import threading
from http.server import ThreadingHTTPServer

import pytest

from viz.ingest import server

DATASET = "tight-header"


@pytest.fixture(scope="module")
def srv(ingested, store):
    allowed = set()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(store, allowed_hosts=allowed))
    port = httpd.server_address[1]
    allowed.update({f"127.0.0.1:{port}", f"localhost:{port}"})
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield port
    httpd.shutdown()
    httpd.server_close()


def get(port, path, method="GET", headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    c.request(method, path, headers=headers or {})      # http.client sends the path exactly as given (no '..' normalisation)
    r = c.getresponse()
    body = r.read()
    out = (r.status, dict((k.lower(), v) for k, v in r.getheaders()), body)
    c.close()
    return out


def test_page_catalog_and_libs(srv, ingested):
    s, h, body = get(srv, "/")
    assert s == 200 and b"Pointcloud viewer" in body and "text/html" in h["content-type"]
    s, h, body = get(srv, "/data/catalog.json")
    assert s == 200 and h["cache-control"] == "no-store" and DATASET.encode() in body
    assert get(srv, "/libs/potree/potree.js")[0] == 200
    assert get(srv, f"/data/datasets/{DATASET}/metadata.json")[0] == 200
    assert get(srv, f"/data/datasets/{DATASET}/hierarchy.bin")[0] == 200
    assert "access-control-allow-origin" not in get(srv, "/data/catalog.json")[1]      # no CORS unless asked


def test_range_requests(srv):
    path = f"/data/datasets/{DATASET}/octree.bin"
    size = 37 * 100_000
    s, h, body = get(srv, path, headers={"Range": "bytes=0-1023"})
    assert s == 206 and h["content-range"] == f"bytes 0-1023/{size}" and len(body) == 1024
    s, h, body = get(srv, path, headers={"Range": "bytes=-100"})
    assert s == 206 and len(body) == 100 and h["content-range"] == f"bytes {size - 100}-{size - 1}/{size}"
    s, h, body = get(srv, path, headers={"Range": f"bytes={size - 10}-"})
    assert s == 206 and len(body) == 10
    full = get(srv, path)
    assert full[0] == 200 and len(full[2]) == size
    assert get(srv, path, headers={"Range": f"bytes={size + 5}-{size + 9}"})[0] == 416
    assert body == full[2][-10:]                                         # the slice really is those bytes
    s, h, body = get(srv, path, method="HEAD", headers={"Range": "bytes=0-9"})
    assert s == 206 and body == b""


@pytest.mark.parametrize("path", [
    "/data/../catalog.lock", "/data/datasets/../../catalog.lock", "/%2e%2e/%2e%2e/etc/passwd", "/libs/../catalog.json",
    "/data/%2e%2e/tools/x", "/..%2f..%2fetc/passwd", "/data/catalog.lock", "/data/tools/PotreeConverter-2.1.2/PotreeConverter",
    "/data/jobs/x.log", f"/data/datasets/{DATASET}/source.json", f"/data/datasets/{DATASET}/log.txt", f"/data/datasets/{DATASET}",
    "/data/datasets/", "/data/", "/libs/", "/libs", "/data", "/nonexistent", "/index.html/../../etc/passwd", "/\\..\\etc\\passwd",
])
def test_traversal_and_private_files_are_not_served(srv, path):
    assert get(srv, path)[0] in (404, 400)


def test_host_header_guard(srv):
    assert get(srv, "/data/catalog.json", headers={"Host": "evil.example"})[0] == 403
    assert get(srv, "/data/catalog.json", headers={"Host": f"localhost:{srv}"})[0] == 200


def test_cors_only_when_asked(store, ingested):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(store, cors=True))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        assert get(port, "/data/catalog.json")[1]["access-control-allow-origin"] == "*"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_loopback_guard():
    assert server.is_loopback("127.0.0.1") and server.is_loopback("localhost") and server.is_loopback("::1")
    assert not server.is_loopback("0.0.0.0") and not server.is_loopback("192.168.1.5")
