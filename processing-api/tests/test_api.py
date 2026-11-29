"""The service without a GPU: fingerprints, the request contract, jobs and the HTTP API (demo pipeline)."""
from __future__ import annotations

import http.client
import json
import threading
import time
from pathlib import Path

import pytest

from raven_api.catalog import Catalog, Raster, _date
from raven_api.contract import ApiError, Row, measurement_set, parse_job_request
from raven_api.fingerprint import fingerprint, fingerprint_bytes, is_fingerprint, ranges
from raven_api.jobs import JobManager
from raven_api.pipelines.axis import Axis
from raven_api.pipelines.demo import DemoPipeline
from raven_api.server import Service, make_server

# Shared with frontend/src/lib/processing/fingerprint.test.ts: change both together.
VECTOR_BIG = "v1:9437191:648613ac4b8e77433f1a539ab69a8b9d2a0338e64819f0444ae2e5fc2edc249d"
VECTOR_MID = "v1:3145733:b01669d77761c4dfdfc8fb927821087bcf5c9ef1f917c4f1f8504e529f19edab"
VECTOR_SMALL = "v1:5:092cda390b47416151199357c71b71d07dbc1fc70a57399d2c91fe246691112c"
ORIGIN = "http://localhost:5173"


def test_fingerprint_matches_the_shared_vectors(tmp_path):
    for name, size, expected in (("big.tif", (9 << 20) + 7, VECTOR_BIG), ("mid.tif", (3 << 20) + 5, VECTOR_MID)):
        (tmp_path / name).write_bytes(bytes(i % 251 for i in range(size)))
        assert fingerprint(tmp_path / name) == expected
    (tmp_path / "small.tif").write_bytes(b"raven")
    assert fingerprint(tmp_path / "small.tif") == VECTOR_SMALL
    assert is_fingerprint(VECTOR_BIG) and not is_fingerprint("v1:5:xyz") and not is_fingerprint(None)


def test_fingerprint_sees_the_middle_of_a_file():
    """Two rasters with the same header and edges, differing inside: whole below 4 MiB, a sample above."""
    small = bytearray(3 << 20)
    other = bytearray(small)
    other[len(other) // 2] = 1
    assert fingerprint_bytes(bytes(small)) != fingerprint_bytes(bytes(other))
    big = bytearray(40 << 20)
    other = bytearray(big)
    offset, _ = ranges(len(big))[8]
    other[offset + 10] = 1
    assert fingerprint_bytes(bytes(big)) != fingerprint_bytes(bytes(other))


def test_dates_from_k158_and_iso_names():
    assert _date("24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff", "") == "2026-11-05"
    assert _date("K158_2026-01-15_DOM.tif", "") == "2026-01-15"
    assert _date("ortho.tif", "2026:11:06 08:12:00") == "2026-11-06"
    assert _date("ortho.tif", "") == ""


class FakeCatalog:
    def __init__(self, rasters):
        self.rasters = rasters
        self.errors = []

    def list(self):
        return list(self.rasters)

    def matches(self, fp):
        return [r for r in self.rasters if r.fingerprint == fp]

    def api(self):
        return [{**r.api(), "ambiguous": False} for r in self.rasters]

    def refresh(self):
        return self.list()


@pytest.fixture
def rasters(tmp_path):
    out = {}
    for name in ("prev_ortho.tif", "cur_ortho.tif", "cur_dom.tif"):
        path = tmp_path / name
        path.write_bytes(name.encode() * 100)
        out[name] = Raster(path, f"data/{name}", fingerprint(path), {"kind": "orthophoto"})
    return out


def request_body(rasters, **over):
    ref = lambda r: {"fingerprint": r.fingerprint, "file_name": r.path.name, "size_bytes": r.path.stat().st_size}
    body = {
        "flights": {
            "previous": {"date": "2026-01-15", "orthophoto": ref(rasters["prev_ortho.tif"])},
            "current": {"date": "2026-11-05", "orthophoto": ref(rasters["cur_ortho.tif"]),
                        "elevation": ref(rasters["cur_dom.tif"])},
        },
        "contract": {"project": {"name": "K158", "number": "24-0698"},
                     "items": [{"oz": "03.0020", "short_text": "Schacht", "unit": "Stk", "qty": 40, "atv": "DIN 18306"}]},
    }
    body.update(over)
    return body


def test_request_contract(rasters):
    req = parse_job_request(request_body(rasters))
    assert req.current.elevation.file_name == "cur_dom.tif" and req.previous.elevation is None
    assert req.item("03.0020").atv == "DIN 18306"
    for bad in ({"flights": {}}, request_body(rasters, contract="x"),
                {"flights": {"previous": {"orthophoto": {"fingerprint": "nope"}}, "current": {}}}):
        with pytest.raises(ApiError) as e:
            parse_job_request(bad)
        assert e.value.status == 400
    swapped = request_body(rasters)
    swapped["flights"]["previous"]["date"] = "2026-12-01"
    with pytest.raises(ApiError, match="older"):
        parse_job_request(swapped)


def test_measurement_set_is_ravens_input_format(rasters):
    req = parse_job_request(request_body(rasters))
    out = measurement_set(req, [Row(oz="03.0020", unit="Stk", station_from=0, station_to=200, qty_cumulative=12,
                                    qty_previous=10, method="detection")], quality={"coverage_pct": 97.6})
    assert out["flights"] == {"previous": "2026-01-15", "current": "2026-11-05"}
    row = out["measurements"][0]
    assert row == {"id": "m-0001", "oz": "03.0020", "unit": "Stk", "station_from": 0.0, "station_to": 200.0, "side": "B",
                   "qty_cumulative": 12.0, "qty_previous": 10.0, "qty_period": 2.0, "method": "detection",
                   "atv": "DIN 18306", "evidence_ref": "", "status": "ok", "note": ""}
    with pytest.raises(ValueError):
        measurement_set(req, [Row(oz="x", unit="Stück", station_from=0, station_to=1, qty_cumulative=1)])


def wait(manager, job_id, states=("done", "failed", "cancelled"), timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        status = manager.get(job_id).status()
        if status["state"] in states:
            return status
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} still {status['state']}")


def test_demo_job_runs_every_stage_and_keeps_its_result(rasters, tmp_path):
    manager = JobManager(DemoPipeline(seconds=0.1), FakeCatalog(rasters.values()), tmp_path / "jobs")
    job = manager.submit(request_body(rasters))
    status = wait(manager, job.id)
    assert status["state"] == "done" and status["overall"] == 1
    assert all(s["state"] == "done" for s in status["stages"].values())
    result = manager.result(job.id)
    assert result["flights"] == {"previous": "2026-01-15", "current": "2026-11-05"}
    assert result["processing"] == {"pipeline": "demo", "simulated": True}
    assert len(result["measurements"]) > 10
    manager.shutdown()
    # A restarted service still has the finished job and its result.
    again = JobManager(DemoPipeline(seconds=0.1), FakeCatalog(rasters.values()), tmp_path / "jobs")
    assert again.get(job.id).state == "done" and again.result(job.id) == result
    again.shutdown()


def test_unknown_rasters_and_cancel(rasters, tmp_path):
    manager = JobManager(DemoPipeline(seconds=5), FakeCatalog([rasters["cur_ortho.tif"]]), tmp_path / "jobs")
    with pytest.raises(ApiError) as e:
        manager.submit(request_body(rasters))
    assert e.value.status == 422 and {m["file_name"] for m in e.value.details} == {"prev_ortho.tif", "cur_dom.tif"}
    copy = Raster(rasters["prev_ortho.tif"].path, "copy/prev_ortho.tif", rasters["prev_ortho.tif"].fingerprint, {})
    manager.catalog = FakeCatalog([*rasters.values(), copy])
    with pytest.raises(ApiError) as e:
        manager.submit(request_body(rasters))
    assert e.value.status == 409 and e.value.details[0]["locations"] == ["data/prev_ortho.tif", "copy/prev_ortho.tif"]
    manager.catalog = FakeCatalog(rasters.values())
    job = manager.submit(request_body(rasters))
    wait(manager, job.id, states=("running",))
    manager.cancel(job.id)
    assert wait(manager, job.id)["state"] == "cancelled"
    with pytest.raises(ApiError) as e:
        manager.result(job.id)
    assert e.value.status == 409
    manager.shutdown()


@pytest.fixture
def server(rasters, tmp_path):
    def start(token=""):
        manager = JobManager(DemoPipeline(seconds=0.2), FakeCatalog(rasters.values()), tmp_path / "jobs")
        httpd = make_server(Service(manager, manager.catalog, token=token), "127.0.0.1", 0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        started.append((httpd, manager))
        return httpd.server_address[1]
    started = []
    yield start
    for httpd, manager in started:
        httpd.shutdown()
        httpd.server_close()
        manager.shutdown()


def call(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    data = json.dumps(body).encode() if body is not None else None
    conn.request(method, path, body=data, headers={"Host": f"localhost:{port}", **({"Content-Type": "application/json"} if data else {}),
                                                    **(headers or {})})
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp.status, dict(resp.getheaders()), (json.loads(raw) if raw else None)


def test_http_api_end_to_end(server, rasters):
    port = server()
    status, headers, health = call(port, "GET", "/api/v1/health", headers={"Origin": ORIGIN})
    assert status == 200 and health["pipeline"]["id"] == "demo" and health["pipeline"]["simulated"]
    assert health["rasters"] == 3 and health["api_version"] == 1
    assert headers["Access-Control-Allow-Origin"] == ORIGIN

    status, _, listing = call(port, "GET", "/api/v1/rasters")
    assert status == 200 and {r["file_name"] for r in listing["rasters"]} == set(rasters)
    assert all("path" not in r and not r["location"].startswith("/") for r in listing["rasters"])

    status, headers, job = call(port, "POST", "/api/v1/jobs", request_body(rasters), {"Origin": ORIGIN})
    assert status == 202 and headers["Location"] == f"/api/v1/jobs/{job['id']}"
    end = time.monotonic() + 10
    while job["state"] not in ("done", "failed") and time.monotonic() < end:
        time.sleep(0.05)
        _, _, job = call(port, "GET", f"/api/v1/jobs/{job['id']}")
    assert job["state"] == "done", job
    status, _, result = call(port, "GET", f"/api/v1/jobs/{job['id']}/result")
    assert status == 200 and result["measurements"]
    _, _, jobs = call(port, "GET", "/api/v1/jobs")
    assert jobs["jobs"][0]["id"] == job["id"]


def test_http_api_refusals(server, rasters):
    port = server()
    assert call(port, "GET", "/api/v1/health", headers={"Host": "evil.example"})[0] == 403
    status, headers, _ = call(port, "OPTIONS", "/api/v1/jobs", headers={
        "Origin": ORIGIN, "Access-Control-Request-Method": "POST", "Access-Control-Request-Private-Network": "true"})
    assert status == 204 and headers["Access-Control-Allow-Private-Network"] == "true"
    assert call(port, "OPTIONS", "/api/v1/jobs", headers={"Origin": "https://evil.example"})[0] == 403
    status, headers, _ = call(port, "GET", "/api/v1/health", headers={"Origin": "https://evil.example"})
    assert "Access-Control-Allow-Origin" not in headers
    assert call(port, "POST", "/api/v1/jobs", {"flights": {}})[2]["error"]["code"] == "bad_request"
    missing = request_body(rasters)
    missing["flights"]["current"]["orthophoto"]["fingerprint"] = "v1:1:" + "0" * 64
    status, _, body = call(port, "POST", "/api/v1/jobs", missing)
    assert status == 422 and body["error"]["code"] == "raster_not_found"
    assert call(port, "GET", "/api/v1/jobs/j20260101-000000-abcd")[0] == 404
    assert call(port, "GET", "/api/v1/nothing")[0] == 404


def test_token(server):
    port = server(token="s3cret")
    assert call(port, "GET", "/api/v1/health")[0] == 401
    assert call(port, "GET", "/api/v1/health", headers={"Authorization": "Bearer wrong"})[0] == 401
    status, _, health = call(port, "GET", "/api/v1/health", headers={"Authorization": "Bearer s3cret"})
    assert status == 200 and health["auth_required"]


def test_axis_stations_and_sections():
    axis = Axis([(0, 0), (300, 0), (300, 400)])
    assert axis.length == 700
    stations, offsets = axis.locate([10, 150, 310, 290], [5, -3, 100, 399])
    assert stations.tolist() == pytest.approx([10, 150, 400, 699])
    assert offsets.tolist() == pytest.approx([5, 3, 10, 10])
    assert axis.sections(200) == [(0, 200), (200, 400), (400, 600), (600, 700)]


def test_catalog_describes_geotiffs(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    import numpy as np
    from rasterio.transform import from_origin

    (tmp_path / "bunte" / "roadgraph").mkdir(parents=True)
    profile = dict(driver="GTiff", width=40, height=30, crs="EPSG:25832", transform=from_origin(390000, 5884000, 0.025, 0.025))
    with rasterio.open(tmp_path / "bunte" / "K158_261105_ortho.tif", "w", count=4, dtype="uint8", compress="deflate", **profile) as dst:
        dst.write(np.zeros((4, 30, 40), "uint8"))
    with rasterio.open(tmp_path / "bunte" / "dom_2026-01-15.tif", "w", count=1, dtype="float32", **profile) as dst:
        dst.write(np.zeros((1, 30, 40), "float32"))
    with rasterio.open(tmp_path / "bunte" / "roadgraph" / "road_mask.tif", "w", count=1, dtype="uint8", **profile) as dst:
        dst.write(np.zeros((1, 30, 40), "uint8"))
    catalog = Catalog([tmp_path / "bunte"])
    found = {r.path.name: r.api() for r in catalog.refresh()}
    assert set(found) == {"K158_261105_ortho.tif", "dom_2026-01-15.tif"}
    ortho, dom = found["K158_261105_ortho.tif"], found["dom_2026-01-15.tif"]
    assert ortho["kind"] == "orthophoto" and ortho["bands"] == 4 and ortho["compression"] == "Deflate"
    assert ortho["date"] == "2026-11-05" and ortho["epsg"] == 25832 and ortho["crs_name"] == "ETRS89 / UTM zone 32N"
    assert ortho["pixel_size_m"] == pytest.approx(0.025) and ortho["location"] == "bunte/K158_261105_ortho.tif"
    assert dom["kind"] == "elevation" and dom["sample_format"] == "float" and dom["date"] == "2026-01-15"
    assert catalog.find(ortho["fingerprint"]).path.name == "K158_261105_ortho.tif"


def test_gpu_pipeline_reports_what_keeps_it_from_running(tmp_path):
    from raven_api.pipelines.k158 import K158Pipeline

    assert "nothing to measure" in K158Pipeline().problems()[0]
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"axis": "missing/axis.geojson", "detect": [
        {"oz": "05.0010", "weights": "missing/arrows.pt", "roi": {"previous": "missing/a.tif", "current": "missing/b.tif"}}]}))
    problems = K158Pipeline(config).problems()
    assert problems == ["axis not found: missing/axis.geojson", "05.0010: weights not found: missing/arrows.pt",
                        "05.0010: road map not found: missing/a.tif", "05.0010: road map not found: missing/b.tif"]


def test_catalog_measures_web_mercator_pixels_on_the_ground(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    import math

    import numpy as np
    from rasterio.transform import from_origin

    with rasterio.open(tmp_path / "web.tif", "w", driver="GTiff", width=10, height=10, count=3, dtype="uint8",
                       crs="EPSG:3857", transform=from_origin(834000, 6800000, 0.05, 0.05)) as dst:
        dst.write(np.zeros((3, 10, 10), "uint8"))
    [raster] = Catalog([tmp_path]).refresh()
    latitude = math.atan(math.sinh((6800000 - 0.25) / 6_378_137))
    assert raster.api()["pixel_size_m"] == pytest.approx(0.05 * math.cos(latitude), abs=1e-6)
