"""The k158 pipeline with ``"source": "dashboard"``: boxes from a stand-in dashboard over HTTP, no model, no roadmarks."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from raven_api.catalog import Raster  # noqa: E402
from raven_api.fingerprint import fingerprint  # noqa: E402
from raven_api.jobs import JobManager  # noqa: E402
from raven_api.pipelines.demo import DemoPipeline  # noqa: E402
from raven_api.pipelines.k158 import K158Pipeline  # noqa: E402
from raven_api.server import Service, make_server  # noqa: E402

from test_api import FakeCatalog, call  # noqa: E402

LEFT, TOP = 390000.0, 5884020.0


def box(e, n, score=0.9, cls="Arrows", side=1.0):
    return {"cls": cls, "score": score, "left": e - side / 2, "bottom": n - side / 2, "right": e + side / 2,
            "top": n + side / 2}


# along the axis y = TOP - 10 from LEFT to LEFT + 100, sections of 40 m
CURRENT = [box(LEFT + 5, TOP - 10), box(LEFT + 25, TOP - 10), box(LEFT + 45, TOP - 10),
           box(LEFT + 85, TOP - 10), box(LEFT + 50, TOP - 10, score=0.3),      # below the configured conf
           box(LEFT + 60, TOP - 10, cls="Other"),                                # not a counted class
           box(LEFT + 30, TOP - 60)]                                             # 50 m off the axis
PREVIOUS = [box(LEFT + 6, TOP - 10), box(LEFT + 26, TOP - 10)]


class StubDashboard:
    """Answers /api/info and /api/marks/export like raven_dashboard; ``scanning`` polls report progress first."""

    def __init__(self, surveys, scanning=0, marks=True, live=False, waiting=False):
        self.surveys, self.scanning, self.marks, self.calls = surveys, scanning, marks, 0
        self.live, self.waiting = live, waiting
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                url = urlsplit(self.path)
                if url.path == "/api/info":
                    body = {"width": 1, "marks": {"surveys": {k: v["file_name"] for k, v in stub.surveys.items()}}
                            if stub.marks else None}
                elif url.path == "/api/marks/export" and stub.marks:
                    date = parse_qs(url.query).get("date", ["latest"])[0]
                    if date not in stub.surveys:
                        return self._send(404, {"error": "no survey"})
                    stub.calls += 1
                    s = stub.surveys[date]
                    busy = stub.scanning > 0
                    stub.scanning -= busy
                    body = {**s, "state": "scanning" if busy else "done", "tiles_done": 40 if busy else 100,
                            "tiles_total": 100, "crs": "EPSG:25832", "road_map": "pavement.tif", "scale": 2.0,
                            "classes": ["Arrows", "Other"], "boxes": [] if busy else s["boxes"], "live": False}
                    if stub.live:
                        body.update(live=True, road_map="live: sam3, 12 chips, 1.20 ha of road")
                    if stub.waiting:
                        body.update(state="waiting", message="waiting for the road segmentation", boxes=[],
                                    tiles_done=0, tiles_total=0)
                else:
                    return self._send(404, {"error": "not found"})
                self._send(200, body)

            def _send(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def ortho(path, grey):
    with rasterio.open(path, "w", driver="GTiff", width=64, height=64, count=3, dtype="uint8", crs="EPSG:25832",
                       transform=from_origin(LEFT, TOP, 0.05, 0.05)) as dst:
        dst.write(np.full((3, 64, 64), grey, "uint8"))
    return path


@pytest.fixture
def site(tmp_path):
    rasters = {n: Raster(ortho(tmp_path / n, g), n, fingerprint(tmp_path / n), {})
               for n, g in (("prev.tif", 60), ("cur.tif", 90))}
    (tmp_path / "axis.geojson").write_text(json.dumps(
        {"type": "LineString", "coordinates": [[LEFT, TOP - 10], [LEFT + 100, TOP - 10]]}))
    started = []

    def start(previous="prev.tif", scanning=0, marks=True, wait_s=30, live=False, waiting=False):
        facts = lambda name: {"file_name": name, "size_bytes": (tmp_path / name).stat().st_size}
        stub = StubDashboard({"latest": {**facts("cur.tif"), "boxes": CURRENT},
                              "earlier": {**facts(previous), "boxes": PREVIOUS}}, scanning, marks, live, waiting)
        config = tmp_path / "config.json"
        config.write_text(json.dumps({
            "axis": str(tmp_path / "axis.geojson"), "section_length_m": 40,
            "dashboard": {"url": stub.url, "wait_s": wait_s, "poll_s": 0.02},
            "detect": [{"oz": "05.0010", "source": "dashboard", "classes": ["Arrows"], "conf": 0.5,
                        "max_offset_m": 30}]}))
        manager = JobManager(K158Pipeline(config), FakeCatalog(rasters.values()), tmp_path / "jobs")
        started.append((stub, manager))
        return stub, manager

    yield rasters, start
    for stub, manager in started:
        manager.shutdown()
        stub.close()


def body(rasters):
    ref = lambda r: {"fingerprint": r.fingerprint, "file_name": r.path.name, "size_bytes": r.path.stat().st_size}
    return {"flights": {"previous": {"date": "2026-01-15", "orthophoto": ref(rasters["prev.tif"])},
                        "current": {"date": "2026-11-05", "orthophoto": ref(rasters["cur.tif"])}},
            "contract": {"items": [{"oz": "05.0010", "short_text": "Richtungspfeil", "unit": "Stk", "qty": 20,
                                    "atv": "DIN 18299"}]}}


def finish(manager, job, timeout=20):
    end = time.monotonic() + timeout
    while manager.get(job.id).state not in ("done", "failed", "cancelled") and time.monotonic() < end:
        time.sleep(0.02)
    return manager.get(job.id).status()


def test_counts_per_section_come_from_the_dashboards_boxes(site):
    rasters, start = site
    stub, manager = start()
    assert manager.pipeline.problems() == []
    job = manager.submit(body(rasters))
    status = finish(manager, job)
    assert status["state"] == "done", status["error"]
    assert status["stages"]["detect"]["state"] == "done"
    rows = manager.result(job.id)["measurements"]
    got = [(r["station_from"], r["station_to"], r["qty_previous"], r["qty_cumulative"]) for r in rows]
    assert got == [(0, 40, 2, 2), (40, 80, 0, 1), (80, 100, 0, 1)]   # low score, other class, far off: not counted
    assert rows[0]["method"] == "object detection, dashboard background detector"
    assert rows[0]["evidence_ref"] == f"{job.id}/detections_05-0010_current.geojson"

    work = manager._dir(job.id) / "work"
    assert len(json.loads((work / "detections_05-0010_current.geojson").read_text())["features"]) == 5
    evidence = manager.evidence(job.id)
    assert evidence["crs"] == "EPSG:25832" and evidence["section_length_m"] == 40 and evidence["axis_length_m"] == 100
    current = next(i for i in evidence["items"] if i["flight"] == "current")
    assert current["date"] == "2026-11-05" and current["file_name"] == "cur.tif" and current["source"] == "dashboard"
    assert current["road_map"] == "pavement.tif" and current["min_score"] == 0.5
    assert [b["counted"] for b in current["boxes"]] == [True, True, True, True, False]
    far = current["boxes"][-1]
    assert far["station"] == pytest.approx(30, abs=0.01) and far["offset"] == pytest.approx(50, abs=0.01)
    assert far["centre"] == [pytest.approx(LEFT + 30), pytest.approx(TOP - 60)]


def test_waits_for_the_dashboard_while_it_scans_and_reports_its_progress(site):
    rasters, start = site
    stub, manager = start(scanning=30)
    job = manager.submit(body(rasters))
    seen = set()
    end = time.monotonic() + 20
    while manager.get(job.id).state not in ("done", "failed") and time.monotonic() < end:
        seen.add(manager.get(job.id).status()["message"])
        time.sleep(0.005)
    assert manager.get(job.id).state == "done"
    assert any("dashboard has scanned 40 of 100 areas" in m for m in seen)


def test_cancel_stops_the_wait(site):
    rasters, start = site
    stub, manager = start(scanning=10 ** 6)
    job = manager.submit(body(rasters))
    end = time.monotonic() + 10
    while stub.calls < 3 and time.monotonic() < end:
        time.sleep(0.01)
    manager.cancel(job.id)
    assert finish(manager, job)["state"] == "cancelled"


def test_a_dashboard_that_scans_another_orthophoto_is_refused(site, tmp_path):
    rasters, start = site
    (tmp_path / "elsewhere.tif").write_bytes(b"x")
    stub, manager = start(previous="elsewhere.tif")
    status = finish(manager, manager.submit(body(rasters)))
    assert status["state"] == "failed" and status["error"]["code"] == "dashboard_raster_mismatch"
    assert "prev.tif" in status["error"]["message"]


def test_timeout_and_missing_dashboard_are_reported(site):
    rasters, start = site
    stub, manager = start(scanning=10 ** 6, wait_s=0.2)
    status = finish(manager, manager.submit(body(rasters)))
    assert status["state"] == "failed" and status["error"]["code"] == "dashboard_timeout"

    stub, manager = start(marks=False)
    assert "without the marking detector" in manager.pipeline.problems()[0]
    stub.close()
    assert "not reachable" in manager.pipeline.problems()[0]


def test_evidence_over_http_and_none_for_the_demo(site, tmp_path):
    rasters, start = site
    stub, manager = start(scanning=10 ** 6)
    httpd = make_server(Service(manager, manager.catalog), "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]
    try:
        _, _, job = call(port, "POST", "/api/v1/jobs", body(rasters))
        assert call(port, "GET", f"/api/v1/jobs/{job['id']}/evidence")[0] == 409
        stub.scanning = 0
        end = time.monotonic() + 10
        while job["state"] != "done" and time.monotonic() < end:
            time.sleep(0.02)
            job = call(port, "GET", f"/api/v1/jobs/{job['id']}")[2]
        status, _, evidence = call(port, "GET", f"/api/v1/jobs/{job['id']}/evidence")
        assert status == 200 and {i["flight"] for i in evidence["items"]} == {"previous", "current"}
        assert call(port, "DELETE", f"/api/v1/jobs/{job['id']}/evidence")[0] == 404
    finally:
        httpd.shutdown()
        httpd.server_close()

    demo = JobManager(DemoPipeline(seconds=0.05), FakeCatalog(rasters.values()), tmp_path / "demo-jobs")
    try:
        job = demo.submit(body(rasters))
        finish(demo, job)
        with pytest.raises(Exception) as e:
            demo.evidence(job.id)
        assert getattr(e.value, "status", None) == 404
    finally:
        demo.shutdown()


def test_a_live_road_map_is_named_in_the_rows_and_an_empty_one_refused(site):
    rasters, start = site
    stub, manager = start(live=True)
    job = manager.submit(body(rasters))
    assert finish(manager, job)["state"] == "done"
    rows = manager.result(job.id)["measurements"]
    assert all("segmented so far" in r["note"] and "live: sam3" in r["note"] for r in rows)
    assert manager.evidence(job.id)["items"][0]["road_map"].startswith("live: sam3")

    stub, manager = start(waiting=True)
    status = finish(manager, manager.submit(body(rasters)))
    assert status["state"] == "failed" and status["error"]["code"] == "dashboard_no_road"
