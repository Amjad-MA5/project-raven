"""The HTTP server on synthetic surveys with stand-in models."""
import http.client
import io
import json
import threading

import pytest
from conftest import BOTH, E0, EARLY_ONLY, N0, RedSquares, analyzer_for, wait_done
from PIL import Image
from tif_loader import TifSource

from dashboard_detection.comparison import SurveyComparison
from dashboard_detection.coverage import Coverage
from dashboard_detection.server import BadRequest, Tiles, make_server, parse_detections


@pytest.fixture(scope="module")
def dashboard(surveys):
    latest, earlier, _ = surveys
    source, before = TifSource(latest), TifSource(earlier)
    analyzer = analyzer_for(surveys, {"red": RedSquares(), "gully": RedSquares("Gully", gsd=0.125)}).start()
    server = make_server(source, Tiles(source, Coverage.from_source(source)), analyzer, 0,
                         comparison=SurveyComparison(source, before, 256))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(path, host="localhost"):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        connection.request("GET", path, headers={"Host": host})
        response = connection.getresponse()
        body, kind = response.read(), response.getheader("Content-Type")
        connection.close()
        return response.status, json.loads(body) if kind == "application/json" else body

    yield analyzer, get
    server.shutdown()
    server.server_close()
    analyzer.stop()
    source.close()
    before.close()


def test_info_lists_the_registered_methods(dashboard, surveys):
    _, get = dashboard
    status, info = get("/api/info")
    assert status == 200 and info["default_detector"] == "red"
    assert [(d["id"], d["name"], d["gsd_m"]) for d in info["detectors"]] == \
        [("red", "Red squares", 0.05), ("gully", "Red squares", 0.125)]
    assert info["surveys"] == {"latest": surveys[0].name, "earlier": surveys[1].name}


def test_boxes_come_back_in_latest_pixels_for_both_surveys(dashboard):
    analyzer, get = dashboard
    wait_done(analyzer)
    status, body = get("/api/detections?date=earlier&view=0,0,3000,2000&score=0.5&model=red")
    assert status == 200 and body["counts"] == {"Arrows": 3} and body["detector"] == "red"
    got = sorted(((b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2) for b in body["boxes"])
    want = sorted(((e - E0) / 0.025, (N0 - n) / 0.025) for e, n in BOTH + EARLY_ONLY)
    for (gx, gy), (wx, wy) in zip(got, want):                       # earlier boxes on the latest grid
        assert abs(gx - wx) < 4 and abs(gy - wy) < 4
    assert get("/api/detections?date=latest&view=0,0,10,10")[1]["boxes"] == []
    wait_done(analyzer, "gully")
    assert get("/api/detections?view=0,0,3000,2000&model=gully")[1]["counts"] == {"Gully": 2}


def test_page_tiles_comparison_and_errors(dashboard):
    _, get = dashboard
    status, page = get("/")
    assert status == 200 and b'id="detector"' in page
    for path in ("/tiles/0/0/0.jpg", "/overview.jpg", "/compare/earlier/0/0/0.jpg", "/compare/difference/0/0/0.jpg"):
        status, body = get(path)
        assert status == 200 and Image.open(io.BytesIO(body)).size[0] > 0
    for path in ("/tiles/0/999/0.jpg", "/compare/new-road/0/0/0.jpg", "/api/design", "/api/segment", "/../pixi.toml"):
        assert get(path)[0] == 404
    assert get("/api/detections?view=0,0,5,5&model=nope")[0] == 400
    assert get("/api/info", host="example.com")[0] == 403


@pytest.mark.parametrize("query", ["", "view=0,0,5,5&date=old", "view=0,0,5", "view=5,0,0,5",
                                   "view=0,0,5,5&score=2", "view=0,0,5,5&level=2", "view=0,0,5,5&score=a"])
def test_bad_detection_requests_are_refused(query):
    with pytest.raises(BadRequest):
        parse_detections(query, "red")
