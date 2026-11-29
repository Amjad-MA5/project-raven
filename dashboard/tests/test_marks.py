"""Background road-marking detection: two synthetic surveys on different grids, a stand-in detector, no torch.

Needs Danny's ``roadmarks`` package: set RAVEN_ROOT to the raven checkout (its ``detection/`` folder is used).
"""
import http.client
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.enums import ColorInterp
from scipy import ndimage
from tif_loader import TifSource

RAVEN = os.environ.get("RAVEN_ROOT")
if RAVEN and str(Path(RAVEN) / "detection") not in sys.path:
    sys.path.insert(0, str(Path(RAVEN) / "detection"))
pytest.importorskip("roadmarks", reason="set RAVEN_ROOT to the raven checkout (detection/roadmarks)")

from raven_dashboard.marks import MarkingDetector  # noqa: E402
from raven_dashboard.road_tracking.analyzer import Analyzer  # noqa: E402
from raven_dashboard.road_tracking.grid import Coverage  # noqa: E402
from raven_dashboard.server import BadRequest, Tiles, make_server, parse_marks  # noqa: E402

E0, N0 = 390000.0, 5883000.0
SIDE = 2.0                                           # marking squares, metres (well under the 6.4 m tile overlap)
# world centres (E, N): one on the line between the first two tile columns of the latest grid (25.6 m), one
# far away, one only in the earlier survey
BOTH = [(E0 + 25.6, N0 - 10.0), (E0 + 60.0, N0 - 40.0)]
EARLY_ONLY = [(E0 + 40.0, N0 - 20.0)]


def write_ortho(path, res, origin, width, height, centres):
    transform = Affine(res, 0, origin[0], 0, -res, origin[1])
    data = np.zeros((4, height, width), np.uint8)
    data[:3] = 90
    data[3] = 255
    inverse = ~transform
    for e, n in centres:
        c0, r0 = inverse * (e - SIDE / 2, n + SIDE / 2)
        c1, r1 = inverse * (e + SIDE / 2, n - SIDE / 2)
        data[:3, int(r0):int(r1), int(c0):int(c1)] = np.array([230, 10, 10], np.uint8)[:, None, None]
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=4, dtype="uint8",
                       crs="EPSG:25832", transform=transform, tiled=True, blockxsize=256, blockysize=256) as dst:
        dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha]
        dst.write(data)
    return path


@pytest.fixture(scope="module")
def surveys(tmp_path_factory):
    folder = tmp_path_factory.mktemp("marks")
    latest = write_ortho(folder / "K158_2026-11-05.tif", 0.025, (E0, N0), 3000, 2000, BOTH)        # 75 x 50 m
    earlier = write_ortho(folder / "K158_2026-01-15.tif", 0.03, (E0 - 3.0, N0 + 2.0), 2700, 1800,
                          BOTH + EARLY_ONLY)                                                     # other grid
    road = folder / "road.tif"                                                                   # all road
    with rasterio.open(road, "w", driver="GTiff", width=400, height=300, count=1, dtype="uint8", crs="EPSG:25832",
                       transform=Affine(0.25, 0, E0 - 5, 0, -0.25, N0 + 5)) as dst:
        dst.write(np.ones((1, 300, 400), np.uint8))
    return latest, earlier, road


class RedSquares:
    """Stand-in detector: each red blob in a tile is one 'Arrows' box, score 0.9."""
    classes = ["Arrows"]

    def __init__(self):
        self.calls = 0

    def predict(self, images):
        self.calls += 1
        out = []
        for im in images:
            red = (im[..., 0] > 150) & (im[..., 1] < 80)
            labels, n = ndimage.label(red)
            rows = []
            for sl in ndimage.find_objects(labels):
                rows.append([sl[1].start, sl[0].start, sl[1].stop, sl[0].stop, 0.9, 0])
            out.append(np.array(rows, float).reshape(-1, 6))
        return out


def detector_for(surveys, **kw):
    latest, earlier, road = surveys
    return MarkingDetector({"latest": (latest, road, latest.name), "earlier": (earlier, road, earlier.name)},
                           None, detector=kw.pop("detector", RedSquares()), **kw)


def wait_done(det, timeout=60):
    end = time.monotonic() + timeout
    world = (E0 - 10, N0 - 60, E0 + 80, N0 + 10)
    while time.monotonic() < end:
        results = {k: det.request(k, world) for k in det.scans}
        if all(r["state"] in ("done", "error") for r in results.values()):
            return results
        time.sleep(0.05)
    raise AssertionError(f"not done: {results}")


def centres(result):
    return sorted(((b["left"] + b["right"]) / 2, (b["bottom"] + b["top"]) / 2) for b in result["boxes"])


def test_every_marking_is_found_once_on_each_survey_in_world_coordinates(surveys):
    det = detector_for(surveys).start()
    try:
        results = wait_done(det)
    finally:
        det.stop()
    for key, expected in (("latest", BOTH), ("earlier", BOTH + EARLY_ONLY)):
        r = results[key]
        assert r["state"] == "done" and r["tiles_done"] == r["tiles_total"] > 1
        assert r["counts"] == {"Arrows": len(expected)}                  # the square on a tile edge counts once
        for (e, n), (fe, fn) in zip(sorted(expected), centres(r)):
            assert abs(e - fe) < 0.1 and abs(n - fn) < 0.1
        for b in r["boxes"]:
            assert abs(b["right"] - b["left"] - SIDE) < 0.15


def test_counts_in_view_and_score_filter(surveys):
    det = detector_for(surveys).start()
    try:
        wait_done(det)
        near_first = (E0 + 20, N0 - 15, E0 + 30, N0 - 5)                  # only the first square
        r = det.request("earlier", near_first)
        assert r["counts_in_view"] == {"Arrows": 1} and r["counts"] == {"Arrows": 3} and r["view_done"]
        assert len(r["boxes"]) == 1
        r = det.request("earlier", near_first, min_score=0.95)
        assert r["counts"] == {} and r["boxes"] == []
    finally:
        det.stop()


def test_scale_2_by_default_or_each_raster_at_a_given_resolution(surveys):
    det = detector_for(surveys)
    det._load()
    assert det.scans["latest"].scale == det.scans["earlier"].scale == 2.0     # as in training and the batch runs
    for s in det.scans.values():
        s.tiler.close()
    det = detector_for(surveys, gsd=0.05)
    det._load()
    assert det.scans["latest"].scale == pytest.approx(2.0)            # 0.05 m / 0.025 m
    assert det.scans["earlier"].scale == pytest.approx(0.05 / 0.03)
    for s in det.scans.values():
        s.tiler.close()


def test_export_gives_every_box_in_world_coordinates_with_the_raster_facts(surveys):
    latest, earlier, road = surveys
    det = detector_for(surveys).start()
    try:
        wait_done(det)
        out = det.export("earlier")
        assert out["file_name"] == earlier.name and out["size_bytes"] == earlier.stat().st_size
        assert out["crs"] == "EPSG:25832" and out["road_map"] == road.name and out["state"] == "done"
        assert out["tiles_done"] == out["tiles_total"] and out["classes"] == ["Arrows"]
        got = sorted(((b["left"] + b["right"]) / 2, (b["bottom"] + b["top"]) / 2) for b in out["boxes"])
        for (e, n), (fe, fn) in zip(sorted(BOTH + EARLY_ONLY), got):
            assert abs(e - fe) < 0.1 and abs(n - fn) < 0.1
        assert det.export("earlier", min_score=0.95)["boxes"] == []
        assert "/" not in json.dumps({k: v for k, v in out.items() if k != "boxes"}).replace("EPSG:", "")
    finally:
        det.stop()


def test_tiles_under_the_view_are_scanned_first(surveys):
    det = detector_for(surveys)
    det._load()
    scan = det.scans["latest"]
    far_corner = (E0 + 55, N0 - 50, E0 + 75, N0 - 30)
    scan.focus = far_corner
    first = scan.next_chunk(2)
    for i in first:
        x0, y0, x1, y1 = scan.bounds[i]
        assert x0 < far_corner[2] and x1 > far_corner[0] and y0 < far_corner[3] and y1 > far_corner[1]
    assert not scan.view_done(far_corner)
    for s in det.scans.values():
        s.tiler.close()


def test_missing_weights_are_an_error_not_a_crash(surveys):
    latest, earlier, road = surveys
    det = MarkingDetector({"latest": (latest, road, latest.name)}, "/nonexistent/best.pt").start()
    try:
        r = wait_done(det)["latest"]
        assert r["state"] == "error" and "weights" in r["message"]
    finally:
        det.stop()


def test_a_survey_without_a_road_map_fails_alone(surveys):
    latest, earlier, road = surveys
    det = MarkingDetector({"latest": (latest, road, latest.name), "earlier": (earlier, None, earlier.name)},
                          None, detector=RedSquares()).start()
    try:
        r = wait_done(det)
        assert r["earlier"]["state"] == "error" and "road map" in r["earlier"]["message"]
        assert r["latest"]["state"] == "done" and r["latest"]["counts"] == {"Arrows": 2}
    finally:
        det.stop()


@pytest.mark.parametrize("query", ["", "view=0,0,5,5&date=old", "view=0,0,5", "view=5,0,0,5",
                                   "view=0,0,5,5&score=2", "view=0,0,5,5&model=x", "view=0,0,5,5&score=a"])
def test_bad_marks_requests_are_refused(query):
    with pytest.raises(BadRequest):
        parse_marks(query)


class NoRoad:
    def load(self):
        return "ready"

    def segment(self, rgb, floor):
        return np.zeros(rgb.shape[:2], np.uint8)


def test_server_returns_boxes_in_latest_pixels_for_both_surveys(surveys):
    latest, earlier, road = surveys
    source = TifSource(latest)
    coverage = Coverage.from_source(source)
    analyzer = Analyzer(source, coverage, NoRoad()).start()
    det = detector_for(surveys).start()
    server = make_server(source, Tiles(source, coverage), analyzer, 0, marks=det)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(path):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        connection.request("GET", path, headers={"Host": "localhost"})
        response = connection.getresponse()
        body = response.read()
        connection.close()
        return response.status, json.loads(body)

    try:
        wait_done(det)
        status, info = get("/api/info")
        assert info["marks"]["surveys"] == {"latest": latest.name, "earlier": earlier.name}
        status, body = get("/api/marks?date=earlier&view=0,0,3000,2000&score=0.5")
        assert status == 200 and body["counts"] == {"Arrows": 3}
        got = sorted(((b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2) for b in body["boxes"])
        want = sorted(((e - E0) / 0.025, (N0 - n) / 0.025) for e, n in BOTH + EARLY_ONLY)
        for (gx, gy), (wx, wy) in zip(got, want):                       # earlier boxes on the latest grid
            assert abs(gx - wx) < 4 and abs(gy - wy) < 4
        assert get("/api/marks?date=latest&view=0,0,10,10")[1]["boxes"] == []
        assert get("/api/marks?date=nope&view=0,0,10,10")[0] == 400
        status, body = get("/api/marks/export?date=latest&score=0.5")
        assert status == 200 and len(body["boxes"]) == 2 and body["file_name"] == latest.name
        assert get("/api/marks/export?date=latest&view=0,0,1,1")[0] == 400
        assert get("/api/segment?view=0,0,3000,2000&level=8")[0] == 200   # road models unaffected
    finally:
        server.shutdown()
        server.server_close()
        det.stop()
        analyzer.stop()
        source.close()


def test_without_the_detector_info_says_so(surveys):
    latest, _, _ = surveys
    source = TifSource(latest)
    coverage = Coverage.from_source(source)
    analyzer = Analyzer(source, coverage, NoRoad())
    server = make_server(source, Tiles(source, coverage), analyzer, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        connection.request("GET", "/api/info", headers={"Host": "localhost"})
        assert json.loads(connection.getresponse().read())["marks"] is None
        for path in ("/api/marks?date=latest&view=0,0,5,5", "/api/marks/export?date=latest"):
            connection.request("GET", path, headers={"Host": "localhost"})
            response = connection.getresponse()
            response.read()
            assert response.status == 404
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        source.close()


# ---- live road map: the dashboard's own segmentation is the detector's road map -----------------------------
STRIP = (E0 + 15.0, N0 - 15.0, E0 + 35.0, N0 - 5.0)     # the only road: under the first square of BOTH


class StripRoad:
    """Stand-in road model: the grey strip is road (its markings are holes the 1.5 m growth closes)."""

    def load(self):
        return "ready"

    def segment(self, rgb, floor):
        return np.where(np.abs(rgb.astype(int) - 130).max(axis=-1) <= 15, 100, 0).astype(np.uint8)


@pytest.fixture(scope="module")
def strip_surveys(tmp_path_factory):
    folder = tmp_path_factory.mktemp("live")
    latest = write_ortho(folder / "K158_2026-11-05.tif", 0.025, (E0, N0), 3000, 2000, BOTH)
    earlier = write_ortho(folder / "K158_2026-01-15.tif", 0.03, (E0 - 3.0, N0 + 2.0), 2700, 1800, BOTH + EARLY_ONLY)
    for path in (latest, earlier):                     # paint the road strip, keeping the red markings on it
        with rasterio.open(path, "r+") as dst:
            data = dst.read()
            inverse = ~dst.transform
            c0, r0 = inverse * (STRIP[0], STRIP[3])
            c1, r1 = inverse * (STRIP[2], STRIP[1])
            block = data[:3, int(r0):int(r1), int(c0):int(c1)]
            block[block == 90] = 130
            dst.write(data)
    return latest, earlier


def live_detector(strip_surveys, segmenters):
    from raven_dashboard.live_roi import LiveRoadMap
    latest, earlier = strip_surveys
    source = TifSource(latest)
    analyzer = Analyzer(source, Coverage.from_source(source), segmenters["sam3"], segmenters=segmenters,
                        split_turns=False).start()
    live = LiveRoadMap(analyzer, source.info["transform"], source.crs, source.width, source.height)
    det = MarkingDetector({"latest": (latest, "live", latest.name), "earlier": (earlier, "live", earlier.name)},
                          None, detector=RedSquares(), live=live)
    return source, analyzer, det


def wait_for(det, states, timeout=60):
    end = time.monotonic() + timeout
    world = (E0 - 10, N0 - 60, E0 + 80, N0 + 10)
    while time.monotonic() < end:
        results = {k: det.request(k, world) for k in det.scans}
        if all(r["state"] in states for r in results.values()):
            return results
        time.sleep(0.05)
    raise AssertionError(f"not {states}: {results}")


def segment_everything(analyzer, model="sam3", timeout=60):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        r = analyzer.request((0, 0, 3000, 2000), 2, model)
        if r["mode"] == "detail" and all(c["state"] != "pending" for c in r["chips"]):
            return
        time.sleep(0.05)
    raise AssertionError("segmentation did not finish")


def test_live_road_map_only_the_segmented_road_is_scanned(strip_surveys, monkeypatch):
    import raven_dashboard.marks as marks_module
    monkeypatch.setattr(marks_module, "LIVE_EVERY", 0.0)
    source, analyzer, det = live_detector(strip_surveys, {"sam3": StripRoad(), "none": NoRoad()})
    det.start()
    try:
        first = wait_for(det, ("waiting",))                         # nothing segmented yet: nothing scanned
        assert first["latest"]["boxes"] == [] and first["latest"]["tiles_total"] == 0

        segment_everything(analyzer)
        done = wait_for(det, ("done",))
        for key in ("latest", "earlier"):                         # far square and earlier-only square: off the road
            r = done[key]
            assert r["counts"] == {"Arrows": 1}, (key, r["counts"])
            (fe, fn), = centres(r)
            assert abs(fe - BOTH[0][0]) < 0.1 and abs(fn - BOTH[0][1]) < 0.1
            assert r["road_map"].startswith("live: sam3") and r["live"]
        assert det.export("earlier")["road_map"].startswith("live: sam3")
        # every scanned tile touches the strip (grown by 1.5 m)
        for left, bottom, right, top in det.scans["latest"].bounds.values():
            assert left < STRIP[2] + 2 and right > STRIP[0] - 2 and bottom < STRIP[3] + 2 and top > STRIP[1] - 2

        segment_everything(analyzer, "none")                      # another model with no road: map and boxes go
        gone = wait_for(det, ("waiting",))
        assert gone["latest"]["counts"] == {} and "none" in gone["latest"]["message"]
    finally:
        det.stop()
        analyzer.stop()
        source.close()


def test_live_road_map_paints_chips_onto_its_grid(strip_surveys):
    from raven_dashboard.live_roi import LiveRoadMap
    import roadmarks
    latest, _ = strip_surveys
    source = TifSource(latest)
    analyzer = Analyzer(source, Coverage.from_source(source), StripRoad(), split_turns=False).start()
    try:
        live = LiveRoadMap(analyzer, source.info["transform"], source.crs, source.width, source.height)
        assert live.update() == ("sam3", 0) and live.roi(roadmarks) is None
        segment_everything(analyzer)
        model, chips = live.update()
        assert model == "sam3" and chips >= 1 and live.update() == (model, chips)   # no change: same key
        roi = live.roi(roadmarks)
        left, bottom, right, top = roi.bounds()
        for got, want in zip((left, bottom, right, top), (STRIP[0] - 1.5, STRIP[1] - 1.5, STRIP[2] + 1.5, STRIP[3] + 1.5)):
            assert abs(got - want) < 1                             # the strip, grown by 1.5 m
        assert roi.contains(*BOTH[0])                              # the marking's hole is closed by the growth and not roi.contains(*BOTH[1]) and not roi.contains(*EARLY_ONLY[0])
    finally:
        analyzer.stop()
        source.close()
