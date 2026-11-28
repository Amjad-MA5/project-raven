"""Dashboard tests: a synthetic GeoTIFF and a stand-in detector (no torch, no network, no partner data)."""
import http.client
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import rasterio
from affine import Affine
from PIL import Image
from rasterio.enums import ColorInterp
from tif_loader import TifSource

from raven_dashboard import grid
from raven_dashboard.analyzer import Analyzer
from raven_dashboard.geometry import mask_rings
from raven_dashboard.grid import CHIP, CORE, MARGIN, Chip, Coverage
from raven_dashboard.server import BadRequest, Tiles, make_server, parse_detect

WIDTH, HEIGHT, RES = 3000, 2000, 0.025
TRANSFORM = Affine(RES, 0, 390000.0, 0, -RES, 5883000.0)
# (x0, y0, x1, y1) in raster pixels. RED straddles the border x = CORE between two level-1 chips.
RED = (CORE - 30, 300, CORE + 50, 360)
BLUE = (1700, 900, 1760, 980)


@pytest.fixture(scope="module")
def raster(tmp_path_factory):
    path = tmp_path_factory.mktemp("dash") / "synthetic.tif"
    data = np.zeros((4, HEIGHT, WIDTH), dtype=np.uint8)
    data[:3] = 90
    data[3, :, :2400] = 255                           # the right part has no data
    for (x0, y0, x1, y1), colour in ((RED, (230, 10, 10)), (BLUE, (10, 10, 230))):
        data[:3, y0:y1, x0:x1] = np.array(colour, dtype=np.uint8)[:, None, None]
    with rasterio.open(path, "w", driver="GTiff", width=WIDTH, height=HEIGHT, count=4, dtype="uint8",
                       crs="EPSG:25832", transform=TRANSFORM, tiled=True, blockxsize=256, blockysize=256) as dst:
        dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha]
        dst.write(data)
    return path


class ColourDetector:
    """Finds the pixels of the colour named by the prompt."""

    def __init__(self, fail_load=False, fail_prompt=None, delay=0.0):
        self.fail_load, self.fail_prompt, self.delay = fail_load, fail_prompt, delay
        self.embedded, self.detected = 0, []

    def load(self):
        if self.fail_load:
            raise RuntimeError("no model here")
        return "stand-in ready"

    def embed(self, rgb):
        assert rgb.shape == (CHIP, CHIP, 3) and rgb.dtype == np.uint8
        self.embedded += 1
        return rgb

    def detect(self, rgb, prompt, threshold):
        time.sleep(self.delay)
        self.detected.append(prompt)
        if prompt == self.fail_prompt:
            raise ValueError("boom")
        channel = {"red": 0, "blue": 2}.get(prompt)
        if channel is None:
            return []
        others = [c for c in range(3) if c != channel]
        mask = (rgb[..., channel] > 150) & (rgb[..., others[0]] < 80) & (rgb[..., others[1]] < 80)
        return [(0.9, mask)] if mask.any() else []


@pytest.fixture
def source(raster):
    src = TifSource(raster, keep_open=2)
    yield src
    src.close()


@pytest.fixture
def coverage(source):
    return Coverage.from_source(source)


def finished(analyzer, view, prompts, level=1, timeout=20):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = analyzer.request(view, prompts, level)
        if result["model"]["state"] == "ready" and not result["pending"]:
            return result
        time.sleep(0.02)
    raise AssertionError(f"not finished: {result}")


# ---------------------------------------------------------------- tif-loader additions
def test_decimated_window_keeps_georeferencing(source):
    batch = source.pixel_window(100, 200, 400, 800, out_shape=(100, 200))
    assert batch.shape == (4, 100, 200) and batch.mask.shape == (100, 200)
    assert batch.transform @ (0, 0) == pytest.approx(TRANSFORM @ (200, 100))
    assert batch.transform @ (200, 100) == pytest.approx(TRANSFORM @ (1000, 500))
    clipped = source.pixel_window(1900, 2900, 500, 500, out_shape=(10, 10))
    assert clipped.transform @ (10, 10) == pytest.approx(TRANSFORM @ (WIDTH, HEIGHT))
    with pytest.raises(ValueError):
        source.pixel_window(0, 0, 10, 10, out_shape=(0, 5))


def test_kept_handles_are_bounded_and_safe_across_threads(source):
    expected = source.pixel_window(RED[1], RED[0], 8, 8).array
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: source.pixel_window(RED[1], RED[0], 8, 8).array, range(64)))
    assert all(np.array_equal(r, expected) for r in results)
    assert 1 <= len(source._idle) <= 2
    source.close()
    assert source._idle == []
    assert np.array_equal(source.pixel_window(RED[1], RED[0], 8, 8).array, expected)   # reopens


def test_handles_are_not_kept_by_default(raster):
    src = TifSource(raster)
    src.pixel_window(0, 0, 4, 4)
    assert src._idle == []


# ---------------------------------------------------------------- grid
def test_cores_partition_the_plane_and_sit_inside_the_window():
    for level in grid.LEVELS:
        a, right, below = Chip(level, 2, 3), Chip(level, 3, 3), Chip(level, 2, 4)
        assert a.core[2] == right.core[0] and a.core[3] == below.core[1]
        assert a.core[0] - a.window[0] == MARGIN * level == a.window[2] - a.core[2]
        assert a.window[2] - a.window[0] == CHIP * level
        assert a.owns(a.core[0], a.core[1]) and not a.owns(a.core[2], a.core[1])


def test_plan_view_picks_detail_by_size_and_skips_empty(coverage):
    level, chips = grid.plan_view((0, 0, 500, 500), coverage)
    assert level == 1 and chips == [Chip(1, 0, 0)]
    level, chips = grid.plan_view((0, 0, WIDTH, HEIGHT), coverage)
    assert level == 2 and len(chips) == 4
    assert len(grid.plan_view((0, 0, WIDTH, HEIGHT), coverage, 1)[1]) == 12    # 4 x 3 chips have data
    nothing = Coverage(np.zeros((10, 10)), WIDTH, HEIGHT)
    assert grid.plan_view((0, 0, 500, 500), nothing, 1) == (1, [])          # no data there
    huge = Coverage(np.ones((100, 100)), 100_000, 100_000)
    assert grid.plan_view((0, 0, 100_000, 100_000), huge) == (None, [])
    assert grid.plan_view((0, 0, 100_000, 100_000), huge, 4) == (None, [])
    assert grid.plan_view((0, 0, 8000, 6000), huge)[0] == 4
    assert grid.plan_view((-900, -900, -100, -100), coverage, 1) == (1, [])


def test_panning_never_changes_the_automatic_level():
    everywhere = Coverage(np.ones((10, 10)), 100_000, 100_000)
    for width in (900, 1700, 2500, 4500, 9000, 12_000):
        levels = {grid.plan_view((x, x / 3, x + width, x / 3 + width * 0.7), everywhere)[0]
                  for x in range(3000, 6100, 97)}
        assert len(levels) == 1, (width, levels)


def test_chips_are_ordered_from_the_centre_and_ring_surrounds_them(coverage):
    _, chips = grid.plan_view((0, 0, 3 * CORE, CORE), coverage, 1)
    assert chips[0] == Chip(1, 1, 0)
    around = grid.ring(chips, coverage)
    assert around and not set(around) & set(chips) and all(c.i >= 0 and c.j >= 0 for c in around)


# ---------------------------------------------------------------- geometry
def test_rings_follow_the_mask_and_drop_specks():
    mask = np.zeros((100, 120), dtype=bool)
    mask[10:50, 20:90] = True
    mask[80, 5] = True
    rings = mask_rings(mask)
    assert len(rings) == 1
    assert rings[0].min(0).tolist() == [20, 10] and rings[0].max(0).tolist() == [90, 50]
    assert len(rings[0]) <= 6
    assert mask_rings(np.zeros((5, 5), dtype=bool)) == []


# ---------------------------------------------------------------- analyzer
def test_object_on_a_chip_border_is_reported_once_with_exact_position(source, coverage):
    analyzer = Analyzer(source, coverage, ColourDetector()).start()
    try:
        result = finished(analyzer, (0, 0, 2 * CORE, CORE), ["red"])
        assert [c["state"] for c in result["chips"]] == ["done", "done"]
        (found,) = result["detections"]
        assert found["box"] == list(RED)
        assert found["area_m2"] == pytest.approx(80 * 60 * RES * RES, abs=0.01)
        assert found["id"].startswith("1/1/0/")               # centre x = CORE + 10 lies in the right core
        points = np.array(found["polygons"][0])
        assert points.min(0).tolist() == [RED[0], RED[1]] and points.max(0).tolist() == [RED[2], RED[3]]
    finally:
        analyzer.stop()


@pytest.mark.parametrize("level", grid.LEVELS)
def test_every_level_places_objects_correctly(source, coverage, level):
    analyzer = Analyzer(source, coverage, ColourDetector()).start()
    try:
        result = finished(analyzer, (1500, 700, 2000, 1100), ["blue"], level)
        (found,) = result["detections"]
        assert np.abs(np.array(found["box"]) - BLUE).max() <= level
    finally:
        analyzer.stop()


def test_results_are_cached_and_reused(source, coverage):
    detector = ColourDetector()
    analyzer = Analyzer(source, coverage, detector).start()
    try:
        view = (0, 0, CORE, CORE)
        finished(analyzer, view, ["red"])
        time.sleep(0.5)                                      # the surrounding chips are analysed ahead
        before = len(detector.detected), detector.embedded
        assert analyzer.request(view, ["red"], 1)["pending"] == 0
        time.sleep(0.2)
        assert (len(detector.detected), detector.embedded) == before
        right = analyzer.request((CORE, 0, 2 * CORE, CORE), ["red"], 1)
        assert right["pending"] == 0 and len(right["detections"]) == 1     # already done ahead of time
    finally:
        analyzer.stop()


def test_a_new_view_takes_over(source, coverage):
    detector = ColourDetector(delay=0.15)
    analyzer = Analyzer(source, coverage, detector).start()
    try:
        analyzer.request((0, 0, WIDTH, HEIGHT), ["a", "b", "c", "d"], 1)
        time.sleep(0.2)
        started = len(detector.detected)
        result = finished(analyzer, (1600, 850, 1900, 1050), ["blue"])
        assert len(result["detections"]) == 1
        assert len(detector.detected) - started <= 3         # not the 40-odd tasks of the old view first
    finally:
        analyzer.stop()


def test_zoomed_out_shows_what_was_found(source):
    coverage = Coverage.from_source(source)
    analyzer = Analyzer(source, coverage, ColourDetector()).start()
    try:
        finished(analyzer, (1500, 700, 2000, 1100), ["blue"])
        big = Coverage(np.ones((10, 10)), 10 ** 6, 10 ** 6)
        analyzer.coverage = big
        result = analyzer.request((0, 0, 10 ** 6, 10 ** 6), ["blue"])
        assert result["mode"] == "overview" and len(result["detections"]) == 1
        assert analyzer.request((0, 0, 10 ** 6, 10 ** 6), ["red"])["detections"] == []
    finally:
        analyzer.stop()


def test_model_load_failure_is_reported(source, coverage):
    analyzer = Analyzer(source, coverage, ColourDetector(fail_load=True)).start()
    try:
        analyzer._thread.join(timeout=5)
        result = analyzer.request((0, 0, 500, 500), ["red"])
        assert result["model"] == {"state": "error", "message": "no model here"} and result["pending"] == 0
    finally:
        analyzer.stop()


def test_a_failing_prompt_does_not_block_the_others_or_loop(source, coverage):
    detector = ColourDetector(fail_prompt="bad")
    analyzer = Analyzer(source, coverage, detector).start()
    try:
        view = (CORE, 0, 2 * CORE, CORE)
        result = finished(analyzer, view, ["bad", "red"])
        assert result["chips"][0]["state"] == "failed" and len(result["detections"]) == 1
        time.sleep(0.3)
        analyzer.request(view, ["bad", "red"], 1)
        time.sleep(0.3)
        assert detector.detected.count("bad") <= 9            # once per chip (view and ring of 8), no retry storm
    finally:
        analyzer.stop()


# ---------------------------------------------------------------- server
@pytest.mark.parametrize("query", [
    "", "view=1,2,3", "view=0,0,0,5", "view=0,0,nan,5", "view=a,b,c,d", "view=0,0,5,5&level=3",
    "view=0,0,5,5&other=1", "view=0,0,5,5&prompt=" + "x" * 61, "view=0,0,5,5&prompt=a%00b",
    "view=0,0,5,5&" + "&".join(f"prompt=p{i}" for i in range(17)),
])
def test_bad_detect_requests_are_refused(query):
    with pytest.raises(BadRequest):
        parse_detect(query)


def test_prompts_are_normalised():
    view, prompts, level = parse_detect("view=0,0,5,5&prompt=%20Pile%20%20of+soil&prompt=pile+of+soil&prompt=&level=2")
    assert view == (0, 0, 5, 5) and prompts == ["pile of soil"] and level == 2


@pytest.fixture
def served(source, coverage):
    analyzer = Analyzer(source, coverage, ColourDetector()).start()
    server = make_server(source, Tiles(source, coverage), analyzer, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def get(path, host="localhost:9999"):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        connection.request("GET", path, headers={"Host": host})
        response = connection.getresponse()
        body = response.read()
        connection.close()
        return response.status, response.headers, body

    yield get, server
    server.shutdown()
    server.server_close()
    analyzer.stop()


def test_server_binds_to_loopback_and_checks_the_host(served):
    get, server = served
    assert server.server_address[0] == "127.0.0.1"
    for host in ("localhost", "127.0.0.1:1234", "[::1]:80"):
        assert get("/api/info", host)[0] == 200
    for host in ("evil.example", "localhost.evil.example", "127.0.0.1.evil.example:80", ""):
        status, headers, _ = get("/api/info", host)
        assert status == 403 and "Access-Control-Allow-Origin" not in headers


def test_server_page_info_tiles_and_errors(served, raster):
    get, _ = served
    status, headers, body = get("/")
    assert status == 200 and b"Raven dashboard" in body and headers["Cache-Control"] == "no-store"
    info = json.loads(get("/api/info")[2])
    assert (info["width"], info["height"], info["max_level"]) == (WIDTH, HEIGHT, 4)
    assert "path" not in info and str(raster.parent) not in json.dumps(info)
    tile = Image.open(io.BytesIO(get(f"/tiles/0/{RED[0] // 256}/{RED[1] // 256}.jpg")[2]))
    assert tile.size == (256, 256)
    pixel = tile.getpixel((RED[0] % 256 + 20, RED[1] % 256 + 20))
    assert pixel[0] > 180 and pixel[2] < 60
    assert get("/tiles/4/0/0.jpg")[0] == 200 and get("/tiles/0/11/7.jpg")[0] == 200     # the clipped last tile
    for path in ("/tiles/5/0/0.jpg", "/tiles/0/12/0.jpg", "/tiles/0/0/8.jpg", "/nothing", "/../pixi.toml",
                 "/tiles/0/-1/0.jpg"):
        assert get(path)[0] == 404, path
    assert get("/overview.jpg")[0] == 200
    status, _, body = get("/api/detect?view=bad")
    assert status == 400 and "view" in json.loads(body)["error"]


def test_detect_endpoint_end_to_end_writes_nothing(served, raster):
    get, _ = served
    before = sorted(p.name for p in raster.parent.iterdir())
    url = "/api/detect?view=1600,850,1900,1050&level=1&prompt=blue"
    for _ in range(300):
        result = json.loads(get(url)[2])
        if result["model"]["state"] == "ready" and not result["pending"]:
            break
        time.sleep(0.02)
    assert [d["box"] for d in result["detections"]] == [list(BLUE)]
    assert sorted(p.name for p in raster.parent.iterdir()) == before


def test_only_8_bit_rasters_are_shown(tmp_path):
    path = tmp_path / "float.tif"
    with rasterio.open(path, "w", driver="GTiff", width=8, height=8, count=1, dtype="float32",
                       crs="EPSG:25832", transform=TRANSFORM) as dst:
        dst.write(np.zeros((1, 8, 8), dtype=np.float32))
    src = TifSource(path)
    with pytest.raises(ValueError, match="8-bit"):
        Tiles(src, Coverage(np.ones((1, 1)), 8, 8))
