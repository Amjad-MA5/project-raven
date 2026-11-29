"""Dashboard tests: a synthetic GeoTIFF and a stand-in segmenter (no torch, no network, no partner data)."""
import http.client
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import numpy as np
import pytest
import rasterio
from affine import Affine
from PIL import Image
from rasterio.enums import ColorInterp
from tif_loader import TifSource

from raven_dashboard.road_tracking import grid
from raven_dashboard.road_tracking.analyzer import Analyzer
from raven_dashboard.design import load_lines
from raven_dashboard.road_tracking.grid import CHIP, CORE, MARGIN, Chip, Coverage
from raven_dashboard.server import BadRequest, Tiles, make_server, parse_segment

WIDTH, HEIGHT, RES = 3000, 2000, 0.025
TRANSFORM = Affine(RES, 0, 390000.0, 0, -RES, 5883000.0)
FINE = grid.LEVELS[0]
# (x0, y0, x1, y1) in raster pixels. RED straddles the border x = CORE * FINE between two of the finest chips.
RED = (CORE * FINE - 30, 300, CORE * FINE + 50, 360)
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


class ColourSegmenter:
    """Calls red pixels road with score 90, blue pixels with score 40."""

    def __init__(self, fail_load=False, failures=0, delay=0.0):
        self.fail_load, self.failures, self.delay = fail_load, failures, delay
        self.calls = 0

    def load(self):
        if self.fail_load:
            raise RuntimeError("no model here")
        return "stand-in ready"

    def segment(self, rgb, floor):
        assert rgb.shape == (CHIP, CHIP, 3) and rgb.dtype == np.uint8 and floor == 0.3
        time.sleep(self.delay)
        self.calls += 1
        if self.calls <= self.failures:
            raise ValueError("boom")
        r, g, b = (rgb[..., c].astype(int) for c in range(3))
        confidence = np.zeros(rgb.shape[:2], dtype=np.uint8)
        confidence[(r > 150) & (g < 80) & (b < 80)] = 90
        confidence[(b > 150) & (r < 80) & (g < 80)] = 40
        return confidence


@pytest.fixture
def source(raster):
    src = TifSource(raster, keep_open=2)
    yield src
    src.close()


@pytest.fixture
def coverage(source):
    return Coverage.from_source(source)


def finished(analyzer, view, level=FINE, timeout=20):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = analyzer.request(view, level)
        if result["model"]["state"] == "ready" and not result["pending"]:
            return result
        time.sleep(0.02)
    raise AssertionError(f"not finished: {result}")


def stitched(analyzer, masks):
    """All listed masks pasted into one raster-sized image."""
    full = np.zeros((HEIGHT + CORE * 16, WIDTH + CORE * 16), dtype=np.uint8)
    for m in masks:
        level, i, j = map(int, m["id"].split("/"))
        grey = np.array(Image.open(io.BytesIO(analyzer.mask(Chip(level, i, j)))))
        assert grey.shape == (CORE, CORE) and grey.dtype == np.uint8
        x0, y0, x1, y1 = m["core"]
        big = grey.repeat(level, axis=0).repeat(level, axis=1)
        assert not (full[y0:y1, x0:x1] & big).any()                  # cores never overlap
        full[y0:y1, x0:x1] = big
    return full[:HEIGHT, :WIDTH]


def box_of(mask):
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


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


def test_plan_view_picks_detail_by_size_and_skips_empty(coverage):
    assert grid.plan_view((0, 0, 500, 500), coverage) == (2, [Chip(2, 0, 0)])
    level, chips = grid.plan_view((0, 0, WIDTH, HEIGHT), coverage)
    assert level == 2 and len(chips) == 4                                   # 2 x 2 chips have data
    nothing = Coverage(np.zeros((10, 10)), WIDTH, HEIGHT)
    assert grid.plan_view((0, 0, 500, 500), nothing, 2) == (2, [])
    huge = Coverage(np.ones((100, 100)), 1_000_000, 1_000_000)
    assert grid.plan_view((0, 0, 1_000_000, 1_000_000), huge) == (None, [])
    assert grid.plan_view((0, 0, 1_000_000, 1_000_000), huge, 16) == (None, [])
    assert grid.plan_view((0, 0, 8000, 6000), huge)[0] == 4
    assert grid.plan_view((-900, -900, -100, -100), coverage, 2) == (2, [])


def test_a_whole_corridor_is_segmented_at_the_coarsest_level():
    """A large raster that is mostly empty: far too many squares by size, few with data."""
    mask = np.zeros((100, 100), dtype=bool)
    mask[np.arange(100), np.arange(100)] = True
    corridor = Coverage(mask, 111_000, 111_000)
    level, chips = grid.plan_view((-20_000, 0, 130_000, 111_000), corridor)
    assert level == 16 and 0 < len(chips) <= grid.MAX_CHIPS


def test_panning_never_changes_the_automatic_level():
    everywhere = Coverage(np.ones((10, 10)), 100_000, 100_000)
    for width in (900, 1700, 2500, 4500, 9000, 12_000):
        levels = {grid.plan_view((x, x / 3, x + width, x / 3 + width * 0.7), everywhere)[0]
                  for x in range(3000, 6100, 97)}
        assert len(levels) == 1, (width, levels)


def test_chips_are_ordered_from_the_centre_and_ring_surrounds_them():
    everywhere = Coverage(np.ones((10, 10)), 100_000, 100_000)
    step = CORE * 2
    _, chips = grid.plan_view((0, 0, 3 * step, step), everywhere, 2)
    assert chips[0] == Chip(2, 1, 0)
    around = grid.ring(chips, everywhere)
    assert around and not set(around) & set(chips) and all(c.i >= 0 and c.j >= 0 for c in around)


# ---------------------------------------------------------------- analyzer
def test_masks_of_neighbouring_chips_stitch_exactly(source, coverage):
    analyzer = Analyzer(source, coverage, ColourSegmenter()).start()
    try:
        result = finished(analyzer, (0, 0, 2 * CORE * FINE, 500))
        assert [m["id"] for m in sorted(result["masks"], key=lambda m: m["id"])] == ["2/0/0", "2/1/0"]
        full = stitched(analyzer, result["masks"])
        expected = np.zeros_like(full)
        expected[RED[1]:RED[3], RED[0]:RED[2]] = 90
        expected[BLUE[1]:BLUE[3], BLUE[0]:BLUE[2]] = 40
        assert np.array_equal(full, expected)
    finally:
        analyzer.stop()


@pytest.mark.parametrize("level", grid.LEVELS)
def test_every_level_places_the_mask_correctly(source, coverage, level):
    analyzer = Analyzer(source, coverage, ColourSegmenter()).start()
    try:
        result = finished(analyzer, (1500, 700, 2000, 1100), level)
        full = stitched(analyzer, result["masks"])
        assert np.abs(np.array(box_of(full == 40)) - BLUE).max() <= level
    finally:
        analyzer.stop()


def test_pixels_without_data_are_never_road(source, coverage):
    class Everything(ColourSegmenter):
        def segment(self, rgb, floor):
            return np.full(rgb.shape[:2], 80, dtype=np.uint8)

    analyzer = Analyzer(source, coverage, Everything()).start()
    try:
        result = finished(analyzer, (0, 0, WIDTH, HEIGHT))
        full = stitched(analyzer, result["masks"])
        assert (full[:, :2400] == 80).all() and not full[:, 2400:].any()
    finally:
        analyzer.stop()


def test_results_are_cached_and_squares_without_road_have_no_mask(source, coverage):
    segmenter = ColourSegmenter()
    analyzer = Analyzer(source, coverage, segmenter).start()
    try:
        view = (0, 0, 500, 500)
        finished(analyzer, view)
        time.sleep(0.5)                                      # the surrounding chips are segmented ahead
        before = segmenter.calls
        again = analyzer.request(view, FINE)
        assert again["pending"] == 0 and again["chips"][0]["state"] == "done"
        time.sleep(0.2)
        assert segmenter.calls == before
        empty = analyzer.request((100, 1600, 400, 1900), FINE)   # no colour there
        assert empty["pending"] == 0 and empty["masks"] == [] and analyzer.mask(Chip(FINE, 0, 1)) is None
    finally:
        analyzer.stop()


def test_a_new_view_takes_over(source):
    everywhere = Coverage(np.ones((10, 10)), WIDTH * 20, HEIGHT * 20)
    segmenter = ColourSegmenter(delay=0.15)
    analyzer = Analyzer(source, everywhere, segmenter).start()
    try:
        analyzer.request((20_000, 10_000, 30_000, 16_000), FINE)
        time.sleep(0.2)
        started = segmenter.calls
        result = finished(analyzer, (1600, 850, 1900, 1050))
        assert len(result["masks"]) == 1
        assert segmenter.calls - started <= 3                # not the old view's queue first
    finally:
        analyzer.stop()


def test_zoomed_out_lists_what_was_found(source, coverage):
    analyzer = Analyzer(source, coverage, ColourSegmenter()).start()
    try:
        finished(analyzer, (1500, 700, 2000, 1100))
        analyzer.coverage = Coverage(np.ones((10, 10)), 10 ** 7, 10 ** 7)
        result = analyzer.request((0, 0, 10 ** 7, 10 ** 7))
        assert result["mode"] == "overview" and result["masks"]
        assert all(analyzer.mask(Chip(*map(int, m["id"].split("/")))) for m in result["masks"])
    finally:
        analyzer.stop()


def test_model_load_failure_is_reported(source, coverage):
    analyzer = Analyzer(source, coverage, ColourSegmenter(fail_load=True)).start()
    try:
        analyzer._thread.join(timeout=5)
        result = analyzer.request((0, 0, 500, 500))
        assert result["model"] == {"state": "error", "message": "no model here"} and result["pending"] == 0
    finally:
        analyzer.stop()


def test_a_failed_chip_is_reported_without_a_retry_storm(source, coverage):
    segmenter = ColourSegmenter(failures=1000)
    analyzer = Analyzer(source, coverage, segmenter).start()
    try:
        view = (0, 0, 500, 500)
        result = finished(analyzer, view)
        assert result["chips"][0]["state"] == "failed" and "see the server log" in result["error"]
        time.sleep(0.3)
        analyzer.request(view, FINE)
        time.sleep(0.3)
        assert segmenter.calls <= 4                          # once per chip: this one and its neighbours
    finally:
        analyzer.stop()


# ---------------------------------------------------------------- server
@pytest.mark.parametrize("query", [
    "", "view=1,2,3", "view=0,0,0,5", "view=0,0,nan,5", "view=a,b,c,d", "view=0,0,5,5&level=1",
    "view=0,0,5,5&other=1", "view=0,0,5,5&prompt=car", "view=0,0,5,5&a=1&b=2&c=3&d=4",
])
def test_bad_segment_requests_are_refused(query):
    with pytest.raises(BadRequest):
        parse_segment(query)


def test_segment_requests_are_parsed():
    assert parse_segment("view=0,0,5,5") == ((0, 0, 5, 5), None)
    assert parse_segment("view=-1,0,5,5&level=16") == ((-1, 0, 5, 5), 16)


@pytest.fixture
def served(source, coverage):
    analyzer = Analyzer(source, coverage, ColourSegmenter()).start()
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
    assert (info["width"], info["height"], info["max_level"], info["prompt"]) == (WIDTH, HEIGHT, 4, "road")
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
    status, _, body = get("/api/segment?view=bad")
    assert status == 400 and "view" in json.loads(body)["error"]


def test_segment_and_mask_endpoints_end_to_end_write_nothing(served, raster):
    get, _ = served
    before = sorted(p.name for p in raster.parent.iterdir())
    assert get("/mask/2/1/0.png")[0] == 404                       # not segmented yet
    for _ in range(300):
        result = json.loads(get("/api/segment?view=1600,850,1900,1050&level=2")[2])
        if result["model"]["state"] == "ready" and not result["pending"]:
            break
        time.sleep(0.02)
    (mask,) = result["masks"]
    status, headers, body = get(f"/mask/{mask['id']}.png")
    assert status == 200 and headers["Content-Type"] == "image/png"
    assert set(np.unique(np.array(Image.open(io.BytesIO(body))))) == {0, 40, 90}    # blue, and part of red
    for path in ("/mask/3/0/0.png", "/mask/2/999/999.png", "/mask/2/-1/0.png"):
        assert get(path)[0] == 404, path
    assert sorted(p.name for p in raster.parent.iterdir()) == before


# ---------------------------------------------------------------- design lines
def landxml(path, boundary, breakline, definition=True):
    """A tiny LandXML surface; points are given as raster pixels and written as northing easting elevation."""
    def points(pixels):
        out = []
        for x, y in pixels:
            easting, northing = TRANSFORM @ (x, y)
            out.append(f"{northing:.4f} {easting:.4f} 5.0")
        return " ".join(out)

    surface = (f'<SourceData><Boundaries><Boundary bndType="outer"><PntList3D>{points(boundary)}</PntList3D></Boundary>'
               f'</Boundaries><Breaklines><Breakline><PntList3D>{points(breakline)}</PntList3D></Breakline>'
               f'</Breaklines></SourceData>')
    mesh = '<Definition surfType="TIN"><Pnts/><Faces/></Definition>' if definition else ""
    path.write_text('<?xml version="1.0" encoding="ISO-8859-1"?><LandXML xmlns="http://www.landxml.org/schema/LandXML-1.2">'
                    f'<Surfaces><Surface name="a">{surface}{mesh}</Surface><Surface name="lines">{surface}</Surface>'
                    '</Surfaces></LandXML>')
    return path


def test_design_lines_are_placed_on_the_raster(source, tmp_path):
    corners, middle = [(100, 200), (900, 200), (900, 600), (100, 600)], [(100, 400), (900, 450)]
    lines = load_lines(landxml(tmp_path / "okd.xml", corners, middle), source)
    assert [line["kind"] for line in lines] == ["boundary", "breakline"]       # the copy without a mesh is skipped
    assert np.allclose(lines[0]["points"], corners + corners[:1], atol=0.11)   # a boundary is closed
    assert np.allclose(lines[1]["points"], middle, atol=0.11)


@pytest.mark.parametrize("content, message", [
    ("<LandXML", "not readable"),
    ("<LandXML/>", "no surface boundaries"),
    ('<LandXML><Surface><Definition/><Breakline><PntList3D>1 2 3 4</PntList3D></Breakline></Surface></LandXML>', "triples"),
    ('<LandXML><Surface><Definition/><Breakline><PntList3D>1 2 3 4 5 6</PntList3D></Breakline></Surface></LandXML>', "outside"),
])
def test_unusable_design_files_are_refused(source, tmp_path, content, message):
    path = tmp_path / "bad.xml"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        load_lines(path, source)


def test_server_serves_the_design_only_when_it_has_one(served, source, coverage, tmp_path):
    get, _ = served
    assert json.loads(get("/api/info")[2])["design"] is None and get("/api/design")[0] == 404
    lines = load_lines(landxml(tmp_path / "okd.xml", [(1, 1), (9, 1), (9, 9)], [(1, 5), (9, 5)]), source)
    server = make_server(source, Tiles(source, coverage), Analyzer(source, coverage, ColourSegmenter()), 0,
                         {"name": "okd.xml", "lines": lines})
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        def fetch(path):
            connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
            connection.request("GET", path)
            response = connection.getresponse()
            body = response.read()
            connection.close()
            return response.status, json.loads(body)

        assert fetch("/api/info")[1]["design"] == {"name": "okd.xml"}
        assert fetch("/api/design") == (200, {"name": "okd.xml", "lines": lines})
    finally:
        server.shutdown()
        server.server_close()


def test_only_8_bit_rasters_are_shown(tmp_path):
    path = tmp_path / "float.tif"
    with rasterio.open(path, "w", driver="GTiff", width=8, height=8, count=1, dtype="float32",
                       crs="EPSG:25832", transform=TRANSFORM) as dst:
        dst.write(np.zeros((1, 8, 8), dtype=np.float32))
    src = TifSource(path)
    with pytest.raises(ValueError, match="8-bit"):
        Tiles(src, Coverage(np.ones((1, 1)), 8, 8))


def test_swipe_serves_each_surveys_mask_on_the_latest_grid(source, coverage, tmp_path):
    from raven_dashboard.comparison import AlignedEarlierSource, SurveyComparison

    path = tmp_path / "earlier.tif"
    offset = 400
    with rasterio.open(source.path) as original:
        profile = original.profile
        profile.update(transform=TRANSFORM @ Affine.translation(offset, 0))
        with rasterio.open(path, "w", **profile) as dst:
            dst.colorinterp = original.colorinterp
            dst.write(original.read())

    earlier = TifSource(path)
    comparison = SurveyComparison(source, earlier, 256)
    aligned = AlignedEarlierSource(comparison)
    model = ColourSegmenter()
    latest_analyzer = Analyzer(source, coverage, model).start()
    earlier_analyzer = Analyzer(aligned, Coverage.from_source(aligned), model).start()
    server = make_server(source, Tiles(source, coverage), latest_analyzer, 0,
                         comparison=comparison, earlier_analyzer=earlier_analyzer)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(url):
        with closing(http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)) as connection:
            connection.request("GET", url)
            response = connection.getresponse()
            return response.status, response.read()

    try:
        assert json.loads(get("/api/info")[1])["comparison"]["live_earlier"]
        query = "/api/segment?view=0,0,2900,1800&level=4&model=sam3"
        assert "earlier" not in json.loads(get(query)[1])
        deadline = time.monotonic() + 10
        while True:
            code, body = get(query + "&swipe=1")
            assert code == 200
            result = json.loads(body)
            if not result["pending"] and not result["earlier"]["pending"]:
                break
            assert time.monotonic() < deadline
            time.sleep(0.02)

        chip_id = result["masks"][0]["id"]
        assert chip_id in {mask["id"] for mask in result["earlier"]["masks"]}
        for prefix, shift in (("", 0), ("/earlier", offset)):
            status, png = get(f"{prefix}/mask/sam3/{chip_id}.png")
            assert status == 200
            scores = np.array(Image.open(io.BytesIO(png)))
            x, y = BLUE[:2]
            level = int(chip_id.split("/")[0])
            assert scores[(y + 20) // level, (x + shift + 20) // level] == 40
            assert scores[(y + 20) // level, (x + offset - shift + 20) // level] == 0
    finally:
        server.shutdown()
        server.server_close()
        earlier_analyzer.stop()
        latest_analyzer.stop()
        earlier.close()
