"""The corridor road graph, on synthetic masks and rasters with stand-in segmenters (no GPU, no network)."""
import http.client
import io
import json
import math
import shutil
import threading

import numpy as np
import pyogrio
import pytest
import rasterio
from affine import Affine
from PIL import Image
from rasterio.enums import ColorInterp
from rasterio.features import rasterize
from tif_loader import TifSource

from raven_dashboard.road_tracking import grid
from raven_dashboard.road_tracking.analyzer import Analyzer
from raven_dashboard.road_tracking.grid import CORE, Chip, Coverage
from raven_dashboard.roadgraph import RoadGraph, build, multiscale, planned
from raven_dashboard.roadgraph.assign import assign_labels, quantify
from raven_dashboard.roadgraph.clean import clean_mask, road_mask
from raven_dashboard.roadgraph.graph import build_graph
from raven_dashboard.roadgraph.mosaic import build_mosaic
from raven_dashboard.roadgraph.raster import Frame, Validity, read_tif, write_tif
from raven_dashboard.roadgraph.stretches import split_graph
from raven_dashboard.roadgraph.trace import TraceConfig, trace
from raven_dashboard.server import Tiles, make_server
from raven_dashboard.road_tracking.tracker import RoadTracker
from test_tracking import arc, road

MPP = 0.1                                       # metres per mask pixel
RES = 0.025                                     # metres per raster pixel
TRANSFORM = Affine(RES, 0, 390000.0, 0, -RES, 5883000.0)


def graphed(mask, confidence=None):
    graph = build_graph(mask.astype(bool), MPP, confidence)
    stretches, nodes = split_graph(graph, MPP, confidence=confidence)
    labels = assign_labels(graph, stretches)
    quantify(stretches, labels, MPP, confidence)
    return graph, stretches, nodes, labels


def raster(path, width, height, boxes, valid=None):
    """An RGBA GeoTIFF: grey ground with red rectangles ``(x0, y0, x1, y1)`` standing for road."""
    data = np.zeros((4, height, width), np.uint8)
    data[:3], data[3] = 90, 255
    if valid is not None:
        data[3] = 0
        x0, y0, x1, y1 = valid
        data[3, y0:y1, x0:x1] = 255
    for x0, y0, x1, y1 in boxes:
        data[:3, y0:y1, x0:x1] = np.array((230, 10, 10), np.uint8)[:, None, None]
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=4, dtype="uint8", crs="EPSG:25832",
                       transform=TRANSFORM, tiled=True, blockxsize=256, blockysize=256, compress="deflate") as dst:
        dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha]
        dst.write(data)
    return path


class Red:
    """Calls red pixels road with score 90; optionally forgets a band along its own core edges."""

    def __init__(self, blind_edge=0, die_after=None):
        self.blind_edge, self.die_after, self.calls = blind_edge, die_after, 0

    def load(self):
        return "red stand-in"

    def segment(self, rgb, floor):
        if self.die_after is not None and self.calls >= self.die_after:
            raise KeyboardInterrupt
        self.calls += 1
        r, g, b = (rgb[..., c].astype(int) for c in range(3))
        out = np.zeros(rgb.shape[:2], np.uint8)
        out[(r > 150) & (g < 80) & (b < 80)] = 90
        if self.blind_edge:
            for edge in (grid.MARGIN, grid.MARGIN + grid.CORE):
                out[:, edge - self.blind_edge:edge + self.blind_edge] = 0
        return out


# ---------------------------------------------------------------- grid and mask cleaning
def test_the_shifted_grid_puts_the_seams_of_one_pass_inside_the_cores_of_the_other():
    coverage = Coverage(np.ones((10, 10)), 20_000, 12_000)
    plain = grid.shifted_chips(4, (0, 0), coverage)
    shifted = grid.shifted_chips(4, (0.5, 0.5), coverage)
    assert [c.core for c in plain][:2] == [Chip(4, 0, 0).core, Chip(4, 1, 0).core]
    seam = plain[0].core[2]
    holder = next(c for c in shifted if c.core[0] < seam < c.core[2])
    assert seam - holder.core[0] == holder.core[2] - seam == CORE * 2
    for chips in (plain, shifted):                                    # each pass tiles the raster
        seen = np.zeros((12_000 // 4, 20_000 // 4), int)
        for c in chips:
            x0, y0, x1, y1 = (max(0, v // 4) for v in c.core)
            seen[y0:y1, x0:x1] += 1
        assert (seen == 1).all()
    assert all(c.window[2] - c.window[0] == grid.CHIP * 4 for c in shifted)
    centred = grid.window_at(5000, 3000, 4)
    assert abs((centred.core[0] + centred.core[2]) / 2 - 5000) <= 4


def test_cleaning_fills_holes_bridges_gaps_and_drops_slivers_and_specks():
    mask = np.zeros((600, 800), bool)
    mask[100:150, 50:750] = True                       # a 5 m road
    mask[120:130, 200:210] = False                     # a small hole
    mask[100:150, 400:415] = False                     # a 1.5 m gap (a vehicle, a seam)
    mask[300:305, 50:750] = True                       # a 0.5 m sliver
    mask[400:440, 100:140] = True                      # 16 square metres
    valid = np.ones_like(mask)
    valid[:, 700:] = False
    out = clean_mask(mask, MPP, valid=valid)
    assert out[125, 205] and out[125, 407]
    assert not out[300:305].any() and not out[400:440].any()
    assert not out[:, 700:].any() and out[125, 60] and out[125, 690]
    assert np.array_equal(clean_mask(mask, MPP, valid=valid, tile=128), out)       # tiling changes nothing
    by_function = clean_mask(mask, MPP, valid=lambda r, c, h, w: valid[r:r + h, c:c + w])
    assert np.array_equal(by_function, out)


def test_road_mask_reads_a_confidence_tif(tmp_path):
    confidence = np.zeros((300, 300), np.uint8)
    confidence[100:160, 20:280] = 80
    confidence[200:260, 20:280] = 40
    write_tif(tmp_path / "c.tif", confidence, TRANSFORM @ Affine.scale(4), "EPSG:25832")
    mask, transform = road_mask(tmp_path / "c.tif", threshold=0.5)
    assert transform.a == pytest.approx(0.1) and mask[130, 150] and not mask[230, 150]
    assert np.array_equal(read_tif(tmp_path / "c.tif")[0], confidence)


# ---------------------------------------------------------------- graph and stretches
@pytest.mark.parametrize("name, lines, count", [
    ("straight road", [[(50, 380), (700, 380)]], 1),
    ("gentle bend of 20 degrees", [arc(100, 700, 600, -90, -70)], 1),
    ("right-angle turn", [[(50, 100), (400, 100), (400, 650)]], 2),
    ("T junction", [[(50, 380), (700, 380)], [(380, 380), (380, 700)]], 3),
    ("U turn", [[(100, 100), (600, 100), (600, 300), (100, 300)]], 3),
    ("long bend of 90 degrees", [arc(100, 700, 600, -90, 0)], 3),
    ("a stub shorter than a stretch", [[(50, 380), (700, 380)], [(380, 380), (380, 440)]], 1),
])
@pytest.mark.parametrize("noise", [0, 1.0])
def test_the_graph_splits_at_turns_and_junctions_only(name, lines, count, noise):
    mask = road(lines, noise=noise).astype(bool)
    _, stretches, nodes, labels = graphed(mask)
    assert len(stretches) == count, name
    assert [s.id for s in stretches] == list(range(1, count + 1))
    assert np.array_equal(labels > 0, mask)                      # every road pixel has a stretch, nothing else
    assert sum(s.pixel_count for s in stretches) == mask.sum()
    assert all(s.from_node in nodes and s.to_node in nodes for s in stretches)
    if noise == 0:
        assert all(3.5 < s.width_m < 4.6 for s in stretches)     # drawn 4.1 m wide


def test_junction_stretches_share_their_node():
    _, stretches, nodes, _ = graphed(road([[(50, 380), (700, 380)], [(380, 380), (380, 700)]]))
    junctions = [k for k, n in nodes.items() if n.kind == "junction"]
    assert len(junctions) == 1
    assert all(junctions[0] in (s.from_node, s.to_node) for s in stretches)


def test_a_ring_road_is_followed_all_the_way_round_and_cut_by_the_turn_rule():
    mask = road([arc(380, 380, 250, 0, 360, 200)]).astype(bool)
    graph, stretches, nodes, labels = graphed(mask)
    assert len(graph.edges) == 1 and graph.edges[0].a == graph.edges[0].b
    assert graph.edges[0].length_m == pytest.approx(2 * math.pi * 25, rel=0.1)
    assert 9 <= len(stretches) <= 14                             # 360 degrees at about 30 degrees each
    assert sum(s.length_m for s in stretches) == pytest.approx(2 * math.pi * 25, rel=0.08)
    assert [n.kind for n in nodes.values()].count("loop") == 1 and np.array_equal(labels > 0, mask)


def test_two_runs_give_identical_stretches_numbered_from_the_west():
    mask = road([[(400, 100), (700, 100)], [(50, 500), (300, 500), (300, 700)], arc(380, 380, 60, 0, 360)])
    first, second = graphed(mask), graphed(mask.copy())
    assert np.array_equal(first[3], second[3])
    table = lambda stretches: [(s.id, s.component, s.from_node, s.to_node, s.pixel_count, s.path.tolist())
                               for s in stretches]
    assert table(first[1]) == table(second[1])
    easting = {s.component: np.mean(np.nonzero(first[0].labels == s.component)[1]) for s in first[1]}
    assert [easting[c] for c in sorted(easting)] == sorted(easting.values())


# ---------------------------------------------------------------- mosaic and the whole build
@pytest.fixture
def long_road(tmp_path):
    """A 10 m road across three chip edges of level 2, with a 0.75 m interruption on the first."""
    seam = CORE * 2
    path = raster(tmp_path / "long.tif", 6000, 1200, [(200, 400, seam - 15, 600), (seam + 15, 400, 5800, 600)])
    source = TifSource(path, keep_open=4)
    yield source
    source.close()


def test_a_road_across_chip_edges_with_gaps_is_one_stretch(long_road, tmp_path):
    roads = build(long_road.path, tmp_path / "out", segmenter=Red(blind_edge=3), levels=(2,), trace=False,
                  progress=None)
    assert len(roads.stretches) == 1
    assert 128 < roads.stretches[0].length_m < (5800 - 200) * RES      # 140 m, less the thinned ends
    confidence = read_tif(tmp_path / "out" / "confidence.tif")[0]
    assert confidence[250, 2 * CORE] == 45                       # one pass missed this seam, the other did not
    assert confidence[250, 600] == 90
    unbridged = build(long_road.path, tmp_path / "raw", segmenter=Red(blind_edge=3), levels=(2,), trace=False,
                      close_m=0, progress=None)
    assert len(unbridged.stretches) > 1                          # it is the closing that repairs the road


def test_an_interrupted_mosaic_resumes_to_the_same_result(long_road, tmp_path):
    coverage = Coverage.from_source(long_road)
    whole = Red()
    stats = build_mosaic(long_road, coverage, whole, 2, tmp_path / "a.tif")
    assert whole.calls == stats["chips_total"] and not (tmp_path / "a.tif.work").exists()
    dying = Red(die_after=whole.calls // 2)
    with pytest.raises(KeyboardInterrupt):
        build_mosaic(long_road, coverage, dying, 2, tmp_path / "b.tif")
    assert not (tmp_path / "b.tif").exists()
    with pytest.raises(ValueError, match="other settings"):
        build_mosaic(long_road, coverage, Red(), 2, tmp_path / "b.tif", resume=True, floor=0.5)
    rest = Red()
    build_mosaic(long_road, coverage, rest, 2, tmp_path / "b.tif", resume=True)
    assert rest.calls == whole.calls - dying.calls
    assert np.array_equal(read_tif(tmp_path / "a.tif")[0], read_tif(tmp_path / "b.tif")[0])
    again = Red()
    assert build_mosaic(long_road, coverage, again, 2, tmp_path / "b.tif", resume=True)["reused"] and not again.calls


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """An L road and a separate straight one, built once through the whole pipeline."""
    folder = tmp_path_factory.mktemp("graph")
    path = raster(folder / "l.tif", 9000, 4000, [(600, 1500, 5000, 1700), (4800, 1500, 5000, 3400),
                                                  (6000, 1500, 8400, 1700)])
    build(path, folder / "out", segmenter=Red(), levels=(16, 4), progress=None)
    return path, folder / "out"


def test_the_build_writes_labels_polygons_and_statistics_that_agree(built):
    _, out = built
    roads = RoadGraph.load(out)
    labels = read_tif(out / "labels.tif")[0]
    mask = read_tif(out / "road_mask.tif")[0]
    assert labels.dtype == np.uint32 and len(roads.stretches) == 3
    assert np.array_equal(labels > 0, mask > 0)
    for s in roads.stretches:
        assert int((labels == s.id).sum()) == s.pixel_count
        assert s.area_m2 == pytest.approx(s.pixel_count * 0.01)
    meta, _, geometry, fields = pyogrio.raw.read(out / "road_graph.gpkg", layer="stretches")
    assert meta["crs"].endswith("25832") and len(geometry) == 3
    columns = dict(zip(meta["fields"], fields))
    assert columns["pixel_count"].tolist() == [s.pixel_count for s in roads.stretches]
    assert {"from_node", "to_node", "length_m", "mean_width_m", "area_m2", "mean_score"} <= set(columns)
    assert {name for name, _ in pyogrio.list_layers(out / "road_graph.gpkg")} == {"stretches", "centrelines", "nodes"}
    from raven_dashboard.roadgraph.assign import outlines
    with rasterio.open(out / "labels.tif") as src:
        shapes = outlines(labels.astype(np.int32), src.transform, 3)
        drawn = rasterize(((({"type": "MultiPolygon", "coordinates": p}), k) for k, p in shapes.items()),
                          out_shape=labels.shape, transform=src.transform, dtype="int32")
    assert ((drawn == labels) | (labels == 0)).sum() / labels.size > 0.999
    assert (drawn == labels)[labels > 0].mean() > 0.97
    stats = json.loads((out / "stats.json").read_text())
    assert stats["totals"]["stretches"] == 3 and "not measured" in stats["accuracy"]
    assert stats["chip_saving"]["fine_chips_run"] <= stats["chip_saving"]["fine_chips_full_grid"]
    assert (out / "confidence_L16.tif").exists() and read_tif(out / "agreement.tif")[0].max() == 2


def test_two_builds_are_identical(built, tmp_path):
    path, out = built
    build(path, tmp_path / "again", segmenter=Red(), levels=(16, 4), progress=None)
    first, second = (json.loads((f / "graph.json").read_text()) for f in (out, tmp_path / "again"))
    assert first["stretches"] == second["stretches"] and first["nodes"] == second["nodes"]


def test_the_graph_reports_tracks_with_the_tracker_keys(built):
    roads = RoadGraph.load(built[1])
    tracker = RoadTracker(CORE, RES)
    from raven_dashboard.road_tracking.turns import split_at_turns
    mask = road([[(50, 380), (700, 380)]])
    tracker.ingest(Chip(4, 0, 0), split_at_turns(mask, mask * 90, MPP))
    assert set(tracker.tracks()[0]) <= set(roads.tracks()[0])
    track = roads.tracks()[0]
    assert track["chips"] and all(c.startswith("4/") for c in track["chips"])
    E, N = track["lines"][0][0]
    assert 390000 < E < 390225 and 5882900 < N < 5883000
    assert roads.geojson()["crs"]["properties"]["name"].endswith("25832")


# ---------------------------------------------------------------- server
def serve(path, roads):
    source = TifSource(path, keep_open=2)
    coverage = Coverage.from_source(source)
    analyzer = Analyzer(source, coverage, Red())
    server = make_server(source, Tiles(source, coverage), analyzer, 0, roads=roads)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(url):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
        connection.request("GET", url)
        response = connection.getresponse()
        body = response.read()
        connection.close()
        return response.status, body

    def close():
        server.shutdown()
        server.server_close()
        source.close()

    return get, close


def decode(body):
    image = np.array(Image.open(io.BytesIO(body))).astype(int)
    return image[..., 0] + 256 * image[..., 1]


def test_graph_mode_serves_the_ids_of_the_label_raster(built):
    path, out = built
    labels = read_tif(out / "labels.tif")[0]
    get, close = serve(path, RoadGraph.load(out))
    before = sorted(p.name for p in out.iterdir())
    try:
        info = json.loads(get("/api/info")[1])
        assert info["segmenters"][0] == {"id": "graph", "name": "Road graph (precomputed)"}
        answer = json.loads(get("/api/segment?view=0,0,9000,4000&level=4")[1])       # graph is the default
        assert answer["segmenter"] == "graph" and answer["pending"] == 0 and answer["model"]["state"] == "ready"
        assert {c["state"] for c in answer["chips"]} == {"done"} and answer["masks"]
        seen = np.zeros_like(labels)
        for m in answer["masks"]:
            status, body = get(f"/instances/graph/{m['id']}.png")
            if status == 404:                                   # a listed square can turn out to be empty
                continue
            ids = decode(body)
            x0, y0 = m["core"][0] // 4, m["core"][1] // 4
            part = labels[y0:y0 + CORE, x0:x0 + CORE]
            assert np.array_equal(ids[:part.shape[0], :part.shape[1]], part)
            assert not ids[part.shape[0]:].any() and not ids[:, part.shape[1]:].any()
            grey = np.array(Image.open(io.BytesIO(get(f"/mask/graph/{m['id']}.png")[1])))
            assert np.array_equal(grey > 0, ids > 0)
            seen[y0:y0 + CORE, x0:x0 + CORE] = part
        assert np.array_equal(seen, labels)
        coarse = decode(get("/instances/graph/16/0/0.png")[1])
        assert set(np.unique(coarse)) == {0, 1, 2, 3}
        far = json.loads(get("/api/segment?view=-1000000,-1000000,1000000,1000000&level=auto&model=graph")[1])
        assert far["mode"] == "detail" and far["masks"]
        tracks = json.loads(get("/api/tracks")[1])
        assert tracks["segmenter"] == "graph" and len(tracks["tracks"]) == 3
        assert len(json.loads(get("/api/tracks.geojson?model=graph")[1])["features"]) == 3
        assert json.loads(get("/api/tracks?model=sam3")[1])["tracks"] == []          # the live mode is still there
        for url in ("/instances/graph/3/0/0.png", "/instances/graph/4/999/999.png", "/mask/graph/4/0/9.png"):
            assert get(url)[0] == 404, url
        assert sorted(p.name for p in out.iterdir()) == before                       # serving writes nothing
    finally:
        close()


def test_without_a_graph_the_graph_model_is_unknown(built):
    get, close = serve(built[0], None)
    try:
        assert "graph" not in json.dumps(json.loads(get("/api/info")[1])["segmenters"])
        assert get("/api/segment?view=0,0,500,500&model=graph")[0] == 400
        assert get("/api/tracks?model=graph")[0] == 400 and get("/instances/graph/4/0/0.png")[0] == 404
        assert json.loads(get("/api/segment?view=0,0,500,500")[1])["segmenter"] == "sam3"
    finally:
        close()


def test_a_graph_of_another_raster_is_refused(built, tmp_path):
    other = raster(tmp_path / "other.tif", 1000, 1000, [])
    with pytest.raises(ValueError, match="does not match"):
        serve(other, RoadGraph.load(built[1]))


def test_ids_above_255_survive_the_png(tmp_path):
    labels = np.zeros((CORE, CORE), np.uint32)
    labels[10:20, :] = 300
    labels[30:40, :] = 65000
    write_tif(tmp_path / "labels.tif", labels, TRANSFORM @ Affine.scale(4), "EPSG:25832")
    record = lambda k: {"id": k, "edge_id": 1, "index": 0, "component": 1, "from_node": 1, "to_node": 2,
                        "length_m": 1.0, "mean_width_m": 1.0, "area_m2": 1.0, "mean_score": 0.8, "pixel_count": 10,
                        "bridged_length_m": 0, "bridged_area_m2": 0, "path": [[0, 0], [1, 1]]}
    (tmp_path / "graph.json").write_text(json.dumps({
        "source": {"name": "x.tif", "width": CORE * 4, "height": CORE * 4, "crs": "EPSG:25832",
                   "transform": list(TRANSFORM)[:6], "resolution": RES},
        "frame": {"x0": 0, "y0": 0, "width": CORE, "height": CORE, "level": 4},
        "stretches": [record(300), record(65000)], "nodes": []}))
    roads = RoadGraph.load(tmp_path)
    assert np.array_equal(decode(roads.labels_png(Chip(4, 0, 0))), labels)
    assert set(np.unique(np.array(Image.open(io.BytesIO(roads.confidence_png(Chip(4, 0, 0))))))) == {0, 80}
    assert roads.labels_png(Chip(4, 5, 5)) is None


# ---------------------------------------------------------------- multi-scale (WP9)
def test_fusion_keeps_weakly_supported_fine_road_and_vetoes_unsupported_detections():
    fine_frame, coarse_frame = Frame(0, 0, 800, 400, 4), Frame(0, 0, 200, 100, 16)
    fine = np.zeros(fine_frame.shape, np.uint8)
    coarse = np.zeros(coarse_frame.shape, np.uint8)
    fine[100:120, 40:760] = 90                  # a thin road the coarse model only half sees
    coarse[23:32, 8:192] = 30
    fine[300:340, 300:340] = 95                 # a fine-only blob: a field, a shadow
    coarse[60:70, 5:60] = 90                    # a coarse-only region
    out, metrics = multiscale.fuse(fine, fine_frame, coarse, coarse_frame, t_fine=0.5, t_coarse_low=0.25)
    assert out[110, 400] and out[100:120, 60:740].all()
    assert not out[300:340, 300:340].any() and not out[240:280, 40:240].any()
    assert metrics["fine_with_coarse_support"] == pytest.approx(720 * 20 / (720 * 20 + 1600), abs=0.02)
    assert metrics["coarse_confirmed_by_fine"] == 0.0
    levels = multiscale.agreement([(coarse, coarse_frame), (fine, fine_frame)], fine_frame)
    assert levels[110, 400] == 1 and levels[320, 320] == 1 and levels[260, 100] == 1 and levels[0, 0] == 0
    coarse[23:32, 8:192] = 90
    assert multiscale.agreement([(coarse, coarse_frame), (fine, fine_frame)], fine_frame)[110, 400] == 2


def test_the_component_veto_keeps_a_half_supported_road_whole_and_still_drops_loners():
    fine_frame, coarse_frame = Frame(0, 0, 800, 400, 4), Frame(0, 0, 200, 100, 16)
    fine = np.zeros(fine_frame.shape, np.uint8)
    coarse = np.zeros(coarse_frame.shape, np.uint8)
    fine[100:140, 40:760] = 90
    coarse[25:30, 10:190] = 90                  # the coarse level sees only the upper half (the rest lies in shadow)
    fine[300:340, 300:340] = 95
    settings = dict(t_fine=0.5, t_coarse_low=0.25)
    pixel = multiscale.fuse(fine, fine_frame, coarse, coarse_frame, **settings)[0]
    piece, metrics = multiscale.fuse(fine, fine_frame, coarse, coarse_frame, veto="component", **settings)
    everything = multiscale.fuse(fine, fine_frame, coarse, coarse_frame, veto="none", **settings)[0]
    assert pixel[110, 400] and not pixel[135, 400] and not pixel[320, 320]
    assert piece[110, 400] and piece[135, 400] and not piece[320, 320] and metrics["veto"] == "component"
    assert np.array_equal(everything, fine >= 50)
    with pytest.raises(ValueError):
        multiscale.fuse(fine, fine_frame, coarse, coarse_frame, veto="maybe")


def test_fine_chips_run_only_near_coarse_roads(tmp_path):
    coarse_frame = Frame(0, 0, 4000, 2000, 16)
    coarse = np.zeros(coarse_frame.shape, np.uint8)
    coarse[100:115, 100:600] = 30
    area = multiscale.candidate_area(coarse, 0.4, t_coarse_low=0.25, buffer_m=30)
    assert area[107, 300] and area[107 + 70, 300] and not area[107 + 100, 300]
    coverage = Coverage(np.ones((10, 10)), 64_000, 32_000)
    every = grid.shifted_chips(4, (0, 0), coverage)
    near = [c for c in every if multiscale.chip_selector(area, coarse_frame)(c)]
    assert 0 < len(near) < len(every) / 10
    path = raster(tmp_path / "corner.tif", 24_000, 4000, [(500, 500, 4000, 700)])
    build(path, tmp_path / "out", segmenter=Red(), levels=(16, 4), trace=False, progress=None)
    saving = json.loads((tmp_path / "out" / "stats.json").read_text())["chip_saving"]
    assert saving["fine_chips_run"] < saving["fine_chips_full_grid"] / 2 and saving["saved_share"] > 0.5


# ---------------------------------------------------------------- road following (WP10)
def built_with_gap(tmp_path, gap_m, **options):
    gap = int(gap_m / RES)
    path = raster(tmp_path / "gap.tif", 10_000, 2400, [(800, 1000, 4000, 1200), (4000 + gap, 1000, 9000, 1200)])
    return build(path, tmp_path / "out", segmenter=Red(), levels=(4,), progress=None, **options), tmp_path / "out"


def test_a_short_occlusion_is_bridged_into_one_stretch_and_not_counted_as_area(tmp_path):
    roads, out = built_with_gap(tmp_path, 15)
    assert len(roads.stretches) == 1
    stretch = roads.stretches[0]
    assert (9000 - 800) * RES - 12 < stretch.length_m < (9000 - 800) * RES
    assert stretch.bridged_length_m == pytest.approx(15, abs=1.5)
    seen = ((4000 - 800) + (9000 - 4000 - 600)) * 200 * RES ** 2
    assert stretch.area_m2 == pytest.approx(seen, rel=0.03)
    assert stretch.bridged_area_m2 == pytest.approx(15 * 5, rel=0.25)
    assert set(np.unique(read_tif(out / "road_mask.tif")[0])) == {0, 1, 2}
    stats = json.loads((out / "stats.json").read_text())
    assert stats["trace"]["before"]["stretches"] == 2 and stats["trace"]["after"]["stretches"] == 1
    assert stats["trace"]["outcomes"]["bridged"] == 1


def test_a_long_gap_is_not_bridged_and_tracing_can_be_switched_off(tmp_path):
    roads, _ = built_with_gap(tmp_path, 40)
    assert len(roads.stretches) == 2 and not any(s.bridged_length_m for s in roads.stretches)
    off, out = built_with_gap(tmp_path / "..", 15, trace=False)
    assert len(off.stretches) == 2 and not (out / "trace_log.json").exists()


def followed(tmp_path, seen_boxes, mask_boxes, valid=None, **config):
    """Trace a mask (raster boxes) that knows less than the model sees."""
    path = raster(tmp_path / "t.tif", 8000, 8000, seen_boxes, valid)
    source = TifSource(path)
    frame = Frame.covering(source.width, source.height, 4)
    mask = np.zeros(frame.shape, bool)
    for x0, y0, x1, y1 in mask_boxes:
        mask[y0 // 4:y1 // 4, x0 // 4:x1 // 4] = True
    graph = build_graph(mask, MPP)
    validity = Validity(path, frame)
    result = trace(graph, mask, frame, source, Red(), validity, MPP, TraceConfig(**config))
    validity.close()
    source.close()
    full = mask | result.added | result.bridged
    rebuilt = build_graph(full, MPP)
    return result, split_graph(rebuilt, MPP)[0], full


L_ROAD = [(800, 1000, 5000, 1200), (4800, 1000, 5000, 6500)]
FIRST_LEG = [(800, 1000, 3200, 1200)]


def test_following_extends_around_a_turn_which_starts_a_new_stretch(tmp_path):
    result, stretches, mask = followed(tmp_path, L_ROAD, FIRST_LEG)
    assert result.added.sum() > 20_000 and len(stretches) == 2
    assert sum(s.length_m for s in stretches) == pytest.approx((4100 + 5400) * RES, rel=0.06)
    assert mask[6300 // 4, 4900 // 4] and not mask[3000 // 4, 3000 // 4]
    assert any(e["outcome"] == "extended" for e in result.log)
    assert result.log[-1]["outcome"] in ("stopped-no-road", "stopped-edge")


def test_a_dead_end_stops_cleanly(tmp_path):
    result, stretches, _ = followed(tmp_path, FIRST_LEG, FIRST_LEG)
    assert len(stretches) == 1 and not result.added.any() and not result.bridged.any()
    assert [e["outcome"] for e in result.log] == ["stopped-no-road"] * 2 and result.chips == 2


def test_following_is_deterministic_and_respects_its_budgets(tmp_path):
    first = followed(tmp_path, L_ROAD, FIRST_LEG)[0]
    second = followed(tmp_path, L_ROAD, FIRST_LEG)[0]
    assert np.array_equal(first.added, second.added) and first.log == second.log
    capped = followed(tmp_path, L_ROAD, FIRST_LEG, max_chips=1)[0]
    assert capped.chips == 1 and any(e["outcome"] == "stopped-budget" for e in capped.log)
    stepped = followed(tmp_path, L_ROAD, FIRST_LEG, max_steps=1)[0]
    assert any(e["outcome"] == "stopped-budget" for e in stepped.log)


def test_ends_at_the_data_edge_are_left_alone(tmp_path):
    result, _, _ = followed(tmp_path, L_ROAD, FIRST_LEG, valid=(780, 0, 3230, 8000))
    assert result.chips == 0 and {e["outcome"] for e in result.log} == {"stopped-edge"}
    assert not result.added.any()


# ---------------------------------------------------------------- design surfaces (LandXML)
def design_file(path, boxes, faces=None):
    """A LandXML mesh of flat rectangles given in raster pixels, written as northing easting elevation."""
    points, triangles = [], []
    for x0, y0, x1, y1 in boxes:
        first = len(points) + 1
        for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
            E, north = TRANSFORM @ (x, y)
            points.append(f'<P id="{len(points) + 1}">{north:.4f} {E:.4f} 2.5</P>')
        triangles += [f"<F>{first} {first + 1} {first + 2}</F>", f"<F>{first} {first + 2} {first + 3}</F>"]
    triangles += faces or []
    path.write_text('<?xml version="1.0"?><LandXML xmlns="http://www.landxml.org/schema/LandXML-1.2"><Surfaces>'
                    f'<Surface name="s"><Definition surfType="TIN"><Pnts>{"".join(points)}</Pnts>'
                    f'<Faces>{"".join(triangles)}</Faces></Definition></Surface></Surfaces></LandXML>')
    return path


PLAN = (500, 1400, 5200, 2600)                 # holds the west-east road, half of the leg south, and bare ground


def test_a_design_mesh_is_read_without_its_hidden_faces(built, tmp_path):
    from raven_dashboard.design import load_triangles
    source = TifSource(built[0])
    path = design_file(tmp_path / "d.xml", [PLAN], faces=['<F i="1">1 2 4</F>'])
    mesh = load_triangles(path, source)
    assert mesh.shape == (2, 3, 3)
    assert mesh[0, 0] == pytest.approx([*(TRANSFORM @ PLAN[:2]), 2.5], abs=1e-3)
    for content, message in (("<LandXML/>", "no triangle mesh"), ("<LandXML", "not readable")):
        (tmp_path / "bad.xml").write_text(content)
        with pytest.raises(ValueError, match=message):
            load_triangles(tmp_path / "bad.xml", source)
    with pytest.raises(ValueError, match="outside the raster"):
        load_triangles(design_file(tmp_path / "far.xml", [(10 ** 7, 10 ** 7, 10 ** 7 + 9, 10 ** 7 + 9)]), source)
    with pytest.raises(ValueError, match="three of its points"):
        load_triangles(design_file(tmp_path / "broken.xml", [PLAN], faces=["<F>1 2 99</F>"]), source)
    source.close()


def test_annotating_a_graph_reports_what_is_on_the_design_and_what_is_missing(built, tmp_path):
    path, out = built
    folder = tmp_path / "copy"
    shutil.copytree(out, folder)
    labels_before = read_tif(folder / "labels.tif")[0]
    source = TifSource(path)
    totals = planned.annotate(folder, source, design_file(tmp_path / "d.xml", [PLAN]))
    source.close()
    metre = lambda px: px * RES
    assert totals["planned_pavement_m2"] == pytest.approx(metre(4700) * metre(1200), rel=0.01)
    on_plan = 4400 * 200 + 200 * 900                                      # road pixels inside the rectangle
    assert totals["planned_seen_as_road_m2"] == pytest.approx(on_plan * RES ** 2, rel=0.03)
    assert totals["planned_seen_as_road_m2"] + totals["planned_not_seen_m2"] == pytest.approx(
        totals["planned_with_imagery_m2"], rel=0.001)
    assert totals["road_outside_design_m2"] == pytest.approx((200 * 800 + 2400 * 200) * RES ** 2, rel=0.03)
    roads = RoadGraph.load(folder)
    shares = sorted(s.design_share for s in roads.stretches)
    assert shares[0] == 0 and shares[2] > 0.99 and 0.4 < shares[1] < 0.65
    assert totals["stretches_on_design"] + totals["stretches_elsewhere"] == 3
    assert roads.summary()["design"]["file"] == "d.xml" and "design_share" in roads.tracks()[0]
    codes = read_tif(folder / "design.tif")[0]
    assert set(np.unique(codes)) == {0, 1, 2, 3}
    assert np.array_equal(read_tif(folder / "labels.tif")[0], labels_before)            # annotating changes no road
    meta, _, geometry, fields = pyogrio.raw.read(folder / "road_graph.gpkg", layer="design_not_seen")
    assert len(geometry) >= 1 and dict(zip(meta["fields"], fields))["area_m2"].max() > 500
    assert "design_share" in pyogrio.raw.read(folder / "road_graph.gpkg", layer="stretches")[0]["fields"]
    assert json.loads((folder / "stats.json").read_text())["design"] == roads.design
    roads.close()


def test_a_build_can_be_clipped_to_a_design_and_compared_with_it(built, tmp_path):
    design = design_file(tmp_path / "d.xml", [PLAN])
    roads = build(built[0], tmp_path / "clipped", segmenter=Red(), levels=(16, 4), progress=None,
                  design=design, clip_to=design, clip_buffer_m=0)
    labels = read_tif(tmp_path / "clipped" / "labels.tif")[0]
    rows, cols = np.nonzero(labels)
    assert cols.max() < PLAN[2] // 4 + 1 and rows.max() < PLAN[3] // 4 + 1
    assert all(s.design_share > 0.99 for s in roads.stretches) and roads.design["road_outside_design_m2"] < 2
    stats = json.loads((tmp_path / "clipped" / "stats.json").read_text())
    assert stats["parameters"]["clip_to"] == "d.xml" and stats["proxy_metrics"]["clip"]["removed_m2"] > 300
    grown = build(built[0], tmp_path / "grown", segmenter=Red(), levels=(4,), progress=None, clip_to=design,
                  clip_buffer_m=10)
    assert grown.summary()["area_m2"] > roads.summary()["area_m2"] + 30 and "design" not in grown.summary()
    with pytest.raises(ValueError, match="no triangle mesh"):
        (tmp_path / "empty.xml").write_text("<LandXML/>")
        build(built[0], tmp_path / "bad", segmenter=Red(die_after=0), design=tmp_path / "empty.xml", progress=None)
