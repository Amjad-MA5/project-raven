"""Turn splitting, track ids across chips, the model harness and the tracks API (synthetic data only)."""
import io
import math
import time

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

import rasterio
from affine import Affine
from rasterio.enums import ColorInterp
from tif_loader import TifSource

from raven_dashboard.road_tracking.analyzer import Analyzer
from raven_dashboard.road_tracking.grid import CORE, Chip, Coverage
from raven_dashboard.road_tracking.harness import PolygonRoadModel, RoadModel, check_model, rasterize_polygons
from raven_dashboard.road_tracking.tracker import RoadTracker
from raven_dashboard.road_tracking.turns import split_at_turns

MPP = 0.1                      # 10 cm per model pixel (detail level 4)


def road(lines, width=40, size=CORE, noise=0, seed=0):
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    for pts in lines:
        draw.line(pts, fill=1, width=1)
    dist = ndi.distance_transform_edt(np.array(img) == 0)
    if noise:
        dist = dist + ndi.gaussian_filter(np.random.default_rng(seed).normal(0, noise, dist.shape), 2) * 3
    return (dist <= width / 2).astype(np.uint8)


def arc(cx, cy, r, a0, a1, n=80):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * t / n)),
             cy + r * math.sin(math.radians(a0 + (a1 - a0) * t / n))) for t in range(n + 1)]


def split(mask):
    return split_at_turns(mask, mask * 90, MPP)


@pytest.mark.parametrize("name, lines, count", [
    ("straight road", [[(50, 380), (700, 380)]], 1),
    ("gentle bend of 20 degrees", [arc(100, 700, 600, -90, -70)], 1),
    ("right-angle turn", [[(50, 100), (400, 100), (400, 650)]], 2),
    ("T junction", [[(50, 380), (700, 380)], [(380, 380), (380, 700)]], 3),
    ("U turn", [[(100, 100), (600, 100), (600, 300), (100, 300)]], 3),
    ("long bend of 90 degrees", [arc(100, 700, 600, -90, 0)], 3),
])
def test_turns_and_junctions_start_new_instances(name, lines, count):
    result = split(road(lines))
    assert len(result.stretches) == count, name
    assert int((result.labels > 0).sum()) == int(road(lines).sum())             # same pixels, only relabelled


def test_a_ragged_straight_road_is_not_split():
    for seed in range(4):
        mask = road([[(50, 380), (700, 395)]], noise=1.0, seed=seed)
        assert len(split(mask).stretches) == 1


def test_separate_model_instances_stay_separate_and_turns_split_each():
    mask = road([[(50, 100), (700, 100)]]).astype(np.uint8)
    other = road([[(50, 500), (300, 500), (300, 700)]]).astype(np.uint8)
    labels = np.where(other > 0, 2, mask)
    result = split_at_turns(labels, labels * 50, MPP)
    assert len(result.stretches) == 3
    assert sorted({s.parent for s in result.stretches.values()}) == [1, 2]
    assert all(s.length_px > 0 for s in result.stretches.values())


def test_instance_labels_stay_within_uint8():
    rng = np.random.default_rng(1)
    mask = np.zeros((CORE, CORE), np.uint8)
    for y in range(10, CORE - 10, 6):
        mask[y:y + 3, 10:CORE - 10] = 1
    labels = np.where(mask > 0, (np.arange(CORE)[:, None] // 3 % 250) + 1, 0).astype(np.uint8)
    result = split_at_turns(labels, mask * 90, MPP)
    assert result.labels.dtype == np.uint8 and result.labels.max() <= 255


def chip_split(lines):
    mask = road(lines)
    return split(mask)


def test_a_road_crossing_a_chip_edge_keeps_one_track_and_a_turn_at_the_edge_does_not():
    tracker = RoadTracker(CORE, 0.025, (0.025, 0, 390000.0, 0, -0.025, 5883000.0))
    left = tracker.ingest(Chip(4, 0, 0), chip_split([[(100, 380), (CORE - 1, 380)]]))
    right = tracker.ingest(Chip(4, 1, 0), chip_split([[(0, 380), (500, 380)]]))
    assert left[1] == right[1]
    # below: a road that runs north-south along the shared edge is a different road
    below = tracker.ingest(Chip(4, 0, 1), chip_split([[(300, 0), (300, CORE - 1)]]))
    side = tracker.ingest(Chip(4, 1, 1), chip_split([[(0, 380), (500, 380)]]))
    assert below[1] != side[1]
    tracks = tracker.tracks()
    assert len({t["id"] for t in tracks}) == 3
    joined = next(t for t in tracks if t["id"] == left[1])
    assert joined["pieces"] == 2 and joined["length_m"] > 0.9 * (CORE + 400) * 0.1 * 0.8
    assert tracker.summary()["count"] == 3
    gj = tracker.geojson("EPSG:25832")
    assert gj["type"] == "FeatureCollection" and gj["features"][0]["geometry"]["type"] == "MultiLineString"
    x, y = gj["features"][0]["geometry"]["coordinates"][0][0]
    assert 390000 < x < 390400 and 5882800 < y < 5883000          # map coordinates, not pixels
    assert tracker.ingest(Chip(4, 0, 0), chip_split([[(100, 380), (CORE - 1, 380)]])) == left   # idempotent


def test_track_ids_are_stable_after_a_late_join():
    tracker = RoadTracker(CORE, 0.025)
    first = tracker.ingest(Chip(4, 0, 0), chip_split([[(100, 380), (CORE - 1, 380)]]))
    third = tracker.ingest(Chip(4, 2, 0), chip_split([[(0, 380), (500, 380)]]))
    assert first[1] != third[1]
    tracker.ingest(Chip(4, 1, 0), chip_split([[(0, 380), (CORE - 1, 380)]]))      # the middle chip joins both
    assert tracker.track_map(Chip(4, 0, 0))[1] == tracker.track_map(Chip(4, 2, 0))[1] == first[1]


class Outline(PolygonRoadModel):
    display_name = "Outline stand-in"

    def propose(self, rgb, floor):
        return [([(100, 100), (900, 100), (900, 140), (100, 140)], 0.9), ([(0, 0), (1, 1)], 0.9),
                ([(100, 500), (900, 500), (900, 540), (100, 540)], 0.2)]


def test_a_polygon_model_plugs_in_and_is_checked():
    model = Outline()
    assert isinstance(model, RoadModel)
    result = check_model(model)
    assert result.confidence.dtype == np.uint8 and set(np.unique(result.instances)) == {0, 1}   # degenerate and low-score outlines dropped
    assert result.confidence[120, 500] == 90
    seg = rasterize_polygons((50, 50), [([(5, 5), (40, 5), (40, 40)], 0.8)])
    assert seg.instances.max() == 1


def test_check_model_rejects_a_bad_output():
    class Bad:
        def load(self): return "x"
        def segment(self, rgb, floor): return np.zeros((10, 10), np.uint8)
    with pytest.raises(ValueError):
        check_model(Bad())
    with pytest.raises(TypeError):
        check_model(object())


@pytest.fixture
def l_road_source(tmp_path):
    data = np.zeros((4, 2000, 3000), np.uint8)
    data[:3], data[3] = 90, 255
    data[:3, 300:350, 200:1000] = np.array((230, 10, 10), np.uint8)[:, None, None]     # 20 m east-west bar
    data[:3, 300:1100, 950:1000] = np.array((230, 10, 10), np.uint8)[:, None, None]    # then a right-angle turn south
    path = tmp_path / "l.tif"
    with rasterio.open(path, "w", driver="GTiff", width=3000, height=2000, count=4, dtype="uint8", crs="EPSG:25832",
                       transform=Affine(0.025, 0, 390000.0, 0, -0.025, 5883000.0), tiled=True,
                       blockxsize=256, blockysize=256) as dst:
        dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha]
        dst.write(data)
    src = TifSource(path, keep_open=2)
    yield src
    src.close()


class Red:
    def load(self):
        return "red stand-in"

    def segment(self, rgb, floor):
        r, g, b = (rgb[..., c].astype(int) for c in range(3))
        out = np.zeros(rgb.shape[:2], np.uint8)
        out[(r > 150) & (g < 80) & (b < 80)] = 90
        return out                                              # one model instance for the whole L


def test_the_analyzer_splits_a_model_instance_at_the_turn_and_reports_tracks(l_road_source):
    analyzer = Analyzer(l_road_source, Coverage.from_source(l_road_source), Red()).start()
    try:
        view = (0, 0, 3000, 2000)
        end = time.monotonic() + 30
        while time.monotonic() < end:
            result = analyzer.request(view, 2)
            if result["model"]["state"] == "ready" and not result["pending"]:
                break
            time.sleep(0.05)
        tracks = analyzer.tracks("sam3")
        assert len(tracks) == 2                                 # the corner started a new instance
        assert result["summary"]["count"] == 2
        assert sorted(round(t["length_m"]) for t in tracks)[0] > 5
        mask = result["masks"][0]
        assert sorted(mask["tracks"].values()) == [t["id"] for t in tracks]
        labels = np.array(Image.open(io.BytesIO(analyzer.mask(Chip(2, 0, 0), instances=True))))
        assert set(np.unique(labels)) == {0, 1, 2}
        confidence = np.array(Image.open(io.BytesIO(analyzer.mask(Chip(2, 0, 0)))))
        assert ((confidence > 0) == (labels > 0)).all()         # splitting relabels; it never changes what is road
        gj = analyzer.geojson("sam3")
        assert len(gj["features"]) == 2 and gj["crs"]["properties"]["name"].endswith("25832")
    finally:
        analyzer.stop()
