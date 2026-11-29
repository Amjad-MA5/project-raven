"""SegFly + 3D model and the plumbing it needs (geo-aware models, extra layers, model totals, preferred model).

No partner data and no torch: a synthetic GeoTIFF and stand-ins. The veto test runs raven's own ``fuse`` when the
raven checkout is on RAVEN_ROOT and is skipped otherwise.
"""
import http.client
import io
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from affine import Affine
from PIL import Image
from rasterio.enums import ColorInterp
from tif_loader import TifSource

from raven_dashboard.road_tracking import grid
from raven_dashboard.road_tracking.analyzer import Analyzer
from raven_dashboard.road_tracking.detector import RoadSegmentation
from raven_dashboard.road_tracking.grid import CHIP, CORE, MARGIN, Chip, Coverage
from raven_dashboard.road_tracking.segfly3d import (SegFly3DRoad, chip_cells, read_window, road_confidence,
                                                    road_instances, survey_date)
from raven_dashboard.server import BadRequest, Tiles, make_server, parse_segment

WIDTH, HEIGHT, RES = 3000, 2000, 0.025
TRANSFORM = Affine(RES, 0, 390000.0, 0, -RES, 5883000.0)
ROAD = (300, 300, 900, 360)               # x0, y0, x1, y1 raster pixels, red
DATES = ["2025-01-22", "2026-01-15", "2026-11-05"]


@pytest.fixture(scope="module")
def raster(tmp_path_factory):
    path = tmp_path_factory.mktemp("segfly3d") / "K158_2026-11-05.tif"
    data = np.zeros((4, HEIGHT, WIDTH), dtype=np.uint8)
    data[:3] = 90
    data[3, :, :2400] = 255
    x0, y0, x1, y1 = ROAD
    data[:3, y0:y1, x0:x1] = np.array([230, 10, 10], np.uint8)[:, None, None]
    with rasterio.open(path, "w", driver="GTiff", width=WIDTH, height=HEIGHT, count=4, dtype="uint8",
                       crs="EPSG:25832", transform=TRANSFORM, tiled=True, blockxsize=256, blockysize=256) as dst:
        dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha]
        dst.write(data)
    return path


@pytest.fixture
def source(raster):
    src = TifSource(raster, keep_open=2)
    yield src
    src.close()


@pytest.fixture
def coverage(source):
    return Coverage.from_source(source)


class GeoStandIn:
    """A geo-aware model: red is road; the left half of the raster is 'state 10', the rest 'state 31'."""
    display_name = "geo stand-in"
    layers = {"state": {"title": "Build state", "classes": {"10": {"name": "asphalt_finished", "colour": "#1e6eff"},
                                                           "31": {"name": "subgrade_reached", "colour": "#b4783c"}}}}

    def __init__(self):
        self.seen = []

    def load(self):
        return "geo ready"

    def segment(self, rgb, floor):
        raise AssertionError("a model with segment_window must not be called through segment")

    def segment_window(self, source, chip, rgb, valid, floor):
        self.seen.append((chip, source.path))
        r, g = rgb[..., 0].astype(int), rgb[..., 1].astype(int)
        road = (r > 150) & (g < 80)
        confidence = np.where(road, 80, 0).astype(np.uint8)
        x0 = chip.window[0]
        cols = x0 + (np.arange(CHIP) + 0.5) * chip.level
        state = np.where(cols[None, :] < WIDTH / 2, 10, 31).repeat(CHIP, 0).astype(np.uint8)
        return RoadSegmentation(confidence, road.astype(np.uint8), None, {"state": state})

    def summary(self, level):
        return {"level": level, "chips": len(self.seen)}


def finished(analyzer, view, level, model, timeout=20):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = analyzer.request(view, level, model)
        if result["model"]["state"] == "ready" and not result["pending"]:
            return result
        time.sleep(0.02)
    raise AssertionError(f"not finished: {result}")


# ---------------------------------------------------------------- pure helpers
def test_survey_date_from_file_names():
    assert survey_date("24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff", DATES) == "2026-11-05"
    assert survey_date("24_0698_VerlegungK158_260115_Bestand_GeoTIFF.tiff", DATES) == "2026-01-15"
    assert survey_date("K158_2026-11-05.tif", DATES) == "2026-11-05"
    assert survey_date("K158_2026-11-06.tif", DATES) is None             # no raven flight that day
    assert survey_date("ortho.tif", DATES) is None


def test_chip_pixels_map_to_the_right_grid_cells():
    # 0.5 m grid whose top-left corner is the raster's; one chip pixel at level 4 is 0.1 m
    cells = (390000.0, 5883000.0, 0.5, 100, 200)
    chip = Chip(4, 0, 0)
    rows, cols, ok = chip_cells(tuple(TRANSFORM)[:6], chip.window, CHIP, cells)
    x0, y0 = chip.window[:2]                                           # (-504, -504): starts outside the grid
    assert not ok[0, 0] and ok[MARGIN + 1, MARGIN + 1]
    u, v = 700, 300                                                    # a chip pixel inside the grid
    E = 390000.0 + (x0 + (u + 0.5) * 4) * RES
    N = 5883000.0 - (y0 + (v + 0.5) * 4) * RES
    assert cols[v, u] == int((E - 390000.0) // 0.5) and rows[v, u] == int((5883000.0 - N) // 0.5)
    assert rows.min() >= 0 and cols.max() < 200                       # clipped indices are always usable


def test_paved_pixels_are_vetoed_only_on_the_planned_pavement():
    material = np.array([[0, 0, 0, 1]], np.uint8)                       # paved, paved, paved, gravel
    prob = np.array([[0.9, 0.8, 0.7, 0.9]])
    fused = np.array([[10, 12, 12, 20]], np.uint8)                       # finished, paved-at-base-top x2, base
    on_pavement = np.array([[True, True, False, True]])
    confidence, vetoed = road_confidence(prob, material, fused, on_pavement, [12, 13, 60])
    assert confidence.tolist() == [[90, 0, 70, 0]]
    assert vetoed.tolist() == [[False, True, False, False]]


def test_road_instances_are_components_without_specks():
    road = np.zeros((20, 20), bool)
    road[1:3, 1:15] = True                                             # 28 px
    road[10:18, 10:12] = True                                          # 16 px
    road[19, 0] = True                                                 # speck
    labels = road_instances(road, min_pixels=5)
    assert labels.dtype == np.uint8 and set(np.unique(labels)) == {0, 1, 2}
    assert (labels[1:3, 1:15] == 1).all() and (labels[10:18, 10:12] == 2).all() and labels[19, 0] == 0


def test_windows_are_read_finer_than_the_chip(source):
    chip = Chip(2, 0, 0)
    rgb, valid = read_window(source, chip.window, 2 * CHIP)            # 2.5 cm: every raster pixel
    x0, y0 = chip.window[:2]
    rx0, ry0, rx1, ry1 = ROAD
    assert (rgb[ry0 - y0 + 5, rx0 - x0 + 5] == [230, 10, 10]).all()
    assert not valid[0, 0] and valid[-y0 + 1, -x0 + 1]


def test_unconfigured_model_explains_how_to_start():
    model = SegFly3DRoad(None)
    model.raven_root = None
    with pytest.raises(RuntimeError, match="--raven"):
        model.load()
    with pytest.raises(RuntimeError, match="raven/surface_fusion.py"):
        SegFly3DRoad("/nonexistent").load()


# ---------------------------------------------------------------- analyzer and server plumbing
def test_geo_aware_models_get_the_chip_and_return_layers(source, coverage):
    geo = GeoStandIn()
    analyzer = Analyzer(source, coverage, GeoStandIn(), segmenters={"geo": geo}, preload="geo").start()
    try:
        view = (0, 0, 1500, 800)
        result = finished(analyzer, view, 2, "geo")
        assert geo.seen and all(path == source.path for _, path in geo.seen)
        assert result["extra"] == {"level": 2, "chips": len(geo.seen)}
        assert result["masks"]
        for entry in result["chips"]:
            level, i, j = map(int, entry["id"].split("/"))
            png = analyzer.layer(Chip(level, i, j), "geo", "state")
            assert png is not None                                    # state everywhere with data
            state = np.array(Image.open(io.BytesIO(png)))
            assert state.shape == (CORE, CORE) and set(np.unique(state)) <= {0, 10, 31}
        assert analyzer.layer(Chip(2, 0, 0), "geo", "nope") is None
        assert analyzer.tracks("geo")                                  # road still goes through the tracker
    finally:
        analyzer.stop()


def test_a_chip_with_a_state_but_no_road_is_kept(source, coverage):
    geo = GeoStandIn()
    analyzer = Analyzer(source, coverage, GeoStandIn(), segmenters={"geo": geo}, preload="geo").start()
    try:
        result = finished(analyzer, (1600, 1200, 2300, 1900), 2, "geo")   # no red here
        ids = {m["id"] for m in result["masks"]}
        assert ids and all(analyzer.layer(Chip(*map(int, i.split("/"))), "geo", "state") for i in ids)
        assert all(not m["tracks"] for m in result["masks"])
    finally:
        analyzer.stop()


def test_unknown_preload_is_refused(source, coverage):
    with pytest.raises(ValueError):
        Analyzer(source, coverage, GeoStandIn(), preload="segfly3d")


def test_model_ids_are_checked_by_the_server_not_the_parser():
    assert parse_segment("view=0,0,5,5&model=segfly3d") == ((0, 0, 5, 5), None)
    for bad in ("view=0,0,5,5&model=../x", "view=0,0,5,5&model=" + "a" * 40, "view=0,0,5,5&model=A"):
        with pytest.raises(BadRequest):
            parse_segment(bad)


@pytest.fixture
def served(source, coverage):
    analyzer = Analyzer(source, coverage, GeoStandIn(), segmenters={"segfly3d": GeoStandIn()},
                        preload="segfly3d").start()
    server = make_server(source, Tiles(source, coverage), analyzer, 0, prefer="segfly3d")
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(path):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        connection.request("GET", path, headers={"Host": "localhost"})
        response = connection.getresponse()
        body = response.read()
        connection.close()
        return response.status, body

    yield get
    server.shutdown()
    server.server_close()
    analyzer.stop()


def test_preferred_model_is_first_and_serves_its_layer(served):
    get = served
    status, body = get("/api/info")
    info = json.loads(body)
    assert status == 200 and info["segmenters"][0]["id"] == "segfly3d"
    assert info["segmenters"][0]["layers"]["state"]["classes"]["10"]["name"] == "asphalt_finished"
    view = "0,0,1500,800"
    end = time.monotonic() + 20
    while True:
        status, body = get(f"/api/segment?view={view}&level=2")         # the preferred model is the default
        result = json.loads(body)
        assert status == 200 and result["segmenter"] == "segfly3d"
        if result["model"]["state"] == "ready" and not result["pending"]:
            break
        assert time.monotonic() < end
        time.sleep(0.05)
    chip = result["masks"][0]["id"]
    status, png = get(f"/layer/segfly3d/state/{chip}.png")
    assert status == 200 and np.array(Image.open(io.BytesIO(png))).shape == (CORE, CORE)
    assert get(f"/layer/segfly3d/other/{chip}.png")[0] == 404
    assert get(f"/layer/nomodel/state/{chip}.png")[0] == 404
    assert get(f"/api/segment?view={view}&level=2&model=nomodel")[0] == 400


# ---------------------------------------------------------------- the real fusion lookup (needs raven)
RAVEN = os.environ.get("RAVEN_ROOT")


@pytest.mark.skipif(not RAVEN or not (Path(RAVEN) / "raven" / "surface_fusion.py").is_file(),
                    reason="set RAVEN_ROOT to the raven checkout (branch danny)")
def test_segment_window_vetoes_paved_pixels_at_base_top_with_ravens_fuse(source):
    from raven import surface_fusion as sf
    import torch

    model = SegFly3DRoad(RAVEN)
    # raven's 0.5 m grid over the raster's left part: OKD at 10 m, asphalt package 0.1 m, EP 9.5 m
    H, W = 100, 100                                                   # 50 m: the raster's data reaches 60 m
    okd = np.full((H, W), 10.0, np.float32)
    base_top = okd - 0.1
    z = np.full((H, W), 10.0, np.float32)
    z[:, 60:] = 9.9                                                    # right half: surface at the base top
    road_names = ["below_subgrade", "subgrade_reached", "base_complete", "finished", "above_design"]
    geo = np.full((H, W), road_names.index("finished"), np.uint8)
    geo[:, 60:] = road_names.index("base_complete")
    cfg = type("Cfg", (dict,), {"dates": DATES})({"crs": "EPSG:25832"})
    model._raven = dict(sf=sf, cfg=cfg, cells=SimpleNamespace(xmin=390000.0, ymax=5883000.0,
                        res=0.5, height=H, width=W), model=SimpleNamespace(top_tol=0.02),
                        road_names=road_names, side_names=["side_below_subgrade", "side_at_subgrade", "side_topsoil",
                                                           "side_above_design"])
    model._heights = {"2026-11-05": dict(z=z, geo=geo, occluded=np.zeros((H, W), bool), corridor=np.ones((H, W), bool),
                                         pavement=np.ones((H, W), bool), okd=okd, base_top=base_top)}
    model._options = {"window_px": 640, "overlap_px": 160, "batch": 8}
    model._torch, model._device, model._models, model.gsd, model._loaded = torch, torch.device("cpu"), [], 0.1, True

    def predict(models, rgb, device, *args, machine=False):            # everything visibly paved, no vehicles
        h, w = rgb.shape[:2]
        p = torch.zeros(len(sf.MATERIALS), h, w)
        p[sf.PAVED] = 0.9
        p[sf.GRAVEL] = 0.1
        return p, torch.zeros(h, w)
    model._raven["sf"] = SimpleNamespace(**{k: getattr(sf, k) for k in ("fuse", "CODE", "FUSED", "PAVED")},
                                         predict=predict)
    chip = Chip(4, 0, 0)
    from raven_dashboard.road_tracking.analyzer import read_chip
    rgb, valid = read_chip(source, chip)
    out = model.segment_window(source, chip, rgb, valid, 0.3)
    state = out.layers["state"]
    rows, cols, inside = chip_cells(tuple(TRANSFORM)[:6], chip.window, CHIP, (390000.0, 5883000.0, 0.5, H, W))
    left = inside & valid & (cols < 60)
    right = inside & valid & (cols >= 60)
    assert (state[left] == sf.CODE["asphalt_finished"]).all() and (out.confidence[left] == 90).all()
    assert (state[right] == sf.CODE["review_paved_at_base_top"]).all() and (out.confidence[right] == 0).all()
    outside = valid & ~inside                                          # no design here: paved stays road, unchecked
    assert outside.any() and (state[outside] == 0).all() and (out.confidence[outside] == 90).all()
    totals = model.summary(4)
    assert totals["chips"] == 1 and totals["vetoed_m2"] > 0 and totals["road_checked_m2"] > 0
    assert set(totals["states_m2"]) == {"asphalt_finished", "review_paved_at_base_top"}
