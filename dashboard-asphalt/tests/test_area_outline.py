"""Measure area: the polygon around the cached road mask between two cuts (synthetic masks only)."""
from __future__ import annotations

import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from affine import Affine
from PIL import Image
from rasterio.crs import CRS

from raven_dashboard.area import RoadAreaCalculation
from raven_dashboard.road_tracking.analyzer import Analyzer
from raven_dashboard.road_tracking.grid import CORE, Chip, Coverage

LEVEL = 4
STEP = CORE * LEVEL                      # raster pixels per chip core
PIXEL = 0.025                            # metres per raster pixel, so 0.1 m per mask pixel
ROAD = (300, 370)                        # mask rows of a straight 7 m road
VIEW = (0, 0, 3 * STEP, STEP)


class Method:
    def load(self):
        return "ready"

    def segment(self, rgb, floor):
        raise AssertionError("measuring the area must not segment anything")


def png(mask):
    out = io.BytesIO()
    Image.fromarray(mask).save(out, format="PNG")
    return out.getvalue(), out.getvalue(), None


def road_chip(value=90):
    mask = np.zeros((CORE, CORE), np.uint8)
    mask[ROAD[0]:ROAD[1]] = value
    return mask


def setup(chips: dict, width=3 * STEP):
    source = SimpleNamespace(width=width, height=STEP, crs=CRS.from_epsg(25832),
                             transform=Affine(PIXEL, 0, 500000, 0, -PIXEL, 5700000),
                             info={"resolution": [PIXEL, PIXEL]})
    analyzer = Analyzer(source, Coverage(np.ones((4, 12), bool), width, STEP), segmenters={"sam3": Method()})
    for i, mask in chips.items():
        analyzer._results[("sam3", Chip(LEVEL, i, 0))] = None if mask is None else png(mask)
    return RoadAreaCalculation(None, source, source, analyzer)


def cut(column):
    """A cut across the road at a mask column."""
    return [[column * LEVEL, 250 * LEVEL], [column * LEVEL, 420 * LEVEL]]


def measure(calculation, first=100, last=1400, side=(700, 335), view=VIEW, threshold=50):
    return calculation.outline([cut(first), cut(last)], [side[0] * LEVEL, side[1] * LEVEL], view,
                               "sam3", threshold)


def test_a_straight_road_across_chips_becomes_a_few_cornered_polygon():
    answer = measure(setup({0: road_chip(), 1: road_chip(), 2: road_chip()}))
    expected = (1400 - 100) * 0.1 * 7.0                        # 130 m long, 7 m wide
    assert answer["area_m2"] == pytest.approx(expected, rel=0.01)
    assert answer["mask_area_m2"] == pytest.approx(expected, rel=0.01)
    assert len(answer["rings"]) == 1 and 4 <= answer["corners"] <= 8
    xs, ys = np.array(answer["rings"][0]).T
    assert (xs.min(), xs.max()) == pytest.approx((101 * LEVEL, 1400 * LEVEL), abs=2 * LEVEL)
    assert (ys.min(), ys.max()) == pytest.approx((ROAD[0] * LEVEL, ROAD[1] * LEVEL), abs=LEVEL)
    json.dumps(answer)


def test_large_gaps_are_cut_out_and_small_ones_count_as_road():
    holed = road_chip()
    holed[310:360, 500:560] = 0                                # 30 m2
    holed[320:340, 200:220] = 0                                # 4 m2
    answer = measure(setup({0: holed, 1: road_chip()}))
    assert len(answer["rings"]) == 2
    assert answer["area_m2"] == pytest.approx(910 - 30, rel=0.01)
    assert answer["mask_area_m2"] == pytest.approx(910 - 34, rel=0.01)


def test_the_view_size_is_not_limited():
    calculation = setup({0: road_chip(), 1: road_chip()}, width=40 * STEP)
    for i in range(2, 40):
        calculation.analyzer._results[("sam3", Chip(LEVEL, i, 0))] = None
    assert measure(calculation, view=(0, 0, 40 * STEP, STEP))["area_m2"] > 0


def test_a_road_running_into_an_unsegmented_chip_is_not_measured():
    calculation = setup({0: road_chip()})
    with pytest.raises(ValueError, match="without a mask yet"):
        measure(calculation, last=600, side=(700, 335))        # the clicked side runs off the mask
    assert measure(calculation, last=600, side=(300, 335))["area_m2"] == pytest.approx(350, rel=0.02)


def test_a_chip_found_empty_ends_the_road():
    calculation = setup({0: road_chip(), 1: None})
    assert measure(calculation, last=600, side=(700, 335))["area_m2"] == pytest.approx(7 * 15.5, rel=0.03)


def test_the_minimum_score_applies_and_a_mask_is_required():
    with pytest.raises(ValueError, match="missed the asphalt mask"):
        measure(setup({0: road_chip(60), 1: road_chip(60)}), threshold=70)
    with pytest.raises(ValueError, match="no road mask here yet"):
        measure(setup({}))


def test_the_survey_comparison_selects_the_same_section(tmp_path):
    calculation = setup({})
    mask = np.zeros((400, 800), np.uint8)
    mask[ROAD[0]:ROAD[1]] = 1
    transform = calculation.latest.transform * Affine.scale(LEVEL)
    with rasterio.open(tmp_path / "road.tif", "w", driver="GTiff", width=800, height=400, count=1,
                       dtype="uint8", crs=calculation.latest.crs, transform=transform) as dst:
        dst.write(mask, 1)
    calculation._cuts, calculation._side = [cut(100), cut(600)], (300 * LEVEL, 335 * LEVEL)
    with rasterio.open(calculation._selected_region(tmp_path / "road.tif", tmp_path / "region.tif")) as src:
        selected = src.read(1)
    assert selected.sum() == pytest.approx(499 * 70, rel=0.01)
