"""Measure area: the polygon around the cached road mask between cuts (synthetic masks only)."""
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
from raven_dashboard.outline import Region, ring_area, trace
from raven_dashboard.road_tracking.analyzer import Analyzer
from raven_dashboard.road_tracking.grid import CORE, Chip, Coverage

LEVEL = 4
STEP = CORE * LEVEL                      # raster pixels per chip core
PIXEL = 0.025                            # metres per raster pixel, so 0.1 m per mask pixel
ROAD = (300, 370)                        # mask rows of a straight 7 m road


class Method:
    def load(self):
        return "ready"

    def segment(self, rgb, floor):
        raise AssertionError("measuring the area must not segment anything")


def png(mask):
    out = io.BytesIO()
    Image.fromarray(mask).save(out, format="PNG")
    return out.getvalue(), out.getvalue(), None


def setup(road: np.ndarray, unsegmented=()):
    """A survey whose segmented chips hold ``road`` (mask pixels, any number of whole or partial chips)."""
    rows, columns = (-(-n // CORE) for n in road.shape)
    full = np.zeros((rows * CORE, columns * CORE), np.uint8)
    full[:road.shape[0], :road.shape[1]] = road
    source = SimpleNamespace(width=columns * STEP, height=rows * STEP, crs=CRS.from_epsg(25832),
                             transform=Affine(PIXEL, 0, 500000, 0, -PIXEL, 5700000),
                             info={"resolution": [PIXEL, PIXEL]})
    coverage = Coverage(np.ones((rows * 4, columns * 4), bool), source.width, source.height)
    analyzer = Analyzer(source, coverage, segmenters={"sam3": Method()})
    for j in range(rows):
        for i in range(columns):
            chip = full[j * CORE:(j + 1) * CORE, i * CORE:(i + 1) * CORE]
            if (i, j) not in unsegmented:
                analyzer._results[("sam3", Chip(LEVEL, i, j))] = png(chip) if chip.any() else None
    return RoadAreaCalculation(None, source, source, analyzer)


def straight(columns, value=90):
    road = np.zeros((CORE, columns * CORE), np.uint8)
    road[ROAD[0]:ROAD[1]] = value
    return road


def raster(*points):
    return [[x * LEVEL, y * LEVEL] for x, y in points]


def down(column, top=250, bottom=420):
    """A cut across a horizontal road at a mask column."""
    return raster((column, top), (column, bottom))


def measure(calculation, cuts, side, threshold=50):
    return calculation.outline(cuts, raster(side)[0], "sam3", threshold)


def disc(shape, centre, radius):
    y, x = np.ogrid[:shape[0], :shape[1]]
    return (x - centre[0]) ** 2 + (y - centre[1]) ** 2 <= radius ** 2


def test_a_straight_road_across_chips_becomes_a_few_cornered_polygon():
    answer = measure(setup(straight(3)), [down(100), down(1400)], (700, 335))
    expected = (1400 - 100) * 0.1 * 7.0                        # 130 m long, 7 m wide
    assert answer["area_m2"] == pytest.approx(expected, rel=0.01)
    assert answer["mask_area_m2"] == pytest.approx(expected, rel=0.01)
    assert len(answer["rings"]) == 1 and 4 <= answer["corners"] <= 8
    xs, ys = np.array(answer["rings"][0]).T
    assert (xs.min(), xs.max()) == pytest.approx((101 * LEVEL, 1400 * LEVEL), abs=2 * LEVEL)
    assert (ys.min(), ys.max()) == pytest.approx((ROAD[0] * LEVEL, ROAD[1] * LEVEL), abs=LEVEL)
    json.dumps(answer)


def test_a_very_long_road_has_no_size_limit():
    answer = measure(setup(straight(300)), [down(100), down(300 * CORE - 100)], (700, 335))
    expected = (300 * CORE - 200) * 0.1 * 7.0                  # 23 km
    assert answer["mask_area_m2"] == pytest.approx(expected, rel=0.0001)
    assert answer["area_m2"] == pytest.approx(expected, rel=0.01)    # the simplified polygon
    assert answer["corners"] <= 8


def test_a_winding_road_through_many_chips():
    x = np.arange(6 * CORE)
    middle = 2 * CORE + 1.6 * CORE * np.sin(x / 600)           # crosses chip borders and corners at all angles
    rows = np.arange(4 * CORE)[:, None]
    road = (np.abs(rows - middle[None, :]) <= 40).astype(np.uint8) * 90
    cuts = [raster((c, middle[c] - 200), (c, middle[c] + 200)) for c in (60, 6 * CORE - 60)]
    answer = measure(setup(road), cuts, (2000, middle[2000]))
    between = road[:, 61:6 * CORE - 60] > 0
    assert answer["mask_area_m2"] == pytest.approx(between.sum() * 0.01, rel=0.002)
    assert answer["area_m2"] == pytest.approx(answer["mask_area_m2"], rel=0.01)
    assert len(answer["rings"]) == 1


def test_chipwise_tracing_matches_tracing_the_whole_image():
    from skimage.measure import find_contours

    size, rng = 16, np.random.default_rng(3)
    for _ in range(40):
        road = rng.random((4 * size, 5 * size)) < 0.62
        road[0:2] = road[:, 0:2] = False
        road[0:2, :] = road[-2:, :] = road[:, -2:] = False
        row, col = np.argwhere(road)[len(np.argwhere(road)) // 2]
        cut = [(0.5, 0.5), (0.5, 1.5)]                         # a cut well away from the road

        def load(i, j, road=road):
            if not (0 <= i < 5 and 0 <= j < 4):
                return None
            return road[j * size:(j + 1) * size, i * size:(i + 1) * size]

        region = Region(load, lambda i, j: False, [], (col, row), size)
        rings = trace(region, region.masks())
        from scipy import ndimage as ndi
        labels = ndi.label(road, structure=np.ones((3, 3)))[0]
        whole = find_contours((labels == labels[row, col]).astype(np.uint8), 0.5, fully_connected="high")
        assert sorted(map(ring_area, rings)) == pytest.approx(
            sorted(ring_area(c[:, ::-1]) for c in whole))


def test_road_meeting_only_at_a_chip_corner_stays_connected():
    road = np.zeros((2 * CORE, 2 * CORE), np.uint8)
    for k in range(CORE - 400, CORE + 400):                    # a one-pixel diagonal through the corner
        road[k, k] = 90
    road[CORE - 400:CORE - 399, :CORE] = 0
    cuts = [raster((c - 30, c + 30), (c + 30, c - 30)) for c in (CORE - 300, CORE + 300)]
    answer = measure(setup(road), cuts, (CORE - 100, CORE - 100))
    assert answer["mask_area_m2"] == pytest.approx(600 * 0.01, rel=0.01)


def test_large_gaps_are_cut_out_and_small_ones_count_as_road():
    road = straight(2)
    road[310:360, CORE - 30:CORE + 30] = 0                     # 30 m2, across a chip border
    road[320:340, 200:220] = 0                                 # 4 m2
    answer = measure(setup(road), [down(100), down(1400)], (700, 335))
    assert len(answer["rings"]) == 2
    assert answer["area_m2"] == pytest.approx(910 - 30, rel=0.01)
    assert answer["mask_area_m2"] == pytest.approx(910 - 34, rel=0.01)


def test_every_cut_bounds_the_region():
    road = straight(2)
    road[ROAD[1]:700, 700:760] = 90                            # a side road
    calculation = setup(road)
    ends = [down(100), down(1400)]
    with_branch = measure(calculation, ends, (500, 335))["area_m2"]
    closed = measure(calculation, [*ends, raster((660, 420), (800, 420))], (500, 335))["area_m2"]
    assert closed == pytest.approx(910 + 6 * 5, rel=0.02)
    assert with_branch - closed == pytest.approx(6 * 28, rel=0.03)


def test_a_ring_road_is_split_by_two_cuts():
    shape, centre = (2 * CORE, 2 * CORE), (CORE, CORE)
    road = (disc(shape, centre, 600) & ~disc(shape, centre, 530)).astype(np.uint8) * 90
    cuts = [raster((CORE, CORE - 660), (CORE, CORE - 470)), raster((CORE, CORE + 470), (CORE, CORE + 660))]
    whole = (road > 0).sum() * 0.01
    answer = measure(setup(road), cuts, (CORE + 565, CORE))
    assert answer["area_m2"] == pytest.approx(whole / 2, rel=0.01)


def test_unsegmented_chips_on_the_road_are_listed():
    calculation = setup(straight(5), unsegmented={(2, 0), (4, 0)})
    cuts = [down(100), down(5 * CORE - 100)]
    assert measure(calculation, cuts, (500, 335)) == {"missing": [list(Chip(LEVEL, 2, 0).core),
                                                                  list(Chip(LEVEL, 4, 0).core)]}
    assert measure(calculation, [down(100), down(1400)], (500, 335))["area_m2"] == pytest.approx(910, rel=0.01)


def test_the_minimum_score_applies_and_cuts_must_cross_the_road():
    calculation = setup(straight(2, 60))
    with pytest.raises(ValueError, match="missed the asphalt mask"):
        measure(calculation, [down(100), down(1400)], (700, 335), threshold=70)
    with pytest.raises(ValueError, match="outside the asphalt"):
        measure(calculation, [down(100, bottom=340), down(1400)], (700, 335))
    with pytest.raises(ValueError, match="click inside"):
        measure(calculation, [down(100), down(1400)], (700, 100))
    with pytest.raises(ValueError, match="missed the asphalt mask"):
        measure(setup(np.zeros((CORE, 2 * CORE), np.uint8)), [down(100), down(1400)], (700, 335))


def test_the_survey_comparison_selects_the_same_section(tmp_path):
    calculation = setup(np.zeros((CORE, CORE), np.uint8))
    mask = np.zeros((400, 800), np.uint8)
    mask[ROAD[0]:ROAD[1]] = 1
    transform = calculation.latest.transform * Affine.scale(LEVEL)
    with rasterio.open(tmp_path / "road.tif", "w", driver="GTiff", width=800, height=400, count=1,
                       dtype="uint8", crs=calculation.latest.crs, transform=transform) as dst:
        dst.write(mask, 1)
    calculation._cuts = [down(100, bottom=390), down(600, bottom=390)]
    calculation._side = raster((300, 335))[0]
    with rasterio.open(calculation._selected_region(tmp_path / "road.tif", tmp_path / "region.tif")) as src:
        selected = src.read(1)
    assert selected.sum() == pytest.approx(499 * 70, rel=0.01)
