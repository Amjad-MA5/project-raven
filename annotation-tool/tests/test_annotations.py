"""Pixel geometry, durability and the browser editing workflow on a small known raster."""
import io
import json
import shutil
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin
from tif_loader import TifSource

from annotation_tool.analyzer import Analyzer
from annotation_tool.annotations import AnnotationStore, Conflict
from annotation_tool.comparison import SurveyComparison
from annotation_tool.grid import Coverage
from annotation_tool.server import TILE, Tiles, make_server


@pytest.fixture
def raster(tmp_path):
    path = tmp_path / "landmarks.tif"
    rgb = np.full((3, 600, 800), 60, dtype="uint8")
    rgb[0, 130:170, 180:220] = 240
    with rasterio.open(path, "w", driver="GTiff", width=800, height=600, count=3, dtype="uint8",
                       crs="EPSG:25832", transform=from_origin(390000, 5883000, .025, .025)) as ds:
        ds.write(rgb)
    return path


def test_separate_images_and_concurrent_edits(raster, tmp_path):
    source = SimpleNamespace(path=raster, width=800, height=600)
    store = AnnotationStore(source, tmp_path / "labels")
    second = AnnotationStore(source, store.path.parent)

    def edit(before, after):
        return {"image": store.image["id"], "before": before, "after": after}

    box = dict(id=str(uuid4()), x=1, y=2, width=10, height=10)
    other = dict(box, id=str(uuid4()))
    store.apply(edit(None, box))
    second.apply(edit(None, other))
    moved = dict(box, x=30)
    store.apply(edit(box, moved))
    store.apply(edit(box, moved))  # retry after a lost response
    with pytest.raises(Conflict):
        second.apply(edit(box, None))
    with pytest.raises(ValueError, match="outside"):
        store.apply(edit(moved, dict(box, y=600)))
    assert second.read()["boxes"] == [moved, other]
    source.path = shutil.copy(raster, tmp_path / "another.tif")
    elsewhere = AnnotationStore(source, store.path.parent)
    assert elsewhere.read()["boxes"] == []
    with pytest.raises(Conflict):
        elsewhere.apply(edit(None, box))


def test_oriented_box_bounds_and_legacy_rotation(raster, tmp_path):
    source = SimpleNamespace(path=raster, width=800, height=600)
    store = AnnotationStore(source, tmp_path)
    box = dict(id=str(uuid4()), x=350, y=70, width=20, height=650, angle=90)

    def edit(before, after):
        store.apply({"image": store.image["id"], "before": before, "after": after})

    # A tall local rectangle fits across the image after rotation.
    edit(None, box)
    assert store.read()["boxes"] == [box]
    with pytest.raises(ValueError, match="outside"):
        edit(box, dict(box, angle=0))
    for angle in (True, "90", float("inf"), float("nan"), -1, 360):
        with pytest.raises(ValueError, match="angle"):
            edit(box, dict(box, angle=angle))
    original = dict(id=str(uuid4()), x=0, y=0, width=20, height=20)
    edit(None, original)
    with pytest.raises(ValueError, match="outside"):
        edit(original, dict(original, angle=45))
    rotated = dict(original, angle=45, x=4.15, y=4.15)
    edit(original, rotated)
    assert store.read()["boxes"] == [box, rotated]


def test_classes_in_legacy_annotations(raster, tmp_path):
    source = SimpleNamespace(path=raster, width=800, height=600)
    store = AnnotationStore(source, tmp_path)
    original = dict(id=str(uuid4()), x=1, y=2, width=10, height=10)
    legacy = {"image": store.image, "boxes": [original]}
    store.path.write_text(json.dumps(legacy))
    assert store.read() == dict(legacy, classes=[])

    def apply(**change):
        store.apply({"image": store.image["id"], **change})

    labeled = {**original, "class": "Storm drain"}
    with pytest.raises(ValueError, match="create the class"):
        apply(before=original, after=labeled)
    assert json.loads(store.path.read_text()) == legacy
    for name in ("", "  ", "two\nlines", 123, "x" * 81):
        with pytest.raises(ValueError):
            apply(add_class=name)

    apply(add_class="Storm drain")
    apply(add_class="Storm drain")
    apply(before=original, after=labeled)
    with pytest.raises(Conflict):
        apply(before=original, after=None)
    apply(before=labeled, after=original)
    apply(before=original, after=None)
    assert AnnotationStore(source, tmp_path).read() == {"image": store.image, "classes": ["Storm drain"], "boxes": []}


@pytest.fixture
def past_raster(tmp_path):
    # The same red landmark on a cropped survey with twice the pixel size.
    path = tmp_path / "site_2026-01-15.tif"
    rgba = np.full((4, 225, 300), 60, dtype="uint8")
    rgba[3] = 255
    rgba[0, 40:60, 40:60] = 240
    rgba[:3, 75:95, 130:150] = 230  # Only visible on the earlier survey.
    rgba[3, 120:140, 40:60] = 0
    with rasterio.open(path, "w", driver="GTiff", width=300, height=225, count=4, dtype="uint8",
                       crs="EPSG:25832", transform=from_origin(390002.5, 5882998.75, .05, .05)) as ds:
        ds.write(rgba)
    return path


def test_survey_alignment_and_common_mask(raster, past_raster):
    with rasterio.open(raster, "r+") as ds:
        mask = np.full(ds.shape, 255, dtype="uint8")
        mask[80:110, 140:170] = 0
        ds.write_mask(mask)
    comp = SurveyComparison(TifSource(raster), TifSource(past_raster), TILE)

    def tile(mode, col=0, row=0, level=0):
        return np.array(Image.open(io.BytesIO(comp.get(mode, level, col, row))))

    older = tile("earlier")
    assert older[150, 200, 0] > 220 and older[150, 200, 2] < 80
    assert abs(int(older[80, 200, 0]) - 60) < 5
    delta = tile("difference")
    assert np.ptp(delta[150, 200]) < 5  # Aligned red landmark has no change.
    changed = tile("difference", col=1)[220, 380 - 256]
    assert changed[0] > 230 and changed[1] > 135 and changed[2] < 75
    for region in (delta[:30, :30], delta[85:100, 145:160],
                   tile("difference", row=1)[45:60, 188:202]):
        assert region.max() - region.min() > 14 and region.max() < 90  # Hatch outside shared coverage.
    assert tile("earlier", level=1)[75, 100, 0] > 220
    assert comp.get("difference", 0, 10, 10) is None


class OfflineRoad:
    def load(self):
        raise RuntimeError("SAM unavailable during labeling test")


@contextmanager
def serve(path, directory, annotate=True, before=None):
    source = TifSource(path)
    coverage = Coverage.from_source(source)
    analyzer = Analyzer(source, coverage, OfflineRoad()).start()
    store = AnnotationStore(source, directory) if annotate else None
    comparison = SurveyComparison(source, TifSource(before), TILE) if before else None
    server = make_server(source, Tiles(source, coverage), analyzer, 0, annotations=store, comparison=comparison)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", store
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
        analyzer.stop()
        source.close()


def test_box_editor_in_chromium(raster, past_raster, tmp_path):
    from playwright.sync_api import Error, expect, sync_playwright

    with sync_playwright() as playwright:
        # Installing the browser is optional for the base dashboard's unit suite.
        try:
            browser = playwright.chromium.launch()
        except Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("install Chromium with pixi run browsers")
            raise
        page = browser.new_page(viewport={"width": 1100, "height": 600}, device_scale_factor=2)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        directory = tmp_path / "labels"

        def drag(start, end):
            page.mouse.move(*start)
            page.mouse.down()
            page.mouse.move(*end, steps=4)
            page.mouse.up()

        def saved():
            expect(page.locator("#box-status")).to_have_text("All edits saved")

        def pixel(x, y):
            return page.evaluate("""([x,y]) => [...ctx.getImageData(x * devicePixelRatio,
                                 y * devicePixelRatio, 1, 1).data].slice(0, 3)""", [x, y])

        with serve(raster, directory) as (url, store), serve(raster, directory, False) as (dashboard, _):
            assert "boxes.js" not in page.request.get(dashboard).text()
            assert page.request.get(dashboard + "/api/annotations").status == 404
            page.goto(url)
            saved()
            page.wait_for_function("ctx.getImageData(200*devicePixelRatio,150*devicePixelRatio,1,1).data[0] > 180")
            # 800 x 600 canvas at 1 image pixel per CSS pixel, offset 300 px by the sidebar.
            page.mouse.click(500, 150)
            saved()
            box, = store.read()["boxes"]
            assert box == dict(id=box["id"], x=180, y=130, width=40, height=40)
            drag((520, 170), (540, 180))   # bottom right handle
            saved()
            sized = dict(box, width=60, height=50)
            assert store.read()["boxes"] == [sized]

            # Rotate around the center, then resize along its rotated width axis.
            angle_input = page.get_by_role("spinbutton", name="Rotation in degrees")
            drag((510, 106), (559, 155))
            saved()
            assert store.read()["boxes"] == [dict(sized, angle=90)]
            page.wait_for_function("ctx.getImageData(235*2,185*2,1,1).data[1] === 207")
            drag((510, 185), (510, 195))
            saved()
            assert store.read()["boxes"] == [dict(sized, x=175, y=135, width=70, angle=90)]
            drag((510, 195), (510, 185))
            saved()
            angle_input.fill("45")
            angle_input.press("Enter")
            saved()
            tilted = dict(sized, angle=45)
            assert store.read()["boxes"] == [tilted]
            reopened = browser.new_page(viewport=page.viewport_size, device_scale_factor=2)
            reopened.goto(url)
            expect(reopened.locator("#box-status")).to_have_text("All edits saved")
            # This point is inside the tilted rectangle but beyond its original bottom edge.
            reopened.mouse.click(516, 186)
            expect(reopened.get_by_label("Rotation in degrees")).to_have_value("45")
            reopened.mouse.wheel(0, -100)
            reopened.wait_for_function("""() => {
                if (view.scale >= 0.9) return false;
                const [x, y] = toScreen(210 + 5 / Math.sqrt(2), 155 + 55 / Math.sqrt(2));
                return ctx.getImageData(x * 2, y * 2, 1, 1).data[1] === 207;
            }""")
            reopened.close()
            drag((510, 155), (520, 167))
            saved()
            assert store.read()["boxes"] == [dict(tilted, x=190, y=142)]
            drag((520, 167), (510, 155))
            saved()
            angle_input.fill("0")
            angle_input.press("Enter")
            saved()
            assert store.read()["boxes"] == [sized]

            page.mouse.move(500, 150)
            page.mouse.wheel(0, -100)
            page.wait_for_function("view.scale < 0.9")
            # Raster position (180,130) remains on the red feature after anchored zoom.
            sx, sy = page.evaluate("toScreen(180,130).map(Math.round)")
            page.wait_for_function("([x,y]) => ctx.getImageData(x*2,y*2,1,1).data[1] === 207", arg=[sx, sy])
            assert pixel(sx, sy) == [255, 207, 113]
            page.get_by_role("button", name="Navigate").click()
            drag((500, 150), (560, 180))
            page.locator("#mini").click(position={"x": 100, "y": 80})
            page.locator("#fit").click()
            assert store.read()["boxes"] == [sized]
            page.get_by_role("button", name="Label", exact=True).click()

            # Move to the image edge; a new box reuses the previous dimensions.
            drag((500, 150), (301, 2))
            saved()
            assert store.read()["boxes"] == [dict(sized, x=0, y=0)]
            page.mouse.click(650, 240)
            saved()
            new = store.read()["boxes"][1]
            assert new == dict(id=new["id"], x=320, y=215, width=60, height=50)
            # West edge handle, kept within image bounds.
            drag((620, 240), (300, 240))
            saved()
            assert store.read()["boxes"][1] == dict(new, x=0, width=380)
            page.reload()
            saved()
            expect(page.locator("#box-count")).to_have_text("2")
            page.mouse.click(500, 240)
            page.keyboard.press("Delete")
            saved()
            assert len(store.read()["boxes"]) == 1

            def fail_write(route):
                route.fulfill(status=500, json={"error": "disk unavailable"})

            page.route("**/api/annotations", fail_write)
            page.mouse.click(650, 200)
            expect(page.locator("#box-status")).to_contain_text("Unsaved")
            expect(page.locator("#box-count")).to_have_text("2")
            assert len(store.read()["boxes"]) == 1
            page.unroute("**/api/annotations")
            page.get_by_role("button", name="Retry").click()
            saved()
            # A new class becomes the default for subsequent boxes only.
            names = page.get_by_label("Class for new boxes")
            assignment = page.get_by_label("Selected box class")
            create = page.get_by_role("button", name="+ New class", exact=True)
            name_field = page.get_by_label("New class name")
            create.click()
            name_field.fill("  Storm drain  ")
            name_field.press("Enter")
            saved()
            expect(names).to_have_value("Storm drain")
            expect(assignment).to_have_value("")
            assert store.read()["classes"] == ["Storm drain"]
            assert all("class" not in box for box in store.read()["boxes"])
            page.mouse.click(700, 250)
            saved()
            placed = store.read()["boxes"][-1]
            assert placed["class"] == "Storm drain"

            create.click()
            name_field.fill("Manhole")
            page.get_by_role("button", name="Add", exact=True).click()
            saved()
            expect(assignment).to_have_value("Storm drain")
            assignment.select_option("Manhole")
            saved()
            assert store.read()["boxes"][-1] == {**placed, "class": "Manhole"}
            names.select_option("Storm drain")
            expect(assignment).to_have_value("Manhole")
            page.mouse.click(750, 300)
            saved()
            assert store.read()["boxes"][-1]["class"] == "Storm drain"
            page.mouse.click(700, 250)
            saved()
            expect(assignment).to_have_value("Manhole")
            assignment.select_option("")
            saved()
            assert "class" not in store.read()["boxes"][-2]
            recorded = store.read()
            assert len(recorded["boxes"]) == 4

        with serve(raster, directory) as (restarted, _):
            page.goto(restarted)
            saved()
            expect(page.locator("#box-count")).to_have_text("4")
            expect(names.locator("option")).to_have_text(["Unassigned", "Storm drain", "Manhole"])
            assert page.request.get(restarted + "/api/annotations").json() == recorded
        with serve(raster, directory, before=past_raster) as (compare_url, store):
            page.goto(compare_url)
            saved()
            mode = page.locator("#survey-mode")
            expect(mode).to_have_value("swipe")
            expect(page.locator("#earlier-date")).to_have_text("2026-01-15")
            # x=380 is bright in the earlier survey and gray in the latest.
            def wait_color(color):
                page.wait_for_function("""color => ctx.getImageData(380*2,220*2,1,1).data
                                       .slice(0, 3).every((v,i) => Math.abs(v-color[i]) < 8)""", arg=color)

            wait_color([230, 230, 230])
            drag((700, 300), (500, 300))
            wait_color([60, 60, 60])
            assert store.read() == recorded  # Dragging the divider cannot place a box.
            mode.select_option("difference")
            wait_color([255, 165, 46])
            assert pixel(380, 220)[2] < 75
            mode.select_option("earlier")
            wait_color([230, 230, 230])
            mode.select_option("latest")
            wait_color([60, 60, 60])
            assert store.read() == recorded

        assert not errors
        browser.close()


def test_model_source_is_optional_and_validated(raster, tmp_path):
    store = AnnotationStore(SimpleNamespace(path=raster, width=800, height=600), tmp_path / "labels")
    box = dict(id=str(uuid4()), x=1, y=2, width=10, height=10, source="model")
    store.apply({"image": store.image["id"], "before": None, "after": box})
    checked = dict(box, x=5, source="model-checked")
    store.apply({"image": store.image["id"], "before": box, "after": checked})
    assert store.read()["boxes"] == [checked]
    with pytest.raises(ValueError, match="source"):
        store.apply({"image": store.image["id"], "before": checked, "after": dict(checked, source="robot")})
