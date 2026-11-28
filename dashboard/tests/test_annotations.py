"""Pixel geometry, durability and the browser editing workflow on a small known raster."""
import shutil
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from tif_loader import TifSource

from raven_dashboard.analyzer import Analyzer
from raven_dashboard.annotations import AnnotationStore, Conflict
from raven_dashboard.grid import Coverage
from raven_dashboard.server import Tiles, make_server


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


class OfflineRoad:
    def load(self):
        raise RuntimeError("SAM unavailable during labeling test")


@contextmanager
def serve(path, directory, annotate=True):
    source = TifSource(path)
    coverage = Coverage.from_source(source)
    analyzer = Analyzer(source, coverage, OfflineRoad()).start()
    store = AnnotationStore(source, directory) if annotate else None
    server = make_server(source, Tiles(source, coverage), analyzer, 0, annotations=store)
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


def test_box_editor_in_chromium(raster, tmp_path):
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
            recorded = store.read()
            assert len(recorded["boxes"]) == 2

        with serve(raster, directory) as (restarted, _):
            page.goto(restarted)
            saved()
            expect(page.locator("#box-count")).to_have_text("2")
            assert page.request.get(restarted + "/api/annotations").json() == recorded
        assert not errors
        browser.close()
