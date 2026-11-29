"""Synthetic checks: coordinates round-trip to native pixels, overlap dedup, ROI blanking, dataset exports."""
import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roadmarks import Box, OrthoTiler, Roi, scan  # noqa: E402
from roadmarks.dataset import build  # noqa: E402
from roadmarks.evaluate import score  # noqa: E402

RES = 0.025
MARKS = [(700, 610, 740, 720), (1290, 620, 1330, 730)]   # native px (x0, y0, x1, y1) on the road band


@pytest.fixture
def scene(tmp_path):
    h, w = 1400, 2600
    img = np.full((4, h, w), 40, dtype="uint8")
    img[:3, 500:900] = 90                         # road band, rows 500..900
    img[3] = 255
    img[3, :, 2400:] = 0                          # transparent strip on the right
    for x0, y0, x1, y1 in MARKS:
        img[:3, y0:y1, x0:x1] = 250
    img[:3, 100:150, 1000:1100] = 250             # bright patch off the road (must be blanked)
    ortho = tmp_path / "ortho.tif"
    tr = from_origin(390000, 5883000, RES, RES)
    with rasterio.open(ortho, "w", driver="GTiff", width=w, height=h, count=4, dtype="uint8",
                       crs="EPSG:25832", transform=tr, photometric="RGB", alpha="YES") as ds:
        ds.write(img)
        ds.build_overviews([2, 4])
    mask = np.zeros((h // 10, w // 10), dtype="uint8")
    mask[50:90] = 1
    roi = tmp_path / "road.tif"
    with rasterio.open(roi, "w", driver="GTiff", width=w // 10, height=h // 10, count=1, dtype="uint8",
                       crs="EPSG:25832", transform=from_origin(390000, 5883000, RES * 10, RES * 10), nodata=255) as ds:
        ds.write(mask[None])
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"image": {"id": "x"}, "classes": ["Arrows"], "boxes": [
        {"id": f"b{i}", "x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0, "class": "Arrows"}
        for i, (x0, y0, x1, y1) in enumerate(MARKS)]}))
    return ortho, roi, labels


class BrightBlobs:
    """Stand-in detector: one box around every bright connected blob, in tile pixels."""
    classes = ["Arrows"]

    def predict(self, images):
        from scipy.ndimage import find_objects, label
        out = []
        for im in images:
            lab, n = label(im[..., 0] > 200)
            rows = [[s[1].start, s[0].start, s[1].stop, s[0].stop, 0.9, 0] for s in find_objects(lab)]
            out.append(np.array(rows, dtype=float).reshape(-1, 6))
        return out


def test_scan_returns_native_boxes_once(scene):
    ortho, roi_path, _ = scene
    roi = Roi.from_file(roi_path, crs="EPSG:25832", buffer_m=0.5)
    with OrthoTiler(ortho, roi, scale=2, tile=320, overlap=64) as tiler:
        tiles = tiler.tiles()
        assert tiles and all(t.size == 640 for t in tiles)
        rgb, valid = tiler.read(tiles[0])
        assert rgb.shape == (320, 320, 3) and not rgb[~valid].any()
        boxes = scan(tiler, BrightBlobs(), batch=4)
    found = sorted((round(b.x0), round(b.y0), round(b.x1), round(b.y1)) for b in boxes)
    assert len(found) == len(MARKS), found               # each mark once despite overlapping tiles
    for got, want in zip(found, sorted(MARKS)):
        assert np.allclose(got, want, atol=2)            # native pixels, within downsampling error
    res = score(boxes, [Box(*m, "Arrows") for m in MARKS])
    assert res["by_conf"][0]["precision"] == 1 and res["by_conf"][0]["recall"] == 1 and res["ap"] == 1


def test_dataset_exports_agree(scene, tmp_path):
    from roadmarks import load_annotator
    ortho, roi_path, labels = scene
    roi = Roi.from_file(roi_path, crs="EPSG:25832", buffer_m=0.5)
    out = tmp_path / "ds"
    with OrthoTiler(ortho, roi, scale=2, tile=320, overlap=64) as tiler:
        m = build(tiler, load_annotator(labels, ["Arrows"]), out, ["Arrows"], block_m=100.0,
                  fractions=(1.0, 0.0, 0.0), seed=1)
    yolo = sum(len(p.read_text().split("\n")) - 1 for p in out.glob("labels/*/*.txt"))
    coco = sum(len(json.loads(p.read_text())["annotations"]) for p in out.glob("annotations/*.json"))
    voc = sum(len(ET.parse(p).findall("object")) for p in out.glob("voc/*/*.xml"))
    assert yolo == coco == voc == sum(m["summary"][s]["boxes"] for s in ("train", "val", "test")) > 0
    assert (out / "data.yaml").read_text().startswith(f"path: {out.resolve()}")


def test_a_fine_road_map_is_reduced_without_losing_thin_roads(tmp_path):
    fine = np.zeros((3001, 2503), np.uint8)
    fine[1500, :] = 1                                            # one pixel wide
    fine[2990:, 2490:] = 2                                       # in the last, partial cells
    path = tmp_path / "road.tif"
    with rasterio.open(path, "w", driver="GTiff", width=2503, height=3001, count=1, dtype="uint8", crs="EPSG:25832",
                       transform=from_origin(500000, 5900000, 0.1, 0.1)) as dst:
        dst.write(fine, 1)
    roi = Roi.from_file(path, crs="EPSG:25832", res=0.3)
    assert roi.res == pytest.approx(0.3) and roi.mask.shape == (1001, 835)
    assert roi.mask[500].all() and roi.mask[-1, -1]
    assert roi.contains(500000 + 100.0, 5900000 - 150.05) and not roi.contains(500000 + 100.0, 5900000 - 100.0)

    grown = roi.buffered(1.5)                                    # across block edges (1024 cells)
    assert grown.contains(500000 + 100.0, 5900000 - 151.4) and not grown.contains(500000 + 100.0, 5900000 - 152.5)
    window = grown.to_grid(from_origin(500090, 5899860, 0.1, 0.1), (200, 200))
    assert window[100].all() and not window[0].any() and not window[-1].any()
