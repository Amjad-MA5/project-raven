"""The GPU pipeline's wiring with the real roadmarks scan, a stand-in detector and a synthetic orthophoto.

Runs where roadmarks is importable (the ``detect`` pixi environment of the backend); skipped elsewhere.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("roadmarks")
from rasterio.transform import from_origin  # noqa: E402
from scipy import ndimage  # noqa: E402

from raven_api.catalog import Raster  # noqa: E402
from raven_api.fingerprint import fingerprint  # noqa: E402
from raven_api.jobs import JobManager  # noqa: E402
from raven_api.pipelines.k158 import K158Pipeline  # noqa: E402

GSD, WIDTH, HEIGHT, LEFT, TOP = 0.05, 2000, 400, 390000.0, 5884020.0
CURRENT = [100, 500, 900, 1300, 1700]    # object columns; 1 m white squares on the row 190..210
PREVIOUS = [100, 500]


class WhiteSquares:
    """Stand-in model: every white blob is an object of class "arrow"."""
    classes = ["arrow", "other"]

    def predict(self, images):
        out = []
        for im in images:
            labels, n = ndimage.label((im > 200).all(axis=-1))
            rows = [[s[1].start, s[0].start, s[1].stop, s[0].stop, 0.9, 0] for s in ndimage.find_objects(labels)]
            out.append(np.array(rows, float).reshape(-1, 6))
        return out


def ortho(path, columns):
    rgb = np.full((3, HEIGHT, WIDTH), 60, "uint8")
    for c in columns:
        rgb[:, 190:210, c:c + 20] = 255
    with rasterio.open(path, "w", driver="GTiff", width=WIDTH, height=HEIGHT, count=3, dtype="uint8", crs="EPSG:25832",
                       transform=from_origin(LEFT, TOP, GSD, GSD)) as dst:
        dst.write(rgb)


class Catalog:
    def __init__(self, rasters):
        self.rasters = rasters

    def matches(self, fp):
        return [r for r in self.rasters if r.fingerprint == fp]


def test_counts_per_section_from_both_flights(tmp_path):
    ortho(tmp_path / "prev.tif", PREVIOUS)
    ortho(tmp_path / "cur.tif", CURRENT)
    with rasterio.open(tmp_path / "road_mask.tif", "w", driver="GTiff", width=WIDTH, height=HEIGHT, count=1,
                       dtype="uint8", crs="EPSG:25832", transform=from_origin(LEFT, TOP, GSD, GSD)) as dst:
        dst.write(np.ones((1, HEIGHT, WIDTH), "uint8"))
    (tmp_path / "axis.geojson").write_text(json.dumps(
        {"type": "LineString", "coordinates": [[LEFT, TOP - 10], [LEFT + 100, TOP - 10]]}))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "axis": str(tmp_path / "axis.geojson"), "section_length_m": 40,
        "detect": [{"oz": "05.0010", "classes": ["arrow"], "weights": "stand-in.pt", "roi": str(tmp_path / "road_mask.tif"),
                    "scale": 1, "tile": 640, "overlap": 128, "roi_buffer_m": 0, "method": "stand-in detector"}],
    }))
    rasters = [Raster(tmp_path / n, n, fingerprint(tmp_path / n), {}) for n in ("prev.tif", "cur.tif")]
    ref = lambda r: {"fingerprint": r.fingerprint, "file_name": r.path.name}
    body = {"flights": {"previous": {"date": "2026-01-15", "orthophoto": ref(rasters[0])},
                        "current": {"date": "2026-11-05", "orthophoto": ref(rasters[1])}},
            "contract": {"items": [{"oz": "05.0010", "short_text": "Richtungspfeil", "unit": "Stk", "qty": 20,
                                    "atv": "DIN 18299"}]}}
    manager = JobManager(K158Pipeline(config, detector_factory=lambda spec: WhiteSquares()), Catalog(rasters),
                         tmp_path / "jobs")
    job = manager.submit(body)
    end = time.monotonic() + 60
    while manager.get(job.id).state not in ("done", "failed") and time.monotonic() < end:
        time.sleep(0.05)
    status = manager.get(job.id).status()
    assert status["state"] == "done", status["error"]
    assert [status["stages"][s]["state"] for s in ("align", "ground", "design")] == ["skipped"] * 3
    rows = manager.result(job.id)["measurements"]
    got = [(r["station_from"], r["station_to"], r["qty_previous"], r["qty_cumulative"]) for r in rows]
    assert got == [(0, 40, 2, 2), (40, 80, 0, 2), (80, 100, 0, 1)]
    assert {r["oz"] for r in rows} == {"05.0010"} and rows[0]["atv"] == "DIN 18299" and rows[0]["status"] == "ok"
    work = tmp_path / "jobs" / job.id / "work"
    assert {p.name for p in work.glob("*.geojson")} == {"detections_05-0010_previous.geojson", "detections_05-0010_current.geojson"}
    assert len(json.loads((work / "detections_05-0010_current.geojson").read_text())["features"]) == 5
    assert rows[0]["evidence_ref"] == f"{job.id}/detections_05-0010_current.geojson"
    manager.shutdown()


@pytest.mark.parametrize("sizing", [{"scale": 1}, {"gsd": GSD}])
@pytest.mark.parametrize("classes, state", [(["arrow"], "done"), (["Arrow"], "failed")])
def test_a_misspelt_class_fails_the_job_and_gsd_sizes_the_tiles(tmp_path, sizing, classes, state):
    ortho(tmp_path / "cur.tif", CURRENT)
    ortho(tmp_path / "prev.tif", PREVIOUS)
    with rasterio.open(tmp_path / "road_mask.tif", "w", driver="GTiff", width=WIDTH, height=HEIGHT, count=1,
                       dtype="uint8", crs="EPSG:25832", transform=from_origin(LEFT, TOP, GSD, GSD)) as dst:
        dst.write(np.ones((1, HEIGHT, WIDTH), "uint8"))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"detect": [{"oz": "05.0010", "classes": classes, "weights": "stand-in.pt",
                                              "roi": str(tmp_path / "road_mask.tif"), "roi_buffer_m": 0, **sizing}]}))
    rasters = [Raster(tmp_path / n, n, fingerprint(tmp_path / n), {}) for n in ("prev.tif", "cur.tif")]
    ref = lambda r: {"fingerprint": r.fingerprint, "file_name": r.path.name}
    manager = JobManager(K158Pipeline(config, detector_factory=lambda spec: WhiteSquares()), Catalog(rasters),
                         tmp_path / "jobs")
    job = manager.submit({"flights": {"previous": {"orthophoto": ref(rasters[0])},
                                      "current": {"orthophoto": ref(rasters[1])}}})
    end = time.monotonic() + 60
    while manager.get(job.id).state not in ("done", "failed") and time.monotonic() < end:
        time.sleep(0.05)
    status = manager.get(job.id).status()
    assert status["state"] == state, status["error"]
    if state == "done":
        assert manager.result(job.id)["measurements"][0]["qty_cumulative"] == len(CURRENT)
    else:
        assert status["error"]["code"] == "unknown_class" and "arrow" in status["error"]["message"]
    manager.shutdown()
