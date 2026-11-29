"""Shared synthetic surveys and stand-in detection models (no torch, no partner data)."""
from __future__ import annotations

import time

import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.enums import ColorInterp
from scipy import ndimage

from dashboard_detection.object_detection.analyzer import Analyzer, Survey

E0, N0 = 390000.0, 5883000.0
SIDE = 2.0                                           # marking squares, metres (well under the 6.4 m tile overlap)
# world centres (E, N): one on the line between the first two tile columns of the latest grid (25.6 m), one
# far away, one only in the earlier survey
BOTH = [(E0 + 25.6, N0 - 10.0), (E0 + 60.0, N0 - 40.0)]
EARLY_ONLY = [(E0 + 40.0, N0 - 20.0)]


def write_ortho(path, res, origin, width, height, centres):
    transform = Affine(res, 0, origin[0], 0, -res, origin[1])
    data = np.zeros((4, height, width), np.uint8)
    data[:3] = 90
    data[3] = 255
    inverse = ~transform
    for e, n in centres:
        c0, r0 = inverse @ (e - SIDE / 2, n + SIDE / 2)
        c1, r1 = inverse @ (e + SIDE / 2, n - SIDE / 2)
        data[:3, int(r0):int(r1), int(c0):int(c1)] = np.array([230, 10, 10], np.uint8)[:, None, None]
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=4, dtype="uint8",
                       crs="EPSG:25832", transform=transform, tiled=True, blockxsize=256, blockysize=256) as dst:
        dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha]
        dst.write(data)
    return path


@pytest.fixture(scope="session")
def surveys(tmp_path_factory):
    folder = tmp_path_factory.mktemp("surveys")
    latest = write_ortho(folder / "K158_2026-11-05.tif", 0.025, (E0, N0), 3000, 2000, BOTH)        # 75 x 50 m
    earlier = write_ortho(folder / "K158_2026-01-15.tif", 0.03, (E0 - 3.0, N0 + 2.0), 2700, 1800,
                          BOTH + EARLY_ONLY)                                                     # other grid
    road = folder / "road.tif"                                                                   # all road
    with rasterio.open(road, "w", driver="GTiff", width=400, height=300, count=1, dtype="uint8", crs="EPSG:25832",
                       transform=Affine(0.25, 0, E0 - 5, 0, -0.25, N0 + 5)) as dst:
        dst.write(np.ones((1, 300, 400), np.uint8))
    return latest, earlier, road


class RedSquares:
    """Stand-in method: each red blob in a tile is one 'Arrows' box, score 0.9."""
    display_name = "Red squares"
    description = "Stand-in."
    image_handling = "local"

    def __init__(self, cls: str = "Arrows", score: float = 0.9, **spec):
        self.classes, self.cls, self.score, self.loads, self.sizes = [], cls, score, 0, set()
        self.__dict__.update(spec)                       # gsd, tile, overlap

    def load(self):
        self.loads += 1
        self.classes = [self.cls]
        return f"{self.display_name} · {self.cls}"

    def detect(self, images, floor):
        out = []
        for im in images:
            self.sizes.add(im.shape)
            red = (im[..., 0] > 150) & (im[..., 1] < 80)
            labels, _ = ndimage.label(red)
            out.append(np.array([[s[1].start, s[0].start, s[1].stop, s[0].stop, self.score, 0]
                                 for s in ndimage.find_objects(labels)], float).reshape(-1, 6))
        return out


WORLD = (E0 - 10, N0 - 60, E0 + 80, N0 + 10)


def analyzer_for(surveys, detectors=None, **kw):
    latest, earlier, road = surveys
    return Analyzer({"latest": Survey(latest, road, latest.name), "earlier": Survey(earlier, road, earlier.name)},
                    detectors or {"red": RedSquares()}, **kw)


def wait_done(analyzer, model=None, timeout=60):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        results = {k: analyzer.request(WORLD, k, model=model) for k in analyzer.surveys}
        if all(r["state"] in ("done", "error") for r in results.values()):
            return results
        time.sleep(0.05)
    raise AssertionError(f"not done: {results}")


def centres(result):
    return sorted(((b["left"] + b["right"]) / 2, (b["bottom"] + b["top"]) / 2) for b in result["boxes"])
