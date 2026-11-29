"""Look at a built road graph on real imagery, and compare it with the per-chip tracker.

  python -m dashboard_detection.roadgraph.report overlay <ortho.tif> <graph folder> <out.png> [--window x0,y0,x1,y1]
  python -m dashboard_detection.roadgraph.report compare <ortho.tif> <graph folder> <out folder> --window x0,y0,x1,y1

``compare`` runs the live per-chip pipeline (SAM 3 with its stretch prompt, level 4) over the
same window and reports both. The figures show the imagery: keep them out of the repository.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from tif_loader import TifSource

from ..road_tracking import grid
from ..road_tracking.analyzer import Analyzer
from ..road_tracking.detector import Sam3Road
from .roads import RoadGraph

EDGE = 2000                  # longest side of a figure


def colours(ids: np.ndarray) -> np.ndarray:
    """The page's golden-angle hue per id, as RGB."""
    hue = (ids * 137.508) % 360 / 60
    chroma = 0.65
    x = chroma * (1 - np.abs(hue % 2 - 1))
    sector = hue.astype(int) % 6
    zero = np.zeros_like(x)
    full = np.full_like(x, chroma)
    table = [(full, x, zero), (x, full, zero), (zero, full, x), (zero, x, full), (x, zero, full), (full, zero, x)]
    rgb = np.zeros((*ids.shape, 3))
    for k, parts in enumerate(table):
        pick = sector == k
        for c in range(3):
            rgb[..., c][pick] = parts[c][pick]
    return ((rgb + 0.5 - chroma / 2) * 255).astype(np.uint8)


def background(source, window):
    x0, y0, x1, y1 = window
    scale = min(1.0, EDGE / max(x1 - x0, y1 - y0))
    shape = (max(1, round((y1 - y0) * scale)), max(1, round((x1 - x0) * scale)))
    batch = source.pixel_window(y0, x0, y1 - y0, x1 - x0, out_shape=shape)
    rgb = np.moveaxis(batch.array[:3], 0, -1).copy()
    rgb[~batch.mask] = 20
    return rgb, shape, scale


def blend(rgb, ids, alpha=0.5):
    road = ids > 0
    out = rgb.copy()
    out[road] = (rgb[road] * (1 - alpha) + colours(ids[road]) * alpha).astype(np.uint8)
    return out


def labels_for(roads: RoadGraph, window, shape) -> np.ndarray:
    """Stretch ids resampled to a figure of ``shape`` over a raster window."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window
    x0, y0, x1, y1 = window
    f = roads.frame
    with rasterio.open(roads.folder / "labels.tif") as src:
        return src.read(1, window=Window((x0 - f.x0) / f.level, (y0 - f.y0) / f.level, (x1 - x0) / f.level,
                                         (y1 - y0) / f.level), out_shape=shape, boundless=True, fill_value=0,
                        resampling=Resampling.nearest).astype(np.int64)


def overlay(source, roads: RoadGraph, window, out_path, numbers: bool = True, seams: bool = True) -> None:
    rgb, shape, scale = background(source, window)
    image = Image.fromarray(blend(rgb, labels_for(roads, window, shape)))
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = window
    if seams:                                                  # the fine chip grid, as ticks at the border
        step = grid.CORE * roads.frame.level
        for x in range(x0 // step * step, x1, step):
            for top in (0, shape[0] - 25):
                draw.line([((x - x0) * scale, top), ((x - x0) * scale, top + 25)], fill=(255, 255, 255), width=2)
        for y in range(y0 // step * step, y1, step):
            for left in (0, shape[1] - 25):
                draw.line([(left, (y - y0) * scale), (left + 25, (y - y0) * scale)], fill=(255, 255, 255), width=2)

    def place(path):
        return [tuple(p) for p in (roads.frame.to_raster(path) - (x0, y0)) * scale]

    for s in roads.stretches:
        if len(s.path) < 2:
            continue
        points = place(s.path)
        draw.line(points, fill=(255, 255, 255) if not s.bridged_length_m else (255, 0, 255), width=1)
        middle = points[len(points) // 2]
        if numbers and 0 <= middle[0] < shape[1] and 0 <= middle[1] < shape[0] and s.length_m > 15:
            draw.text(middle, str(s.id), fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
    image.save(out_path)


def window_totals(roads: RoadGraph, window) -> dict:
    """Stretches with pixels in the window, and the centre line and road area inside it."""
    x0, y0, x1, y1 = window
    f = roads.frame
    shape = ((y1 - y0) // f.level, (x1 - x0) // f.level)
    labels = labels_for(roads, window, shape)
    length = 0.0
    for s in roads.stretches:
        for a, b in zip(s.path[:-1], s.path[1:]):
            mx, my = f.to_raster((a + b) / 2)
            if x0 <= mx < x1 and y0 <= my < y1:
                length += float(np.hypot(*(b - a))) * roads.resolution
    return {"stretches": int(len(np.unique(labels)) - (labels == 0).any()), "centre_line_m": round(length, 1),
            "road_area_m2": round(float(np.count_nonzero(labels)) * roads.resolution ** 2, 1)}


def per_chip(source, coverage, window, level: int = 4):
    """The live pipeline over a window: ``(analyzer, chips)`` once every chip is done."""
    analyzer = Analyzer(source, coverage, Sam3Road(), cache_entries=100_000)
    analyzer.segmenters["sam3"].load()
    chips = grid.chips_in_view(window, level, coverage, 100_000)
    for chip in chips:
        analyzer._results[("sam3", chip)] = analyzer._segment(chip, analyzer.segmenters["sam3"], "sam3")
    return analyzer, chips


def compare(source, roads: RoadGraph, window, out_dir: Path) -> dict:
    import io

    from ..road_tracking.grid import Coverage
    started = time.monotonic()
    analyzer, chips = per_chip(source, Coverage.from_source(source), window)
    seconds = time.monotonic() - started
    x0, y0, x1, y1 = window
    rgb, shape, scale = background(source, window)
    ids = np.zeros(shape, np.int64)
    inside_m, tracks = 0.0, set()
    for chip in chips:
        result = analyzer._results[("sam3", chip)]
        if result is None:
            continue
        labels = np.array(Image.open(io.BytesIO(result[1])))
        track = analyzer.tracker("sam3").track_map(chip)
        lookup = np.zeros(256, np.int64)
        for label, tid in track.items():
            lookup[label] = tid
        cx0, cy0, cx1, cy1 = chip.core
        left, top = round((cx0 - x0) * scale), round((cy0 - y0) * scale)
        right, bottom = round((cx1 - x0) * scale), round((cy1 - y0) * scale)
        part = np.array(Image.fromarray(lookup[labels].astype(np.int32)).resize((right - left, bottom - top),
                                                                               Image.NEAREST))
        r0, c0, r1, c1 = max(0, top), max(0, left), min(shape[0], bottom), min(shape[1], right)
        if r0 < r1 and c0 < c1:
            ids[r0:r1, c0:c1] = part[r0 - top:r1 - top, c0 - left:c1 - left]
    resolution = source.info["resolution"][0]
    for node in analyzer.tracker("sam3")._nodes.values():
        for a, b in zip(node.path[:-1], node.path[1:]):
            mx, my = (a + b) / 2
            if x0 <= mx < x1 and y0 <= my < y1:
                inside_m += float(np.hypot(*(b - a))) * resolution
                tracks.add(analyzer.tracker("sam3")._find(node.id))
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(blend(rgb, ids)).save(out_dir / "compare_per_chip.png")
    overlay(source, roads, window, out_dir / "compare_graph.png", numbers=False)
    report = {"window": list(window), "per_chip_tracker": {
        "tracks": len(tracks), "centre_line_m": round(inside_m, 1), "chips": len(chips), "seconds": round(seconds, 1)},
        "road_graph": window_totals(roads, window)}
    (out_dir / "compare.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="roadgraph.report")
    parser.add_argument("command", choices=("overlay", "compare"))
    parser.add_argument("src")
    parser.add_argument("graph")
    parser.add_argument("out")
    parser.add_argument("--window", type=lambda t: [int(v) for v in t.split(",")])
    parser.add_argument("--no-numbers", action="store_true")
    args = parser.parse_args(argv)
    source = TifSource(args.src, keep_open=2)
    roads = RoadGraph.load(args.graph)
    window = args.window or [int(v) for v in roads.frame.bounds]
    if args.command == "overlay":
        overlay(source, roads, window, args.out, numbers=not args.no_numbers)
    else:
        print(json.dumps(compare(source, roads, window, Path(args.out)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
