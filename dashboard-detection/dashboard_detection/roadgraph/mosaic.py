"""The corridor confidence mosaic: the road model on two offset chip grids, averaged per pixel.

Each pass keeps only the chip cores, so it tiles the frame exactly; the second pass is
shifted by half a core, which puts every seam of one pass inside a core of the other. A
pixel's confidence is the mean over the passes that looked at it. The union of the model's
instances is used; their ids are ignored.

A run is resumable: finished chips are recorded next to the output (``<name>.work/``) and
the work folder is removed once the GeoTIFF is complete.
"""
from __future__ import annotations

import json
import shutil
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio

from ..road_tracking import grid
from ..road_tracking.analyzer import MIN_VALID, SCORE_FLOOR, read_chip
from ..road_tracking.detector import RoadSegmentation
from .raster import Frame, write_tif

OFFSETS = ((0.0, 0.0), (0.5, 0.5))
TAG = "raven_mosaic"


def segment_confidence(segmenter, rgb: np.ndarray, floor: float) -> np.ndarray:
    result = segmenter.segment(rgb, floor)
    return result.confidence if isinstance(result, RoadSegmentation) else np.asarray(result, np.uint8)


def model_name(segmenter) -> str:
    return " / ".join(str(v) for v in (getattr(segmenter, "model_id", None) or type(segmenter).__name__,
                                       getattr(segmenter, "prompt", None)) if v)


def _paste(target: np.ndarray, frame: Frame, chip, values: np.ndarray) -> None:
    """Copy a chip core's values into a frame-sized array, clipped to the frame."""
    col = (chip.core[0] - frame.x0) // frame.level
    row = (chip.core[1] - frame.y0) // frame.level
    r0, c0 = max(0, row), max(0, col)
    r1, c1 = min(frame.height, row + grid.CORE), min(frame.width, col + grid.CORE)
    if r0 < r1 and c0 < c1:
        target[r0:r1, c0:c1] = values[r0 - row:r1 - row, c0 - col:c1 - col]


def _prefetch(source, chips, readers: int):
    """``(chip, rgb, valid)`` in order, reading ahead on a few threads while the model runs."""
    pool = ThreadPoolExecutor(max(1, readers))
    try:
        waiting = deque()
        todo = iter(chips)
        while True:
            for chip in todo:
                waiting.append((chip, pool.submit(read_chip, source, chip)))
                if len(waiting) >= 2 * readers:
                    break
            if not waiting:
                return
            chip, future = waiting.popleft()
            yield (chip, *future.result())
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def build_mosaic(source, coverage, segmenter, level: int, out_path, *, offsets=OFFSETS, floor: float = SCORE_FLOOR,
                 progress=None, frame: Frame | None = None, select=None, resume: bool = False, readers: int = 6) -> dict:
    """Write the confidence mosaic (uint8 percent) of one level and return what was done.

    ``frame`` limits the area (default: the whole raster); ``select(chip)`` limits the chips.
    ``segmenter`` must already be loaded.
    """
    say = progress or (lambda message: None)
    out_path = Path(out_path)
    frame = frame or Frame.covering(source.width, source.height, level)
    if frame.level != level:
        raise ValueError("the frame's level differs from the mosaic's")
    passes = []
    for offset in offsets:
        chips = grid.shifted_chips(level, offset, coverage, frame.bounds)
        full = len(chips)
        if select is not None:
            chips = [c for c in chips if select(c)]
        passes.append((chips, full))
    settings = {"source": source.path.name, "size": [source.width, source.height], "level": level,
                "offsets": [list(o) for o in offsets], "floor": floor, "model": model_name(segmenter),
                "frame": [frame.x0, frame.y0, frame.width, frame.height],
                "chips": [[c.id for c in chips] for chips, _ in passes]}
    work = out_path.with_name(out_path.name + ".work")
    header = json.dumps(settings, sort_keys=True)

    if resume and out_path.exists() and not work.exists():
        with rasterio.open(out_path) as done_tif:
            tag = json.loads(done_tif.tags().get(TAG, "{}"))
        if tag.get("settings") != header:
            raise ValueError(f"{out_path} was built with other settings; run without --resume to rebuild it")
        say(f"level {level}: mosaic already complete")
        return {**tag["stats"], "reused": True}

    done_file = work / "done.txt"
    done: dict[str, str] = {}
    if resume and done_file.exists():
        lines = done_file.read_text().split("\n")
        if lines[0] != header:
            raise ValueError(f"{work} belongs to a run with other settings; run without --resume to start again")
        done = dict(line.split(" ") for line in lines[1:-1])           # a half-written last line is ignored
        done_file.write_text("\n".join([header, *(f"{k} {v}" for k, v in done.items()), ""]))
    else:
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        done_file.write_text(header + "\n")
    out_path.unlink(missing_ok=True)

    layers = []
    for k in range(len(passes)):
        path = work / f"pass{k}.npy"
        mode = "r+" if path.exists() else "w+"
        layers.append(np.lib.format.open_memmap(path, mode=mode, dtype=np.uint8, shape=frame.shape))

    total = sum(len(chips) for chips, _ in passes)
    grid_total = sum(full for _, full in passes)
    say(f"level {level}: {total} chips to cover ({grid_total} with data in the frame, {len(passes)} passes), "
        f"{len(done)} already done")
    started, ran, reported = time.monotonic(), 0, time.monotonic()
    with done_file.open("a") as record:
        for k, (chips, _) in enumerate(passes):
            todo = [c for c in chips if c.id not in done]
            for chip, rgb, valid in _prefetch(source, todo, readers):
                state = "empty"
                if valid.mean() >= MIN_VALID:
                    confidence = segment_confidence(segmenter, rgb, floor)
                    core = slice(grid.MARGIN, grid.MARGIN + grid.CORE)
                    _paste(layers[k], frame, chip, np.where(valid[core, core], confidence[core, core], 0))
                    state, ran = "run", ran + 1
                record.write(f"{chip.id} {state}\n")                   # after the pixels: a repeat is harmless
                record.flush()
                done[chip.id] = state
                if time.monotonic() - reported >= 20:
                    reported = time.monotonic()
                    say(f"level {level}: {len(done)} / {total} chips, {ran / (reported - started):.2f} chips/s")
    seconds = time.monotonic() - started

    mean = np.zeros(frame.shape, np.uint8)
    both_any = both_all = 0
    ones = np.ones((grid.CORE, grid.CORE), bool)
    covered = []
    for chips, _ in passes:
        seen = np.zeros(frame.shape, bool)
        for chip in chips:
            if done.get(chip.id) == "run":
                _paste(seen, frame, chip, ones)
        covered.append(seen)
    for r in range(0, frame.height, 1024):
        stack = np.stack([layer[r:r + 1024] for layer in layers]).astype(np.uint16)
        seen = np.stack([c[r:r + 1024] for c in covered])
        count = seen.sum(axis=0, dtype=np.uint16)
        summed = (stack * seen).sum(axis=0, dtype=np.uint16)
        block = mean[r:r + 1024]
        looked = count > 0
        block[looked] = (summed[looked] + count[looked] // 2) // count[looked]
        if len(passes) > 1:
            twice = count == len(passes)
            road = (stack >= 50) & twice
            both_any += int(road.any(axis=0).sum())
            both_all += int((road.sum(axis=0) == len(passes)).sum())
    del layers, covered

    stats = {"level": level, "chips_total": total, "chips_in_frame": grid_total, "chips_run": sum(
        v == "run" for v in done.values()), "chips_empty": sum(v == "empty" for v in done.values()),
        "chips_this_session": ran, "seconds": round(seconds, 1),
        "chips_per_second": round(ran / seconds, 3) if seconds > 0 and ran else None,
        "pass_agreement": round(both_all / both_any, 4) if both_any else None}
    write_tif(out_path, mean, frame.transform(source.transform), source.crs)
    with rasterio.open(out_path, "r+") as dst:
        dst.update_tags(**{TAG: json.dumps({"settings": header, "stats": stats})})
    shutil.rmtree(work)
    say(f"level {level}: done, {stats['chips_run']} chips with imagery in {seconds:.0f} s")
    return stats
