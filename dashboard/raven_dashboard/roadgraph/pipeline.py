"""The offline build: orthophoto -> confidence mosaics -> clean mask -> graph -> stretches -> files."""
from __future__ import annotations

import json
import resource
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from tif_loader import TifSource

from ..road_tracking.analyzer import SCORE_FLOOR
from ..design import load_triangles
from ..road_tracking.detector import GRAPH_PROMPT, Sam3Road
from ..road_tracking.grid import LEVELS, Coverage
from ..road_tracking.turns import TurnConfig
from . import multiscale, planned
from .assign import assign_labels, outlines, quantify
from .clean import clean_mask, drop_small_components
from .export import NOTE, write_gpkg, write_graph_json, write_stats
from .graph import build_graph
from .mosaic import OFFSETS, build_mosaic, model_name
from .raster import Frame, Validity, read_tif, write_tif
from .roads import MAX_ID, RoadGraph
from .skeleton import arc_length
from .stretches import split_graph
from .trace import TraceConfig, trace as follow_roads

BYTES_PER_PIXEL = 16         # rough peak of the full-frame arrays at the finest level
MATCH_M = 5.0                # a coarse centre line this close to a fine one belongs to the same road
OUTPUTS = ("graph.json", "stats.json", "road_graph.gpkg", "labels.tif", "road_mask.tif", "agreement.tif",
           "trace_log.json", "design.tif")


def _commit() -> str | None:
    root = Path(__file__).resolve().parent
    try:
        head = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "-C", root, "status", "--porcelain", "-uno"], capture_output=True,
                               text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return head.stdout.strip() + (" (with uncommitted changes)" if dirty.stdout.strip() else "")


def _available_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return None


def _graph_stage(mask, resolution, confidence, turn, bridged=None):
    graph = build_graph(mask, resolution, confidence)
    stretches, nodes = split_graph(graph, resolution, turn, confidence)
    if len(stretches) > MAX_ID:
        raise ValueError(f"{len(stretches)} stretches: more than the {MAX_ID} the dashboard can show")
    labels = assign_labels(graph, stretches)
    quantify(stretches, labels, resolution, confidence, bridged)
    return graph, stretches, nodes, labels


def totals(stretches, nodes) -> dict:
    kinds = [n.kind for n in nodes.values()]
    return {"stretches": len(stretches), **{f"{k}_nodes": kinds.count(k) for k in ("junction", "end", "turn", "loop")},
            "components": len({s.component for s in stretches}),
            "centre_line_m": round(sum(s.length_m for s in stretches), 1),
            "area_m2": round(sum(s.area_m2 for s in stretches), 1),
            "bridged_length_m": round(sum(s.bridged_length_m for s in stretches), 1),
            "bridged_area_m2": round(sum(s.bridged_area_m2 for s in stretches), 1)}


def _length_agreement(coarse_graph, coarse_frame, graph, stretches, frame, resolution) -> dict:
    """Centre-line length of the coarse and the fine level, component by component (fine components)."""
    seeds = [s.seeds for s in stretches if len(s.seeds)]
    if not seeds or not coarse_graph.edges:
        return {"components_compared": 0}
    tree = cKDTree(np.vstack(seeds))
    owner = np.concatenate([np.full(len(s.seeds), s.component) for s in stretches if len(s.seeds)])
    ratio = coarse_frame.level / frame.level
    coarse_m: dict[int, float] = {}
    unmatched = 0.0
    for edge in coarse_graph.edges:
        if len(edge.path) < 2:
            continue
        lengths = np.diff(arc_length(edge.path)) * resolution * ratio
        middle = (edge.path[:-1] + edge.path[1:]) / 2 * ratio
        distance, nearest = tree.query(middle, distance_upper_bound=MATCH_M / resolution)
        hit = np.isfinite(distance)
        unmatched += float(lengths[~hit].sum())
        for component, length in zip(owner[nearest[hit]], lengths[hit]):
            coarse_m[int(component)] = coarse_m.get(int(component), 0.0) + float(length)
    fine_m: dict[int, float] = {}
    for s in stretches:
        fine_m[s.component] = fine_m.get(s.component, 0.0) + s.length_m
    both = [(k, fine_m[k], coarse_m[k]) for k in sorted(fine_m) if k in coarse_m]
    long = [c / f for _, f, c in both if f >= 50]
    return {"components_compared": len(both),
            "fine_m": round(sum(f for _, f, _ in both), 1), "coarse_m": round(sum(c for _, _, c in both), 1),
            "coarse_m_away_from_any_fine_line": round(unmatched, 1),
            "median_coarse_over_fine_for_components_over_50_m": round(float(np.median(long)), 3) if long else None,
            "largest": [{"component": k, "fine_m": round(f, 1), "coarse_m": round(c, 1)}
                        for k, f, c in sorted(both, key=lambda t: -t[1])[:30]]}


def _coarse_metrics(coarse_conf, coarse_frame, fine_mask_unvetoed, fused, frame, graph, stretches,
                    source, threshold, clean, area=None) -> dict:
    """Proxy figures comparing the two levels. They measure agreement, not accuracy."""
    res_coarse = source.info["resolution"][0] * coarse_frame.level
    res_fine = source.info["resolution"][0] * frame.level
    valid = Validity(source.path, coarse_frame)
    coarse_mask = clean_mask(coarse_conf >= round(threshold * 100), res_coarse, valid=valid, **clean)
    valid.close()
    ratio = coarse_frame.level // frame.level
    if area is not None:                                      # a clipped build: compare inside the clip only
        coarse_mask &= area[::ratio, ::ratio][:coarse_frame.height, :coarse_frame.width]
    coarse_graph = build_graph(coarse_mask, res_coarse, coarse_conf)

    fine_any = np.zeros(coarse_frame.shape, bool)             # coarse cells holding any fine road
    rows, cols = np.nonzero(fused)
    fine_any[np.minimum(rows // ratio, coarse_frame.height - 1), np.minimum(cols // ratio, coarse_frame.width - 1)] = True
    only_coarse = multiscale.single_level_components(
        coarse_mask, fine_any, coarse_frame, coarse_frame.transform(source.transform), res_coarse)
    support = np.zeros(frame.shape, bool)                     # fine pixels of pieces with any coarse support
    support[rows, cols] = True
    only_fine = multiscale.single_level_components(
        fine_mask_unvetoed, support, frame, frame.transform(source.transform), res_fine)
    return {"length_per_level": _length_agreement(coarse_graph, coarse_frame, graph, stretches, frame, res_fine),
            "centre_line_m_coarse_total": round(sum(e.length_m for e in coarse_graph.edges), 1),
            "only_at_coarse_level": only_coarse, "only_at_fine_level": only_fine}


def build(source_path, out_dir, *, levels=(16, 4), threshold: float = 0.5, offsets=OFFSETS,
          turn: TurnConfig | None = None, resume: bool = False, segmenter=None, progress=print,
          window=None, t_coarse_low: float = 0.25, veto: str = "pixel", buffer_m: float = 30.0, floor: float = SCORE_FLOOR,
          min_area_m2: float = 50, min_width_m: float = 1.5, close_m: float = 1.0, hole_m2: float = 200,
          trace: bool = True, trace_config: TraceConfig | None = None, ram_gb: float | None = None,
          readers: int = 6, design=None, clip_to=None, clip_buffer_m: float = 2.0) -> RoadGraph:
    """Build the road graph of one orthophoto into ``out_dir`` and return it loaded.

    ``levels`` are raster pixels per model pixel; the coarsest finds the roads, the finest draws
    them (one level alone skips the fusion). ``window`` (x0, y0, x1, y1 in raster pixels) limits
    the area. Only the local model sees the imagery.

    ``design`` (LandXML of the finished pavement) records how the roads relate to it without
    changing them; ``clip_to`` (any LandXML mesh) keeps only road within its footprint grown
    by ``clip_buffer_m``.
    """
    started = time.monotonic()
    say = progress or (lambda message: None)
    if veto not in multiscale.VETOES:
        raise ValueError(f"veto must be one of {', '.join(multiscale.VETOES)}")
    levels = tuple(sorted({int(v) for v in levels}, reverse=True))
    if not levels or any(v not in LEVELS for v in levels):
        raise ValueError(f"levels must be among {', '.join(map(str, LEVELS))}")
    if not 0 < threshold <= 1 or not 0 <= t_coarse_low <= 1:
        raise ValueError("thresholds are fractions between 0 and 1")
    turn = turn or TurnConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean = {"min_area_m2": min_area_m2, "min_width_m": min_width_m, "close_m": close_m, "hole_m2": hole_m2}
    coarse_level, level = levels[0], levels[-1]
    source = TifSource(source_path, keep_open=readers)
    timings: dict[str, float] = {}
    lap = [time.monotonic()]

    def timed(stage):
        now = time.monotonic()
        timings[stage] = round(now - lap[0], 1)
        lap[0] = now
        say(f"[{now - started:7.0f} s] {stage}: {timings[stage]} s")

    try:
        frames = {v: Frame.covering(source.width, source.height, v, window, align=coarse_level) for v in levels}
        frame = frames[level]
        needed = frame.width * frame.height * BYTES_PER_PIXEL / 1024 ** 3
        budget = ram_gb if ram_gb is not None else _available_gb()
        if budget is not None and needed > budget:
            raise MemoryError(f"level {level} over {frame.width} x {frame.height} pixels may need about {needed:.0f} GB; "
                              f"the budget is {budget:.0f} GB. Use a coarser level, a --window, or raise --ram-gb")
        for name in OUTPUTS:                                   # never leave an older graph looking current
            (out_dir / name).unlink(missing_ok=True)
        resolution = source.info["resolution"][0] * level
        for path in (design, clip_to):                         # a bad design file should fail before the model runs
            if path is not None:
                load_triangles(path, source)
        coverage = Coverage.from_source(source)
        segmenter = segmenter or Sam3Road(prompt=GRAPH_PROMPT)
        say(segmenter.load())
        timed("load")

        def mosaic_path(v):
            return out_dir / ("confidence.tif" if v == level else f"confidence_L{v}.tif")

        mosaics = {}
        select = None
        for v in levels:                                       # coarse first: it decides where the others run
            mosaics[v] = build_mosaic(source, coverage, segmenter, v, mosaic_path(v), offsets=offsets, floor=floor,
                                      progress=say, frame=frames[v], select=select, resume=resume, readers=readers)
            if v == coarse_level and len(levels) > 1:
                coarse_conf = read_tif(mosaic_path(v))[0]
                area = multiscale.candidate_area(
                    coarse_conf, source.info["resolution"][0] * v, t_coarse_low=t_coarse_low,
                    buffer_m=buffer_m, min_area_m2=min_area_m2)
                select = multiscale.chip_selector(area, frames[v])
                del area
            timed(f"mosaic_L{v}")

        confidence = read_tif(mosaic_path(level))[0]
        metrics: dict = {}
        if len(levels) > 1:
            raw, metrics["fusion"] = multiscale.fuse(confidence, frame, coarse_conf, frames[coarse_level],
                                                     t_fine=threshold, t_coarse_low=t_coarse_low, veto=veto)
            agree = multiscale.agreement([(read_tif(mosaic_path(v))[0], frames[v]) for v in levels], frame, threshold)
            write_tif(out_dir / "agreement.tif", agree, frame.transform(source.transform), source.crs)
            del agree
        else:
            raw = confidence >= round(threshold * 100)
        timed("fusion")

        valid = Validity(source.path, frame)
        mask = clean_mask(raw, resolution, valid=valid, **clean)
        pixel = resolution * resolution
        metrics["cleaning"] = {"before_m2": round(float(np.count_nonzero(raw)) * pixel, 1),
                               "added_by_filling_and_closing_m2": round(float(np.count_nonzero(mask & ~raw)) * pixel, 1),
                               "removed_by_opening_size_and_data_m2": round(float(np.count_nonzero(raw & ~mask)) * pixel, 1)}
        del raw
        area = None
        if clip_to is not None:
            area = planned.footprint(clip_to, source, frame, clip_buffer_m)
            before_clip = int(np.count_nonzero(mask))
            mask &= area
            drop_small_components(mask, min_area_m2 / pixel)
            metrics["clip"] = {"file": Path(clip_to).name, "buffer_m": clip_buffer_m,
                               "removed_m2": round((before_clip - int(np.count_nonzero(mask))) * pixel, 1)}
        timed("clean")
        graph, stretches, nodes, labels = _graph_stage(mask, resolution, confidence, turn)
        timed("graph")

        if len(levels) > 1:
            unvetoed = clean_mask(confidence >= round(threshold * 100), resolution, valid=valid, **clean)
            if area is not None:
                unvetoed &= area
            metrics["levels"] = _coarse_metrics(coarse_conf, frames[coarse_level], unvetoed, mask, frame, graph,
                                                stretches, source, threshold, clean, area)
            coarse_support = coarse_conf >= round(t_coarse_low * 100)
            del unvetoed, coarse_conf
            timed("metrics")

        bridged = None
        trace_report = {"enabled": False}
        if trace:
            cfg = trace_config or TraceConfig(threshold=threshold, turn_deg=turn.turn_deg)
            before = totals(stretches, nodes)
            result = follow_roads(graph, mask, frame, source, segmenter, valid, resolution, cfg,
                                  confidence=confidence, progress=say, min_len_m=turn.min_len_m)
            if area is not None:
                result.added &= area
                result.bridged &= area
            trace_report = {"enabled": True, "config": asdict(cfg), **result.summary(), "before": before}
            (out_dir / "trace_log.json").write_text(json.dumps(result.log, indent=1) + "\n")
            added = result.added
            if added.any():                                    # how much of it the global passes had seen
                observed = read_tif(mosaic_path(level))[0][added] >= round(threshold * 100)
                trace_report["added_seen_by_fine_mosaic"] = round(float(observed.mean()), 3)
                if len(levels) > 1:
                    rows, cols = np.nonzero(added)
                    ratio = coarse_level // level
                    support = coarse_support[np.minimum(rows // ratio, coarse_support.shape[0] - 1),
                                             np.minimum(cols // ratio, coarse_support.shape[1] - 1)]
                    trace_report["added_with_coarse_support"] = round(float(support.mean()), 3)
            if result.added.any() or result.bridged.any():
                bridged = result.bridged & ~result.added
                mask = mask | result.added | bridged
                del graph, labels
                graph, stretches, nodes, labels = _graph_stage(mask, resolution, confidence, turn, bridged)
            trace_report["after"] = totals(stretches, nodes)
            timed("trace")
        valid.close()

        transform = frame.transform(source.transform)
        coded = mask.astype(np.uint8)
        if bridged is not None:
            coded[bridged] = 2
        write_tif(out_dir / "road_mask.tif", coded, transform, source.crs)
        del coded
        write_tif(out_dir / "labels.tif", labels.astype(np.uint32, copy=False), transform, source.crs)
        polygons = outlines(labels, transform, len(stretches))
        write_gpkg(out_dir, source, frame, stretches, nodes, polygons)
        timed("export")

        full = sum(m["chips_in_frame"] for v, m in mosaics.items() if v != coarse_level or len(levels) == 1)
        run = sum(m["chips_total"] for v, m in mosaics.items() if v != coarse_level or len(levels) == 1)
        seconds = time.monotonic() - started
        write_stats(out_dir, {
            "note": NOTE, "accuracy": "not measured: no hand labels exist",
            "source": {"name": source.path.name, "width": source.width, "height": source.height},
            "parameters": {"levels": list(levels), "threshold": threshold, "t_coarse_low": t_coarse_low,
                           "veto": veto if len(levels) > 1 else None, "buffer_m": buffer_m, "offsets": [list(o) for o in offsets], "score_floor": floor,
                           **clean, "turn": asdict(turn), "window": list(window) if window else None,
                           "clip_to": Path(clip_to).name if clip_to else None,
                           "clip_buffer_m": clip_buffer_m if clip_to else None},
            "model": model_name(segmenter), "software_commit": _commit(),
            "resolution_m": resolution, "totals": totals(stretches, nodes),
            "road_mask_area_m2": round(float(np.count_nonzero(mask)) * resolution ** 2, 1),
            "mosaics": {str(v): m for v, m in mosaics.items()},
            "chip_saving": {"fine_chips_run": run, "fine_chips_full_grid": full,
                            "saved_share": round(1 - run / full, 3) if full else None},
            "proxy_metrics": metrics, "trace": trace_report, "timings_s": timings,
            "wall_time_s": round(seconds, 1),
            "peak_ram_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2)})
        write_graph_json(out_dir, source, frame, stretches, nodes)     # last: it marks the graph complete
        if design is not None:
            del mask, labels, confidence, graph
            planned.annotate(out_dir, source, design, progress=say)
            timed("design")
        say(f"[{seconds:7.0f} s] {len(stretches)} stretches, "
            f"{totals(stretches, nodes)['centre_line_m']} m of centre line -> {out_dir}")
    finally:
        source.close()
    return RoadGraph.load(out_dir)
