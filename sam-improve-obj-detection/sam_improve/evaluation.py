"""Region-level detection and quantity metrics for exhaustive annotations."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Point, Polygon, shape
from shapely.ops import transform as transform_geometry


def _polygon(points):
    polygon = Polygon(points)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    return polygon


def _world_polygon(record):
    points = record.get("polygon_world")
    if points is None:
        raise ValueError("detections and labels must include polygon_world")
    return _polygon(points)


def load_regions(path, target_crs="EPSG:25832") -> list[dict]:
    """Read region GeoJSON and return geometries in the raster's CRS."""
    import json
    from pathlib import Path
    from pyproj import CRS, Transformer

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    crs_entry = data.get("crs", {}).get("properties", {}).get("name", target_crs)
    source_crs, target = CRS.from_user_input(crs_entry), CRS.from_user_input(target_crs)
    project = None if source_crs == target else Transformer.from_crs(source_crs, target, always_xy=True).transform
    result = []
    for index, feature in enumerate(data.get("features", [])):
        geometry = shape(feature["geometry"])
        if project:
            geometry = transform_geometry(project, geometry)
        properties = feature.get("properties", {})
        region_id = str(properties.get("id", feature.get("id", f"region-{index:04d}")))
        result.append({"id": region_id, "split": properties.get("split"),
                       "block_id": str(properties.get("block_id", region_id)),
                       "geometry": geometry})
    return result


def _label_polygon(label):
    points = getattr(label, "polygon_world", None)
    if points is None:
        points = label.get("polygon_world")
    return _polygon(points)


def _label_center(label):
    value = getattr(label, "center_world", None)
    return tuple(value if value is not None else label["center_world"])


def _label_length(label):
    value = getattr(label, "long_axis_m", None)
    return float(value if value is not None else label["long_axis_m"])


def _region_label_items(labels, region):
    return [(label, _label_polygon(label)) for label in labels
            if region["geometry"].covers(Point(_label_center(label)))]


def _region_detection_items(detections, region):
    result = []
    for detection in detections:
        center = detection.get("centroid_world")
        if center is not None and region["geometry"].covers(Point(center)):
            result.append(detection)
    return result


def pairwise_iou(predictions, ground_truth):
    matrix = np.zeros((len(predictions), len(ground_truth)), dtype=float)
    pred_shapes = [_world_polygon(item) for item in predictions]
    gt_shapes = [_world_polygon(item) for item in ground_truth]
    for i, a in enumerate(pred_shapes):
        for j, b in enumerate(gt_shapes):
            union = a.union(b).area
            if union:
                matrix[i, j] = a.intersection(b).area / union
    return matrix


def _matches(predictions, ground_truth, nominal_size_m: float, iou_threshold: float = 0.5):
    if not predictions or not ground_truth:
        return []
    ious = pairwise_iou(predictions, ground_truth)
    weights = np.zeros_like(ious)
    for i, prediction in enumerate(predictions):
        p = Point(prediction["centroid_world"])
        for j, label in enumerate(ground_truth):
            if ious[i, j] >= iou_threshold:
                weights[i, j] = 1.0 + ious[i, j]
            else:
                center = _label_center(label)
                distance = p.distance(Point(center))
                radius = 0.5 * nominal_size_m
                if radius > 0 and distance <= radius:
                    weights[i, j] = 0.5 * (1.0 - distance / radius)
    row, col = linear_sum_assignment(-weights)
    return [(int(i), int(j), float(ious[i, j])) for i, j in zip(row, col) if weights[i, j] > 0]


def _block_table(detections, labels, regions, threshold, kind, nominal_size_m):
    table = []
    for region in regions:
        gt = _region_label_items(labels, region)
        region_labels = [item[0] for item in gt]
        preds = [d for d in _region_detection_items(detections, region)
                 if float(d.get("score", 0)) >= threshold]
        matches = _matches(preds, region_labels, nominal_size_m)
        tp, fp, fn = len(matches), len(preds) - len(matches), len(region_labels) - len(matches)
        row = {"region_id": region["id"], "block_id": region["block_id"],
               "split": region["split"], "n_gt": len(region_labels), "n_pred": len(preds),
               "tp": tp, "fp": fp, "fn": fn, "signed_count_error": len(preds) - len(region_labels)}
        if kind == "length":
            gt_length = sum(_label_length(label) for label in region_labels)
            pred_length = sum(float(d.get("long_axis_m", 0)) for d in preds)
            row.update(gt_length_m=gt_length, pred_length_m=pred_length,
                       signed_length_error_m=pred_length - gt_length,
                       relative_length_error=(pred_length - gt_length) / gt_length if gt_length else None)
        table.append(row)
    return table


def _bootstrap(values, rng, draws=2000):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(values):
        return [None, None]
    if draws <= 0:
        return [None, None]
    if len(values) == 1:
        value = float(values[0])
        return [value, value]
    samples = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[samples].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def _ratio_bootstrap(blocks, rng, draws, numerator, denominator):
    if not blocks or draws <= 0:
        return [None, None]
    values = []
    for indices in (np.zeros((1, 1), dtype=int) if len(blocks) == 1 else
                    rng.integers(0, len(blocks), size=(draws, len(blocks)))):
        rows = [row for index in indices for row in blocks[int(index)]]
        values.append(numerator(rows) / denominator(rows) if denominator(rows) else 0.0)
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def _pr_curve(detections, labels, regions):
    gt = [label for label in labels
          if any(region["geometry"].covers(Point(_label_center(label))) for region in regions)]
    ranked = sorted((d for d in detections
                     if any(region["geometry"].covers(Point(d["centroid_world"])) for region in regions)),
                    key=lambda d: float(d.get("score", 0)), reverse=True)
    gt_shapes = [_label_polygon(label) for label in gt]
    matched = set()
    tp = fp = 0
    curve = [{"score": 1.0, "precision": 1.0, "recall": 0.0, "tp": 0, "fp": 0}]
    for detection in ranked:
        polygon = _world_polygon(detection)
        candidates = []
        for index, ground in enumerate(gt_shapes):
            if index in matched:
                continue
            union = polygon.union(ground).area
            candidates.append((polygon.intersection(ground).area / union if union else 0.0, index))
        overlap, best = max(candidates, default=(0.0, -1))
        if overlap >= 0.5:
            matched.add(best)
            tp += 1
        else:
            fp += 1
        curve.append({"score": float(detection.get("score", 0)),
                      "precision": tp / (tp + fp), "recall": tp / len(gt) if gt else 0.0,
                      "tp": tp, "fp": fp})
    return curve


def _ap50(detections, labels, regions, nominal_size_m):
    ranked = sorted((d for d in detections
                     if any(r["geometry"].covers(Point(d["centroid_world"])) for r in regions)),
                    key=lambda d: float(d.get("score", 0)), reverse=True)
    ground_truth = [label for label in labels
                    if any(r["geometry"].covers(Point(_label_center(label))) for r in regions)]
    if not ground_truth:
        return None
    matched = set()
    tp, fp = [], []
    gt_shapes = [_label_polygon(label) for label in ground_truth]
    for detection in ranked:
        polygon = _world_polygon(detection)
        candidates = [(polygon.intersection(g).area / polygon.union(g).area if polygon.union(g).area else 0, i)
                      for i, g in enumerate(gt_shapes) if i not in matched]
        best_iou, best_index = max(candidates, default=(0.0, -1))
        if best_iou >= 0.5:
            matched.add(best_index)
            tp.append(1)
            fp.append(0)
        else:
            tp.append(0)
            fp.append(1)
    if not tp:
        return 0.0
    cumulative_tp, cumulative_fp = np.cumsum(tp), np.cumsum(fp)
    recall = cumulative_tp / len(ground_truth)
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1)
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    change = np.where(recall[1:] != recall[:-1])[0]
    return float(np.sum((recall[change + 1] - recall[change]) * precision[change + 1]))


def evaluate(detections, labels, regions, *, threshold: float, kind: str,
             nominal_size_m: float, bootstrap_draws: int = 2000, seed: int = 17) -> dict:
    """Score predictions against exhaustive regions and bootstrap by region block."""
    block_rows = _block_table(detections, labels, regions, threshold, kind, nominal_size_m)
    tp = sum(row["tp"] for row in block_rows)
    fp = sum(row["fp"] for row in block_rows)
    fn = sum(row["fn"] for row in block_rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    rng = np.random.default_rng(seed)
    blocks: dict[str, list[dict]] = {}
    for row in block_rows:
        blocks.setdefault(row["block_id"], []).append(row)
    block_count_errors = [sum(row["signed_count_error"] for row in rows) for rows in blocks.values()]
    result = {"threshold": threshold, "precision": precision, "recall": recall, "f1": f1,
              "ap50": _ap50(detections, labels, regions, nominal_size_m) if bootstrap_draws > 0 else None,
              "pr_curve": _pr_curve(detections, labels, regions) if bootstrap_draws > 0 else [],
              "n_blocks": len(blocks), "block_rows": block_rows,
              "count_mean_absolute_error": float(np.mean(np.abs(block_count_errors))) if block_count_errors else None,
              "count_blocks_within_1": (sum(abs(v) <= 1 for v in block_count_errors) / len(block_count_errors)
                                         if block_count_errors else None),
              "total_signed_count_error": int(sum(block_count_errors)),
              "count_mae_ci95": _bootstrap([abs(v) for v in block_count_errors], rng, bootstrap_draws),
              "within_1_ci95": _bootstrap([float(abs(v) <= 1) for v in block_count_errors], rng, bootstrap_draws),
              "signed_count_ci95": _bootstrap(block_count_errors, rng, bootstrap_draws)}
    result.update(
        precision_ci95=_ratio_bootstrap(
            list(blocks.values()), rng, bootstrap_draws,
            lambda rows: sum(row["tp"] for row in rows),
            lambda rows: sum(row["tp"] + row["fp"] for row in rows)),
        recall_ci95=_ratio_bootstrap(
            list(blocks.values()), rng, bootstrap_draws,
            lambda rows: sum(row["tp"] for row in rows),
            lambda rows: sum(row["tp"] + row["fn"] for row in rows)),
        f1_ci95=_ratio_bootstrap(
            list(blocks.values()), rng, bootstrap_draws,
            lambda rows: 2 * sum(row["tp"] for row in rows),
            lambda rows: 2 * sum(row["tp"] for row in rows) +
                         sum(row["fp"] + row["fn"] for row in rows)),
    )
    if kind == "length":
        errors = [row["relative_length_error"] for row in block_rows]
        errors = [value for value in errors if value is not None]
        result.update(length_mean_absolute_relative_error=(float(np.mean(np.abs(errors))) if errors else None),
                      length_total_relative_error=(
                          sum(row["pred_length_m"] for row in block_rows) /
                          sum(row["gt_length_m"] for row in block_rows) - 1
                          if sum(row["gt_length_m"] for row in block_rows) else None),
                      length_relative_error_ci95=_bootstrap([abs(value) for value in errors], rng, bootstrap_draws),
                      length_total_relative_error_ci95=_ratio_bootstrap(
                          list(blocks.values()), rng, bootstrap_draws,
                          lambda rows: sum(row["pred_length_m"] for row in rows) -
                                       sum(row["gt_length_m"] for row in rows),
                          lambda rows: sum(row["gt_length_m"] for row in rows)))
    return result


def choose_threshold(detections, labels, regions, *, kind: str, nominal_size_m: float,
                     min_precision: float = 0.95) -> tuple[float, dict]:
    """Choose the validation threshold with best F1 while meeting precision."""
    scores = sorted({float(d.get("score", 0)) for d in detections}, reverse=True)
    candidates = sorted(set(scores + [0.0, 1.0]))
    if len(candidates) > 201:
        candidates = sorted(set(float(v) for v in np.quantile(scores, np.linspace(0, 1, 201))) | {0.0, 1.0})
    best = None
    fallback = None
    for threshold in candidates:
        metrics = evaluate(detections, labels, regions, threshold=threshold, kind=kind,
                           nominal_size_m=nominal_size_m, bootstrap_draws=0)
        row = (metrics["f1"], metrics["recall"], threshold)
        if fallback is None or row > fallback[0]:
            fallback = (row, threshold, metrics)
        if metrics["precision"] >= min_precision and (best is None or row > best[0]):
            best = (row, threshold, metrics)
    selected = best or fallback
    return selected[1], selected[2]

