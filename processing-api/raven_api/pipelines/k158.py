"""The GPU pipeline: what the backend can measure today, wired to Raven's stages.

Built today:
  read     opens every GeoTIFF of the job and checks they share one coordinate system
  detect   counts objects with ``roadmarks`` (dashboard-detection) in each flight's orthophoto, inside a road
           map, and maps them to contract items; one row per road section along the axis
  measure  turns the counts into rows; match reports which rows meet a contract item

Not built yet, reported to Raven as skipped: align (flights against each other), ground (terrain model from the
elevation models), design (comparison with the LandXML surfaces). Volumes and layer areas come in with those;
each is one ``with ctx.stage(...)`` block below that appends rows.

Configuration (JSON, see ``config.example.json``)::

    {"axis": "data/k158/axis.geojson", "section_length_m": 200,
     "detect": [{"oz": "05.0010", "classes": ["Arrows"], "weights": "data/bunte-geotiff/best.pt",
                 "roi": {"previous": ".../road_mask.tif", "current": ".../road_mask.tif"},
                 "gsd": 0.05, "tile": 640, "overlap": 128, "conf": 0.6, "method": "YOLO11n arrows, 5 cm"}]}

``classes`` are the model's own class names. ``gsd`` (metres per model pixel) suits flights of different
resolution; ``scale`` (orthophoto pixels per model pixel) is used without it.

Needs the ``detect`` pixi environment (rasterio, ultralytics, roadmarks on the path).
"""
from __future__ import annotations

import json
from pathlib import Path

from ..contract import ApiError, Row, measurement_set
from .axis import Axis


def evidence_name(oz: str, slot: str) -> str:
    """File name stem of a detection's evidence; no dots, since roadmarks adds its suffixes with with_suffix."""
    return f"detections_{oz.replace('.', '-')}_{slot}"


def _yolo(spec: dict):
    from roadmarks import YoloDetector
    return YoloDetector(spec["weights"], conf=float(spec.get("conf", 0.25)), imgsz=int(spec.get("tile", 640)))


class K158Pipeline:
    id = "k158"
    name = "K158 · roadmarks detection (GPU)"
    description = "Counts objects in the orthophotos with roadmarks and bills them per road section."
    simulated = False
    stages = ("read", "detect", "measure", "match")

    def __init__(self, config: str | Path | None = None, detector_factory=None, **_):
        self.config_path = Path(config) if config else None
        self.config = json.loads(self.config_path.read_text(encoding="utf-8")) if self.config_path else {}
        self.detector_factory = detector_factory or _yolo

    def problems(self) -> list[str]:
        """What keeps a job from running, shown at start and in /api/v1/health."""
        specs = self.config.get("detect") or []
        found = [] if specs else ["nothing to measure: add 'detect' entries to the config (see config.example.json)"]
        if self.config.get("axis") and not Path(self.config["axis"]).is_file():
            found.append(f"axis not found: {self.config['axis']}")
        for spec in specs:
            for key in ("oz", "weights", "roi"):
                if key not in spec:
                    found.append(f"detect entry {spec.get('oz', '?')}: '{key}' is missing")
            if "weights" in spec and not Path(spec["weights"]).is_file():
                found.append(f"{spec.get('oz', '?')}: weights not found: {spec['weights']}")
            rois = spec.get("roi", {})
            if isinstance(rois, dict) and rois:
                found += [f"{spec.get('oz', '?')}: no road map for the {slot} flight"
                          for slot in ("previous", "current") if slot not in rois]
            for path in (rois.values() if isinstance(rois, dict) else [rois]):
                if not Path(path).is_file():
                    found.append(f"{spec.get('oz', '?')}: road map not found: {path}")
        return found

    def run(self, ctx) -> dict:
        specs = self.config.get("detect") or []
        if not specs:
            raise ApiError(500, "not_configured", "the k158 pipeline has nothing to measure: add 'detect' entries to "
                                                  "its config (see processing-api/config.example.json)")
        import rasterio

        with ctx.stage("read"):
            crs, pixels, count = set(), 0, 0
            for slot, flight in ctx.request.flights().items():
                for kind in flight.rasters():
                    with rasterio.open(ctx.raster(slot, kind).path) as src:
                        crs.add(src.crs.to_string() if src.crs else "")
                        pixels += src.width * src.height
                        count += 1
            if len(crs) > 1:
                raise ApiError(422, "crs_mismatch", "the GeoTIFFs use different coordinate systems: " + ", ".join(sorted(crs)))
            ctx.progress(1, f"{count} GeoTIFFs, {pixels / 1e9:.1f} gigapixels, {next(iter(crs)) or 'no CRS'}")

        ctx.skip("align", "not built yet: the flights are not aligned against each other")
        ctx.skip("ground", "not built yet: no terrain model from the elevation models")

        with ctx.stage("detect"):
            rows = self._detect(ctx, specs)

        ctx.skip("design", "not built yet: no comparison with the design surfaces")

        with ctx.stage("measure"):
            ctx.progress(1, f"{len(rows)} rows from {len(specs)} detected item(s)")

        with ctx.stage("match"):
            known = sum(1 for r in rows if ctx.request.item(r.oz))
            ctx.progress(1, f"{known} of {len(rows)} rows meet a contract item")

        return measurement_set(ctx.request, rows, processing={
            "pipeline": self.id, "simulated": False, "skipped": ["align", "ground", "design"]})

    # ---- detect ------------------------------------------------------------------------------------------
    def _detect(self, ctx, specs: list[dict]) -> list[Row]:
        import rasterio
        from roadmarks import OrthoTiler, Roi, scan
        from roadmarks.export import write_all

        axis = Axis.from_geojson(self.config["axis"]) if self.config.get("axis") else None
        section_m = float(self.config.get("section_length_m", 200))
        slots = [s for s in ("previous", "current") if ctx.raster(s, "orthophoto")]
        if "current" not in slots:
            raise ApiError(422, "no_orthophoto", "detection needs the orthophoto of the current flight")
        runs, done, detectors, rows = len(specs) * len(slots), 0, {}, []
        for spec in specs:
            oz, classes = spec["oz"], set(spec.get("classes") or [])
            centres: dict[str, list[tuple[float, float]]] = {}
            for slot in slots:
                raster = ctx.raster(slot, "orthophoto")
                key = (spec["weights"], float(spec.get("conf", 0.25)), int(spec.get("tile", 640)))
                if key not in detectors:
                    ctx.progress(done / runs, f"{oz}: loading the model")
                    detectors[key] = self.detector_factory(spec)
                unknown = classes - set(detectors[key].classes)
                if unknown:     # a misspelt class would silently count nothing
                    raise ApiError(500, "unknown_class",
                                   f"{oz}: the model has no class {', '.join(sorted(unknown))}; it has "
                                   f"{', '.join(detectors[key].classes)}")
                roi_path = spec["roi"][slot] if isinstance(spec["roi"], dict) else spec["roi"]
                scale = float(spec.get("scale", 2))
                if "gsd" in spec:
                    with rasterio.open(raster.path) as src:
                        scale = float(spec["gsd"]) / abs(src.res[0])
                with OrthoTiler(raster.path, Roi.from_file(roi_path, buffer_m=float(spec.get("roi_buffer_m", 1.5))),
                                scale=scale, tile=int(spec.get("tile", 640)),
                                overlap=int(spec.get("overlap", 128))) as tiler:
                    def tick(i, n, slot=slot):
                        ctx.progress((done + i / max(n, 1)) / runs, f"{oz}: {slot} flight, tile {i} of {n}")
                    boxes = [b for b in scan(tiler, detectors[key], progress=tick) if not classes or b.cls in classes]
                    write_all(boxes, ctx.workdir / evidence_name(oz, slot), tiler.transform, tiler.src.crs)
                    centres[slot] = [tuple(tiler.transform @ b.centre) for b in boxes]
                done += 1
            rows += self._rows(ctx, spec, centres, axis, section_m)
        return rows

    def _rows(self, ctx, spec: dict, centres: dict, axis: Axis | None, section_m: float) -> list[Row]:
        oz = spec["oz"]
        item = ctx.request.item(oz)
        method = spec.get("method") or f"object detection, {Path(spec['weights']).stem}"
        has_previous = "previous" in centres
        evidence = f"{ctx.job.id}/{evidence_name(oz, 'current')}.geojson"
        note = "" if has_previous else "no previous orthophoto: the previous count is not measured"
        common = dict(oz=oz, unit="Stk", method=method, atv=spec.get("atv", item.atv if item else ""),
                      evidence_ref=evidence, status="ok" if has_previous else "check")
        if axis is None:
            return [Row(station_from=0, station_to=0, qty_cumulative=len(centres["current"]),
                        qty_previous=len(centres["previous"]) if has_previous else None,
                        note=(note + "; " if note else "") + "no road axis configured: the whole site in one row", **common)]
        limit = float(spec.get("max_offset_m", 30))
        per_section: dict[str, list[int]] = {}
        sections = axis.sections(section_m)
        for slot, points in centres.items():
            counts = [0] * len(sections)
            if points:
                xs, ys = zip(*points)
                stations, offsets = axis.locate(xs, ys)
                for s, off in zip(stations, offsets):
                    if off <= limit:
                        counts[min(int(s // section_m), len(sections) - 1)] += 1
            per_section[slot] = counts
        rows = []
        for i, (a, b) in enumerate(sections):
            current = per_section["current"][i]
            previous = per_section["previous"][i] if has_previous else None
            if current or previous:
                rows.append(Row(station_from=a, station_to=b, qty_cumulative=current, qty_previous=previous,
                                note=note, **common))
        if not rows:   # nothing found is a result too: say so for the whole axis
            rows.append(Row(station_from=0, station_to=axis.length, qty_cumulative=0,
                            qty_previous=0 if has_previous else None,
                            note=(note + "; " if note else "") + "none found along the axis", **common))
        return rows
