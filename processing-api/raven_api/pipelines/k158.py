"""The GPU pipeline: what the backend can measure today, wired to Raven's stages.

Built today:
  read     opens every GeoTIFF of the job and checks they share one coordinate system
  detect   counts objects with ``roadmarks`` in each flight's orthophoto, inside a road map, and maps them to
           contract items; one row per road section along the axis. An entry with ``"source": "dashboard"``
           takes the boxes from the dashboard's background detector instead of scanning (dashboard_marks.py)
  measure  turns the counts into rows; match reports which rows meet a contract item

Not built yet, reported to Raven as skipped: align (flights against each other), ground (terrain model from the
elevation models), design (comparison with the LandXML surfaces). Volumes and layer areas come in with those;
each is one ``with ctx.stage(...)`` block below that appends rows.

Configuration (JSON, see ``config.example.json``)::

    {"axis": "data/k158/axis.geojson", "section_length_m": 200,
     "detect": [{"oz": "05.0010", "classes": ["arrow"], "weights": "data/detection/weights/arrows-v2.pt",
                 "roi": {"previous": ".../road_mask.tif", "current": ".../road_mask.tif"},
                 "scale": 2, "tile": 640, "overlap": 128, "conf": 0.25, "method": "YOLO11n arrows, 5 cm"}]}

or, with the dashboard running ``scripts/dashboard_detector.sh`` on the same machine::

    {"dashboard": {"url": "http://127.0.0.1:8097", "wait_s": 1800},
     "detect": [{"oz": "05.0010", "source": "dashboard", "classes": ["Arrows"], "conf": 0.25}]}

Every job writes ``evidence.json`` next to its result: each box with class, score, world bounds, station and
offset along the axis, and whether it was counted (``GET /api/v1/jobs/<id>/evidence``).

Needs the ``detect`` pixi environment (rasterio, ultralytics, roadmarks on the path).
"""
from __future__ import annotations

import json
from pathlib import Path

from ..contract import ApiError, Row, measurement_set
from .axis import Axis
from .dashboard_marks import DEFAULT_URL, DashboardMarks, write_geojson

EVIDENCE = "evidence.json"


def evidence_name(oz: str, slot: str) -> str:
    """File name stem of a detection's evidence; no dots, since roadmarks adds its suffixes with with_suffix."""
    return f"detections_{oz.replace('.', '-')}_{slot}"


def _yolo(spec: dict):
    from roadmarks import YoloDetector
    return YoloDetector(spec["weights"], conf=float(spec.get("conf", 0.25)))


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
        dashboard = self.config.get("dashboard") or {}
        self.dashboard = DashboardMarks(dashboard.get("url", DEFAULT_URL), float(dashboard.get("timeout_s", 10)))
        self.dashboard_wait_s = float(dashboard.get("wait_s", 1800))
        self.dashboard_poll_s = float(dashboard.get("poll_s", 2))

    @staticmethod
    def _from_dashboard(spec: dict) -> bool:
        return spec.get("source") == "dashboard"

    def problems(self) -> list[str]:
        """What keeps a job from running, shown at start and in /api/v1/health."""
        specs = self.config.get("detect") or []
        found = [] if specs else ["nothing to measure: add 'detect' entries to the config (see config.example.json)"]
        if self.config.get("axis") and not Path(self.config["axis"]).is_file():
            found.append(f"axis not found: {self.config['axis']}")
        if any(self._from_dashboard(s) for s in specs):
            problem = self.dashboard.problem()
            if problem:
                found.append(problem)
        for spec in specs:
            if spec.get("source") not in (None, "scan", "dashboard"):
                found.append(f"detect entry {spec.get('oz', '?')}: source must be scan or dashboard")
            if self._from_dashboard(spec):
                if "oz" not in spec:
                    found.append("detect entry ?: 'oz' is missing")
                continue
            for key in ("oz", "weights", "roi"):
                if key not in spec:
                    found.append(f"detect entry {spec.get('oz', '?')}: '{key}' is missing")
            if "weights" in spec and not Path(spec["weights"]).is_file():
                found.append(f"{spec.get('oz', '?')}: weights not found: {spec['weights']}")
            rois = spec.get("roi", {})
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
        axis = Axis.from_geojson(self.config["axis"]) if self.config.get("axis") else None
        section_m = float(self.config.get("section_length_m", 200))
        slots = [s for s in ("previous", "current") if ctx.raster(s, "orthophoto")]
        if "current" not in slots:
            raise ApiError(422, "no_orthophoto", "detection needs the orthophoto of the current flight")
        runs, done, detectors, rows, evidence, crs = len(specs) * len(slots), 0, {}, [], [], None
        for spec in specs:
            oz, classes = spec["oz"], set(spec.get("classes") or [])
            centres: dict[str, list[tuple[float, float]]] = {}
            live = []
            for slot in slots:
                if self._from_dashboard(spec):
                    found, facts = self._from_dashboard_survey(ctx, spec, slot, done, runs)
                else:
                    found, facts = self._scan(ctx, spec, slot, done, runs, detectors)
                boxes = [b for b in found if (not classes or b["cls"] in classes)
                         and b["score"] >= float(spec.get("conf", 0.0))]
                crs = crs or facts.get("crs")
                if facts.get("live"):
                    live.append(f"{slot}: {facts.get('road_map')}")
                if facts["source"] == "dashboard":      # the scan wrote roadmarks' own evidence files
                    write_geojson(boxes, ctx.workdir / evidence_name(oz, slot), facts.get("crs"))
                centres[slot] = [((b["left"] + b["right"]) / 2, (b["bottom"] + b["top"]) / 2) for b in boxes]
                evidence.append(self._evidence(ctx, spec, slot, boxes, centres[slot], facts, axis))
                done += 1
            spec_rows = self._rows(ctx, spec, centres, axis, section_m)
            if live:     # the dashboard's live road map: only the road segmented so far was counted
                extra = "counted on the road the dashboard has segmented so far (" + "; ".join(live) + ")"
                for row in spec_rows:
                    row.note = f"{row.note}; {extra}" if row.note else extra
            rows += spec_rows
        (ctx.workdir / EVIDENCE).write_text(json.dumps(
            {"crs": crs, "axis": bool(axis), "section_length_m": section_m if axis else None,
             "axis_length_m": round(axis.length, 2) if axis else None, "items": evidence},
            ensure_ascii=False), encoding="utf-8")
        return rows

    def _scan(self, ctx, spec: dict, slot: str, done: int, runs: int, detectors: dict):
        """Boxes in world coordinates from a fresh roadmarks scan of this flight's orthophoto."""
        from roadmarks import OrthoTiler, Roi, scan
        from roadmarks.export import write_all

        oz, raster, key = spec["oz"], ctx.raster(slot, "orthophoto"), spec["weights"]
        if key not in detectors:
            ctx.progress(done / runs, f"{oz}: loading the model")
            detectors[key] = self.detector_factory(spec)
        roi_path = spec["roi"][slot] if isinstance(spec["roi"], dict) else spec["roi"]
        with OrthoTiler(raster.path, Roi.from_file(roi_path, buffer_m=float(spec.get("roi_buffer_m", 1.5))),
                        scale=float(spec.get("scale", 2)), tile=int(spec.get("tile", 640)),
                        overlap=int(spec.get("overlap", 128))) as tiler:
            def tick(i, n):
                ctx.progress((done + i / max(n, 1)) / runs, f"{oz}: {slot} flight, tile {i} of {n}")
            classes = set(spec.get("classes") or [])
            found = [b for b in scan(tiler, detectors[key], progress=tick) if not classes or b.cls in classes]
            write_all(found, ctx.workdir / evidence_name(oz, slot), tiler.transform, tiler.src.crs)
            boxes = []
            for b in found:
                left, bottom, right, top = b.world(tiler.transform)
                boxes.append({"cls": b.cls, "score": round(float(b.score), 4), "left": left, "bottom": bottom,
                              "right": right, "top": top})
            crs = tiler.src.crs.to_string() if tiler.src.crs else None
        return boxes, {"source": "scan", "crs": crs, "road_map": Path(roi_path).name,
                       "scale": float(spec.get("scale", 2))}

    def _from_dashboard_survey(self, ctx, spec: dict, slot: str, done: int, runs: int):
        """Boxes in world coordinates from the dashboard's background detector, once it has scanned the survey."""
        oz, raster = spec["oz"], ctx.raster(slot, "orthophoto")
        ctx.progress(done / runs, f"{oz}: {slot} flight, asking the dashboard")
        survey = self.dashboard.find(raster)

        def tick(fraction, n, total):
            ctx.progress((done + fraction) / runs, f"{oz}: {slot} flight, the dashboard has scanned {n:,} of "
                                                   f"{total:,} areas")
        out = self.dashboard.wait(survey, tick, self.dashboard_wait_s, self.dashboard_poll_s)
        ctx.progress((done + 1) / runs, f"{oz}: {slot} flight, {len(out['boxes'])} boxes from the dashboard")
        return out["boxes"], {"source": "dashboard", "crs": out.get("crs"), "road_map": out.get("road_map"),
                              "scale": out.get("scale"), "live": bool(out.get("live"))}

    def _evidence(self, ctx, spec: dict, slot: str, boxes: list[dict], centres: list, facts: dict,
                  axis: Axis | None) -> dict:
        """One item and flight of evidence.json: every box with its place along the axis."""
        limit = float(spec.get("max_offset_m", 30))
        stations = offsets = [None] * len(boxes)
        if axis is not None and centres:
            xs, ys = zip(*centres)
            s, o = axis.locate(xs, ys)
            stations, offsets = [round(float(v), 2) for v in s], [round(float(v), 2) for v in o]
        flight = ctx.request.flights()[slot]
        raster = ctx.raster(slot, "orthophoto")
        out = []
        for b, (e, n), st, off in zip(boxes, centres, stations, offsets):
            out.append({"cls": b["cls"], "score": b["score"],
                        "bbox": [round(b["left"], 3), round(b["bottom"], 3), round(b["right"], 3), round(b["top"], 3)],
                        "centre": [round(e, 3), round(n, 3)], "station": st, "offset": off,
                        "counted": off is None or off <= limit})
        return {"oz": spec["oz"], "flight": slot, "date": flight.date, "file_name": raster.path.name,
                "source": facts.get("source"), "road_map": facts.get("road_map"), "scale": facts.get("scale"),
                "classes": sorted(spec.get("classes") or []), "min_score": float(spec.get("conf", 0.0)),
                "max_offset_m": limit if axis is not None else None, "boxes": out}

    def _rows(self, ctx, spec: dict, centres: dict, axis: Axis | None, section_m: float) -> list[Row]:
        oz = spec["oz"]
        item = ctx.request.item(oz)
        method = spec.get("method") or (
            "object detection, dashboard background detector" if self._from_dashboard(spec)
            else f"object detection, {Path(spec['weights']).stem}")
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
