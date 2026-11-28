"""Build a private offline walkthrough from a completed Raven run."""
import argparse
import base64
import csv
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds as window_from_bounds

from raven.config import load_config


def read_json(path):
    return json.loads(path.read_text())


def image_uri(pixels, fmt):
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, fmt, **({"quality": 80} if fmt == "WEBP" else {}))
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def photo(path, crs, bounds, width, height):
    """Read a display-sized RGB(A) view, including the source's transparency."""
    with rasterio.open(path) as src:
        same_crs = src.crs == crs
        source_bounds = bounds if same_crs else transform_bounds(crs, src.crs, *bounds)
        window = window_from_bounds(*source_bounds, src.transform)
        outside = (window.col_off < -1e-6 or window.row_off < -1e-6
                   or window.col_off + window.width > src.width + 1e-6
                   or window.row_off + window.height > src.height + 1e-6)
        # Read the native overview pyramid before any reprojection of the small image.
        pixels = src.read(window=window, out_shape=(src.count, height, width), boundless=outside,
                          resampling=Resampling.bilinear)
        if src.count == 3:
            alpha = np.any(pixels != 0, axis=0).astype(np.uint8)*255
            pixels = np.concatenate((pixels, alpha[None]), axis=0)
        if not same_crs:
            target = np.zeros_like(pixels)
            reproject(pixels, target, src_transform=from_bounds(*source_bounds, width, height),
                      dst_transform=from_bounds(*bounds, width, height), src_crs=src.crs, dst_crs=crs,
                      src_alpha=4, dst_alpha=4, resampling=Resampling.bilinear)
            pixels = target
        return image_uri(pixels.transpose(1, 2, 0), "WEBP")


def overlay(folder, start, end, shape):
    def sample(name):
        with rasterio.open(folder / f"{name}_{start}_{end}.tif") as src:
            return src.read(1, out_shape=shape, resampling=Resampling.nearest, masked=True).filled(0)

    # Nearest sampling preserves native measured classes. These are display pixels only.
    rgba = np.zeros((*shape, 4), dtype=np.uint8)
    rgba[sample("change_earthworks") > .05] = [205, 239, 116, 235]
    rgba[sample("cut_billable_depth") > .05] = [254, 145, 106, 235]
    earth = image_uri(rgba, "PNG")
    rgba[:] = 0
    rgba[sample("newly_finished_road") == 1] = [114, 226, 237, 245]
    return {"earth": earth, "road": image_uri(rgba, "PNG")}


def reviewed_examples(root, photos, crs):
    # The existing candidate CSV belongs to the orthophoto used by the exploration.
    from scripts.explore_corridor_scan import ORTHO
    csv_path = root / "explore/scan_review_labels.csv"
    source = root / ORTHO
    date = next((d for d, p in photos.items() if p.resolve() == source.resolve()), None)
    if not date or not csv_path.is_file():
        return None
    with csv_path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    labels = {"gully_at_curb": "Curb gully", "drain_inlet_grate": "Drain inlet grate",
              "manhole_riser_under_construction": "Manhole riser under construction"}
    samples = []
    for value, label in labels.items():
        row = next((r for r in rows if r["visual_label"] == value), None)
        if row:
            e, n = float(row["E"]), float(row["N"])
            # Six metres across. Keep each recorded candidate at the image centre.
            pixels = photo(source, crs, (e-3, n-2, e+3, n+2), 270, 180)
            samples.append({"label": label, "image": pixels})
    return {"date": date, "total": len(rows), "samples": samples,
            "reviewed": sum(r["visual_label"] not in ("", "not_reviewed") for r in rows),
            "falsePositives": sum(r["visual_label"] == "false_positive" for r in rows)}


def find_bundle(cfg, requested):
    """Resolve one published revision for both the map and the statement."""
    if requested is None:
        manifests = (cfg.outputs_dir / "backend").glob("run_*/manifest.json")
    else:
        root = Path(requested).resolve()
        manifests = [root / "manifest.json"]
    choices = []
    for path in manifests:
        manifest = read_json(path)
        if (manifest["project"], manifest["crs"], manifest["dates"]) != (
                cfg["project"], cfg["crs"], cfg.dates):
            if requested is not None:
                raise ValueError("Selected run does not match this project's CRS and survey dates")
            continue
        report = read_json(path.parent / manifest["artifacts"]["engine"])
        if report["run"]["config"]["flights"] != cfg["flights"]:
            if requested is not None:
                raise ValueError("Survey source files differ from the selected config")
            continue
        choices.append((report["created"], path, manifest, report))
    if choices:
        _, path, manifest, report = max(choices, key=lambda entry: (entry[0], entry[1]))
        return path.parent, manifest, report
    return None


def backend_evidence(root, manifest):
    files = manifest["artifacts"]

    def rows(key):
        with (root / files[key]).open(encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))

    def png(relpath):
        content = (root / relpath).read_bytes()
        return "data:image/png;base64," + base64.b64encode(content).decode("ascii")

    cases = read_json(root / files["cases"])
    for case in cases:
        for survey in case["surveys"].values():
            if survey["image"]:
                survey["image"] = png(survey["image"])
        case["overlay"] = png(case["overlay"])
        if case.get("review_overlay"):
            case["review_overlay"] = png(case["review_overlay"])
    return {"revision": manifest["revision"], "intervals": manifest["intervals"],
            "statement": rows("lv_csv"), "stations": rows("stations_csv"),
            "components": rows("components_csv"), "cases": cases,
            "endpoint": read_json(root / files["endpoint"])}


def show_reviewed_pavement(rgba, bounds, cases, date):
    """Draw current component decisions over the model preview at the same grid coordinates."""
    from rasterio.features import rasterize
    from raven.backend_evidence import review_colour, reviewed_parts

    parts = [part for case in cases if case["kind"] == "component" and case["component_survey"] == date
             for part in reviewed_parts(case)]
    if not parts:
        return []
    height, width = rgba.shape[:2]
    labels = sorted({p["label"] for p in parts})
    codes = {label: i for i, label in enumerate(labels, 1)}
    reviewed = rasterize([(p["geometry"], codes[p["label"]]) for p in parts],
                         out_shape=(height, width), transform=from_bounds(*bounds, width, height),
                         dtype="int32")
    legend = []
    for label in labels:
        colour = review_colour(label)
        rgba[reviewed == codes[label]] = (*colour, 190)
        legend.append(["#%02x%02x%02x" % colour, label])
    return legend


def build(cfg, backend_run=None):
    outputs = cfg.outputs_dir
    bundle = find_bundle(cfg, backend_run)
    if bundle:
        bundle_root, manifest, report = bundle
        run = (bundle_root / manifest["artifacts"]["engine"]).parent
    else:
        run = (outputs / "latest").resolve()
        report = read_json(run / "quantities.json")
    config = report["run"]["config"]
    raw = cfg.root / config["paths"]["raw"]
    derived = cfg.root / config["paths"]["derived"]
    flights = report["flights"]
    crs = report["grid"]["crs"]
    photos = {f["date"]: raw / f["orthophoto"] for f in config["flights"]
              if f.get("orthophoto") and (raw / f["orthophoto"]).is_file()}
    with rasterio.open(run / "rasters" / f"state_{next(iter(flights))}.tif") as src:
        bounds = tuple(src.bounds)
        scale = min(1., 1400 / max(src.width, src.height))
        width, height = max(1, round(src.width*scale)), max(1, round(src.height*scale))
    basemaps = {}
    for date in flights:
        path = derived / "flights" / date / "rgb.tif"
        basemaps[date] = {"cloud": photo(path, crs, bounds, width, height)}
        if date in photos:
            basemaps[date]["ortho"] = photo(photos[date], crs, bounds, width, height)

    squares = read_json(run / "survey_squares.geojson")
    intervals = []
    for phase in report["earthwork_activity"]["phases"]:
        start, end = phase["start"], phase["end"]
        key = f"{start}->{end}"
        info = report["intervals"][key]
        intervals.append({**phase, "items": info["items"], "sensitivity": info["finished_sensitivity"],
                          "valid_area_m2": info["valid_area_m2"], "road_change": info["finished_road_check"],
                          "overlays": overlay(run / "rasters", start, end, (height, width)),
                          "squares": [p["properties"] for p in squares["features"] if p["properties"]["interval"] == key]})

    files = []
    def link(path, title, kind):
        if path.is_file():
            files.append({"title": title, "kind": kind, "href": quote(os.path.relpath(path, outputs), safe="/")})

    backend = None
    if bundle:
        backend = backend_evidence(bundle_root, manifest)
        for field, key in (("reportHref", "pdf"), ("workbookHref", "workbook")):
            backend[field] = quote(os.path.relpath(bundle_root / manifest["artifacts"][key], outputs))
        for key, title in (("pdf", "Measurement report with cross-sections"),
                           ("workbook", "Revision workbook"), ("lv_csv", "LV statement"),
                           ("review", "Revision GeoPackage"), ("stations_csv", "Station quantities"),
                           ("components_csv", "Component quantities"), ("objects_csv", "Dated objects")):
            path = bundle_root / manifest["artifacts"][key]
            link(path, title, path.suffix[1:].upper())
        # This manifest stays pinned when a later review revision becomes current.
        link(bundle_root / Path(manifest["artifacts"]["cases"]).parent / "manifest.json", "Revision manifest", "JSON")
    for name, title in [("site_report.pdf", "Interval maps"), ("quantities.xlsx", "Engine quantities"),
                        ("survey_squares.geojson", "Survey squares"), ("quantities.json", "Run quantities"),
                        ("validation/accuracy.md", "Accuracy checks")]:
        path = run / name
        link(path, title, path.suffix[1:].upper())
    precision_dir = (outputs / "precision/latest").resolve()
    inspection = None
    if (precision_dir / "precision.json").is_file():
        fine = read_json(precision_dir / "precision.json")
        if set(fine["flights"]) == set(flights):
            latest_date = max(flights)
            last = fine["flights"][latest_date]
            inspection = {"date": latest_date, "grid": fine["resolution_m"],
                          "band": 100*fine["settings"]["inspection_band_m"], **last["classes_m2"]}
            link(precision_dir / "precision.md", "Fine-grid inspection", "MD")
            if last.get("ortho_review"):
                link(precision_dir / last["ortho_review"], "Orthophoto inspection sheets", "PDF")

    segmentation = None
    seg = (outputs / "segmentation/latest").resolve()
    if bundle and "segmentation" in manifest["artifacts"]:
        seg = (bundle_root / manifest["artifacts"]["segmentation"]).parent
    if (not bundle or "segmentation" in manifest["artifacts"]) and (seg / "segmentation.json").is_file():
        result = read_json(seg / "segmentation.json")
        d = result["date"]
        if (d in photos and result["project"] == report["project"] and
                photos[d] == raw / result["source"] and result["crs"] == crs):
            with rasterio.open(seg / "pavement.tif") as src:
                if src.crs != crs or not np.allclose(src.bounds, bounds, rtol=0, atol=1e-4):
                    raise ValueError("Pavement overlay does not match the report grid")
                coverage = src.read(1, out_shape=(height,width), out_dtype="float32",
                                    masked=True, resampling=Resampling.average).filled(0)
            rgba = np.zeros((height,width,4), np.uint8)
            rgba[:,:,:3] = [251,191,58]
            rgba[:,:,3] = np.rint(np.clip(coverage,0,1)*170).astype(np.uint8)
            legend = show_reviewed_pavement(rgba, bounds, backend["cases"], d) if backend else []
            marks = result["objects"]["reviewed_locations"]
            for mark in marks:
                e, n = mark["e"], mark["n"]
                mark["images"] = {day: photo(photos.get(day, derived / "flights" / day / "rgb.tif"),
                                               crs, (e-3,n-2,e+3,n+2), 210,140) for day in flights}
            segmentation = {"date": d, "mask": image_uri(rgba,"PNG"), "reviewLegend": legend, "pavement":result["pavement"],
                            "objects":result["objects"], "review":quote(os.path.relpath(seg / "review.pdf", outputs))}
            for name, title in (("pavement.tif","Original visible pavement prediction"),("objects.gpkg","Object evidence"),
                                ("review.pdf","Held-out pavement review"),("segmentation.json","Segmentation scores")):
                link(seg / name, title, Path(name).suffix[1:].upper())

    native = None
    if bundle and "native_surface" in manifest["artifacts"]:
        artifacts = manifest["artifacts"]
        def href(path):
            return quote(os.path.relpath(path, outputs))
        meta_path = bundle_root / artifacts["native_grid"]
        render_dir = meta_path.parent
        native = dict(date=manifest["dates"][-1], selected=manifest["stages"]["selected_surface"],
                      preview="data:image/png;base64," + base64.b64encode((bundle_root / artifacts["native_preview"]).read_bytes()).decode("ascii"),
                      legend=read_json(bundle_root / artifacts["native_legend"])["colours"],
                      evaluation=read_json(bundle_root / artifacts["native_evaluation"])["pooled"],
                      pack=href(bundle_root / artifacts["native_contact_sheet"]),
                      crops={key:href(render_dir / row["path"]) for key,row in read_json(bundle_root / artifacts["native_crops"]).items()})
        for key, title in (("native_surface","Native reviewed surface raster"),("native_components","Native component boundaries"),
                           ("native_station_areas","Surface areas by station"),("native_allocations","Measured quantities by native surface"),
                           ("native_blind_pack","Blind labels and trace windows"),("native_outline_tasks","Disputed outlines"),
                           ("native_evaluation","Native holdout scores"),("native_blind_scores","Independent evaluation")):
            if key in artifacts:
                path=bundle_root / artifacts[key]
                link(path,title,path.suffix[1:].upper())

    cfg_layers = config["layers"]
    asphalt = next((b for b in cfg_layers["stack"] if b["name"] == "asphalt"), {})
    data = {"project": report["project"], "version": report["engine_version"], "created": report["created"],
            "run": manifest["run_id"] if bundle else run.name, "backend": backend,
            "crs": crs, "resolution": report["grid"]["res"], "bounds": bounds,
            "photos": basemaps, "totals": report["earthwork_activity"]["totals"], "phases": intervals,
            "flights": {d: {"pct": f["road_finished_pct"], "area": f["road_area_m2"]} for d, f in flights.items()},
            "tolerance": 100*cfg_layers["finished_tolerance"], "asphalt": asphalt,
            "segmentation": segmentation, "native": native, "inspection": inspection, "files": files, "objects": reviewed_examples(cfg.root, photos, crs)}
    template = Path(__file__).with_name("pipeline_preview.html").read_text()
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    result = template.replace("<!--RUN_DATA-->", payload)
    target = outputs / "pipeline.html"
    with NamedTemporaryFile("w", dir=outputs, suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(result)
    os.replace(tmp.name, target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/raven.yaml")
    parser.add_argument("--backend-run", type=Path, help="Pin a completed backend run directory")
    args = parser.parse_args()
    with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_CACHEMAX=128 * 1024**2):
        print(build(load_config(args.config), args.backend_run))
