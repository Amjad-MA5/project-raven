"""Local, single-survey visible pavement baseline, trained on visually traced development sections."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

import cv2
import joblib
from sklearn.ensemble import ExtraTreesClassifier
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, from_bounds

from raven.grid import Grid
from raven.segmentation_review import evaluate, object_review

RES = 0.25
HALO = 6


def descriptors(image):
    rgb = image[:3].transpose(1, 2, 0).astype("float32")
    valid = image[3] > 0
    light = rgb.mean(axis=2)
    values = [*rgb.transpose(2, 0, 1), rgb[..., 0] - rgb[..., 1], rgb[..., 1] - rgb[..., 2]]
    # Local lightness and texture. Exclude transparent pixels from the statistics.
    for width in (3, 9):
        def average(a):
            return cv2.blur(a, (width, width), borderType=cv2.BORDER_REPLICATE)
        support = np.maximum(average(valid.astype("float32")), 1e-6)
        mean = average(light * valid) / support
        variance = average(light**2 * valid) / support - mean**2
        values.extend((mean, np.sqrt(np.maximum(variance, 0))))
    return np.stack(values, axis=-1), valid


def section_window(src, geom):
    window = from_bounds(*geom.bounds, transform=src.transform)
    return window.round_offsets().round_lengths()


def truth(section, groups, src, win):
    target = np.zeros((int(win.height), int(win.width)), np.uint8)
    for name, value in (("pavement", 1), ("ignore", 255)):
        geoms = groups[name].loc[groups[name].section == section, "geometry"]
        if len(geoms):
            mask = rasterize(geoms, out_shape=target.shape, transform=src.window_transform(win))
            target[mask == 1] = value
    return target


def fit(src, sections, groups):
    x, y = [], []
    for section in sections[sections.split == "development"].itertuples():
        win = section_window(src, section.geometry)
        features, valid = descriptors(src.read(window=win))
        labels = truth(section.section, groups, src, win)
        usable = valid & (labels != 255)
        x.append(features[usable])
        y.append(labels[usable])
    x, y = np.concatenate(x), np.concatenate(y).astype("int32")
    if len(np.unique(y)) != 2:
        raise ValueError("Development labels must contain pavement and background.")
    model = ExtraTreesClassifier(n_estimators=32, max_depth=12, min_samples_leaf=6,
                                 random_state=413, n_jobs=4)
    return model.fit(x, y)


def segment(src, model, path):
    profile = dict(driver="GTiff", width=src.width, height=src.height, count=1,
                   crs=src.crs, transform=src.transform, dtype="uint8", nodata=255,
                   compress="deflate", tiled=True, blockxsize=512, blockysize=512)
    extent = Window(0, 0, src.width, src.height)
    with rasterio.open(path, "w", **profile) as dst:
        for _, win in dst.block_windows(1):
            x, y, w, h = (int(v) for v in win.flatten())
            padded = Window(x-HALO, y-HALO, w+2*HALO, h+2*HALO).intersection(extent)
            image = src.read(window=padded)
            mask = np.full(image.shape[1:], 255, dtype="uint8")
            if image[3].any():
                features, valid = descriptors(image)
                pred = model.predict(features[valid])
                mask[valid] = pred.ravel().astype("uint8")
                # Only filter where all neighbours have coverage.
                interior = cv2.erode(valid.astype("uint8"), np.ones((3, 3), np.uint8)) != 0
                mask[interior] = cv2.medianBlur(mask, 3)[interior]
            dx, dy = int(x-padded.col_off), int(y-padded.row_off)
            dst.write(mask[dy:dy+h, dx:dx+w], 1, window=win)


def run(cfg, destination):
    labels = cfg.root / "data/labels/pavement"
    manifest = json.loads((labels / "manifest.json").read_text())
    date = manifest["date"]
    flight = cfg.flight(date)
    if flight.get("orthophoto") != manifest["orthophoto"]:
        raise ValueError("Labels must reference the configured orthophoto for this date.")
    dataset = labels / "review.gpkg"
    groups = {name: gpd.read_file(dataset, layer=name) for name in ("sections","pavement","ignore","objects")}
    sections = groups["sections"]
    grid = Grid.from_config(cfg)
    if any(frame.crs != grid.crs for frame in groups.values()):
        raise ValueError("Review coordinates must use the survey grid CRS.")
    train = sections[sections.split == "development"]
    test = sections[sections.split == "test"]
    if train.empty or test.empty or any(train.intersects(g).any() for g in test.geometry):
        raise ValueError("Provide spatially disjoint development and test sections.")
    destination.mkdir(parents=True, exist_ok=True)
    out = Path(mkdtemp(prefix=f"run_{date}_", dir=destination))
    transform = from_origin(grid.xmin, grid.ymax, RES, RES)
    width = round(grid.width * grid.res / RES)
    height = round(grid.height * grid.res / RES)
    source = cfg.raw_dir / flight["orthophoto"]
    with rasterio.Env(GDAL_PAM_ENABLED="NO", GDAL_CACHEMAX=256*1024**2), rasterio.open(source) as raw:
        if raw.count != 4:
            raise ValueError("The labelled baseline requires an RGBA orthophoto.")
        with WarpedVRT(raw, crs=grid.crs, transform=transform, width=width, height=height,
                       resampling=Resampling.bilinear) as src:
            model = fit(src, sections, groups)
            joblib.dump(model, out / "pavement_model.joblib")
            segment(src, model, out / "pavement.tif")
            pavement = evaluate(src, out, test, groups, section_window, truth)
    objects = object_review(cfg.root / manifest["candidates"], sections, groups["objects"], out, date)
    report = dict(date=date, source=flight["orthophoto"], project=cfg["project"], crs=grid.crs,
                  resolution_m=RES, label_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                  pavement=pavement, objects=objects)
    (out / "segmentation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    link = destination / f".latest-{uuid4().hex}"
    link.symlink_to(out.name, target_is_directory=True)
    os.replace(link, destination / "latest")
    return out
