"""Produce a sparse GeoTIFF on the exact source grid, reading full-resolution blocks."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import logging
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.windows import bounds
from shapely.geometry import box

from raven.backend_spatial import dump, read
from raven.grid import Grid
from raven.native_surface import (CLASSES, classify_tile, index_points, study_area,
                                  tile_list, train)

log = logging.getLogger(__name__)


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda:file.read(8*1024**2),b""):
            digest.update(block)
    return digest.hexdigest()


def sources(cfg, root):
    meta = read(root/"manifest.json")
    flight = cfg.flight(meta["dates"][-1])
    labels = cfg.root/"data/labels/pavement"
    training = read(labels/"manifest.json")
    original = read(root/meta["artifacts"]["engine"])["run"]["config"]
    if (meta["project"]!=cfg["project"] or original["flights"]!=cfg["flights"]
            or original["grid"]!=cfg["grid"] or original["design"]!=cfg["design"]
            or training["date"]!=flight["date"] or training["orthophoto"]!=flight.get("orthophoto")):
        raise ValueError("Survey, design grid or annotation source mismatch")
    return cfg.raw_dir/flight["orthophoto"], cfg.raw_dir/flight["pointcloud"], labels/"review.gpkg"


def render(cfg,root,folder):
    source, cloud, labels = sources(cfg,root)
    groups = {name:gpd.read_file(labels,layer=name) for name in ("sections","pavement","ignore")}
    area = study_area(root,groups["sections"])
    grid = Grid.from_config(cfg)
    ep = np.full(grid.shape,np.nan,np.float32)
    okd = np.full_like(ep,np.nan)
    with np.load(root/"engine/support.npz") as data:
        cell = (data["row"],data["col"])
        ep[cell],okd[cell] = data["ep"],data["okd"]
    cv2.setNumThreads(1)
    with rasterio.Env(GDAL_PAM_ENABLED="NO",GDAL_CACHEMAX=384*1024**2), rasterio.open(source) as src:
        if (src.crs!=grid.crs or abs(src.transform.b)>1e-10 or abs(src.transform.d)>1e-10
                or src.transform.a<=0 or src.transform.e>=0 or src.count!=4):
            raise ValueError("Expected an axis-aligned RGBA orthophoto in the project CRS")
        tree = train(src,groups["sections"],groups["pavement"],groups["ignore"])
        windows = tile_list(src,area)
        identity = dict(site=cfg["project"],date=cfg.dates[-1],image_sha256=fingerprint(source),
                        crs=str(src.crs),transform=list(src.transform)[:6],shape=list(src.shape))
        profile = dict(driver="GTiff",height=src.height,width=src.width,crs=src.crs,transform=src.transform,
                       count=2,dtype="uint8",nodata=0,tiled=True,blockxsize=256,blockysize=256,
                       compress="deflate",SPARSE_OK="TRUE",BIGTIFF="YES")
        with TemporaryDirectory(dir=folder) as tmp:
            scratch = Path(tmp)
            log.info("Indexing original survey points for %s source windows",len(windows))
            index_points(src,cloud,windows,scratch)
            def process(win):
                with rasterio.open(source) as local:
                    clipped = area.intersection(box(*bounds(win,local.transform)))
                    return win,classify_tile(local,win,clipped,tree,scratch,grid,ep,okd)
            with rasterio.open(folder/"candidate.tif","w",**profile) as dst, ThreadPoolExecutor(6) as pool:
                dst.set_band_description(1,"Native candidate surface class")
                dst.set_band_description(2,"Original returns within 25 cm neighbourhood, capped at 255")
                queue = deque()
                for i,win in enumerate(windows.values()):
                    queue.append(pool.submit(process,win))
                    if len(queue)>=8:
                        w,(mask,count) = queue.popleft().result()
                        dst.write(mask,1,window=w)
                        dst.write(count,2,window=w)
                    if i%100==0:
                        log.info("Native windows %d/%d",i,len(windows))
                for job in queue:
                    w,(mask,count) = job.result()
                    dst.write(mask,1,window=w)
                    dst.write(count,2,window=w)
        dump(folder/"grid.json",dict(identity=identity,classes=CLASSES,source_pixel_area_m2=abs(src.transform.determinant),
                                     training_sha256=fingerprint(labels),windows=[list(w.flatten()) for w in windows.values()]))
