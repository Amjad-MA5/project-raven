"""Publish a pinned native-surface candidate and score a returned blind reference pack."""
import hashlib
import logging
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window
from shapely.geometry import box,shape

from raven.backend import _deliver, _history, _locked
from raven.backend_spatial import read,dump
from raven.config import load_config
from raven.grid import Grid
from raven.native_labels import observations, registry_path
from raven.native_quantities import measure,overlap_axis
from raven.native_raster import render,sources
from raven.native_review import crop,evaluate,review_pack
from raven.native_surface import CLASSES,pixel_window

COLOURS = {1:(33,173,149),2:(71,133,202),3:(224,177,57),4:(157,119,80),
           5:(134,137,145),6:(222,105,30),7:(144,91,194)}

PRODUCTS = dict(native_candidate="candidate.tif",native_surface="reviewed.tif",
                native_components="components.gpkg",native_station_areas="station_surfaces.csv",
                native_allocations="station_allocations.csv",native_areas="surface_areas.csv",
                native_checks="checks.json",native_evaluation="evaluation.json",native_grid="grid.json",
                native_observations="observations.gpkg",native_blind_pack="blind_review/labels.gpkg",
                native_contact_sheet="blind_review/index.html",native_crops="crops.json",
                native_preview="overview.png",native_legend="legend.json")


def case_crops(cfg,root,folder,src,manifest):
    crops=folder/"case_crops"
    crops.mkdir()
    reference=[]
    items={}
    for case in read(root/manifest["artifacts"]["cases"]):
        geom=box(*case["crop_bounds"])
        name=case["case_id"]+".png"
        footprint=crop(src,geom,crops/name)
        items[case["case_id"]]=dict(path="case_crops/"+name,bounds=list(footprint.bounds))
        if case["decision"].get("action")=="segmentation_review":
            reference.append(dict(case_id=case["case_id"],survey=case["component_survey"],
                                  geometry=shape(case["geometry"])))
    # Imported disputes may have no case ID in this run. Give them a separate editable task.
    obs=gpd.read_file(folder/"observations.gpkg",layer="observations")
    for row in obs[obs.label=="segmentation_review"].itertuples():
        if not any(r["geometry"].equals(row.geometry) for r in reference):
            ident="outline-"+hashlib.sha256(row.geometry.normalize().wkb).hexdigest()[:12]
            footprint=crop(src,row.geometry.buffer(3).envelope,crops/(ident+".png"))
            items[ident]=dict(path="case_crops/"+ident+".png",bounds=list(footprint.bounds))
            reference.append(dict(case_id=ident,survey=row.survey,geometry=row.geometry))
    if reference:
        path=folder/"outline_tasks.gpkg"
        gpd.GeoDataFrame(reference,crs=src.crs).to_file(path,layer="review_windows")
        gpd.GeoDataFrame({k:np.array([],dtype=object) for k in ("case_id","label")},geometry=[],crs=src.crs).to_file(
            path,layer="corrected_parts",geometry_type="Polygon")
        # Original pixels with embedded georeferencing for tracing in GIS.
        for task in reference:
            win=pixel_window(task["geometry"].buffer(3).envelope,src)
            with rasterio.open(crops/(task["case_id"]+".tif"),"w",driver="GTiff",count=src.count,
                               width=int(win.width),height=int(win.height),dtype=src.dtypes[0],
                               crs=src.crs,transform=src.window_transform(win),compress="deflate") as dst:
                dst.write(src.read(window=win))
    dump(folder/"crops.json",items)


def overview(cfg,folder,width=1400):
    grid=Grid.from_config(cfg)
    scale=max(grid.width,grid.height)/width
    h,w=max(1,round(grid.height/scale)),max(1,round(grid.width/scale))
    sx=grid.width*grid.res/w
    sy=grid.height*grid.res/h
    mass=np.zeros((len(CLASSES)+1,h,w),np.float32)
    with rasterio.open(folder/"reviewed.tif") as src:
        for coords in read(folder/"grid.json")["windows"]:
            win=Window(*coords)
            im=src.read(1,window=win)
            if not im.any():
                continue
            aff=src.window_transform(win)
            ys,ym=overlap_axis(-aff.f,-aff.e,im.shape[0],-grid.ymax,sy,h)
            xs,xm=overlap_axis(aff.c,aff.a,im.shape[1],grid.xmin,sx,w)
            for k in np.unique(im):
                if k:
                    mass[k,ys,xs]+=(xm@(ym@(im==k)).T).T
    display=np.zeros((h,w,4),np.uint8)
    majority=mass.argmax(axis=0)
    for k,colour in COLOURS.items():
        display[majority==k,:3]=colour
    display[:,:,3]=np.rint(190*np.clip(mass.sum(axis=0)/(sx*sy),0,1)).astype(np.uint8)
    Image.fromarray(display).save(folder/"overview.png")
    dump(folder/"legend.json",dict(bounds=grid.bounds,colours=[["#%02x%02x%02x"%v,CLASSES[k]] for k,v in COLOURS.items()]))


def import_state(cases,state,obs):
    """Transfer whole-case decisions only on matching footprints; arbitrary intersections live in native allocations."""
    result=dict(state)
    for c in cases:
        key=c["case_id"]
        if key in result:
            continue
        geom=shape(c["geometry"])
        candidates=obs[(obs.kind==c["kind"]) & (obs.survey==c["component_survey"])]
        matching=candidates[candidates.geometry.geom_equals(geom)]
        if len(matching)!=1:
            continue
        label=matching.iloc[0].label
        if c["kind"]=="object":
            result[key]=dict(action="confirm",observations={c["component_survey"]:label})
        elif label=="segmentation_review":
            result[key]=dict(action=label,reason="Previously reviewed outline needs correction")
        else:
            result[key]=dict(action="label",label=label)
    return result


def publish(root,expected,native,state=None):
    # Caller holds the per-run lock; all published revision records are immutable.
    history=list(_history(root))
    if history[0]["revision"]!=expected:
        raise ValueError("The review revision changed during native processing; retry using the current revision")
    revision=f"r{len(history):04d}-{uuid4().hex[:8]}"
    record=root/"revisions"/revision
    record.mkdir()
    dump(record/"revision.json",dict(revision=revision,parent=expected,request=None,
         state=history[0]["state"] if state is None else state,native=native))
    manifest=_deliver(root,record,revision)
    temp=root/(".manifest-"+uuid4().hex)
    dump(temp,manifest)
    os.replace(temp,root/"manifest.json")
    return record/"manifest.json"


def complete(cfg,root,stage,manifest,registry):
    """Publish fully verified staged artifacts, leaving the previous snapshot usable on failure."""
    identity=read(stage/"grid.json")["identity"]
    exported=gpd.read_file(stage/"observations.gpkg",layer="observations")
    dest=root/"native"/uuid4().hex
    products=dict(PRODUCTS)
    if (stage/"outline_tasks.gpkg").exists():
        products["native_outline_tasks"]="outline_tasks.gpkg"
    for name in products.values():
        if not (stage/name).is_file():
            raise ValueError("Missing native product "+name)
    spec=dict(artifacts={k:str((dest/v).relative_to(root)) for k,v in products.items()},
              selected="baseline",survey=identity["date"])
    dest.parent.mkdir(exist_ok=True)
    registry.parent.mkdir(parents=True,exist_ok=True)
    with _locked(root),_locked(registry.parent):
        if read(root/"manifest.json")["revision"]!=manifest["revision"]:
            raise ValueError("Review changed before publication")
        current=observations(root,manifest,identity,registry)
        cols=["kind","label","origin_run","origin_revision","geometry"]
        if not current[cols].reset_index(drop=True).equals(exported[cols].reset_index(drop=True)):
            raise ValueError("Geographic review registry changed during analysis")
        cases=read(root/manifest["artifacts"]["cases"])
        state=read(root/manifest["artifacts"]["revision_record"])["state"]
        state=import_state(cases,state,exported)
        stage.rename(dest)
        result=publish(root,manifest["revision"],spec,state)
        tmp=registry.with_name(".registry-"+uuid4().hex+".gpkg")
        shutil.copyfile(dest/"observations.gpkg",tmp)
        os.replace(tmp,registry)
    return result


def segment_native(run,config="config/raven.yaml"):
    cfg=load_config(config) if isinstance(config,(str,Path)) else config
    root=Path(run).resolve()
    manifest=read(root/"manifest.json")
    if "segmentation" not in manifest["artifacts"]:
        raise ValueError("Native comparison requires the labelled November baseline")
    source,_,labels=sources(cfg,root)
    baseline=(root/manifest["artifacts"]["segmentation"]).with_name("pavement.tif")
    with TemporaryDirectory(dir=root,prefix=".surface-") as tmp,rasterio.Env(GDAL_PAM_ENABLED="NO",GDAL_CACHEMAX=384*1024**2):
        stage=Path(tmp)/"products"
        stage.mkdir()
        render(cfg,root,stage)
        identity=read(stage/"grid.json")["identity"]
        registry=registry_path(cfg,identity)
        obs=observations(root,manifest,identity,registry)
        obs.to_file(stage/"observations.gpkg",layer="observations",geometry_type="Unknown")
        with rasterio.open(source) as src:
            review_pack(cfg,root,stage,src,gpd.read_file(labels,layer="sections"),obs)
            case_crops(cfg,root,stage,src,manifest)
        dump(stage/"checks.json",measure(cfg,root,stage,obs))
        overview(cfg,stage)
        dump(stage/"evaluation.json",evaluate(stage/"candidate.tif",baseline,labels))
        return complete(cfg,root,stage,manifest,registry)


def score_returned(run,labels):
    root=Path(run).resolve()
    manifest=read(root/"manifest.json")
    record=read(root/manifest["artifacts"]["revision_record"])
    if "native" not in record:
        raise ValueError("Generate the native candidate for this revision first")
    snapshot=dict(record["native"])
    artifacts=dict(snapshot["artifacts"])
    original=root/artifacts["native_blind_pack"]
    if Path(labels).resolve()==original.resolve():
        raise ValueError("Submit a labelled copy of the blind pack")
    for layer,id_col,fields in (("sections","section",["block","context"]),("points","sample_id",["block","split"])):
        old=gpd.read_file(original,layer=layer).set_index(id_col).sort_index()
        new=gpd.read_file(labels,layer=layer).set_index(id_col).sort_index()
        if (not old.index.equals(new.index) or old.crs!=new.crs or not old[fields].equals(new[fields])
                or not old.geometry.geom_equals(new.geometry).all()):
            raise ValueError("References must use the original reserved locations and splits")
    # Never evaluate human-adjusted predictions against their own labels.
    baseline=(root/manifest["artifacts"]["segmentation"]).with_name("pavement.tif")
    scores=evaluate(root/artifacts["native_candidate"],baseline,labels,blind=True)
    with _locked(root):
        if read(root/"manifest.json")["revision"]!=manifest["revision"]:
            raise ValueError("Review changed during scoring")
        directory=root/"native"/uuid4().hex
        directory.mkdir()
        dump(directory/"blind_scores.json",scores)
        shutil.copyfile(labels,directory/"returned.gpkg")
        artifacts.update(native_blind_scores=str((directory/"blind_scores.json").relative_to(root)),
                         native_returned_labels=str((directory/"returned.gpkg").relative_to(root)))
        snapshot.update(artifacts=artifacts,selected=scores["selected"])
        return publish(root,manifest["revision"],snapshot)
