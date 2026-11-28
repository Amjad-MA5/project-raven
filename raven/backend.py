"""Immutable, portable Raven measurement bundles. Paths returned are manifest files."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import copy
import os
from pathlib import Path
import re
import tempfile
from uuid import uuid4

import numpy as np
import rasterio
import shapely
from shapely.geometry import shape, mapping

from raven import pipeline
from raven.backend_evidence import COMPONENTS, LABELS, allowed_labels, coverage, evidence, spatial_base
from raven.backend_spatial import (capture, dump, read, layer, measure_specs, reference_file,
                                   stations, weights)
from raven.config import Config, load_config
from raven.grid import Grid


def analyze(config="config/raven.yaml", out=None):
    """Analyze a series and publish a complete, self-contained bundle under out."""
    cfg = load_config(config) if isinstance(config,(str,Path)) else config
    dates = cfg.dates
    if len(dates)!=3 or dates!=sorted(set(dates)):
        raise ValueError("analyze requires three distinct surveys in chronological order")
    parent = Path(out) if out else cfg.outputs_dir/"backend"
    if parent.resolve().is_relative_to(cfg.raw_dir.resolve()):
        raise ValueError("Output must be outside the raw data directory")
    parent.mkdir(parents=True,exist_ok=True)
    run_id = "run_"+uuid4().hex
    with tempfile.TemporaryDirectory(dir=parent,prefix=".analysis-") as tmp:
        root = Path(tmp)/run_id
        root.mkdir()
        # Different submissions can use the same survey dates. Isolate the ingest cache.
        settings=copy.deepcopy(cfg.raw)
        settings["paths"]["derived"]=str((Path(tmp)/"ingest").resolve())
        run_cfg=Config(settings,cfg.root)
        with rasterio.Env(GDAL_PAM_ENABLED="NO",GDAL_CACHEMAX=192*1024**2):
            pipeline.run(run_cfg,root/"engine",evidence_hook=capture,publish_latest=False)
            quantities=read(root/"engine/quantities.json")
            quantities["run"]["config"]=cfg.raw
            dump(root/"engine/quantities.json",quantities)
            prepare(run_cfg,root)
            initial = root/"revisions"/"r0000"
            initial.mkdir(parents=True)
            dump(initial/"revision.json",dict(revision="r0000",parent=None,state={},request=None))
            manifest = _deliver(root,initial,"r0000")
        dump(root/"manifest.json",manifest)
        if cfg.raw.get("backend",{}).get("native_surfaces",False) and "segmentation" in manifest["artifacts"]:
            from raven.native_delivery import segment_native
            segment_native(root,cfg)
        target = parent/run_id
        root.rename(target)
    return target/"manifest.json"


def prepare(cfg,root):
    grid = Grid.from_config(cfg)
    report = read(root/"engine/quantities.json")
    seg = None
    labels = cfg.root/"data/labels/pavement"
    if (labels/"manifest.json").is_file() and (labels/"review.gpkg").is_file():
        meta = read(labels/"manifest.json")
        f = cfg.flight(cfg.dates[-1])
        if (meta["date"]==f["date"] and f.get("orthophoto")==meta["orthophoto"]
                and (cfg.raw_dir/meta["orthophoto"]).is_file() and (cfg.root/meta["candidates"]).is_file()):
            from raven.segmentation import run
            seg = run(cfg,root/"segmentation")
    support = dict(np.load(root/"engine/support.npz"))
    ids,station = stations(cfg,grid,support["row"],support["col"],root)
    specs = measure_specs(cfg)
    vals = weights(root,cfg,grid,support["row"],support["col"],specs)
    frac = coverage(seg,grid,support)
    cases = evidence(cfg,root,seg,grid,support,frac,vals,specs,ids,station)
    spatial_base(cfg,root,grid,support,vals,specs,ids,station,frac)
    samples=[]
    for key in ("coverage","lines","posts"):
        features = layer(reference_file(cfg),key,grid.crs)
        if "date" in features:
            features=features[features.date==cfg.dates[-1]]
        if not features.empty:
            if key=="lines":
                features["length_m"]=features.length
                samples=features.drop(columns="geometry").to_dict("records")
            features.to_file(root/"spatial.gpkg",layer="sample_"+key)
    dump(root/"lines.json",samples)
    metadata=dict(schema_version="1.0",run_id=root.name,project=cfg["project"],crs=grid.crs,
                  resolution_m=grid.res,dates=cfg.dates,
                  intervals=[dict(id=f"P{i+1}",start=a,end=b) for i,(a,b) in enumerate(cfg.intervals())],
                  stations=ids,components=COMPONENTS,measures=specs,units=["m","m2","m3","t","Stueck"],
                  road_state_names=report["design"]["road_state_names"],
                  imagery={d:("orthophoto" if (cfg.raw_dir/cfg.flight(d).get("orthophoto","")).is_file()
                              else "cloud_rgb") for d in cfg.dates},
                  stages=dict(measurement="complete",endpoint="complete",
                              segmentation="available" if seg else "unavailable",
                              stationing="provisional" if len(ids)>2 else "unavailable",
                              reviewed_lines="sample_only" if samples else "unavailable",
                              review_cases=len(cases)),
                  segmentation_path=str(seg.relative_to(root)) if seg else None)
    dump(root/"analysis.json",metadata)


def _deliver(root,folder,revision):
    from raven.backend_export import render
    meta = read(root/"analysis.json")
    record=read(root/"revisions"/revision/"revision.json")
    artifacts=render(root,folder,meta,record["state"],revision)
    manifest = {k:meta[k] for k in ("schema_version","run_id","project","crs","resolution_m","dates",
                                     "intervals","units","stages","imagery")}
    if "native" in record:
        artifacts.update(record["native"]["artifacts"])
        manifest["stages"]["native_surfaces"]="available"
        manifest["stages"]["selected_surface"]=record["native"]["selected"]
        artifacts["selected_surface"] = (artifacts["native_surface"] if record["native"]["selected"]=="candidate"
                                         else str(Path(artifacts["segmentation"]).with_name("pavement.tif")))
    elif record.get("native_refresh_required"):
        manifest["stages"]["native_surfaces"]="refresh_required"
    manifest.update(revision=revision,path_base="run_root",artifacts=artifacts)
    for name,path in artifacts.items():
        if not (root/path).is_file():
            raise ValueError(f"Missing delivery artifact: {name}")
    dump(folder/"manifest.json",manifest)
    return manifest


def _history(root):
    current = read(root/"manifest.json")["revision"]
    while current is not None:
        record = read(root/"revisions"/current/"revision.json")
        yield record
        current = record["parent"]


def export(run, revision=None):
    """Regenerate a committed revision to a new export directory, using frozen evidence only."""
    root=Path(run).resolve()
    record=next((r for r in _history(root) if revision is None or r["revision"]==revision),None)
    if record is None:
        raise ValueError("Unknown revision for this run")
    folder=root/"exports"/uuid4().hex
    folder.mkdir(parents=True)
    _deliver(root,folder,record["revision"])
    return folder/"manifest.json"


@contextmanager
def _locked(root):
    with (root/".review.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        yield


def _parts(case,decision):
    footprint=shape(case["geometry"])
    parts=decision.get("parts",[])
    if not isinstance(parts,list) or len(parts)<2 or len(parts)>128:
        raise ValueError("A split needs 2 to 128 labelled polygons")
    polygons=[]
    for part in parts:
        geom=shape(part["geometry"])
        if (part["label"] not in LABELS or geom.geom_type not in ("Polygon","MultiPolygon")
                or geom.is_empty or not geom.is_valid or not np.isfinite(geom.area) or geom.area<=0):
            raise ValueError("Invalid split geometry or label")
        polygons.append(geom)
    union=shapely.union_all(polygons)
    tolerance=max(1e-9,footprint.area*1e-9)
    if sum(p.area for p in polygons)-union.area>tolerance or footprint.symmetric_difference(union).area>tolerance:
        raise ValueError("Split has a gap, overlap or geometry outside its case")
    return [dict(label=p["label"],geometry=mapping(g)) for p,g in zip(parts,polygons)]


def _apply(case,decision,prior):
    action=decision["action"]
    if action == "segmentation_review" and case["kind"] == "component":
        return dict(action=action, reason=decision.get("reason", "Segmentation outline needs correction"))
    if action=="geometry_review" and case["kind"]=="component":
        return dict(action=action,reason=decision.get("reason","Measurement needs review"))
    if action=="defer":
        return dict(action="defer",reason=decision.get("reason",""))
    if case["kind"]=="object":
        if action!="confirm" or decision.get("label") not in allowed_labels(case):
            raise ValueError("Object confirmation needs a supported label")
        day=decision.get("survey")
        if day not in case["surveys"] or not case["surveys"][day]["image"]:
            raise ValueError("Missing evidence for the selected survey")
        observations=dict(prior.get("observations",{}))
        observations[day]=decision["label"]
        return dict(action=action,observations=observations)
    if action=="split":
        return dict(action=action,parts=_parts(case,decision))
    if action=="accept":
        label={"carriageway_candidate":"carriageway","unpaved_candidate":"unpaved",
               "other_paved":"other_paved","unknown":"unknown"}[case["suggested"]]
    elif action=="label" and decision.get("label") in LABELS:
        label=decision["label"]
    else:
        raise ValueError("Invalid component decision")
    return dict(action=action,label=label)


def review_apply(run,decisions,*,dry_run=False):
    """Apply an optimistic, idempotent batch. Replaying a request returns its pinned revision."""
    root=Path(run).resolve()
    batch=read(Path(decisions)) if isinstance(decisions,(str,Path)) else decisions
    request_id=batch.get("request_id")
    if not isinstance(request_id,str) or not re.fullmatch(r"[\w.-]{1,128}",request_id):
        raise ValueError("Supply a unique request_id")
    fingerprint=hashlib.sha256(json.dumps(batch,sort_keys=True,allow_nan=False).encode()).hexdigest()
    with _locked(root):
        if batch.get("run_id")!=read(root/"manifest.json")["run_id"]:
            raise ValueError("Decision run_id does not match")
        history=list(_history(root))
        for record in history:
            if record["request"]==request_id:
                if record["fingerprint"]!=fingerprint:
                    raise ValueError("request_id was used for different content")
                if dry_run:
                    return dict(run_id=batch["run_id"],revision=record["revision"],already_applied=True,changes=[])
                return root/"revisions"/record["revision"]/"manifest.json"
        current=history[0]
        if batch.get("expected_revision")!=current["revision"]:
            raise ValueError("Stale expected_revision")
        state=dict(current["state"])
        if "restore_revision" in batch:
            restored=next((r for r in history if r["revision"]==batch["restore_revision"]),None)
            if restored is None or "decisions" in batch:
                raise ValueError("Restore must name a committed revision and contain no decisions")
            state=restored["state"]
        else:
            cases={c["case_id"]:c for c in read(root/"cases.json")}
            entries=batch.get("decisions")
            if not isinstance(entries,list) or not entries:
                raise ValueError("Supply a nonempty decisions array")
            seen=set()
            for entry in entries:
                key=entry["case_id"]
                if key not in cases or key in seen:
                    raise ValueError(f"Unknown or duplicate case: {key}")
                state[key]=_apply(cases[key],entry,state.get(key,{}))
                seen.add(key)
        if dry_run:
            from raven.backend_export import allocate, revision_components
            meta=read(root/"analysis.json")
            cases=read(root/"cases.json")
            component_ids = revision_components(meta, current["state"], state)
            before=allocate(root,meta,cases,current["state"],component_ids)[0]
            after=allocate(root,meta,cases,state,component_ids)[0]
            changes=[]
            for s,k,p,j in zip(*np.nonzero(np.abs(after-before)>1e-9)):
                changes.append(dict(station_id=meta["stations"][s],component_id=component_ids[k],
                                    period_id=meta["intervals"][p]["id"],item_id=meta["measures"][j]["id"],
                                    unit=meta["measures"][j]["unit"],before=float(before[s,k,p,j]),
                                    after=float(after[s,k,p,j])))
            return dict(run_id=batch["run_id"],revision=current["revision"],already_applied=False,
                        changes=changes,proposed_state=state)
        revision=f"r{len(history):04d}-{uuid4().hex[:8]}"
        folder=root/"revisions"/revision
        folder.mkdir()
        record=dict(revision=revision,parent=current["revision"],request=request_id,
                    fingerprint=fingerprint,batch=batch,state=state)
        if "restore_revision" in batch and "native" in restored:
            record["native"]=restored["native"]
        elif current.get("native") or current.get("native_refresh_required"):
            record["native_refresh_required"]=True
        dump(folder/"revision.json",record)
        manifest=_deliver(root,folder,revision)
        tmp=root/(".manifest-"+uuid4().hex)
        dump(tmp,manifest)
        os.replace(tmp,root/"manifest.json")
        return folder/"manifest.json"
