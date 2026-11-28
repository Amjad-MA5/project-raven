"""Spatial evidence shared by all revisions of a backend analysis."""
import csv
import json
import math

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from rasterio.features import shapes
from shapely.geometry import Point, shape
from shapely.ops import substring

from raven.engine import quantities
from raven.engine.align import vertical_bias


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def read(path):
    return json.loads(path.read_text())


def csv_rows(path, rows, fields=None):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reference_file(cfg):
    return cfg.root / cfg.raw.get("backend", {}).get("reference", ".")


def layer(path, name, crs):
    if not path.is_file() or name not in set(gpd.list_layers(path).name):
        return gpd.GeoDataFrame(geometry=[], crs=crs)
    frame = gpd.read_file(path, layer=name)
    if frame.crs != crs:
        raise ValueError(f"Reference layer {name} must use {crs}")
    return frame


def axes_for(cfg):
    axes = layer(reference_file(cfg), "axes", cfg["crs"])
    if not axes.empty and (axes.branch_id.duplicated().any() or
                           any(g.geom_type != "LineString" or g.length == 0 for g in axes.geometry)):
        raise ValueError("Each reference axis needs a unique branch ID and a nonempty line")
    return axes


def capture(cfg, grid, model, surfaces, bridge, stable, report, out):
    """Run the ordinary engine on the two endpoints and sample the cleaned profile surfaces."""
    start, end = cfg.dates[0], cfg.dates[-1]
    a, b = surfaces[start], surfaces[end]
    bias = vertical_bias(a, b, stable, grid, cfg)
    items, extra = quantities.interval(a, b, bias, model, bridge, grid, cfg)
    dump(out / "endpoint.json", dict(start=start, end=end, purpose="direct_endpoint_comparison",
                                     items=items, bias=bias))
    del extra
    work = model.work_area & ~bridge
    rr, cc = np.nonzero(work)
    np.savez_compressed(out / "support.npz", row=rr.astype("int32"), col=cc.astype("int32"),
                        road=model.road[work], ep=model.ep[work], okd=model.okd[work],
                        z=b.z[work], filled=b.filled[work])
    axes = axes_for(cfg)
    # Pick neighbourhoods with the largest measured contribution of each kind.
    block = grid.cells(20)
    ids = (rr // block) * (grid.width + 1) + cc // block
    uniq, inv = np.unique(ids, return_inverse=True)
    inv = inv.ravel()
    used = []
    rows = []
    for title, stem in (("Auftrag", "change_earthworks"), ("Abtrag", "cut_billable_depth"),
                        ("Prueffall", "cut_pending_review")):
        depth = np.zeros(len(rr))
        for first, last in cfg.intervals():
            values = grid.read(out / "rasters" / f"{stem}_{first}_{last}.tif")[work]
            depth += np.maximum(np.nan_to_num(values), 0)
        weights = np.bincount(inv, weights=depth)
        for idx in np.argsort(weights)[::-1]:
            take = inv == idx
            if not np.any(depth[take] > 0):
                break
            candidates = np.flatnonzero(take)
            cell = candidates[np.argmax(depth[take])]
            x,y = grid.xy(rr[cell], cc[cell])
            if all(np.hypot(x-px,y-py) >= 30 for px,py in used):
                break
        else:
            continue
        if weights[idx] <= 0:
            continue
        used.append((x,y))
        normal = np.array([1.,0.])
        if not axes.empty:
            point = Point(x,y)
            line = axes.loc[axes.distance(point).idxmin()].geometry
            chain = line.project(point)
            v = np.array(line.interpolate(min(chain+1,line.length)).coords[0]) - line.interpolate(max(chain-1,0)).coords[0]
            normal = np.array([-v[1],v[0]]) / np.linalg.norm(v)
        for distance in np.arange(-30., 30.+grid.res/2, grid.res):
            px, py = np.array([x,y]) + distance*normal
            r,c,inside = grid.index(px,py)
            if not inside:
                continue
            def number(v):
                return float(v) if np.isfinite(v) else None
            row = dict(profile=title, offset_m=distance, e=px,n=py, EP=number(model.ep[r,c]),OKD=number(model.okd[r,c]))
            for date, surface in surfaces.items():
                row[date] = number(surface.z[r,c])
                row[date+"_interpolated"] = bool(surface.filled[r,c])
            rows.append(row)
    csv_rows(out/"profiles.csv", rows, ["profile","offset_m","e","n","EP","OKD",
                                        *[v for d in cfg.dates for v in (d,d+"_interpolated")]])


def stations(cfg, grid, rr, cc, out):
    """Assign each cell centre by perpendicular projection; reserve equidistant junctions."""
    axes = axes_for(cfg)
    ids = ["unassigned", "junction"]
    assignment = np.zeros(len(rr), np.int32)
    best = np.full(len(rr), np.inf)
    second = best.copy()
    pts = shapely.points(*grid.xy(rr,cc))
    gpkg = out / "spatial.gpkg"
    segments = []
    lengths = []
    if not axes.empty:
        axes.to_file(gpkg, layer="axes")
    states = {d:grid.read(out/"engine"/"rasters"/f"state_{d}.tif") for d in cfg.dates}
    for route in axes.itertuples():
        line = route.geometry
        offset = len(ids)
        for index in range(math.ceil(line.length/100)):
            begin,end = index*100., min((index+1)*100.,line.length)
            station_id = f"{route.branch_id}:{int(begin):05d}"
            ids.append(station_id)
            part = substring(line,begin,end)
            segments.append(dict(station_id=station_id, branch_id=route.branch_id, start_m=begin,
                                 end_m=end, status="provisional", geometry=part))
            edges = np.append(np.arange(0,part.length,1.),part.length)
            sample = shapely.line_interpolate_point(part,(edges[1:]+edges[:-1])/2)
            r,c,ok = grid.index(shapely.get_x(sample), shapely.get_y(sample))
            for date, state in states.items():
                codes = np.full(len(ok),255)
                codes[ok] = state[r[ok],c[ok]]
                for code in np.unique(codes):
                    lengths.append(dict(station_id=station_id,date=date,state_code=int(code),
                                        length_m=float(np.diff(edges)[codes==code].sum())))
        dist = shapely.distance(pts,line)
        closer = dist < best
        second = np.minimum(second,np.maximum(dist,best))
        best = np.minimum(best,dist)
        chain = shapely.line_locate_point(line,pts[closer])
        assignment[closer] = offset + np.minimum((chain/100).astype(int),len(ids)-offset-1)
    with np.errstate(invalid="ignore"):
        assignment[(second-best <= 2) & np.isfinite(best)] = 1
    assignment[best > 80] = 0
    if segments:
        gpd.GeoDataFrame(segments,crs=grid.crs).to_file(gpkg,layer="stations")
    csv_rows(out/"axis_progress.csv",lengths,["station_id","date","state_code","length_m"])
    arr = np.zeros(grid.shape,dtype=np.int16)
    arr[rr,cc] = assignment+1
    grid.write(out/"station_cells.tif", arr, nodata=0)
    polygons = [dict(station_id=ids[int(value)-1], geometry=shape(geom))
                for geom,value in shapes(arr, mask=arr>0, transform=grid.transform)]
    gpd.GeoDataFrame(polygons,crs=grid.crs).to_file(gpkg,layer="station_footprints")
    return ids, assignment


def measure_specs(cfg):
    # Scale converts each positive depth (or binary cell) to the stated unit after multiplying by cell area.
    specs = [
        ("fill","Auftrag bis Erdplanum","m3","change_earthworks",1,"Earthworks fill (below design subgrade)"),
        ("cut","Abtrag gesamt","m3","cut_billable_depth",1,"Earthworks cut – total"),
        ("topsoil","Oberbodenauftrag","m3","change_topsoil",1,"Topsoil / shoulder material placed (sides)"),
        ("finish","Fahrbahn auf Sollhöhe","m2","newly_finished_road",1,"Road area finished to design surface"),
        ("cut_review","Abtrag zur Prüfung","m3","cut_pending_review",1,"Lowering beneath disappeared tall objects"),
        ("above","Auftrag über Soll","m3","change_above_design",1,"Material placed ABOVE design surface")]
    specs.extend([
        ("cut_below","Davon Abtrag unter EP","m3","cut_below_ep",1,"of which cut below design subgrade"),
        ("cut_above","Davon Abtrag über EP","m3","cut_above_ep",1,"of which excavation above subgrade (soil / old pavement)"),
        ("subgrade","Fahrbahn auf Planum","m2","reached_subgrade_reached",1,"Road area brought to subgrade (Planum)"),
        ("side_grade","Seitenraum auf Planum","m2","reached_side_at_subgrade",1,"Side area (slopes/shoulders) brought to subgrade"),
        ("side_cover","Seitenraum bedeckt","m2","reached_side_topsoil",1,"Side area covered (topsoil/shoulder)"),
        ("clearing_review","Verschwundene Hochobjekte","m2","disappeared_tall_objects",1,"Disappeared tall-object footprint")])
    for band in cfg["layers"]["stack"][1:]:
        k = band["name"]
        specs.append((k+"_area","Fahrbahn auf "+k,"m2","reached_"+k+"_complete",1,
                      "Road area with "+k.replace("_"," ")+" completed"))
    names = {"unbound_base":"Ungebundene Tragschicht","asphalt":"Asphalt"}
    for band in cfg["layers"]["stack"]:
        k = band["name"]
        label = k.replace("_"," ").capitalize()+" placed"
        specs.append((k,names.get(k,k),"m3","change_"+k,1,label))
        if band.get("density_t_m3"):
            specs.append((k+"_t",names.get(k,k)+" (Schätzung)","t","change_"+k,band["density_t_m3"],label+" (mass)"))
    return [dict(zip(("id","name","unit","stem","scale","engine_item"),s)) for s in specs]


def weights(out,cfg,grid,row,col,specs):
    q = read(out/"engine/quantities.json")
    values = np.zeros((len(row),len(cfg.intervals()),len(specs)),dtype="float64")
    for i,(a,b) in enumerate(cfg.intervals()):
        reported = {v["item"].strip():v["value"] for v in q["intervals"][f"{a}->{b}"]["items"]}
        for j,spec in enumerate(specs):
            path = out/"engine/rasters"/f"{spec['stem']}_{a}_{b}.tif"
            with rasterio.open(path) as src:
                val = src.read(1,masked=True).filled(0)[row,col]
            v = values[:,i,j]
            v[:] = np.maximum(val.astype(float),0)*grid.cell_area*spec["scale"]
            if abs(v.sum()-reported[spec["engine_item"]]) > max(.51,abs(v.sum())*1e-6):
                raise ValueError(f"Raster does not reconcile to engine statement: {path.name}")
    return values
