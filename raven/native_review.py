"""Blind native survey crops, reserved tracing sections and comparable mask evaluation."""
import html

import geopandas as gpd
import numpy as np
from PIL import Image
import rasterio
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from scipy import ndimage
import shapely
from shapely.geometry import Point,box

from raven.backend_spatial import dump,read
from raven.grid import Grid
from raven.native_surface import CLASSES,PAVED,pixel_window,reference_mask


def crop(src,geom,path):
    win = pixel_window(geom,src)
    image = src.read(window=win)
    Image.fromarray(np.moveaxis(image,0,-1)).save(path)
    return box(*src.window_bounds(win))


def review_pack(cfg,root,folder,src,known,observations):
    pack = folder/"blind_review"
    pack.mkdir()
    images = pack/"crops"
    images.mkdir()
    excluded = shapely.union_all([*known.geometry,*observations.geometry]).buffer(15)
    grid = Grid.from_config(cfg)
    with np.load(root/"engine/support.npz") as data:
        rows,cols = data["row"],data["col"]
    with rasterio.open(root/"station_cells.tif") as st:
        stations = st.read(1)[rows,cols]
    rng = np.random.default_rng(18571)
    buckets = {}
    # Reserve complete national-grid 100 m squares before any labels are scored.
    for i in rng.permutation(len(rows))[:min(100000,len(rows))]:
        x,y = grid.xy(rows[i],cols[i])
        key = (int(x//100),int(y//100))
        if len(buckets.get(key,[]))>=24 or excluded.intersects(Point(x,y)):
            continue
        buckets.setdefault(key,[]).append((x,y,stations[i]))
    # Narrow junctions are rare among all measured cells. Seed an interior location in
    # each eligible junction block before selecting blocks or filling the sample quota.
    seeded = set()
    for i in rng.permutation(np.flatnonzero(stations==2)):
        x,y=grid.xy(rows[i],cols[i])
        k=(int(x//100),int(y//100))
        if k in seeded or min(x%100,y%100,100-x%100,100-y%100)<7:
            continue
        if excluded.intersects(box(x-6,y-6,x+6,y+6)):
            continue
        buckets.setdefault(k,[]).insert(0,(x,y,stations[i]))
        seeded.add(k)
    keys = sorted(buckets)
    rng.shuffle(keys)
    eligible = [k for k in keys if not excluded.intersects(
        box(k[0]*100,k[1]*100,(k[0]+1)*100,(k[1]+1)*100))]
    junctions = [k for k in eligible if any(p[2]==2 for p in buckets[k])]
    reserve = set((junctions[:3]+[k for k in eligible if k not in junctions[:3]])[:max(3,len(keys)//3)])
    picks,by_block = [],{}
    for j in range(24):
        for k in keys:
            if len(buckets[k])<=j or len(picks)>=300:
                continue
            x,y,station = buckets[k][j]
            if any(np.hypot(x-a,y-b)<4 for a,b in by_block.get(k,[])):
                continue
            small = box(x-2,y-2,x+2,y+2)
            win = pixel_window(small,src)
            raw = src.read(window=win)
            if (raw[3]>0).mean()<.95:
                continue
            ident = f"S{len(picks)+1:03d}"
            Image.fromarray(np.moveaxis(raw,0,-1)).save(images/(ident+".png"))
            med = np.median(raw[:3],axis=(1,2))
            by_block.setdefault(k,[]).append((x,y))
            picks.append(dict(sample_id=ident,split="holdout" if k in reserve else "development",
                              block=f"{k[0]}_{k[1]}",label="",survey=cfg.dates[-1],
                              crop=f"crops/{ident}.png",crop_bounds=list(src.window_bounds(win)),
                              junction=bool(station==2),light=float(med.mean()),soil=float(med[0]-med[2]),
                              geometry=Point(x,y)))
    if not picks:
        raise ValueError("The project has no image-covered locations outside existing labels")
    pts = gpd.GeoDataFrame(picks,crs=grid.crs)
    gpkg=pack/"labels.gpkg"
    pts.drop(columns=["light","soil","junction","crop_bounds"]).to_file(gpkg,layer="points")
    sections=[]
    used=set()
    hold=[p for p in picks if p["split"]=="holdout"]
    for context,rank in (("junction",lambda p:-int(p["junction"])),("dark_surface",lambda p:p["light"]),
                         ("possible_exposed_soil",lambda p:-p["soil"]),("ordinary",lambda p:p["sample_id"])):
        n=0
        for p in sorted(hold,key=rank):
            x,y=p["geometry"].coords[0]
            search=box(x-6,y-6,x+6,y+6)
            block_x,block_y=map(int,p["block"].split("_"))
            square=box(100*block_x,100*block_y,100*block_x+100,100*block_y+100)
            if (p["block"] in used or not square.covers(search) or excluded.intersects(search)
                    or (context=="junction" and not p["junction"])):
                continue
            ident="T"+p["sample_id"][1:]
            footprint=crop(src,search,images/(ident+".png"))
            sections.append(dict(section=ident,context=context,block=p["block"],reviewed=0,
                                 crop=f"crops/{ident}.png",geometry=footprint))
            used.add(p["block"])
            n+=1
            if n==3:
                break
    gpd.GeoDataFrame(sections,columns=["section","context","block","reviewed","crop","geometry"],
                     geometry="geometry",crs=grid.crs).to_file(gpkg,layer="sections",geometry_type="Polygon")
    for name in ("pavement","ignore"):
        gpd.GeoDataFrame({"section":np.array([],dtype=object)},geometry=[],crs=grid.crs).to_file(gpkg,layer=name,geometry_type="Polygon")
    def sheet(items,key):
        return "".join(f'<figure><img loading="lazy" src="{p["crop"]}"><figcaption>{html.escape(p[key])}</figcaption></figure>'
                       for p in items)
    (pack/"index.html").write_text('<!doctype html><meta charset="utf-8"><title>Native surface review</title>'
        '<style>body{font:16px system-ui;margin:2rem}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(165px,1fr));gap:1rem}figure{margin:0}img{width:100%;height:auto}</style>'
        '<h1>Blind surface review</h1><p>In labels.gpkg, label the centre point of each sample. Use carriageway, other_paved, raised_paved, unpaved, ongoing_construction or unknown. '
        'For each tracing window, draw visible paved polygons in pavement and ambiguous areas in ignore using its section ID. Mark reviewed=1 after inspecting the entire window, including empty windows. '
        'Open any crop at its original size for edge inspection.</p><h2>Boundary tracing</h2><main>'+sheet(sections,"section")+'</main><h2>Point samples</h2><main>'+sheet(picks,"sample_id")+'</main>')
    dump(pack/"sampling.json",dict(seed=18571,point_target=300,points=len(pts),sections=len(sections),
         source=read(folder/"grid.json")["identity"],reserved_blocks=sorted([list(k) for k in reserve]),
         crop_bounds={p["sample_id"]:p["crop_bounds"] for p in picks}))
    return gpkg


def score_masks(truth,valid,pred,pixel):
    positive=truth==1
    tp=int(np.sum(valid & pred & positive))
    fp=int(np.sum(valid & pred & ~positive))
    fn=int(np.sum(valid & ~pred & positive))
    # Boundaries of excluded areas or clipping windows must not create artificial edges.
    interior=ndimage.binary_erosion(valid)
    def edge(m):
        return (m ^ ndimage.binary_erosion(m)) & interior
    a,b=edge(pred),edge(positive)
    samples=int(a.sum()+b.sum())
    if a.any() and b.any():
        total=(ndimage.distance_transform_edt(~a,sampling=pixel)[b].sum()+
               ndimage.distance_transform_edt(~b,sampling=pixel)[a].sum())
    else:
        total=samples*np.hypot(truth.shape[0]*pixel[0],truth.shape[1]*pixel[1])
    return dict(tp=tp,fp=fp,fn=fn,boundary_sum_m=float(total),boundary_samples=samples,
                valid_pixels=int(valid.sum()))


def aggregate(rows,area):
    totals={k:sum(r[k] for r in rows) for k in ("tp","fp","fn","boundary_sum_m","boundary_samples","valid_pixels")}
    tp,fp,fn=totals["tp"],totals["fp"],totals["fn"]
    def ratio(n,d): return n/d if d else None
    return dict(**totals,precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),iou=ratio(tp,tp+fp+fn),
                mean_boundary_error_m=ratio(totals["boundary_sum_m"],totals["boundary_samples"]),
                missed_m2=fn*area,extra_m2=fp*area,evaluated_m2=totals["valid_pixels"]*area)


def evaluate(candidate,baseline,labels,blind=False):
    sections=gpd.read_file(labels,layer="sections")
    pavement=gpd.read_file(labels,layer="pavement")
    ignore=gpd.read_file(labels,layer="ignore")
    eligible=sections[sections.reviewed==1] if blind else sections[sections.split=="test"]
    audits=[]
    with rasterio.open(candidate) as src,rasterio.open(baseline) as base, WarpedVRT(base,
            crs=src.crs,transform=src.transform,width=src.width,height=src.height,
            resampling=Resampling.nearest) as old:
        if any(f.crs!=src.crs for f in (sections,pavement,ignore)):
            raise ValueError("Evaluation layer CRS mismatch")
        for row in eligible.itertuples():
            win=pixel_window(row.geometry,src)
            truth=reference_mask(row,win,src,pavement,ignore)
            native=src.read(1,window=win)
            coarse=old.read(1,window=win)
            valid=(native!=0)&(coarse!=255)&(truth!=255)
            entry=dict(section=row.section)
            for name,pred in (("candidate",np.isin(native,PAVED)),("baseline",coarse==1)):
                entry[name]=score_masks(truth,valid,pred,src.res[::-1])
            audits.append(entry)
        totals={name:aggregate([r[name] for r in audits],abs(src.transform.determinant)) for name in ("candidate","baseline")}
        points=[]
        if blind:
            frame=gpd.read_file(labels,layer="points")
            if frame.crs!=src.crs:
                raise ValueError("Blind point CRS mismatch")
            for p in frame[frame.split=="holdout"].itertuples():
                if p.label and isinstance(p.label,str):
                    if p.label not in CLASSES.values():
                        raise ValueError("Unknown reference point label")
                    code=int(next(src.sample([p.geometry.coords[0]],indexes=1))[0])
                    points.append(dict(sample=p.sample_id,reference=p.label,predicted=CLASSES.get(code,"unobserved")))
    new,old=totals["candidate"],totals["baseline"]
    sufficient=bool(blind and len(audits)==len(sections) and len(audits)>0 and
                    all(v is not None for row in (new,old) for v in (row["iou"],row["mean_boundary_error_m"])))
    better=bool(sufficient and new["iou"]>old["iou"] and new["mean_boundary_error_m"]<old["mean_boundary_error_m"])
    confusion = {}
    for p in points:
        cells = confusion.setdefault(p["reference"],{})
        cells[p["predicted"]] = cells.get(p["predicted"],0)+1
    support = {name:sum(confusion.get(name,{}).values()) for name in CLASSES.values()}
    return dict(sections=audits,pooled=totals,point_results=points,point_confusion=confusion,
                reference_point_support=support,provisional_classes=[k for k,n in support.items() if n<10],blind=blind,
                promotion_eligible=better,selected="candidate" if better else "baseline",
                ready_for_comparison=sufficient)
