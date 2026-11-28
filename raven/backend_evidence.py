"""Freeze component support, decision footprints and dated image evidence for a backend run."""
from contextlib import ExitStack
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.features import rasterize
from rasterio.transform import from_bounds as grid_from_bounds
from scipy.ndimage import binary_erosion
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from shapely.geometry import box, mapping

from raven.backend_spatial import csv_rows, dump, layer, reference_file

COMPONENTS = ["carriageway_candidate", "other_paved", "unpaved_candidate", "unknown", "pending",
              "carriageway", "paved_path", "raised_paved", "unpaved"]
LABELS = ["carriageway","paved_path","raised_paved","unpaved","unknown","ongoing_construction"]
OBJECT_LABELS = ["gully","inlet","manhole","other","absent","unknown","patchwork"]


def allowed_labels(case):
    """Include new review choices on runs with a frozen, older case vocabulary."""
    extra = "ongoing_construction" if case["kind"] == "component" else "patchwork"
    return list(dict.fromkeys([*case["allowed"], extra]))


def reviewed_parts(case):
    decision = case.get("decision", {})
    if decision.get("action") == "split":
        return decision["parts"]
    if decision.get("action") == "segmentation_review":
        label = "segmentation_review"
    elif case["kind"] == "object":
        label = decision.get("observations", {}).get(case["component_survey"])
    else:
        label = decision.get("label")
    return [{"label": label, "geometry": case["geometry"]}] if label else []


def review_colour(label):
    if label in ("carriageway", "paved_path", "raised_paved", "other_paved"):
        return (24, 165, 148)
    return {"ongoing_construction": (222, 105, 30), "patchwork": (22, 132, 190),
            "segmentation_review": (144, 91, 194), "unpaved": (141, 100, 68),
            "unknown": (108, 115, 119)}.get(label, (40, 133, 136))


def save_review_overlay(case, root, folder):
    parts = reviewed_parts(case)
    if not parts:
        return
    with Image.open(root / case["overlay"]) as original:
        width, height = original.size
    transform = grid_from_bounds(*case["crop_bounds"], width, height)
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    for part in parts:
        mask = rasterize([(part["geometry"], 1)], out_shape=(height, width),
                         transform=transform, dtype="uint8").astype(bool)
        colour = review_colour(part["label"])
        # A disputed boundary has only a search window until a corrected outline arrives.
        opacity = 0 if part["label"] == "segmentation_review" else 65
        rgba[mask] = (*colour, opacity)
        rgba[mask & ~binary_erosion(mask, iterations=2)] = (*colour, 255)
    target = folder / (case["case_id"] + "_review.png")
    Image.fromarray(rgba).save(target)
    case["review_overlay"] = str(target.relative_to(root))


def coverage(seg,grid,support):
    r,c = support["row"],support["col"]
    fractions = np.zeros((len(r),len(COMPONENTS)),dtype="float32")
    fractions[:,3] = 1
    if seg is None:
        return fractions
    with rasterio.open(seg/"pavement.tif") as src:
        ratio = round(grid.res/src.res[0])
        if (ratio < 1 or src.shape != (grid.height*ratio, grid.width*ratio) or src.crs != grid.crs
                or not np.allclose(src.bounds,grid.bounds,rtol=0,atol=1e-5)):
            raise ValueError("Segmentation must nest on the measurement grid")
        pix = src.read(1)
    fractions[:,3] = 0
    on_road = support["road"]
    for dy in range(ratio):
        for dx in range(ratio):
            sub = pix[r*ratio+dy,c*ratio+dx]
            fractions[:,0] += (sub == 1) & on_road
            fractions[:,1] += (sub == 1) & ~on_road
            fractions[:,2] += sub == 0
            fractions[:,3] += sub == 255
    fractions /= ratio**2
    if not np.allclose(fractions.sum(axis=1),1,atol=1e-6,rtol=0):
        raise ValueError("Incomplete component partition")
    fractions[support["filled"]] = 0
    fractions[support["filled"],3] = 1
    return fractions


def select_cases(grid,support,fractions,values):
    r,c = support["row"],support["col"]
    k = grid.cells(8)
    cols = (grid.width+k-1)//k
    group,inv = np.unique(r//k*cols+c//k,return_inverse=True)
    inv = inv.ravel()
    counts = np.bincount(inv)
    paved = fractions[:,0]+fractions[:,1]
    share = np.bincount(inv,weights=paved)/counts
    conflict = support["road"] & (paved>.5) & (np.abs(support["z"]-support["okd"])>.08)
    signal = np.bincount(inv,weights=conflict)/counts
    # Rank mixed and height-discordant regions independently by affected quantity.
    amount = values[:,:,0].sum(axis=1) + values[:,:,1].sum(axis=1)
    priority = np.bincount(inv,weights=amount)
    eligible = (counts >= .75*k*k) & (priority>0)
    selected = []
    for reason,condition in (("Pavement appearance conflicts with design height",signal >= .2),
                             ("Paved and unpaved pixels share this footprint",(share>.15)&(share<.85)),
                             ("Final component lacks visual classification",np.bincount(inv,weights=fractions[:,3])/counts > .5)):
        added = 0
        if len(selected) >= 10:
            break
        for idx in np.argsort(np.where(eligible & condition,priority,-1))[::-1]:
            if not eligible[idx] or not condition[idx]:
                break
            gr,gc = divmod(int(group[idx]),cols)
            left,top = grid.xmin+gc*k*grid.res,grid.ymax-gr*k*grid.res
            if any(np.hypot(left-s[0],top-s[1]) < 60 for s in selected):
                continue
            selected.append((left,top,idx,reason))
            added += 1
            if added == 5 or len(selected) == 10:
                break
    cases,indices = [],[]
    for i,(left,top,idx,reason) in enumerate(selected):
        loc = np.flatnonzero(inv==idx)
        size = k*grid.res
        geom = box(left,top-size,left+size,top)
        proposed = COMPONENTS[int(np.argmax(fractions[loc,:4].sum(axis=0)))]
        cases.append(dict(case_id=f"region-{i+1:02}",kind="component",reason=reason,
                          question="Which final-survey component occupies this outlined footprint?",
                          suggested=proposed,allowed=LABELS,geometry=mapping(geom),
                          bounds=list(geom.bounds),status="pending"))
        indices.append(loc)
    return cases,indices


def crop(src, bounds, size, path, target_crs):
    if src.crs != target_crs:
        from rasterio.transform import from_bounds as display_transform
        from rasterio.vrt import WarpedVRT
        with WarpedVRT(src,crs=target_crs,width=size,height=size,
                       transform=display_transform(*bounds,size,size),resampling=Resampling.bilinear) as vrt:
            arr=vrt.read()
    else:
        win=from_bounds(*bounds,src.transform)
        arr=src.read(window=win,out_shape=(src.count,size,size),boundless=True,fill_value=0,
                     resampling=Resampling.bilinear)
    alpha = arr[3] if src.count==4 else np.any(arr[:3]!=0,axis=0).astype("uint8")*255
    if not np.any(alpha):
        return False
    Image.fromarray(np.dstack((*arr[:3],alpha))).save(path)
    return True


def evidence(cfg,out,seg,grid,support,fractions,values,specs,station_ids,assignment):
    cases,indices = select_cases(grid,support,fractions,values)
    ids = np.full(len(assignment),-1,dtype=int)
    for i,(case,loc) in enumerate(zip(cases,indices)):
        ids[loc] = i
        case["amounts"] = {f"P{p+1}/{s['id']}":float(values[loc,p,j].sum())
                           for p in range(len(cfg.intervals())) for j,s in enumerate(specs)
                           if np.any(values[loc,p,j])}
        case["station_ids"] = sorted({station_ids[j] for j in assignment[loc]})
    has = ids>=0
    np.savez_compressed(out/"case_cells.npz",case=ids[has],x=grid.xy(support["row"][has],support["col"][has])[0],
                        y=grid.xy(support["row"][has],support["col"][has])[1], station=assignment[has],
                        values=values[has])
    folder = out/"evidence"
    folder.mkdir()
    objects = []
    ref = reference_file(cfg)
    date = cfg.dates[-1]
    station_raster = rasterio.open(out/"station_cells.tif")
    with ExitStack() as stack:
        stack.callback(station_raster.close)
        sources = {}
        for day in cfg.dates:
            f = cfg.flight(day)
            ortho = cfg.raw_dir / f.get("orthophoto","")
            path = ortho if ortho.is_file() else cfg.derived_dir/"flights"/day/"rgb.tif"
            if path.is_file():
                src = stack.enter_context(rasterio.open(path))
                sources[day] = (src,"orthophoto" if ortho.is_file() else "cloud_rgb")
        def position(x,y):
            val = int(next(station_raster.sample([(x,y)]))[0])
            return station_ids[val-1] if val else "unassigned"

        if seg:
            candidates = gpd.read_file(seg/"objects.gpkg",layer="candidate_boxes")
            for row in candidates.itertuples():
                objects.append(dict(object_id=f"det-{row.candidate_id}",kind=row.visual_label,
                                    proposed=row.label,score=float(row.score),e=float(row.E),n=float(row.N),
                                    survey=date,station_id=position(row.E,row.N),bounds=list(row.geometry.bounds),
                                    visibility=("unknown" if row.visual_label=="not_reviewed" else
                                                "rejected" if row.visual_label=="false_positive" else "reviewed_candidate"),
                                    installation_interval=None,coverage="detector_candidates"))
        posts = layer(ref,"posts",grid.crs)
        for row in posts.itertuples():
            if row.date != date:
                continue
            x,y = row.geometry.x,row.geometry.y
            objects.append(dict(object_id=row.id,kind=row.kind,proposed=row.kind,score=None,e=x,n=y,
                                survey=date,station_id=position(x,y),bounds=[x-.25,y-.25,x+.25,y+.25],
                                visibility=row.status,installation_interval=None,coverage=row.coverage_id))
        for obj in objects:
            x,y=obj["e"],obj["n"]
            name = f"evidence/{obj['object_id']}.png"
            obj["crop_bounds"] = [x-2,y-2,x+2,y+2]
            obj["crop"] = (name if date in sources and crop(sources[date][0],obj["crop_bounds"],160,out/name,grid.crs)
                           else None)
        uncertain = sorted((o for o in objects if o["visibility"]=="unknown"),key=lambda o:-o["score"])
        for obj in uncertain[:2]:
            cases.append(dict(case_id="review-"+obj["object_id"],kind="object",object_id=obj["object_id"],
                              reason="Unreviewed detector candidate",question="Is a drainage asset visible on this survey?",
                              allowed=OBJECT_LABELS,suggested=obj["proposed"],
                              status="pending",bounds=obj["bounds"],geometry=mapping(box(*obj["bounds"])),
                              amounts={},station_ids=[obj["station_id"]]))
        for i,case in enumerate(cases):
            left,bottom,right,top = case["bounds"]
            width = max(right-left,top-bottom,3)*1.7
            cx,cy = (left+right)/2,(top+bottom)/2
            bounds = [cx-width/2,cy-width/2,cx+width/2,cy+width/2]
            case.update(evidence_id=case["case_id"],crop_bounds=bounds,crs=grid.crs,
                        component_survey=date,surveys={})
            for day in cfg.dates:
                name = f"evidence/{case['case_id']}_{day}.png"
                available = day in sources and crop(sources[day][0],bounds,256,out/name,grid.crs)
                case["surveys"][day] = dict(image=name if available else None,
                                            source=sources[day][1] if available else "unavailable")
            mask = Image.new("RGBA",(256,256))
            draw = ImageDraw.Draw(mask)
            def pixel(x,y):
                return (round((x-bounds[0])*256/width),round((bounds[3]-y)*256/width))
            if i < len(indices):
                loc = indices[i]
                xx,yy = grid.xy(support["row"][loc],support["col"][loc])
                for x,y,p in zip(xx,yy,(fractions[loc,0]+fractions[loc,1])):
                    h = grid.res/2
                    draw.rectangle([pixel(x-h,y+h),pixel(x+h,y-h)],fill=(250,184,35,round(180*p)))
            draw.rectangle([pixel(left,top),pixel(right,bottom)],outline="red",width=2)
            case["overlay"] = f"evidence/{case['case_id']}_overlay.png"
            mask.save(out/case["overlay"])
    dump(out/"objects.json",objects)
    dump(out/"cases.json",cases)
    fractions[has] = 0
    fractions[has,COMPONENTS.index("pending")] = 1
    return cases


def spatial_base(cfg,out,grid,support,values,specs,ids,station,frac):
    joint = np.zeros((len(ids),len(COMPONENTS),len(cfg.intervals()),len(specs)))
    for k in range(len(COMPONENTS)):
        weights = frac[:,k]
        if not weights.any():
            continue
        for p in range(len(cfg.intervals())):
            for j in range(len(specs)):
                joint[:,k,p,j] = np.bincount(station, weights=values[:,p,j]*weights,minlength=len(ids))
    station_reference=np.stack([np.bincount(station,weights=values[:,p,j],minlength=len(ids))
                                for p in range(values.shape[1]) for j in range(values.shape[2])],axis=1)
    station_reference=station_reference.reshape(len(ids),*values.shape[1:])
    np.savez_compressed(out/"base.npz",joint=joint,totals=values.sum(axis=0),station_reference=station_reference)
    # Store the partition on the engine grid. Outside support is nodata in every band.
    with rasterio.open(out/"station_cells.tif") as src:
        profile=src.profile.copy()
    profile.update(count=len(COMPONENTS),dtype="float32",nodata=-1)
    with rasterio.open(out/"component_fractions.tif","w",**profile) as dst:
        for k,key in enumerate(COMPONENTS):
            band=np.full(grid.shape,-1,dtype=np.float32)
            band[support["row"],support["col"]]=frac[:,k]
            dst.write(band,k+1)
            dst.set_band_description(k+1,key)
