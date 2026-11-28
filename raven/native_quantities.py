"""Integrate native pixel rectangles over the original ledger and merge tile boundaries."""
from collections import defaultdict

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from rasterio.features import rasterize, shapes
from rasterio.windows import Window
from scipy.sparse import coo_matrix
from shapely.geometry import shape

from raven.backend_spatial import csv_rows, read, weights
from raven.grid import Grid
from raven.native_surface import CLASSES, CODES


def overlap_axis(origin, step, size, ledger_origin, ledger_step, ledger_size):
    """Sparse intersection lengths (metres) for two independently anchored axes."""
    edges = origin + np.arange(size+1)*step
    start = max(0,int(np.floor((edges[0]-ledger_origin)/ledger_step)))
    stop = min(ledger_size,int(np.ceil((edges[-1]-ledger_origin)/ledger_step)))
    if stop<=start:
        return slice(0,0),coo_matrix((0,size)).tocsr()
    dest = ledger_origin+np.arange(start,stop+1)*ledger_step
    # Partition at every edge from either grid. Each subinterval belongs to exactly one pair.
    cuts = np.unique(np.clip(np.concatenate((edges,dest)),max(edges[0],dest[0]),min(edges[-1],dest[-1])))
    mid = (cuts[1:]+cuts[:-1])/2
    r = np.searchsorted(dest,mid,side="right")-1
    c = np.searchsorted(edges,mid,side="right")-1
    valid = (r>=0)&(r<stop-start)&(c>=0)&(c<size)
    mat = coo_matrix((np.diff(cuts)[valid],(r[valid],c[valid])),shape=(stop-start,size))
    return slice(start,stop),mat.tocsr()


def accumulate(mask, affine, grid, ledger, areas):
    ys,ym = overlap_axis(-affine.f,-affine.e,mask.shape[0],-grid.ymax,grid.res,grid.height)
    xs,xm = overlap_axis(affine.c,affine.a,mask.shape[1],grid.xmin,grid.res,grid.width)
    ids = ledger[ys,xs]
    ok = ids>=0
    if not ok.any():
        return
    for k in np.unique(mask):
        if k:
            covered = (xm@(ym@(mask==k)).T).T
            areas[ids[ok],k] += covered[ok]


def vector_parts(geom):
    """Discard only zero-area geometries after repairing pixel-corner self-contacts."""
    for g in shapely.get_parts(geom):
        if g.geom_type=="Polygon" and g.area>0:
            yield g
        elif g.geom_type in ("GeometryCollection","MultiPolygon"):
            yield from vector_parts(g)


def transfer(geom, old, new, grid, ledger, areas):
    x,y,X,Y = geom.bounds
    rr,cc,_ = grid.index(x,Y)
    end_r,end_c,_ = grid.index(X,y)
    rs = np.arange(max(0,rr),min(grid.height,end_r+1))
    cs = np.arange(max(0,cc),min(grid.width,end_c+1))
    ids = ledger[np.ix_(rs,cs)]
    r,c = np.nonzero(ids>=0)
    if len(r):
        xx,yy = grid.xy(rs[r],cs[c])
        h = grid.res/2
        cells = shapely.box(xx-h,yy-h,xx+h,yy+h)
        a = shapely.area(shapely.intersection(cells,geom))
        areas[ids[r,c],old] -= a
        areas[ids[r,c],new] += a


def measure(cfg,root,folder,observations):
    grid = Grid.from_config(cfg)
    meta = read(root/"analysis.json")
    with np.load(root/"engine/support.npz") as data:
        r,c = data["row"],data["col"]
    ledger = np.full(grid.shape,-1,np.int32)
    ledger[r,c] = np.arange(len(r))
    areas = np.zeros((len(r),len(CLASSES)+1))
    geoms = defaultdict(list)
    raw_counts = np.zeros(len(CLASSES)+1,np.int64)
    reviewed_counts = raw_counts.copy()
    delta_area = np.zeros(len(raw_counts))
    corrections = observations[observations.kind=="component"]
    with rasterio.open(folder/"candidate.tif") as src:
        profile = src.profile.copy()
        profile.update(count=1,SPARSE_OK="TRUE",BIGTIFF="YES")
        with rasterio.open(folder/"reviewed.tif","w",**profile) as dst:
            dst.set_band_description(1,"Native cells with dated review overrides")
            for coords in read(folder/"grid.json")["windows"]:
                w = Window(*coords)
                mask = src.read(1,window=w)
                if not mask.any():
                    continue
                aff = src.window_transform(w)
                accumulate(mask,aff,grid,ledger,areas)
                raw_counts += np.bincount(mask.ravel(),minlength=len(raw_counts))
                local = corrections.iloc[corrections.sindex.query(
                    shapely.box(*src.window_bounds(w)),predicate="intersects")]
                changed = mask.copy() if len(local) else mask
                for row in local.itertuples():
                    pixels = rasterize([(row.geometry,1)],out_shape=mask.shape,transform=aff,dtype="uint8")
                    changed[(pixels>0)&(mask>0)] = CODES[row.label]
                dst.write(changed,1,window=w)
                reviewed_counts += np.bincount(changed.ravel(),minlength=len(raw_counts))
                local_shapes = defaultdict(list)
                for raw,k in shapes(mask,mask=mask>0,transform=aff):
                    base = shapely.set_precision(shapely.make_valid(shape(raw)),1e-7)
                    for g in vector_parts(base):
                        k = int(k)
                        for row in local.itertuples():
                            if not g.intersects(row.geometry):
                                continue
                            overlap = g.intersection(row.geometry)
                            if overlap.area<=0:
                                continue
                            target = CODES[row.label]
                            transfer(overlap,k,target,grid,ledger,areas)
                            delta_area[k] -= overlap.area
                            delta_area[target] += overlap.area
                            local_shapes[target].extend(vector_parts(overlap))
                            g = g.difference(row.geometry)
                        local_shapes[k].extend(vector_parts(g))
                for k,parts in local_shapes.items():
                    geoms[k].extend(parts)
        pixel_area = abs(src.transform.determinant)
    # A disjoint-subset union joins adjoining pixel components across window seams.
    records = []
    polygon_area = np.zeros(len(raw_counts))
    for k,parts in geoms.items():
        union = shapely.disjoint_subset_union_all(parts)
        for geom in vector_parts(union):
            records.append(dict(code=k,surface=CLASSES[k],area_m2=geom.area,geometry=geom))
            polygon_area[k] += geom.area
    expected = raw_counts*pixel_area+delta_area
    if not np.allclose(polygon_area[1:],expected[1:],rtol=2e-6,atol=.0001):
        raise ValueError("Dissolved native polygons lost area")
    vector = gpd.GeoDataFrame(records,crs=grid.crs)
    vector.to_file(folder/"components.gpkg",layer="surfaces")
    areas[:,0] = grid.cell_area-areas[:,1:].sum(axis=1)
    if areas.min() < -1e-6 or not np.allclose(areas.sum(axis=1),grid.cell_area,rtol=0,atol=1e-7):
        raise ValueError("Native coverage fails ledger partition")
    areas = np.maximum(areas,0)
    with rasterio.open(root/"station_cells.tif") as st:
        station = st.read(1)[r,c]-1
    vals = weights(root,cfg,grid,r,c,meta["measures"])
    totals = vals.sum(axis=0)
    sums = np.zeros_like(totals)
    measured, surface = [],[]
    names = {0:"unobserved",**CLASSES}
    for i,station_id in enumerate(meta["stations"]):
        take = station==i
        by_class = areas[take]
        alloc = (by_class.T @ vals[take].reshape(take.sum(),-1)
                 if take.any() else np.zeros((len(names),vals.shape[1]*vals.shape[2])))
        alloc = alloc.reshape(len(names),*totals.shape)/grid.cell_area
        sums += alloc.sum(axis=0)
        for k,name in names.items():
            surface.append(dict(station_id=station_id,surface=name,area_m2=float(by_class[:,k].sum())))
            for p,j in zip(*np.nonzero(alloc[k]>1e-10)):
                spec=meta["measures"][j]
                measured.append(dict(station_id=station_id,surface=name,period=meta["intervals"][p]["id"],
                                     item=spec["id"],unit=spec["unit"],amount=float(alloc[k,p,j])))
    if not np.allclose(sums,totals,atol=1e-7,rtol=.001):
        raise ValueError("Native allocations disagree with the measured statement")
    csv_rows(folder/"station_surfaces.csv",surface)
    csv_rows(folder/"station_allocations.csv",measured,["station_id","surface","period","item","unit","amount"])
    csv_rows(folder/"surface_areas.csv",[
        dict(surface=name,candidate_pixel_m2=float(raw_counts[k]*pixel_area),
             reviewed_pixel_m2=float(reviewed_counts[k]*pixel_area),reviewed_polygon_m2=float(polygon_area[k]),
             review_area_adjustment_m2=float(delta_area[k])) for k,name in CLASSES.items()])
    return dict(max_item_error=float(abs(sums-totals).max()),ledger_cells=len(r),
                polygon_area_error_m2=float(abs(polygon_area[1:]-expected[1:]).max()),
                max_review_raster_rounding_m2=float(abs(polygon_area[1:]-reviewed_counts[1:]*pixel_area).max()))
