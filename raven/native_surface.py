"""Native orthophoto and original survey point processing. All windows use source pixels."""
import cv2
import geopandas as gpd
import laspy
import numpy as np
import rasterio
import shapely
from rasterio.features import rasterize
from rasterio.windows import Window, bounds
from shapely.geometry import box
from sklearn.tree import DecisionTreeClassifier

TILE = 768
HALO = 32
CLASSES = {1:"carriageway", 2:"other_paved", 3:"raised_paved", 4:"unpaved",
           5:"unknown", 6:"ongoing_construction", 7:"segmentation_review"}
PAVED = (1, 2, 3)
CODES = {name:code for code,name in CLASSES.items()}
CODES["paved_path"] = 2
POINT = np.dtype([("r","i4"),("c","i4"),("z","f4")])


def pixel_window(geom, src):
    left, bottom, right, top = geom.bounds
    inv = ~src.transform
    x,y = inv * (left,top)
    X,Y = inv * (right,bottom)
    c,r = max(0,int(np.floor(x))),max(0,int(np.floor(y)))
    stop_c,stop_r = min(src.width,int(np.ceil(X))), min(src.height,int(np.ceil(Y)))
    if stop_c <= c or stop_r <= r:
        raise ValueError("Geometry has no source image intersection")
    return Window(c,r,stop_c-c,stop_r-r)


def study_area(root, sections):
    areas = list(gpd.read_file(root/"spatial.gpkg",layer="station_footprints").geometry)
    for file in sorted((root/"engine/zones").glob("outside_design_*.geojson")):
        areas.extend(gpd.read_file(file).geometry)
    return shapely.union_all([shapely.union_all(areas).buffer(5), *sections.geometry])


def tile_list(src, area):
    windows = {}
    for part in shapely.get_parts(area.intersection(box(*src.bounds))):
        if part.is_empty or not part.area:
            continue
        w = pixel_window(part, src)
        for r in range(int(w.row_off)//TILE, int(w.row_off+w.height-1)//TILE+1):
            for c in range(int(w.col_off)//TILE, int(w.col_off+w.width-1)//TILE+1):
                win = Window(c*TILE,r*TILE,min(TILE,src.width-c*TILE),min(TILE,src.height-r*TILE))
                if part.intersects(box(*bounds(win,src.transform))):
                    windows[r,c] = win
    return dict(sorted(windows.items()))


def index_points(src, point_file, windows, scratch):
    """Stream original point locations once. Keep all returns in and around selected tiles."""
    nr,nc = (src.height+TILE-1)//TILE,(src.width+TILE-1)//TILE
    wanted = np.zeros((nr,nc),bool)
    for r,c in windows:
        wanted[max(0,r-1):r+2,max(0,c-1):c+2] = True
    inv = ~src.transform
    with laspy.open(point_file) as cloud:
        for chunk in cloud.chunk_iterator(2_000_000):
            x,y = np.asarray(chunk.x),np.asarray(chunk.y)
            c,r = inv*(x,y)
            c,r = np.floor(c).astype("i4"),np.floor(r).astype("i4")
            valid = (r>=0)&(r<src.height)&(c>=0)&(c<src.width)
            selected = np.flatnonzero(valid)
            selected = selected[wanted[r[selected]//TILE,c[selected]//TILE]]
            if not len(selected):
                continue
            keys = (r[selected]//TILE)*nc+c[selected]//TILE
            order = np.argsort(keys,kind="stable")
            key = keys[order]
            splits = np.flatnonzero(np.diff(key))+1
            data = np.empty(len(order),dtype=POINT)
            take = selected[order]
            data["r"],data["c"],data["z"] = r[take],c[take],np.asarray(chunk.z)[take]
            for group in np.split(np.arange(len(key)),splits):
                rr,cc = divmod(int(key[group[0]]),nc)
                with (scratch/f"{rr}_{cc}.pts").open("ab") as out:
                    data[group[0]:group[-1]+1].tofile(out)


def point_features(win, scratch, pixel_m):
    h,w = int(win.height),int(win.width)
    row,col = int(win.row_off),int(win.col_off)
    counts = np.zeros((h,w),np.float32)
    sums = np.zeros_like(counts)
    for r in range(row//TILE,(row+h-1)//TILE+1):
        for c in range(col//TILE,(col+w-1)//TILE+1):
            file = scratch/f"{r}_{c}.pts"
            if not file.exists():
                continue
            points = np.fromfile(file,POINT)
            rr,cc = points["r"]-row,points["c"]-col
            ok = (rr>=0)&(rr<h)&(cc>=0)&(cc<w)
            idx = rr[ok]*w+cc[ok]
            np.add.at(counts.ravel(),idx,1)
            np.add.at(sums.ravel(),idx,points["z"][ok])
    width = max(3, 2*round(.125/pixel_m)+1)
    def total(a):
        return cv2.boxFilter(a,-1,(width,width),normalize=False,borderType=cv2.BORDER_CONSTANT)
    n = total(counts)
    z = np.divide(total(sums),n,out=np.zeros_like(n),where=n>0)
    # Compare directly observed neighbourhood means across 25 cm and 75 cm.
    delta = max(1,round(.25/pixel_m))
    step = np.zeros_like(n)
    slope = np.zeros_like(n)
    def supported(shift,axis):
        both = (n>=2)&(np.roll(n,shift,axis)>=2)
        edge = slice(0,shift) if shift>0 else slice(shift,None)
        if axis==0:
            both[edge,:]=False
        else:
            both[:,edge]=False
        return both
    for axis in (0,1):
        for sign in (-1,1):
            shift = sign*delta
            there = np.roll(z,shift,axis)
            visible = supported(shift,axis)
            step = np.maximum(step,np.where(visible,z-there,0))
            far = 3*shift
            visible = supported(far,axis)
            slope = np.maximum(slope,np.where(visible,abs(z-np.roll(z,far,axis))/(abs(far)*pixel_m),0))
    return z,n,step,slope


def descriptors(image):
    rgb = np.ascontiguousarray(image[:3].transpose(1,2,0))
    lab = cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    light = lab[:,:,0].astype("float32")
    valid = (image[3]>0).astype("float32")
    planes = [*lab.transpose(2,0,1), rgb[:,:,1].astype("float32")*2-rgb[:,:,0]-rgb[:,:,2]]
    for width in (9,25):
        norm = np.maximum(cv2.blur(valid,(width,width)),1e-6)
        mean = cv2.blur(light*valid,(width,width))/norm
        var = cv2.blur(light*light*valid,(width,width))/norm-mean*mean
        planes.extend([mean,np.sqrt(np.maximum(var,0))])
    return np.stack(planes,axis=-1).astype("float32",copy=False)


def train(src,sections,pavement,ignore):
    rng = np.random.default_rng(413)
    features,labels = [],[]
    for row in sections[sections.split=="development"].itertuples():
        win = pixel_window(row.geometry,src)
        im = src.read(window=win)
        gt = reference_mask(row,win,src,pavement,ignore)
        use = np.flatnonzero((gt!=255)&(im[3]>0))
        ix = rng.choice(use,size=min(len(use),60000),replace=False)
        features.append(descriptors(im).reshape(-1,8)[ix])
        labels.append(gt.ravel()[ix])
    x,y = np.concatenate(features),np.concatenate(labels)
    if len(np.unique(y))!=2:
        raise ValueError("Native training requires both pavement and background")
    return DecisionTreeClassifier(max_depth=13,min_samples_leaf=64,random_state=413).fit(x,y)


def reference_mask(row,win,src,pavement,ignore):
    geoms = [(row.geometry,0)]
    geoms += [(g,1) for g in pavement.loc[pavement.section==row.section,"geometry"]]
    geoms += [(g,255) for g in ignore.loc[ignore.section==row.section,"geometry"]]
    return rasterize(geoms,out_shape=(int(win.height),int(win.width)),fill=255,
                     transform=src.window_transform(win),dtype="uint8")


def classify_tile(src,win,area,tree,scratch,grid,ep,okd):
    h,w = int(win.height),int(win.width)
    c,r = int(win.col_off),int(win.row_off)
    # A fixed, global pixel lattice plus a halo makes every boundary decision tile invariant.
    halo = max(HALO,round(.25/src.res[0])*3 + round(.125/src.res[0])+2)
    pad = Window(max(0,c-halo), max(0,r-halo),0,0)
    pad = Window(pad.col_off,pad.row_off,min(src.width,c+w+halo)-pad.col_off,
                 min(src.height,r+h+halo)-pad.row_off)
    im = src.read(window=pad)
    z,n,step,slope = point_features(pad,scratch,src.res[0])
    f = descriptors(im)
    pr = tree.predict_proba(f.reshape(-1,8))[:,1].astype("float32").reshape(n.shape)
    # Edge-preserving local voting on the native pixel lattice.
    pr = cv2.medianBlur(pr,5)
    cc = np.arange(pad.col_off,pad.col_off+pad.width)+.5
    rr = np.arange(pad.row_off,pad.row_off+pad.height)+.5
    x = src.transform.c+cc*src.transform.a
    y = src.transform.f+rr*src.transform.e
    gy = np.floor((grid.ymax-y)/grid.res).astype(int)
    gx = np.floor((x-grid.xmin)/grid.res).astype(int)
    inside = ((gy>=0)&(gy<grid.height))[:,None] & ((gx>=0)&(gx<grid.width))[None,:]
    sub = np.ix_(gy.clip(0,grid.height-1),gx.clip(0,grid.width-1))
    top,base = okd[sub],ep[sub]
    road = inside & np.isfinite(top) & np.isfinite(base)
    mask = np.full(n.shape,5,np.uint8)
    mask[pr<.4] = 4
    paved = pr>=.6
    mask[paved & ~road] = 2
    mask[paved & road & (n>=2) & (abs(z-top)<=.08)] = 1
    mask[paved & (n>=2) & (step>=.05) & (step<=.25) & (slope<.25) &
         (~road | (z>top+.04))] = 3
    sl = (slice(int(r-pad.row_off),int(r-pad.row_off)+h),slice(int(c-pad.col_off),int(c-pad.col_off)+w))
    clip = rasterize([(area,1)],out_shape=(h,w),transform=src.window_transform(win),
                     dtype="uint8").astype(bool)
    valid = (im[3][sl]>0) & clip
    return np.where(valid,mask[sl],0).astype("uint8"), np.where(valid,np.clip(n[sl],0,255),0).astype("uint8")
