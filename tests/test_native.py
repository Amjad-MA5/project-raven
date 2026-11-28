"""Native geometry, tile halos, geographic review transfer and assessment."""
import shutil

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from affine import Affine
from shapely.geometry import box,mapping
from sklearn.tree import DecisionTreeClassifier

from raven.backend_spatial import dump
from raven.grid import Grid
from raven.native_labels import observations
from raven.native_quantities import accumulate,transfer
from raven.native_review import score_masks
from raven.native_surface import classify_tile,descriptors
from rasterio.windows import Window


def test_shifted_native_pixel_intersections_and_partial_review():
    grid=Grid(.037,1.02,.5,3,2,"EPSG:25832")
    aff=Affine.translation(-.008,1.033) @ Affine.scale(.0249006177,-.0249006177)
    rr,cc=np.indices((45,65))
    mask=np.where((cc==21)|(rr==cc),1,4).astype("uint8")
    mask[15:25,15:25]=0
    ids=np.arange(6).reshape(grid.shape)
    area=np.zeros((6,8))
    accumulate(mask,aff,grid,ids,area)
    whole=area.copy()
    divided=np.zeros_like(area)
    for x in (0,33):
        stop=33 if x==0 else mask.shape[1]
        accumulate(mask[:,x:stop],aff @ Affine.translation(x,0),grid,ids,divided)
    np.testing.assert_allclose(whole,divided,atol=1e-12)
    cut=box(.138,.11,.967,.713)
    reference=np.zeros_like(area)
    for row,col in zip(*np.nonzero(mask)):
        x,y=aff @ (col,row)
        X,Y=aff @ (col+1,row+1)
        px=box(x,Y,X,y)
        k=mask[row,col]
        subset=px.intersection(cut)
        if subset.area>0:
            transfer(subset,k,6,grid,ids,area)
        for i in range(6):
            cx,cy=grid.xy(i//3,i%3)
            cell=box(cx-.25,cy-.25,cx+.25,cy+.25)
            reference[i,k]+=cell.intersection(px.difference(cut)).area
            reference[i,6]+=cell.intersection(subset).area
    np.testing.assert_allclose(area,reference,atol=1e-9)
    assert whole[:,1].sum()>0 and np.any(whole.sum(axis=1)<grid.cell_area-.001)


def test_native_source_pixels_and_halo_seam(tmp_path):
    transform=Affine.translation(100,200) @ Affine.scale(.0249,-.0249)
    rng=np.random.default_rng(11)
    im=rng.integers(20,220,(4,130,180),dtype=np.uint8)
    im[3]=255
    im[3,45:60,76:90]=0
    im[:3,10:20,30:150]=35
    file=tmp_path/"source.tif"
    with rasterio.open(file,"w",driver="GTiff",count=4,crs="EPSG:25832",height=130,width=180,
                       dtype="uint8",transform=transform) as dst:
        dst.write(im)
    train=descriptors(im).reshape(-1,8)
    tree=DecisionTreeClassifier(max_depth=5,random_state=2).fit(train,(train[:,0]<130))
    grid=Grid(100,200,.5,12,8,"EPSG:25832")
    ep=np.zeros(grid.shape)
    okd=np.full(grid.shape,np.nan)
    with rasterio.open(file) as src:
        geom=box(*src.bounds)
        def predict(w):
            return classify_tile(src,w,geom,tree,tmp_path,grid,ep,okd)
        full,count=predict(Window(0,0,180,130))
        chunks=[predict(Window(x,0,90,130))[0] for x in (0,90)]
    np.testing.assert_array_equal(full,np.hstack(chunks))
    assert full[48,80]==0 and set(np.unique(full)).issuperset({2,4})
    assert count.max()==0


def test_geographic_feedback_independent_of_case_ids(tmp_path):
    ident=dict(crs="EPSG:25832",image_sha256="abc",site="example",date="2026-11-05")
    prior=dict(site="example",survey=ident["date"],image_sha256="abc",origin_run="old",origin_revision="r1",
               kind="component",label="ongoing_construction",geometry=box(0,0,3,2))
    path=tmp_path/"old.gpkg"
    gpd.GeoDataFrame([prior,{**prior,"image_sha256":"unrelated","geometry":box(4,4,5,5)}],
                     crs=ident["crs"]).to_file(path,layer="observations")
    m=dict(revision="r2",run_id="new",artifacts={"cases":"cases.json"})
    c=dict(case_id="different",kind="component",geometry=mapping(box(2,0,4,2)),
           component_survey=ident["date"],decision={"action":"segmentation_review"})
    dump(tmp_path/"cases.json",[c])
    obs=observations(tmp_path,m,ident,path)
    assert dict(zip(obs.label,obs.area))=={"ongoing_construction":4,"segmentation_review":4}
    np.testing.assert_allclose(obs.area.sum(),obs.geometry.union_all().area)


def test_boundary_error_is_metric_and_ignores_window_edges():
    truth=np.zeros((20,25),dtype="uint8")
    truth[:,10:]=1
    pred=np.zeros_like(truth,dtype=bool)
    pred[:,12:]=True
    valid=np.ones_like(pred)
    scores=score_masks(truth,valid,pred,(.025,.025))
    assert scores["boundary_sum_m"]/scores["boundary_samples"]==pytest.approx(.05)
    assert scores["fn"]==40


def test_fresh_native_batch_and_returned_pack(tmp_path):
    import yaml
    from shapely.geometry import Point
    from examples.backend_example import make_inputs
    from raven.backend import analyze,export
    from raven.backend_spatial import read
    from raven.config import load_config
    from raven.native_delivery import overview,score_returned
    from raven.native_labels import registry_path
    from raven.native_raster import fingerprint

    config=make_inputs(tmp_path/"site")
    cfg=load_config(config)
    cfg.raw["backend"]["native_surfaces"]=True
    flight=cfg.raw["flights"][-1]
    flight["orthophoto"]="final.tif"
    config.write_text(yaml.safe_dump(cfg.raw))
    east,north=500000,5700000
    src=cfg.raw_dir/flight["orthophoto"]
    grey=np.full((1024,1024),70,np.uint8)
    grey[450:580]=150
    image=np.stack([grey,np.where(grey==70,grey+50,grey),grey,np.full_like(grey,255)])
    with rasterio.open(src,"w",driver="GTiff",count=4,width=1024,height=1024,dtype="uint8",
                       transform=Affine(.125,0,east-.017,0,-.125,north+128.013),crs=cfg["crs"]) as dst:
        dst.write(image)
    labels=cfg.root/"data/labels/pavement"
    labels.mkdir(parents=True)
    ann=labels/"review.gpkg"
    sections=[dict(section="A",split="development",geometry=box(east+8,north+49,east+30,north+79)),
              dict(section="B",split="test",geometry=box(east+94,north+49,east+116,north+79))]
    for layer,records in (("sections",sections),("pavement",[
        dict(section=s["section"],geometry=s["geometry"].intersection(box(east,north+56,east+128,north+71))) for s in sections]),
        ("ignore",[dict(section="A",geometry=box(east+8,north+49,east+9,north+50))]),
        ("objects",[dict(section="A",geometry=Point(east+15,north+65))])):
        gpd.GeoDataFrame(records,crs=cfg["crs"]).to_file(ann,layer=layer)
    (labels/"candidates.csv").write_text("E,N,w_m,h_m,score,label,visual_label\n500048,5700064,1,1,.7,cover,not_reviewed\n")
    dump(labels/"manifest.json",dict(date=flight["date"],orthophoto=flight["orthophoto"],
                                     candidates="data/labels/pavement/candidates.csv"))
    identity=dict(site=cfg["project"],date=flight["date"],image_sha256=fingerprint(src))
    registry=registry_path(cfg,identity)
    registry.parent.mkdir(parents=True)
    gpd.GeoDataFrame([dict(site=cfg["project"],survey=flight["date"],image_sha256=identity["image_sha256"],
                           origin_run="first-job",origin_revision="prior",kind="object",label="patchwork",
                           geometry=box(500047.5,5700063.5,500048.5,5700064.5))],crs=cfg["crs"]).to_file(registry,layer="observations")
    current=analyze(config)
    root=current.parent
    manifest=read(current)
    info=manifest["artifacts"]
    assert manifest["stages"]["native_surfaces"]=="available"
    assert not read(root/info["objects"])[0]["counted"]
    assert read(root/info["objects"])[0]["kind"]=="patchwork"
    native=(root/info["native_surface"]).parent
    quantities=(native/"station_allocations.csv").read_bytes()
    overview(cfg,native,width=22)
    assert quantities==(native/"station_allocations.csv").read_bytes()
    # A returned pack with no human labels must never promote the candidate.
    returned=tmp_path/"copy.gpkg"
    shutil.copyfile(root/info["native_blind_pack"],returned)
    receipt=read(score_returned(root,returned))
    assert receipt["stages"]["selected_surface"]=="baseline"
    assert read(root/receipt["artifacts"]["native_blind_scores"])["promotion_eligible"] is False
    historic=read(export(root,manifest["revision"]))
    assert historic["artifacts"]["native_candidate"]==info["native_candidate"]
