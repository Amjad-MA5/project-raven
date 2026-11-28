"""Synthetic checks for point-split precision, spatial holdouts and dated image evidence."""
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.enums import ColorInterp

from raven.grid import Grid
from raven.precision import error_stats, injection_test, neighbourhood, strict_classes
from raven.precision_inputs import RoadGrid, road_colours


def test_height_band_disagreement_and_common_offset():
    first = np.array([0., -.03, .03, -.021, .01, .01])
    second = np.array([.01, -.04, .04, -.019, .01, .01])
    valid = np.array([True,True,True,True,False,True])
    footprint = np.array([True,True,True,True,True,False])
    pooled = (first + second)/2
    assert list(strict_classes(pooled,first,second,valid,footprint,.02)) == [1,2,3,4,5,255]
    # Both halves can agree and still share a systematic survey shift.
    shifted = strict_classes(pooled+.03,first+.03,second+.03,valid,footprint,.02)
    assert shifted[0] == 3


def test_image_edges_change_weights_and_missing_image_falls_back_to_height():
    z = np.array([0., .02, np.nan, 1.],np.float32)
    idx = [np.array([1,0,0,-1])]
    plain,_ = neighbourhood(z,idx,None,.04,.12)
    colours = np.zeros((4,3))
    colours[1] = 1.
    colour,edge = neighbourhood(z,idx,colours,.04,.12)
    assert 0 <= colour[0] < plain[0] and edge[0] == 1.
    assert np.isnan(colour[2]) and colour[-1]==1.
    colours[1] = np.nan
    missing,_ = neighbourhood(z,idx,colours,.04,.12)
    assert np.allclose(missing,plain,equal_nan=True)


def test_block_mae_equal_weights_and_minimum_coverage():
    dz = np.array([0.,0.,0.,0.,.04,.04,1.])
    b = np.array([0,0,0,0,1,1,2])
    stats, scores = error_stats(dz, np.ones(len(b),bool), b, 2)
    assert stats["blocks"] == 2 and stats["cells"] == 6
    assert stats["block_mae_cm"] == 2 and scores=={0:0.,1:4.}


def test_sparse_ids_cross_parent_boundary_and_reject_outside():
    g = Grid(0., 2., 1., 3, 2, "EPSG:25832")
    fine = Grid(0., 2., .5, 6, 4, g.crs)
    p = np.array([[0,1,-1],[-1,2,-1]],np.int32)
    road = RoadGrid(fine,g,p,None,None,None,[],None,None)
    assert list(road.ids(np.array([0,0,1,2,-1,0,4]),np.array([1,2,3,2,0,-1,1])))==[1,4,7,8,-1,-1,-1]


def test_ortho_window_samples_correct_cell_and_alpha(tmp_path):
    g = Grid(500000., 4500002., .25, 8, 8, "EPSG:25832")
    path = tmp_path/"image.tif"
    rgb = np.zeros((4,8,8),np.uint8)
    rgb[3]=255
    rgb[:3,2,3]=[30,60,90]
    rgb[3,4,5]=0
    with rasterio.open(path,"w",driver="GTiff",height=8,width=8,count=4,crs=g.crs,
                       transform=g.transform,dtype="uint8") as ds:
        ds.write(rgb)
        ds.colorinterp = (ColorInterp.red,ColorInterp.green,ColorInterp.blue,ColorInterp.alpha)
    road = SimpleNamespace(grid=g,row=np.array([2,4]),col=np.array([3,5]))
    data = road_colours(path,road)
    assert np.allclose(data[0],np.array([30,60,90])/255)
    assert np.isnan(data[1]).all()


def test_known_patch_steps_recovered_on_disjoint_square_sites():
    g = Grid(0.,8.,1.,16,8,"EPSG:25832")
    r,c = np.indices(g.shape)
    r,c = r.ravel(),c.ravel()
    n = len(r)
    zeros = np.zeros(n)
    good = np.ones(n,bool)
    road = SimpleNamespace(grid=g,row=r,col=c,top=zeros,neighbours=[])
    opts = dict(injection_size_m=4, injection_min_coverage=.5, min_points_per_half=2,
                injection_steps_cm=[-3,-1,0,1,3],height_scale_m=.04,rgb_scale=.12)
    z = np.zeros((2,n))
    results = injection_test(road,good,None,np.full((2,n),3),z,z,opts,c//8,good,good,"raw",zeros)
    assert [v["sites"] for v in results]==[2]*5
    assert [v["median_recovered_cm"] for v in results] == pytest.approx(opts["injection_steps_cm"])
    assert [v["outside_2cm_pct"] for v in results]==[100,0,0,0,100]


def test_two_seeded_partitions_preserve_every_input_height(tmp_path):
    import laspy
    from raven.precision_inputs import split_points

    parent = Grid(500000.,4500002.,1.,2,2,"EPSG:25832")
    fine = Grid(parent.xmin,parent.ymax,.5,4,4,parent.crs)
    road = RoadGrid(fine,parent,np.array([[0,-1],[-1,-1]],np.int32),
                    np.array([0,0,1,1]),np.array([0,1,0,1]),
                    np.ones(4),[],np.full(4,.10),np.zeros(4))
    header = laspy.LasHeader(point_format=3,version="1.2")
    header.offsets = [parent.xmin,parent.ymax,0.]
    header.scales = [.001,.001,.001]
    cloud = laspy.LasData(header)
    offsets = np.tile([-.10,.10],24)
    cloud.x = parent.xmin + .25 + offsets
    cloud.y = np.full(len(offsets),parent.ymax-.25)
    cloud.z = 1. + .10*offsets
    path = tmp_path/"synthetic.las"
    cloud.write(path)
    a,b = split_points(path,road,[101,303])
    for counts,z,shift in (a,b):
        assert counts.sum() == len(offsets) and counts[:,1:].sum() == 0
        assert np.allclose(z[:,0]-shift[:,0],1.)
        assert np.nansum(counts*z) == pytest.approx(len(offsets),abs=.0001)
    assert np.array_equal(a[0].sum(axis=0),b[0].sum(axis=0))
