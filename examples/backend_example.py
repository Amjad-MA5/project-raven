"""Generate three entirely synthetic surveys and a portable Raven backend bundle.

pixi run python -m examples.backend_example /tmp/raven-demo
"""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import geopandas as gpd
import laspy
import numpy as np
from shapely.geometry import LineString
import yaml

from raven.backend import analyze


def make_inputs(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    source=root/"invented"
    source.mkdir()
    config=root/"config"
    config.mkdir()
    # Invented coordinates, flat designs, broad cut/fill pads and uniform point spacing.
    east,north=500000,5700000
    res=1.
    size=128
    dates=["2020-01-01","2020-03-01","2020-06-01"]
    raw=dict(project="Synthetic training corridor",crs="EPSG:25832",
             paths=dict(raw="invented",derived="cache",outputs="results"),
             flights=[dict(date=d,pointcloud=d+".las") for d in dates],
             design=dict(subgrade="subgrade.xml",finished="finish.xml"),
             grid=dict(xmin=east,ymax=north+size,width_m=size,height_m=size,res=res),
             layers=dict(stack=[dict(name="asphalt",thickness=.2,density_t_m3=2.4),
                                dict(name="unbound_base",thickness="rest")],
                         finished_tolerance=.04,layer_top_tolerance=.03,above_design_margin=.1),
             sides=dict(topsoil_thickness=.2),masks=dict(roughness_max=.2,fill_max_distance_m=2.,
                       tall_object_min_height_m=3,tall_object_max_width_m=8,
                       bridge_design_jump_m=4,bridge_asbuilt_above_m=4,bridge_buffer_m=2),
             alignment=dict(stable_buffer_m=3,hard_roughness_max=.1,hard_slope_max=.08,
                            max_abs_dz=.25,residual_sigma_m=.02),
             uncertainty=dict(block_size_m=10,block_sigma_fallback_m=.03,layer_thickness_delta_m=.03),
             flags=dict(outside_design=dict(buffer_m=4,min_abs_dz=.3,min_zone_m2=100),
                        above_design=dict(margin_m=.3,min_zone_m2=25)),
             backend=dict(reference="axes.gpkg"))
    for name,height,width in (("subgrade",10.,32),("finish",10.5,20)):
        verts=[(10,64-width/2),(118,64-width/2),(118,64+width/2),(10,64+width/2)]
        tree=ET.Element("LandXML")
        surface=ET.SubElement(tree,"Surface",name=name)
        points=[]
        for i,(x,y) in enumerate(verts,1):
            val=f"{north+y} {east+x} {height}"
            ET.SubElement(surface,"P",id=str(i)).text=val
            points.append(val)
        for face in ("1 2 3","1 3 4"):
            ET.SubElement(surface,"F").text=face
        boundary=ET.SubElement(surface,"Boundary",bndType="outer")
        ET.SubElement(boundary,"PntList3D").text=" ".join(points+[points[0]])
        ET.ElementTree(tree).write(source/raw["design"][{"subgrade":"subgrade","finish":"finished"}[name]])
    y,x=np.mgrid[0:size,0:size]
    region=(x>=10)&(x<118)&(abs(y+.5-64)<16)
    for i,day in enumerate(dates):
        z=np.full(x.shape,9.)
        z[region]=np.where(x[region]<64,[8.,9.,10.5][i],[12.,10.75,10.5][i])
        header=laspy.LasHeader(point_format=7,version="1.4")
        header.offsets=[east,north,0]
        las=laspy.LasData(header)
        las.x=(east+x+.5).ravel()
        las.y=(north+y+.5).ravel()
        las.z=z.ravel()
        las.red=np.where(region,125,35).ravel().astype("uint16")*257
        las.green=np.where(region,125,95).ravel().astype("uint16")*257
        las.blue=las.red
        las.write(source/(day+".las"))
    gpd.GeoDataFrame([dict(branch_id="demo",geometry=LineString([(east+10,north+64),(east+118,north+64)]))],
                     crs=raw["crs"]).to_file(root/"axes.gpkg",layer="axes")
    path=config/"raven.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,help="new directory for invented inputs, cache and example bundle")
    print(analyze(make_inputs(parser.parse_args().directory)))
