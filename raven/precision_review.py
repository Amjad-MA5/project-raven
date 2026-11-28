"""Paired orthophoto and classification windows for local survey review."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import numpy as np
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT


def review_windows(road, classes, colours, block_size):
    """Rank 20 m windows by visible split disagreements and spread them over distinct blocks."""
    width = road.grid.cells(20.)
    ncols = (road.grid.width + width-1)//width
    tiles = (road.row//width)*ncols + road.col//width
    count = np.bincount(tiles[(classes==4) & np.all(np.isfinite(colours),axis=1)])
    chosen, used = [], set()
    for t in np.argsort(-count,kind="stable"):
        if count[t]==0 or len(chosen)==3:
            break
        r,c = divmod(int(t),ncols)
        r,c = r*width,c*width
        block = (r//block_size,c//block_size)
        if block in used:
            continue
        used.add(block)
        use = tiles==t
        view = np.full((width,width),255,np.uint8)
        view[road.row[use]-r,road.col[use]-c] = classes[use]
        chosen.append((r,c,view))
    return chosen


def write_review(out: Path, date, road, classes, colours, path, settings):
    windows = review_windows(road,classes,colours,road.grid.cells(settings["holdout_block_m"]))
    if not windows:
        return None
    filename = f"ortho_review_{date}.pdf"
    palette = ["#37a66f","#3669bc","#c75628","#ffd04b","#9d9d9d"]
    labels = ["Within band","Below","Above","Split disagreement","Insufficient support"]
    cmap = ListedColormap(palette)
    norm = BoundaryNorm(np.arange(.5,6.),cmap.N)
    tol = settings["inspection_band_m"]*100
    with rasterio.Env(GDAL_PAM_ENABLED="NO"), rasterio.open(path) as src, PdfPages(out/filename) as pdf:
        for r,c,view in windows:
            g=road.grid
            left,top = g.xmin+c*g.res,g.ymax-r*g.res
            width=view.shape[0]*g.res
            bounds = left,top-width,left+width,top
            # Warp only this crop. Read at near-native image scale for manual review.
            with WarpedVRT(src,crs=g.crs,width=800,height=800,transform=from_bounds(*bounds,800,800),
                           resampling=Resampling.bilinear) as image:
                bands=[image.colorinterp.index(channel)+1 for channel in
                       (ColorInterp.red,ColorInterp.green,ColorInterp.blue)]
                photo = image.read(bands).transpose(1,2,0)
            fig,axes=plt.subplots(1,2,figsize=(11.7,7.2))
            fig.subplots_adjust(left=.055,right=.96,bottom=.20,top=.81,wspace=.08)
            fig.text(.055,.91,f"Road height review   ·   {date}",fontsize=20,weight="bold",color="#203e4b")
            fig.text(.055,.86,f"Southwest corner {left:,.1f} E, {top-width:,.1f} N    ·    {g.crs}    ·    {width:g} m window",fontsize=11)
            for ax in axes:
                ax.imshow(photo,extent=(0,width,0,width))
                ax.set_xlabel("Metres east")
                ax.set_yticks([])
            axes[0].set_title("Survey orthophoto",loc="left")
            axes[1].set_title(f"Point-cloud height vs design   ±{tol:g} cm",loc="left")
            axes[1].imshow(np.ma.masked_equal(view,255),cmap=cmap,norm=norm,alpha=.70,
                           extent=(0,width,0,width),interpolation="nearest")
            fig.legend(handles=[Patch(facecolor=x,label=y) for x,y in zip(palette,labels)],ncol=5,
                       loc="lower center",bbox_to_anchor=(.5,.09),frameon=False,fontsize=10)
            area=float(np.sum(view==4)*g.cell_area)
            fig.text(.055,.05,f"Selected for point-split disagreement ({area:,.1f} m²). Image boundaries may also reflect shadows or paint.",fontsize=10)
            pdf.savefig(fig)
            plt.close(fig)
    return filename
