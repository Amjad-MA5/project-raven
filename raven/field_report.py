"""Printable interval quantities with an offline map of the measured earthworks."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import calculate_default_transform, reproject


def ortho_overview(path, crs):
    """Read a bounded overview once. Reproject only its small display array if necessary."""
    with rasterio.Env(GDAL_PAM_ENABLED="NO"), rasterio.open(path) as src:
        scale = min(1., 1200 / max(src.height, src.width))
        height, width = max(1, round(src.height * scale)), max(1, round(src.width * scale))
        rgb = src.read((1, 2, 3), out_shape=(3, height, width), resampling=Resampling.bilinear,
                       masked=True).astype(np.float32)
        gray = (.299 * rgb[0] + .587 * rgb[1] + .114 * rgb[2]).filled(np.nan)
        bounds = src.bounds
        if src.crs != crs:
            target, w, h = calculate_default_transform(src.crs, crs, width, height, *bounds)
            dst = np.full((h, w), np.nan, np.float32)
            reproject(gray, dst, src_transform=from_bounds(*bounds, width, height), src_crs=src.crs,
                      dst_transform=target, dst_crs=crs, src_nodata=np.nan, dst_nodata=np.nan,
                      resampling=Resampling.bilinear)
            gray = dst
            bounds = rasterio.transform.array_bounds(h, w, target)
    left, bottom, right, top = bounds
    return gray, np.array([left, right, bottom, top]) / 1000


def write_field_report(report, out, cfg):
    ortho = next(((f["date"], cfg.raw_dir / f["orthophoto"]) for f in reversed(cfg["flights"])
                  if f.get("orthophoto") and (cfg.raw_dir / f["orthophoto"]).is_file()), None)
    background = ortho_overview(ortho[1], report["grid"]["crs"]) if ortho else None
    with PdfPages(out / "site_report.pdf") as pdf:
        for interval, iv in report["intervals"].items():
            suffix = interval.replace("->", "_") + ".tif"
            def read_map(stem):
                with rasterio.open(out / "rasters" / (stem + "_" + suffix)) as src:
                    factor = min(1., 1050 / max(src.width, src.height))
                    shape = (max(1, round(src.height*factor)), max(1, round(src.width*factor)))
                    a = src.read(1, out_shape=shape, masked=True, resampling=Resampling.average)
                    return a, src.bounds

            earth, bounds = read_map("change_earthworks")
            upper_cut, _ = read_map("change_excavation_above_subgrade")
            withheld, _ = read_map("cut_pending_review")
            # Signed earthworks already include the below-subgrade portion of gross cut.
            net = earth - upper_cut + withheld
            active = np.ma.masked_inside(net, -.05, .05)
            h, w = earth.shape
            left, bottom, right, top = bounds
            ext = np.array([left, right, bottom, top]) / 1000
            fig = plt.figure(figsize=(11.69, 8.27), facecolor="white")
            fig.text(.065,.93,report["project"],fontsize=21,weight="bold",color="#18394a")
            fig.text(.065,.885,interval.replace("->","  →  "),fontsize=13,color="#436573")
            ax = fig.add_axes((.065,.22,.42,.59), facecolor="#f2f4f2")
            if background is not None:
                gray, photo_extent = background
                ax.imshow(gray, extent=photo_extent, cmap="gray", alpha=.57, interpolation="nearest")
            im = ax.imshow(active, extent=ext, cmap="RdBu_r", norm=TwoSlopeNorm(0., -3., 3.),
                           interpolation="nearest")
            rr, cc = np.nonzero(~np.ma.getmaskarray(earth))
            if rr.size:
                dx, dy = (right-left)/w, (top-bottom)/h
                pad = 70
                ax.set_xlim((left+cc.min()*dx-pad)/1000, (left+(cc.max()+1)*dx+pad)/1000)
                ax.set_ylim((top-(rr.max()+1)*dy-pad)/1000, (top-rr.min()*dy+pad)/1000)
            ax.ticklabel_format(style="plain", useOffset=False)
            ax.tick_params(labelsize=8)
            ax.set_xlabel("Easting (km)",fontsize=9)
            ax.set_ylabel("Northing (km)",fontsize=9)
            ax.set_title("Earthworks in the design area",loc="left",fontsize=12)
            cax = fig.add_axes((.11,.14,.32,.017))
            fig.colorbar(im, cax=cax, orientation="horizontal", extend="both").set_label(
                "Excavation (−) / fill (+), metres", fontsize=9)
            caption = f"Background survey  {ortho[0]}   ·   " if ortho else ""
            fig.text(.065,.065,caption + report["grid"]["crs"] + "   ·   Changes under 5 cm hidden on map",fontsize=8)

            x, y = .54,.805
            items = iv["items"]
            fig.text(x,y,"Measured work",fontsize=14,weight="bold",color="#18394a")
            y -= .045
            fig.text(x,y,"Item",fontsize=9,color="#526970")
            fig.text(.865,y,"Quantity",ha="right",fontsize=9,color="#526970")
            fig.text(.952,y,"Vertical ±",ha="right",fontsize=9,color="#526970")
            y -= .033
            names = {"Earthworks fill (below design subgrade)": "Earthworks fill",
                     "Earthworks cut – total": "Excavation", "Topsoil / shoulder material placed (sides)": "Topsoil / shoulder",
                     "Road area finished to design surface": "Newly finished road"}
            for it in items:
                if not it["billable"] or (it["item"] not in names and not it["item"].endswith((" placed"," placed (mass)"))):
                    continue
                unit = {"m2":"m²","m3":"m³"}.get(it["unit"],it["unit"])
                fig.text(x,y,names.get(it["item"],it["item"]),fontsize=10)
                fig.text(.865,y,f"{it['value']:,} {unit}",ha="right",fontsize=10)
                error = it["uncertainty"]
                fig.text(.952,y,f"{error:,}" if error is not None else "—",ha="right",fontsize=10)
                y -= .034
            y -= .028
            fig.text(x,y,"Finish tolerance",fontsize=12,weight="bold",color="#18394a")
            y -= .038
            for s in iv["finished_sensitivity"]:
                fig.text(x,y,f"{100*s['shortfall_m']:g} cm below design",fontsize=10)
                fig.text(.95,y,f"{s['newly_finished_m2']:,.0f} m²",ha="right",fontsize=10)
                y -= .032
            y -= .022
            fig.text(x,y,"Held for site review",fontsize=12,weight="bold",color="#18394a")
            for name, label in [("Lowering beneath disappeared tall objects","Cut under removed objects"),
                                ("Material placed ABOVE design surface","Added above design"),
                                ("Change OUTSIDE design area – fill","Outside-design fill")]:
                it = next(line for line in items if line["item"] == name)
                y -= .034
                fig.text(x,y,label,fontsize=10)
                fig.text(.95,y,f"{it['value']:,} m³",ha="right",fontsize=10)
            top_layer = cfg["layers"]["stack"][0]
            basis = top_layer["name"].replace("_", " ").capitalize()
            if isinstance(top_layer["thickness"], (int, float)):
                basis += f" model  {100*top_layer['thickness']:g} cm"
            if top_layer.get("density_t_m3"):
                basis += f"  ·  {top_layer['density_t_m3']:g} t/m³"
            fig.text(x,.096,basis + "\nVertical ± covers measurement only. Confirm the layer build-up, scope\n"
                     "and contract units before billing. The workbook links each item to evidence.",
                     fontsize=8.5,linespacing=1.5,color="#425961")
            pdf.savefig(fig)
            plt.close(fig)
