"""Render a chosen review revision from frozen measurement and evidence files."""
from collections import defaultdict

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from openpyxl import Workbook
from openpyxl.styles import Font
from PIL import Image
from rasterio.enums import Resampling
from shapely.geometry import shape

from raven.backend_evidence import allowed_labels, save_review_overlay
from raven.backend_spatial import csv_rows, dump, read


def revision_components(meta, *states):
    # The bands of base.npz and component_fractions.tif keep their original order.
    labels = set()
    for state in states:
        for decision in state.values():
            if "label" in decision:
                labels.add(decision["label"])
            labels.update(part["label"] for part in decision.get("parts", []))
    return [*meta["components"], *sorted(labels.difference(meta["components"]))]


def allocate(root,meta,cases,state,component_ids):
    with np.load(root/"base.npz") as base:
        joint=base["joint"]
        totals=base["totals"]
        station_reference=base.get("station_reference")
    extra = len(component_ids) - len(meta["components"])
    if extra:
        joint = np.pad(joint, ((0,0),(0,extra),(0,0),(0,0)))
    regions=[c for c in cases if c["kind"]=="component"]
    pending=component_ids.index("pending")
    with np.load(root/"case_cells.npz") as src:
        data=dict(src)
    half=meta["resolution_m"]/2
    for i,case in enumerate(regions):
        decision=state.get(case["case_id"],{})
        if decision.get("action","defer") in ("defer","geometry_review","segmentation_review"):
            continue
        take=data["case"]==i
        vals=data["values"][take]
        stations=data["station"][take]
        x,y=data["x"][take],data["y"][take]
        if decision["action"]=="split":
            cells=shapely.box(x-half,y-half,x+half,y+half)
            shares=[(part["label"],shapely.area(shapely.intersection(cells,shape(part["geometry"]))) / (4*half**2))
                    for part in decision["parts"]]
        else:
            shares=[(decision["label"],np.ones(len(vals)))]
        if not np.allclose(sum(w for _,w in shares),1,atol=1e-6,rtol=0):
            raise ValueError("Reviewed partition does not cover the measured cells")
        for s in np.unique(stations):
            local=stations==s
            joint[s,pending]-=vals[local].sum(axis=0)
            for label,w in shares:
                joint[s,component_ids.index(label)]+=(vals[local]*w[local,None,None]).sum(axis=0)
    if joint.min() < -1e-7:
        raise ValueError("Negative component allocation")
    joint[np.abs(joint)<1e-9]=0
    def check(actual):
        error=np.abs(actual-totals)
        if np.any(error>np.maximum(1e-8,.001*totals)):
            raise ValueError("Reconciliation exceeds 0.1%")
        return float(error.max())
    if station_reference is not None and not np.allclose(joint.sum(axis=1),station_reference,rtol=.001,atol=1e-8):
        raise ValueError("Individual station quantities no longer reconcile to the original cells")
    checks=dict(tolerance_relative=.001,
                station_max_abs=check(joint.sum(axis=1).sum(axis=0)),
                component_max_abs=check(joint.sum(axis=0).sum(axis=0)),
                comparison="unrounded engine evidence rasters",units="native item unit")
    return joint,totals,checks


def summary(meta,report,totals,joint,objects,lines):
    first=report["flights"][meta["dates"][0]]
    last=report["flights"][meta["dates"][-1]]
    summary=[]
    for j,spec in enumerate(meta["measures"]):
        k=spec["id"]
        rem_key={"fill":"earthworks_to_subgrade_m3", "asphalt":"asphalt_missing_m3",
                 "unbound_base":"unbound_base_missing_m3","asphalt_t":"asphalt_missing_m3"}.get(k)
        target=first["remaining"].get(rem_key)
        rest=last["remaining"].get(rem_key)
        if target is not None:
            target*=spec["scale"]
            rest*=spec["scale"]
        actual=float(totals[:,j].sum())
        pct=None
        basis="Summe der Perioden"
        if k=="finish":
            target=last["road_area_m2"]
            actual=last["state_areas_m2"]["finished"]
            rest=target-actual
            pct=last["road_finished_pct"]
            basis="Endbestand auf Sollhöhe; Rest = nicht als fertig bestätigt"
        if k in ("subgrade","side_grade","side_cover") or k.endswith("_area"):
            names=meta["road_state_names"]
            if k.startswith("side_"):
                selected=["side_topsoil"] if k=="side_cover" else ["side_at_subgrade","side_topsoil"]
            else:
                start=1 if k=="subgrade" else names.index(k.removesuffix("_area")+"_complete")
                selected=names[start:-1]
                target=last["road_area_m2"]
            actual=sum(last["state_areas_m2"].get(v,0) for v in selected)
            if target is not None:
                rest=target-actual
                pct=100*actual/target if target else None
            basis="Endbestand auf oder über Stufe, ohne Überprofil"
        status="Prüfmenge" if k in ("cut_review","above","clearing_review") else "Geometrische Schätzung"
        if k in ("cut_above","cut_below"):
            status="Teilmenge des Abtrags"
        summary.append(dict(item_id=k,position=None,bezeichnung=spec["name"],einheit=spec["unit"],soll=target,
                            periode_1=float(totals[0,j]),periode_2=float(totals[1,j]),ist_kumuliert=actual,
                            fertig_pct=pct,rest=rest,basis=basis,status=status,
                            soll_quelle=("Planfläche" if k in ("finish","subgrade") or k.endswith("_area") else "Ausgangsbedarf aus Startscan und Entwurf"
                                        if target is not None else "Kein bestätigtes Soll"),
                            nachweis="engine/quantities.json"))
    for kind in sorted({o["kind"] for o in objects if o["counted"]}):
        count=sum(o["kind"]==kind and o["counted"] for o in objects)
        summary.append(dict(item_id="asset/"+kind,bezeichnung=kind,einheit="Stueck",ist_kumuliert=count,
                            basis="Visuell bestätigte Stichprobe am Endtermin",status="Stichprobe",
                            nachweis="objects.csv"))
    for kind in sorted({s["kind"] for s in lines}):
        sel=[s for s in lines if s["kind"]==kind]
        summary.append(dict(item_id="length/"+kind,bezeichnung=kind,einheit="m",
                            ist_kumuliert=sum(s["length_m"] for s in sel),basis="Digitalisierte Teilstrecke",
                            status=sel[0]["status"],nachweis="lines.json"))
    return summary


def workbook(path,tables,root):
    book=Workbook()
    book.remove(book.active)
    import os
    for name,rows,headers in tables:
        sh=book.create_sheet(name)
        sh.append(headers)
        for cell in sh[1]:
            cell.font=Font(bold=True,color="174961")
        widths=[len(k)+2 for k in headers]
        for row_index,r in enumerate(rows,2):
            values=[r.get(k) for k in headers]
            sh.append(values)
            for j,(key,value) in enumerate(zip(headers,values),1):
                cell=sh.cell(row_index,j)
                if key in ("crop","nachweis","overlay") and value:
                    dest = root/value
                    if not dest.is_file():
                        dest=path.parent/value
                    if dest.is_file():
                        cell.hyperlink=os.path.relpath(dest,path.parent)
                        cell.style="Hyperlink"
                if isinstance(value,float):
                    cell.number_format='#,##0.00'
                widths[cell.column-1]=max(widths[cell.column-1],min(52,len(str(value))+2))
        for idx,col in enumerate(sh[1]):
            sh.column_dimensions[col.column_letter].width=widths[idx]
        sh.freeze_panes="A2"
        sh.auto_filter.ref=sh.dimensions
    book.save(path)


def report_pdf(path,root,meta,revision,summary_rows,objects,component_rows):
    with PdfPages(path) as pdf:
        def page(title):
            fig=Figure(figsize=(11.7,8.3),layout="constrained")
            fig.suptitle(title+"\n"+meta["project"]+" · "+revision,fontsize=14)
            return fig
        numeric=lambda v: "—" if v is None else f"{v:,.1f}".replace(","," ").replace(".",",")
        for start in range(0,len(summary_rows),15):
            fig=page("Leistungsstands- und Aufmaßbericht")
            ax=fig.subplots();ax.axis("off")
            body=[[r["bezeichnung"],r["einheit"],*[numeric(r.get(k)) for k in
                   ("soll","periode_1","periode_2","ist_kumuliert","rest")]] for r in summary_rows[start:start+15]]
            table=ax.table(cellText=body,colLabels=["Leistung","Einheit","Soll","Periode 1","Periode 2","Ist","Rest"],
                           cellLoc="right",loc="center",colWidths=[.31,.07,.12,.12,.12,.12,.12])
            table.auto_set_font_size(False);table.set_fontsize(8);table.scale(1,1.4)
            ax.text(0,.97,"   →   ".join(meta["dates"]),transform=ax.transAxes)
            ax.text(0,.03,"Mengen ohne Vertragspreise. Bestände, Stichproben und Periodensummen siehe CSV und Excel.",
                    transform=ax.transAxes,fontsize=9)
            pdf.savefig(fig)
        fig=page("Mengen nach Endkomponente · Periode 2")
        ax=fig.subplots();ax.axis("off")
        display=[r for r in component_rows if r["period_id"]=="P2" and r["item_id"] in ("fill","cut","asphalt","finish")]
        body=[[r["component_id"],r["item_id"],numeric(r["amount"]),r["unit"]] for r in display]
        if body:
            ax.table(cellText=body,colLabels=["Komponente","Position","Menge","Einheit"],loc="center").set_fontsize(8)
        pdf.savefig(fig)
        profiles=pd.read_csv(root/"engine/profiles.csv")
        for phase in meta["intervals"]:
            fig=page("Höhenänderung · "+phase["start"]+" → "+phase["end"])
            ax=fig.subplots()
            arrays=[]
            for stem in ("change_earthworks","cut_billable_depth"):
                file=root/"engine/rasters"/f"{stem}_{phase['start']}_{phase['end']}.tif"
                if not file.is_file():
                    continue
                with rasterio.open(file) as src:
                    scale=min(1,1000/max(src.shape))
                    arr=src.read(1,out_shape=tuple(max(1,round(d*scale)) for d in src.shape),
                                 masked=True,resampling=Resampling.average)
                    arrays.append(np.maximum(arr.filled(0),0))
                    b=src.bounds
            if len(arrays)==2:
                change=arrays[0]-arrays[1]
                im=ax.imshow(np.ma.masked_where(abs(change)<.05,change),extent=[b.left,b.right,b.bottom,b.top],
                             cmap="RdBu",vmin=-2,vmax=2)
                fig.colorbar(im,ax=ax,label="Abtrag (rot) / Auftrag (blau) · m")
                for name,g in profiles.groupby("profile"):
                    ax.plot(g.e,g.n,label=name)
                if len(profiles):
                    ax.legend()
                ax.set(xlabel="Easting (m)",ylabel="Northing (m)")
                pdf.savefig(fig)
        for name,g in profiles.groupby("profile",sort=False):
            fig=page("Querprofil · "+name)
            ax=fig.subplots()
            for day in meta["dates"]:
                line,=ax.plot(g.offset_m,g[day],label=day)
                fill=g[day+"_interpolated"]==True
                ax.scatter(g.offset_m[fill],g[day][fill],s=9,color=line.get_color(),marker="x")
            for k in ("EP","OKD"):
                ax.plot(g.offset_m,g[k],"--",label=k)
            ax.legend();ax.set(xlabel="Abstand vom Profilzentrum (m)",ylabel="Höhe (m)")
            ax.set_title("Kreuze = interpoliert · Lücken = keine Daten")
            pdf.savefig(fig)
        gallery=[o for o in objects if o["crop"] and o["counted"]][:12]
        if gallery:
            fig=page("Prüfnachweis · sichtbare Objekte")
            for ax in fig.subplots(3,4).flat:
                ax.axis("off")
            for ax,o in zip(fig.axes,gallery):
                with Image.open(root/o["crop"]) as im:
                    ax.imshow(im)
                ax.set_title(o["object_id"]+" · "+o["kind"].split("_")[0],fontsize=9)
            pdf.savefig(fig)


def render(root,folder,meta,state,revision=None):
    cases=read(root/"cases.json")
    objects=read(root/"objects.json")
    lines=read(root/"lines.json")
    report=read(root/"engine/quantities.json")
    component_ids = revision_components(meta, state)
    joint,totals,checks=allocate(root,meta,cases,state,component_ids)
    rev=revision or folder.name
    folders=lambda p:str(p.relative_to(root))
    object_index={o["object_id"]:o for o in objects}
    regions=[]
    for c in cases:
        decision=state.get(c["case_id"],{})
        c["allowed"] = allowed_labels(c)
        c["decision"]=decision
        c["status"]={"defer":"pending","geometry_review":"geometry_review",
                     "segmentation_review":"pending"}.get(decision.get("action","defer"),"reviewed")
        observed = decision.get("observations", {}).get(c["component_survey"])
        reviewed_label = decision.get("label") or observed
        if decision.get("action") == "segmentation_review":
            reviewed_label = "segmentation_review"
        save_review_overlay(c, root, folder)
        parts=decision.get("parts",[dict(label=reviewed_label or c["status"],geometry=c["geometry"])])
        for part in parts:
            regions.append(dict(case_id=c["case_id"],kind=c["kind"],component=part["label"],
                                status=c["status"],survey=c["component_survey"],review_note=decision.get("reason",""),
                                geometry=shape(part["geometry"])))
        if c["kind"]=="object":
            obj=object_index[c["object_id"]]
            obj["observations"]=decision.get("observations",{})
            latest=obj["observations"].get(meta["dates"][-1])
            if latest:
                obj["kind"]=latest
                obj["visibility"] = {"patchwork":"rejected","absent":"absent","unknown":"unknown"}.get(latest,"reviewed")
    for o in objects:
        o["counted"]=o["kind"] in ("gully_at_curb","drain_inlet_grate","manhole_riser_under_construction",
                                   "gully","inlet","manhole","roadside_post") and o["visibility"] not in ("rejected","absent","unknown")
    summary_rows=summary(meta,report,totals,joint,objects,lines)
    for row in summary_rows:
        if row["nachweis"]=="objects.csv":
            row["nachweis"]=folders(folder/"objects.csv")
    station_assets=defaultdict(int)
    for obj in objects:
        if obj["counted"]:
            station_assets[(obj["station_id"],obj["kind"],obj["survey"])]+=1
    asset_rows=[dict(station_id=s,kind=k,survey=date,count=count,coverage="reviewed_locations_only")
                for (s,k,date),count in sorted(station_assets.items())]
    asset_fields=["station_id","kind","survey","count","coverage"]
    csv_rows(folder/"station_assets.csv",asset_rows,asset_fields)
    measurement_index=[]
    for phase in meta["intervals"]:
        for spec in meta["measures"]:
            raster=f"engine/rasters/{spec['stem']}_{phase['start']}_{phase['end']}.tif"
            if not (root/raster).is_file():
                raise ValueError(f"Missing measurement raster {raster}")
            key=phase["id"]+"/"+spec["id"]
            measurement_index.append(dict(line_id=key,period_id=phase["id"],item_id=spec["id"],
                unit=spec["unit"],raster=raster,scale=spec["scale"],cell_area_m2=meta["resolution_m"]**2,
                review_cases=[c["case_id"] for c in cases if key in c["amounts"]]))
    dump(folder/"measurement_index.json",measurement_index)
    dated=[dict(date=d,state=key,area_m2=value) for d,f in report["flights"].items()
           for key,value in f["state_areas_m2"].items()]
    csv_rows(folder/"dated_states.csv",dated)
    sh=list(summary_rows[0])
    csv_rows(folder/"lv.csv",summary_rows,sh)
    allocations=[];components=[];stations=[]
    for p,period in enumerate(meta["intervals"]):
        for j,s in enumerate(meta["measures"]):
            common=dict(period_id=period["id"],item_id=s["id"],unit=s["unit"])
            mat=joint[:,:,p,j]
            for i,k in zip(*np.nonzero(mat)):
                allocations.append(dict(**common,station_id=meta["stations"][i],component_id=component_ids[k],
                                        amount=float(mat[i,k])))
            for k,value in enumerate(mat.sum(axis=0)):
                components.append(dict(**common,component_id=component_ids[k],amount=float(value)))
            for i,value in enumerate(mat.sum(axis=1)):
                stations.append(dict(**common,station_id=meta["stations"][i],amount=float(value)))
    ah=["period_id","item_id","unit","station_id","component_id","amount"]
    csv_rows(folder/"allocations.csv",allocations,ah)
    csv_rows(folder/"components.csv",components)
    csv_rows(folder/"stations.csv",stations)
    dump(folder/"cases.json",cases)
    dump(folder/"objects.json",objects)
    obj_fields=["object_id","survey","kind","e","n","score","station_id","visibility","coverage","counted",
                "installation_interval","crop"]
    obj_rows=[{k:o.get(k) for k in obj_fields} for o in objects]
    csv_rows(folder/"objects.csv",obj_rows,obj_fields)
    check_path=folder/"checks.json"
    dump(check_path,checks)
    gpkg=folder/"review.gpkg"
    if regions:
        gpd.GeoDataFrame(regions,crs=meta["crs"]).to_file(gpkg,layer="review_regions")
    if objects:
        frame=pd.DataFrame(obj_rows)
        gpd.GeoDataFrame(frame,geometry=gpd.points_from_xy(frame.e,frame.n),crs=meta["crs"]).to_file(gpkg,layer="objects")
    for name,rows,fields in (("allocations",allocations,ah),("stations",stations,list(stations[0])),
                             ("components",components,list(components[0])),("lv",summary_rows,sh)):
        pyogrio.write_dataframe(pd.DataFrame(rows,columns=fields),gpkg,layer=name,driver="GPKG")
    review_rows=[dict(case_id=c["case_id"],kind=c["kind"],status=c["status"],reason=c["reason"],
                      question=c["question"],survey=c["component_survey"],review_action=c["decision"].get("action"),
                      review_label=c["decision"].get("label") or c["decision"].get("observations",{}).get(c["component_survey"]),
                      review_note=c["decision"].get("reason"),overlay=c.get("review_overlay",c["overlay"])) for c in cases]
    workbook(folder/"aufmass.xlsx",[("LV-Übersicht",summary_rows,sh),("Stationen",stations,list(stations[0])),
             ("Komponenten",components,list(components[0])),("Aufteilung",allocations,ah),
             ("Stationsobjekte",asset_rows,asset_fields),("Zustandsflächen",dated,list(dated[0])),
             ("Prüffälle",review_rows,["case_id","kind","status","reason","question","survey","review_action",
                                     "review_label","review_note","overlay"]),
             ("Objekte",obj_rows,obj_fields),("Linienproben",lines,["id","kind","coverage_id","length_m","status"])],root)
    report_pdf(folder/"aufmass.pdf",root,meta,rev,summary_rows,objects,components)
    artifacts={p.stem if p.suffix!=".csv" else p.stem+"_csv":folders(p) for p in folder.iterdir()
               if p.name in ("lv.csv","allocations.csv","components.csv","stations.csv","objects.csv",
                             "station_assets.csv","dated_states.csv","measurement_index.json",
                             "cases.json","objects.json","checks.json","review.gpkg")}
    artifacts.update(workbook=folders(folder/"aufmass.xlsx"),pdf=folders(folder/"aufmass.pdf"),
                     engine="engine/quantities.json",endpoint="engine/endpoint.json",profiles="engine/profiles.csv",
                     spatial="spatial.gpkg",station_cells="station_cells.tif",initial_fractions="component_fractions.tif",
                     axis_progress="axis_progress.csv",line_samples="lines.json",analysis="analysis.json",
                     revision_record=f"revisions/{rev}/revision.json")
    if meta.get("segmentation_path"):
        artifacts["segmentation"]=meta["segmentation_path"]+"/segmentation.json"
    return artifacts
