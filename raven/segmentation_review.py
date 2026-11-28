"""Score a frozen mask on held-out polygons and locate drainage proposals against visual reference points."""
import numpy as np
import geopandas as gpd
import pandas as pd
import rasterio
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from shapely.geometry import Point, box


def fraction(n, d):
    return float(n / d) if d else None


def scores(tp, fp, fn):
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), precision=fraction(tp, tp+fp),
                recall=fraction(tp, tp+fn), iou=fraction(tp, tp+fp+fn))


def evaluate(src, out, test, groups, section_window, truth):
    rows = []
    with rasterio.open(out / "pavement.tif") as prediction, PdfPages(out / "review.pdf") as pdf:
        for section in test.itertuples():
            win = section_window(src, section.geometry)
            labels = truth(section.section, groups, src, win)
            p = prediction.read(1, window=win)
            valid = (p != 255) & (labels != 255)
            tp = valid & (p == 1) & (labels == 1)
            fp = valid & (p == 1) & (labels == 0)
            fn = valid & (p == 0) & (labels == 1)
            row = scores(tp.sum(), fp.sum(), fn.sum())
            rows.append(dict(section=section.section, evaluated_cells=int(valid.sum()),
                             excluded_cells=int((~valid).sum()), **row))
            fig = Figure(figsize=(10,4))
            fig.suptitle(f"Section {section.section} · visible pavement")
            a, b, c = fig.subplots(1, 3)
            photo = src.read((1,2,3),window=win).transpose(1,2,0)
            for ax in (a,b,c):
                ax.imshow(photo)
                ax.axis("off")
            a.set_title("Orthophoto")
            b.set_title("Visual reference")
            c.set_title("Prediction errors")
            reference = np.zeros((*valid.shape,4), dtype=np.uint8)
            reference[labels == 1] = (36,196,158,150)
            reference[~valid] = (135,113,173,190)
            b.imshow(reference)
            diff = np.zeros_like(reference)
            diff[fp] = (240,98,60,230)
            diff[fn] = (68,182,243,230)
            diff[~valid] = (135,113,173,190)
            c.imshow(diff)
            fig.text(.5,.08,"Green = traced pavement     Orange = extra     Blue = missed     Purple = excluded",
                     ha="center")
            pdf.savefig(fig)
    total = scores(*(sum(row[k] for row in rows) for k in ("tp","fp","fn")))
    area = abs(src.transform.a * src.transform.e)
    total.update(evaluated_m2=area*sum(r["evaluated_cells"] for r in rows),
                 missed_m2=area*total["fn"], extra_m2=area*total["fp"])
    return dict(sections=rows, pooled=total)


def match(pred, reference, tolerance=.75):
    """Maximise one-to-one matches within the radius, then minimise their distance."""
    count = 0
    if len(pred) and len(reference):
        distances = cdist(pred, reference)
        cost = np.where(distances <= tolerance, distances, (min(distances.shape)+1)*tolerance)
        i, j = linear_sum_assignment(cost)
        count = int((distances[i,j] <= tolerance).sum())
    return count, len(pred)-count, len(reference)-count


def object_review(csv_path, sections, reference, out, date):
    candidates = pd.read_csv(csv_path).copy()
    crs = sections.crs
    candidates["candidate_id"] = np.arange(len(candidates))
    candidates["survey_date"] = date
    candidates["installation_interval"] = "unknown"
    candidates["geometry"] = [box(r.E-r.w_m/2, r.N-r.h_m/2, r.E+r.w_m/2, r.N+r.h_m/2)
                              for r in candidates.itertuples()]
    candidates = gpd.GeoDataFrame(candidates, crs=crs)
    candidates.to_file(out / "objects.gpkg", layer="candidate_boxes", driver="GPKG")
    reference.to_file(out / "objects.gpkg", layer="visual_reference", driver="GPKG")
    points = gpd.GeoSeries([Point(x,y) for x,y in zip(candidates.E,candidates.N)], crs=crs)
    results = {}
    for split in ("test", "object_challenge"):
        rows = []
        for s in sections[sections.split == split].itertuples():
            pred = candidates.loc[points.covered_by(s.geometry), ["E","N"]].to_numpy()
            ref = reference[reference.section == s.section].geometry
            centres = np.column_stack((ref.x, ref.y))
            tp, fp, fn = match(pred, centres)
            rows.append(dict(section=s.section, tp=tp, fp=fp, fn=fn))
        tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp","fp","fn"))
        results[split] = dict(sections=rows, tp=tp, fp=fp, fn=fn, precision=fraction(tp,tp+fp),
                              recall=fraction(tp,tp+fn))
    visible = candidates[candidates.visual_label.isin(("gully_at_curb", "drain_inlet_grate",
                                                       "manhole_riser_under_construction"))]
    marks = [dict(e=row.E,n=row.N,label=row.visual_label, id=row.candidate_id) for row in visible.itertuples()]
    return dict(match_radius_m=.75, proposals=len(candidates), reviewed_locations=marks, **results)
