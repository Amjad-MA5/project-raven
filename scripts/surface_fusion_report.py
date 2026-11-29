"""Offline HTML report of the surface bake-off and the height fusion (private: writes under ignored outputs/).

    .pixi/envs/detect/bin/python -m scripts.surface_fusion_report [--run outputs/surface_fusion/latest_2026-11-05]
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from scipy import ndimage
from shapely.geometry import shape

from raven.config import load_config
from raven.surface_fusion import CODE, FUSED, PALETTE, orthophoto, read_rgb

PX = 760  # crop width in pixels


def b64(img: np.ndarray | Image.Image, fmt="JPEG", q=82) -> str:
    im = img if isinstance(img, Image.Image) else Image.fromarray(img)
    buf = io.BytesIO(); im.convert("RGB").save(buf, fmt, quality=q)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def window(path, bounds, shape, fill):
    """Raster values over bounds, nearest-resampled to shape."""
    with rasterio.open(path) as s:
        w = from_bounds(*bounds, transform=s.transform)
        return s.read(1, window=w, out_shape=shape, boundless=True, fill_value=fill,
                      resampling=rasterio.enums.Resampling.nearest)


def colour_states(codes):
    rgb = np.zeros(codes.shape + (3,), np.uint8); a = np.zeros(codes.shape, bool)
    for c, col in PALETTE.items():
        m = codes == c; rgb[m] = col; a |= m
    return rgb, a


def blend(base, over, mask, alpha=0.55):
    out = base.astype(float)
    out[mask] = (1 - alpha) * out[mask] + alpha * over[mask]
    return out.astype(np.uint8)


def outline(mask, width=2):
    return mask & ~ndimage.binary_erosion(mask, iterations=width)


def crop_bounds(cx, cy, size):
    return (cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2)


def fused_panel(cfg, run, b):
    gsd = (b[2] - b[0]) / PX
    rgb, _ = read_rgb(orthophoto(cfg, "2026-11-05"), b, gsd)
    codes = window(run / "fused_state_0p5m.tif", b, rgb.shape[:2], 0)
    col, m = colour_states(codes)
    return rgb, blend(rgb, col, m)


def section_panel(cfg, run, sec, pav, ign, old):
    x0, y0, x1, y1 = sec.geometry.bounds
    b = (x0 - 3, y0 - 3, x1 + 3, y1 + 3)
    gsd = (b[2] - b[0]) / PX
    rgb, _ = read_rgb(orthophoto(cfg, "2026-11-05"), b, gsd)
    sh = rgb.shape[:2]; tr = rasterio.transform.from_origin(b[0], b[3], gsd, gsd)
    g = pav[pav.section == sec.section].geometry
    truth = rasterize(g, out_shape=sh, transform=tr).astype(bool) if len(g) else np.zeros(sh, bool)
    g = ign[ign.section == sec.section].geometry
    ignore = rasterize(g, out_shape=sh, transform=tr).astype(bool) if len(g) else np.zeros(sh, bool)
    inside = rasterize([sec.geometry], out_shape=sh, transform=tr).astype(bool)
    panels = []
    for path in (run / "pavement_25cm.tif", old):
        p = window(path, b, sh, 255)
        pred, ok = p == 1, (p != 255) & inside & ~ignore
        over = np.zeros(sh + (3,), np.uint8); m = np.zeros(sh, bool)
        for sel, c in ((pred & truth & ok, (40, 200, 60)), (pred & ~truth & ok, (230, 30, 30)), (~pred & truth & ok, (30, 90, 255))):
            over[sel] = c; m |= sel
        im = blend(rgb, over, m, 0.5)
        im[outline(inside, 2)] = (255, 255, 0)
        im[(p == 255) & inside] = (im[(p == 255) & inside] * 0.35).astype(np.uint8)   # outside corridor
        panels.append(im)
    return rgb, panels


def pick_windows(run, size_m=80):
    """Centres of the 80 m windows with the highest share of a few illustrative states."""
    with rasterio.open(run / "fused_state_0p5m.tif") as s:
        f = s.read(1); tr = s.transform
    k = int(size_m / 0.5)
    picks = []
    for title, names in (("Finished road: paved and at OKD", ["asphalt_finished"]),
                         ("Asphalt below OKD (partial package?)", ["asphalt_partial_package"]),
                         ("Base and subgrade in progress", ["base_complete", "base_in_progress", "subgrade_reached", "earthworks_below_subgrade"]),
                         ("Paved outside the road design", ["review_paved_outside_road"])):
        m = np.isin(f, [CODE[n] for n in names]).astype(np.float32)
        d = ndimage.uniform_filter(m, k, mode="constant")
        r, c = np.unravel_index(np.argmax(d), d.shape)
        x, y = rasterio.transform.xy(tr, r, c)
        picks.append((title, x, y, float(d[r, c])))
    return picks


def table(rows, head):
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"


ROAD_COL = {1: (30, 110, 255), 5: (0, 200, 120), 2: (150, 70, 200), 3: (230, 230, 230), 6: (70, 70, 70), 4: (255, 140, 0)}


def road_panel(cfg, raster, date, b, px=PX):
    """Orthophoto of ``date`` with the road-area classes (raven/road_area.py) of one interval."""
    gsd = (b[2] - b[0]) / px
    rgb, _ = read_rgb(orthophoto(cfg, date), b, gsd)
    cls = window(raster, b, rgb.shape[:2], 255)
    over = np.zeros(rgb.shape, np.uint8); m = np.zeros(cls.shape, bool)
    for c, col in ROAD_COL.items():
        over[cls == c] = col; m |= cls == c
    im = blend(rgb, over, m, 0.5)
    im[outline(cls != 255, 1)] = (255, 255, 0)            # road (OKD) footprint edge
    return rgb, im


def item_rows(items, keys):
    out = []
    for i in items:
        if any(k in i["item"] for k in keys):
            rng = "" if not i["range"] else f"{i['range'][0]:,} – {i['range'][1]:,}"
            unc = "" if i["uncertainty"] is None else f"± {i['uncertainty']:,}"
            out.append([html.escape(i["item"]), i["unit"], f"{i['value']:,}", unc, rng, ", ".join(i["assumptions"])])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("outputs/surface_fusion/latest_2026-11-05"))
    ap.add_argument("--bakeoff", type=Path, default=Path("outputs/segfly/bakeoff"))
    ap.add_argument("--out", type=Path, default=Path("outputs/surface_fusion/report.html"))
    a = ap.parse_args()
    cfg = load_config(); run = a.run.resolve()
    rep = json.loads((run / "fused.json").read_text())
    bake = json.loads((a.bakeoff / "results.json").read_text())["results"]

    # --- bake-off table
    best = max(bake, key=lambda r: (r["sections_nov"]["pooled"]["iou"], r["2026-11-05"]["patch"]["macro_F1"]))
    rows = []
    for r in bake:
        n, j, s = r["2026-11-05"]["patch"], r["2026-01-15"]["patch"], r["sections_nov"]["pooled"]
        tag = " ★" if r is best else ""
        rows.append([f"<b>{r['model']}{tag}</b>", f"{r['gsd_cm']:g} cm", f"{s['iou']:.3f}", f"{s['extra_m2']:.0f} / {s['missed_m2']:.0f}",
                     f"{n['macro_F1']:.3f}", f"{n['asphalt_err_pct']:+.1f} %", f"{j['acc']:.2f}", f"{j['asphalt_m2_pred']:.0f} m²"])
    rows.append(["<i>current RGB/texture model</i>", "25 cm", "0.740", "332 / 110", "–", "–", "–", "–"])
    rows.append(["<i>experiment B / C (site-trained)</i>", "5 cm", "–", "–", "0.446", "−19.7 / −15.2 %", "0.99 / 0.98", "9 / 0 m²"])
    bake_tbl = table(rows, ["Model", "Pixel", "Nov sections IoU", "Extra / missed m²", "Nov patch macro F1",
                            "Nov asphalt area err", "Jan pixel acc", "Jan phantom asphalt"])
    pc = best["2026-11-05"]["patch"]["per_class_F1"]
    perclass = table([[m, "–" if v is None else f"{v:.2f}"] for m, v in zip(["asphalt", "gravel", "bare soil", "vegetation", "other"], pc)],
                     ["Material", f"F1 ({best['model']} {best['gsd_cm']:g} cm, Nov)"])

    # --- section panels
    rv = Path("data/labels/pavement/review.gpkg")
    secs = gpd.read_file(rv, layer="sections"); pav = gpd.read_file(rv, layer="pavement"); ign = gpd.read_file(rv, layer="ignore")
    old = Path("outputs/segmentation/latest/pavement.tif")
    sec_html = []
    iou = {s["section"]: s["iou"] for s in best["sections_nov"]["sections"]}
    for s in secs[secs.split == "test"].itertuples():
        rgb, (new_p, old_p) = section_panel(cfg, run, s, pav, ign, old)
        sec_html.append(f"<figure class='row3'><figcaption>Section {s.section} · SegFly IoU {iou.get(s.section) or 'no pavement'}</figcaption>"
                        f"<div><img src='{b64(rgb)}'><span>orthophoto</span></div>"
                        f"<div><img src='{b64(new_p)}'><span>new: SegFly in corridor</span></div>"
                        f"<div><img src='{b64(old_p)}'><span>current model</span></div></figure>")

    # --- showcase and review windows
    show = []
    for title, x, y, share in pick_windows(run):
        rgb, over = fused_panel(cfg, run, crop_bounds(x, y, 80))
        show.append(f"<figure class='row2'><figcaption>{html.escape(title)} · {share*100:.0f} % of this 80 m window · "
                    f"E {x:.0f} N {y:.0f}</figcaption><div><img src='{b64(rgb)}'><span>orthophoto</span></div>"
                    f"<div><img src='{b64(over)}'><span>fused state</span></div></figure>")
    zones = json.loads((run / "review_zones.geojson").read_text())["features"][:6]
    for f in zones:
        p = f["properties"]; g = shape(f["geometry"])
        x0, y0, x1, y1 = g.bounds; size = min(max(x1 - x0, y1 - y0) + 20, 140)
        rgb, over = fused_panel(cfg, run, crop_bounds(p["centroid_E"], p["centroid_N"], size))
        top = sorted(p["states"].items(), key=lambda kv: -kv[1])[:2]
        desc = ", ".join(f"{k.replace('review_', '').replace('_', ' ')} {v:.0f} m²" for k, v in top)
        show.append(f"<figure class='row2'><figcaption>Review zone {p['id']} · {p['area_m2']:.0f} m² · {html.escape(desc)} · "
                    f"{size:.0f} m window</figcaption><div><img src='{b64(rgb)}'><span>orthophoto</span></div>"
                    f"<div><img src='{b64(over)}'><span>fused state</span></div></figure>")

    # --- road area (V7) and volumes (V6, M8) from the latest engine run
    q = json.loads(Path("outputs/latest/quantities.json").read_text())
    road_html, vol_html = [], []
    for key, iv in q["intervals"].items():
        A, B = key.split("->")
        rows = item_rows(iv["items"], ("Road area finished", "newly paved", "of which finished", "marked with white",
                                        "of which below design", "built before", "Existing marked road", "outside the asphalt layer"))
        road_html.append(f"<h3>{A} → {B}</h3>" + table(rows, ["Item", "Unit", "Value", "±", "Range", "Assumptions"]))
        rows = item_rows(iv["items"], ("Earthworks", "Asphalt placed", "Unbound base placed", "unbound material in", "laid over",
                                        "Topsoil", "ABOVE design"))
        vol_html.append(f"<h3>{A} → {B}</h3>" + table(rows, ["Item", "Unit", "Value", "±", "Range", "Assumptions"]))
    latest = Path("outputs/latest").resolve() / "rasters"
    views = [("North-west stretch, paved by January 2026 (scan 1 → 2)", "2025-01-22_2026-01-15", "2026-01-15", (390100, 5883160, 120)),
             ("Existing road ~7 cm under OKD: one decision per 10 m piece, no striping (scan 2 → 3)", "2026-01-15_2026-11-05", "2026-11-05", (389840, 5883793, 80)),
             ("Junction finished by November (scan 2 → 3)", "2026-01-15_2026-11-05", "2026-11-05", (390146, 5883109, 80)),
             ("Construction yard: little new road, review cells (scan 2 → 3)", "2026-01-15_2026-11-05", "2026-11-05", (391146, 5882589, 80))]
    for title, iv, date, (x, y, size) in views:
        r = latest / f"road_area_{iv}.tif"
        if r.exists():
            rgb, im = road_panel(cfg, r, date, crop_bounds(x, y, size))
            road_html.append(f"<figure class='row2'><figcaption>{html.escape(title)} · E {x} N {y} · {size} m</figcaption>"
                             f"<div><img src='{b64(rgb)}'><span>orthophoto {date}</span></div>"
                             f"<div><img src='{b64(im)}'><span>road area classes</span></div></figure>")
    vj = Path("outputs/volumes/latest/volumes.json")
    attrib = ""
    if vj.exists():
        v = json.loads(vj.read_text())["intervals"].get("2026-01-15->2026-11-05", {})
        rows = []
        for comp in v.get("attribution", {}).values():
            mm = comp.get("by_material_m3")
            if mm and comp["total_m3"]:
                rows.append([html.escape(comp["label"]), f"{comp['total_m3']:,}"] +
                            [f"{100 * mm[x] / comp['total_m3']:.0f} %" for x in ("asphalt", "gravel", "bare_soil", "vegetation", "other")] + [comp["by"]])
        attrib = ("<h3>Visible top material per volume, 2026-01-15 → 2026-11-05</h3>" +
                  table(rows, ["Component", "m³", "asphalt", "gravel", "bare soil", "vegetation", "other", "attributed by"]) +
                  "<p class='mut'>The orthophoto sees only the top surface: for fill this is the construction stage, not the fill material. "
                  "Patch precision on November: asphalt 0.96, gravel 0.89, vegetation 0.72, bare soil 0.24.</p>")

    # --- overview + legend + areas
    ql = Image.open(run / "fused_quicklook.png"); ql.thumbnail((1400, 1400), Image.NEAREST)
    areas = rep["fused_areas_m2"]
    legend = "".join(f"<li><i style='background:rgb{PALETTE[c]}'></i>{html.escape(n.replace('_', ' '))}"
                     f"<b>{areas.get(n, 0):,.0f} m²</b></li>" for c, n in FUSED.items() if c in PALETTE)
    fa, sens = rep["finished_agreement"], rep["paved_within_shortfall_m2"]
    jan = [b64(Image.open(a.bakeoff / f"sheet_{m}_25mm.jpg").reduce(2)) for m in ("segfly", "segformer")]

    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Surface Fusion Report</title><style>
:root{{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#e3e2dc;--acc:#2f6f4f}}
@media (prefers-color-scheme:dark){{:root{{--bg:#17171a;--fg:#ececea;--mut:#a3a39e;--card:#202024;--line:#34343a;--acc:#7cc39b}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}}
main{{max-width:1180px;margin:auto;padding:24px 16px 80px}} h1{{font-size:26px;margin:0 0 4px}} h2{{margin-top:44px;border-bottom:1px solid var(--line);padding-bottom:6px}}
p.mut,.mut{{color:var(--mut)}} table{{border-collapse:collapse;width:100%;margin:12px 0;font-variant-numeric:tabular-nums;background:var(--card)}}
th,td{{border-bottom:1px solid var(--line);padding:6px 8px;text-align:right}} th:first-child,td:first-child{{text-align:left}} th{{font-size:13px;color:var(--mut);font-weight:600}}
.kpi{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:16px 0}} .kpi div{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}}
.kpi b{{display:block;font-size:24px;color:var(--acc)}} figure{{margin:22px 0;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px}}
figcaption{{font-weight:600;margin-bottom:8px}} figure.row3,figure.row2{{display:grid;gap:8px}} figure.row3{{grid-template-columns:repeat(3,1fr)}} figure.row2{{grid-template-columns:repeat(2,1fr)}}
figure figcaption{{grid-column:1/-1}} figure div span{{display:block;font-size:12px;color:var(--mut)}} img{{width:100%;height:auto;display:block;border-radius:6px}}
ul.leg{{columns:3 220px;list-style:none;padding:0}} ul.leg li{{display:flex;gap:8px;align-items:center;font-size:13px;margin:2px 0}} ul.leg i{{width:14px;height:14px;border-radius:3px;flex:none;border:1px solid var(--line)}}
ul.leg b{{margin-left:auto;font-weight:500;color:var(--mut);padding-right:12px}} .sw{{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-1px}}
@media (max-width:700px){{figure.row3,figure.row2{{grid-template-columns:1fr}}}}
</style></head><body><main>
<h1>Zero-shot surface material × height vs design</h1>
<p class="mut">K158, flight 2026-11-05 · model <b>{rep['model']}</b> at {rep['gsd_m']*100:g} cm per pixel · design corridor {rep['corridor_m2']:,} m² (EP or OKD, bridges excluded) ·
assumptions {', '.join(rep['assumptions'])} · informational only, never billed (T2) · private, do not share.</p>
<div class="kpi"><div>Pavement IoU, held-out sections<b>{best['sections_nov']['pooled']['iou']:.3f}</b><span class="mut">current model 0.740</span></div>
<div>Finished asphalt confirmed by height<b>{areas.get('asphalt_finished',0):,.0f} m²</b><span class="mut">{fa['finished_and_paved_m2']/(fa['finished_and_paved_m2']+fa['finished_not_paved_m2'])*100:.0f} % of the engine's finished road</span></div>
<div>Paved but below OKD − 5 cm<b>{areas.get('asphalt_partial_package',0):,.0f} m²</b><span class="mut">surface course missing? (L4)</span></div>
<div>Review zones<b>{rep['review_zones']}</b><span class="mut">≥ 50 m² each</span></div></div>

<h2>1 · Which model</h2>
<p>Scored without any site training on private references: six held-out November sections (binary pavement), three 25 m human-labelled patches per date, 210 points.
Selection rule fixed before the run: November sections IoU, then November patch macro F1. ★ = selected.</p>
{bake_tbl}{perclass}
<p class="mut">January is not used to choose: every zero-shot model invents asphalt on the bare winter gravel; SegFormer labels almost all of it paved.</p>

<h2>2 · Held-out pavement sections</h2>
<p><span class="sw" style="background:#28c83c"></span> correct pavement · <span class="sw" style="background:#e61e1e"></span> extra (false pavement) ·
<span class="sw" style="background:#1e5aff"></span> missed · yellow = section outline · darkened = outside the design corridor (not evaluated for the new mask).</p>
{''.join(sec_html)}

<h2>3 · Fused construction state over the corridor</h2>
<figure><figcaption>Whole corridor (north up)</figcaption><img src="{b64(ql, 'PNG')}"></figure>
<ul class="leg">{legend}</ul>
{table([[k, f"{v:,} m²"] for k, v in fa.items()], ["Paved vs engine 'finished' (road, visible, unoccluded)", "Area"])}
{table([[f"within {k} below OKD", f"{v:,} m²"] for k, v in sens.items()], ["Paved road by allowable shortfall (L4)", "Area"])}

<h2>4 · Close-ups</h2>
<p class="mut">The first four windows are picked automatically as the 80 m window with the highest share of each state; then the six largest review zones.</p>
{''.join(show)}

<h2>5 · Road area built (orthophoto at 0.25 m, height as a broad check)</h2>
<p>Paved in that date's orthophoto, inside the road (OKD) footprint and inside the asphalt package height. Newly built =
built at the end, not at the start. At / below design is decided once per 10 m piece from the median height vs OKD.
2025 has no orthophoto: there only road already at design height counts as built (pre-construction survey).
<span class="sw" style="background:#00c878"></span> new, marked (top course laid) · <span class="sw" style="background:#1e6eff"></span> new, unmarked at design ·
<span class="sw" style="background:#9646c8"></span> new, unmarked below design (partial package) · <span class="sw" style="background:#e6e6e6"></span> built before ·
<span class="sw" style="background:#464646"></span> existing marked road at another level · <span class="sw" style="background:#ff8c00"></span> paved-looking, outside the asphalt layer (review) ·
yellow = road footprint edge.</p>
{''.join(road_html)}

<h2>6 · Volumes (3D) with the visible-pavement check</h2>
<p class="mut">Asphalt counts only where that date's orthophoto shows pavement (V6, confirmed by the site team for January 2026);
a rise into the asphalt band elsewhere is unbound base. Masking machines seen in the orthophoto changed no item by more than 1 %
(moving cars are already averaged out of the point cloud), so it stays off (M8).</p>
{''.join(vol_html)}{attrib}

<h2>7 · Experiment tiles, both dates (2.5 cm)</h2>
<p class="mut">Rows T1–T3; columns January | November; each pair is orthophoto | prediction (dark asphalt, light gravel, brown soil, green vegetation, magenta other).</p>
<figure><figcaption>SegFly</figcaption><img src="{jan[0]}"></figure>
<figure><figcaption>SegFormer (Semantic Drone Dataset)</figcaption><img src="{jan[1]}"></figure>
</main></body></html>"""
    a.out.write_text(doc)
    print(a.out, f"{a.out.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
