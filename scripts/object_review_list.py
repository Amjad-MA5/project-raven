"""Build a local click-through list of detected drainage objects for labelling in the TIFF annotator.

Reads the deduplicated OWLv2 corridor proposals (outputs/segmentation/latest/objects.gpkg, layer
candidate_boxes, with the earlier visual review), the four section reference points, and the
annotator's saved boxes. Each candidate links to the annotator at its position. Candidates with a
Manhole or Gully box within --radius metres are marked as labelled. Re-run to refresh.

    pixi run python -m scripts.object_review_list [--labels DIR] [--port 8098]
Output: outputs/object_review/index.html (private, git-ignored).
"""
import argparse, html, json
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, rasterio

NOV = Path('data/raw/challenges/eyes-in-the-sky/orthophotos/K158_2026-11-05.tif')
PRIORITY = {  # earlier visual review -> (group, rank)
    'manhole_riser_under_construction': ('manhole', 0), 'manhole_possible': ('manhole', 1),
    'utility_or_valve_cover': ('manhole', 2), 'gully_at_curb': ('gully', 0), 'drain_inlet_grate': ('gully', 1),
    'bridge_drain_possible': ('gully', 2), 'pipe_outlet_or_culvert': ('other', 3),
    'not_reviewed': ('unreviewed', 4), 'material_pipes_rings': ('excluded', 5), 'material_other': ('excluded', 5),
    'gcp_target': ('excluded', 5), 'false_positive': ('excluded', 6)}


def annotator_boxes(labels_dir: Path):
    with rasterio.open(NOV) as s:
        tr = s.transform
    rows = []
    for f in sorted(labels_dir.glob('K158_2026-11-05-*.json')):
        for b in json.loads(f.read_text()).get('boxes', []):
            cx, cy = b['x'] + b['width'] / 2, b['y'] + b['height'] / 2
            e, n = tr * (cx, cy)
            rows.append(dict(E=e, N=n, cls=b.get('class') or 'Unassigned'))
    return pd.DataFrame(rows, columns=['E', 'N', 'cls'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', type=Path, default=Path('/root/project-raven-annotator/dashboard/labels'))
    ap.add_argument('--port', type=int, default=8098)
    ap.add_argument('--radius', type=float, default=1.0)
    ap.add_argument('--out', type=Path, default=Path('outputs/object_review/index.html'))
    a = ap.parse_args()

    c = gpd.read_file('outputs/segmentation/latest/objects.gpkg', layer='candidate_boxes')
    c = pd.DataFrame(c.drop(columns='geometry'))
    c['visual_label'] = c.visual_label.fillna('not_reviewed')
    c['source'] = 'OWLv2 scan'
    ref = gpd.read_file('data/labels/pavement/review.gpkg', layer='objects')
    kind = {'gully': 'gully_at_curb', 'inlet': 'drain_inlet_grate', 'manhole_riser': 'manhole_riser_under_construction'}
    extra = []
    for r in ref.itertuples():
        d = np.hypot(c.E - r.geometry.x, c.N - r.geometry.y)
        if d.min() > 0.75:  # not already a proposal
            extra.append(dict(candidate_id=f'ref-{r.section}', E=r.geometry.x, N=r.geometry.y, label='section reference',
                              score=np.nan, w_m=1, h_m=1, visual_label=kind.get(r.kind, r.kind), source='visual reference'))
    c = pd.concat([c, pd.DataFrame(extra)], ignore_index=True)
    c[['group', 'rank']] = c.visual_label.map(PRIORITY).apply(pd.Series)
    c = c.sort_values(['rank', 'score'], ascending=[True, False]).reset_index(drop=True)

    boxes = annotator_boxes(a.labels)
    def near(r):
        if boxes.empty:
            return ''
        d = np.hypot(boxes.E - r.E, boxes.N - r.N)
        m = boxes[d <= a.radius]
        return ', '.join(sorted(set(m.cls)))
    c['annotated'] = c.apply(near, axis=1)

    base = f'http://127.0.0.1:{a.port}/'
    rows = []
    for i, r in c.iterrows():
        view = max(8, 4 * max(r.w_m, r.h_m))
        link = f'{base}#E={r.E:.1f}&N={r.N:.1f}&width={view:.0f}'
        score = '' if pd.isna(r.score) else f'{r.score:.2f}'
        rows.append(f'<tr class="g-{r.group}" data-id="{html.escape(str(r.candidate_id))}">'
                    f'<td><input type="checkbox" class="done"></td><td>{i + 1}</td>'
                    f'<td><a href="{link}" target="annot">{r.E:.1f}, {r.N:.1f}</a></td>'
                    f'<td><span class="pill p-{r.group}">{r.group}</span> {html.escape(r.visual_label)}</td>'
                    f'<td>{html.escape(str(r.label))}</td><td class="num">{score}</td>'
                    f'<td class="num">{r.w_m:.1f}×{r.h_m:.1f}</td><td>{html.escape(r.annotated)}</td></tr>')
    counts = c.group.value_counts().to_dict()
    n_ann = (c.annotated.str.contains('Manhole|Gully')).sum()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(PAGE.format(rows='\n'.join(rows), n=len(c), n_ann=n_ann, n_boxes=len(boxes),
                                 counts=' · '.join(f'{k} {v}' for k, v in counts.items()), port=a.port))
    c.drop(columns=['rank']).to_csv(a.out.with_name('candidates.csv'), index=False)
    print(f'{len(c)} candidates ({counts}); {n_ann} already near a Manhole/Gully box; {len(boxes)} annotator boxes -> {a.out}')


PAGE = """<!doctype html><meta charset="utf-8"><title>Drainage object review</title>
<style>
:root{{--bg:#fff;--fg:#1d2321;--mut:#5b6763;--line:#e3e7e5;--hi:#f3f6f5}}
body{{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,sans-serif}}
h1{{font-size:18px;margin:0 0 4px}} p{{margin:4px 0 10px;color:var(--mut)}}
table{{border-collapse:collapse;width:100%}} th,td{{padding:5px 8px;border-bottom:1px solid var(--line);text-align:left}}
th{{position:sticky;top:0;background:var(--bg);font-weight:600}} tr:hover{{background:var(--hi)}} .num{{text-align:right}}
tr.sel{{outline:2px solid #2a7a8c}} tr.isdone{{opacity:.45}}
.pill{{display:inline-block;padding:0 6px;border-radius:8px;font-size:12px;color:#fff}}
.p-manhole{{background:#2a7a8c}}.p-gully{{background:#a2582c}}.p-other{{background:#6b6b6b}}.p-unreviewed{{background:#8a7a2a}}.p-excluded{{background:#b9bfbd}}
.bar{{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin-bottom:8px}}
</style>
<h1>Drainage object review — {n} model candidates</h1>
<p>OWLv2 zero-shot corridor scan (deduplicated) plus section reference points, sorted manholes → gullies → other → unreviewed → excluded. {counts}.
Click a coordinate to open the <a href="http://127.0.0.1:{port}/" target="annot">annotator</a> there, then draw a box with class <b>Manhole</b> or <b>Gully</b> (or skip it if it is not one).
<b>{n_ann}</b> candidates already have a Manhole/Gully box within 1 m ({n_boxes} boxes saved). Re-run <code>pixi run python -m scripts.object_review_list</code> to refresh that column.
Keys: <b>J/K</b> next/previous, <b>Enter</b> open, <b>X</b> tick done (kept in this browser only).</p>
<div class="bar"><label><input type="checkbox" id="hideex" checked> hide excluded (material, GCP, false positives)</label>
<label><input type="checkbox" id="hidedone"> hide ticked</label></div>
<table><thead><tr><th>✓</th><th>#</th><th>E, N (EPSG:25832)</th><th>earlier review</th><th>model prompt</th><th class="num">score</th><th class="num">box m</th><th>annotator</th></tr></thead>
<tbody>{rows}</tbody></table>
<script>
const K='drainage-review-done';let done={{}};try{{done=JSON.parse(localStorage.getItem(K)||'{{}}')}}catch(e){{}}
const rows=[...document.querySelectorAll('tbody tr')];let cur=-1;
function save(){{try{{localStorage.setItem(K,JSON.stringify(done))}}catch(e){{}}}}
function vis(){{const he=hideex.checked,hd=hidedone.checked;rows.forEach(r=>{{const d=!!done[r.dataset.id];r.classList.toggle('isdone',d);r.querySelector('.done').checked=d;
 r.hidden=(he&&r.classList.contains('g-excluded'))||(hd&&d)}})}}
rows.forEach(r=>r.querySelector('.done').onchange=e=>{{done[r.dataset.id]=e.target.checked;save();vis()}});
hideex.onchange=vis;hidedone.onchange=vis;vis();
function go(d){{const v=rows.filter(r=>!r.hidden);if(!v.length)return;let i=v.indexOf(rows[cur]);i=Math.max(0,Math.min(v.length-1,i+d));
 rows.forEach(r=>r.classList.remove('sel'));cur=rows.indexOf(v[i]);v[i].classList.add('sel');v[i].scrollIntoView({{block:'center'}})}}
addEventListener('keydown',e=>{{if(e.key=='j')go(1);else if(e.key=='k')go(-1);else if(e.key=='Enter'&&cur>=0)rows[cur].querySelector('a').click();
 else if(e.key=='x'&&cur>=0){{const id=rows[cur].dataset.id;done[id]=!done[id];save();vis()}}}});
</script>
"""

if __name__ == '__main__':
    main()
