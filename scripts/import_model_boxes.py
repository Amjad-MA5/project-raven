"""Import detector candidates into the running TIFF annotator as editable boxes (source="model").

Boxes go through the annotator's own validated, locked edit API, so the label file is never written
directly. Imported IDs are recorded in outputs/object_review/imported_ids.json, so re-running never
brings back a box you deleted. Candidates with
any existing box within --radius metres are skipped. Excluded groups (material, GCP targets, false
positives from the earlier visual review) are not imported unless --include-excluded is given.

    pixi run python -m scripts.import_model_boxes [--port 8098] [--dry-run]
"""
import argparse, json, uuid, urllib.request
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, rasterio

NOV = Path('data/raw/challenges/eyes-in-the-sky/orthophotos/K158_2026-11-05.tif')
NS = uuid.UUID('6f0b3c1e-7a51-4c9e-9f7e-2b8d6c3a9d10')


def target_class(r):
    if r.group == 'manhole':
        return 'Manhole'
    if r.group == 'gully':
        return 'Gully'
    if r.group == 'other':
        return 'Pipe outlet'
    if r.group == 'unreviewed':
        if r.label in ('a manhole cover', 'a round metal lid on the ground', 'a rectangular utility cover'):
            return 'Manhole'
        if r.label == 'a storm drain grate':
            return 'Gully'
        return 'Unsure'
    return 'Unsure'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8098)
    ap.add_argument('--radius', type=float, default=1.0)
    ap.add_argument('--include-excluded', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    base = f'http://127.0.0.1:{a.port}'

    def call(path, body=None):
        req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    info, data = call('/api/info'), call('/api/annotations')
    if info['name'] != NOV.name:
        raise SystemExit(f'annotator shows {info["name"]}, expected {NOV.name}')
    image = data['image']['id']
    with rasterio.open(NOV) as s:
        inv, res = ~s.transform, s.res[0]

    c = pd.read_csv('outputs/object_review/candidates.csv')
    geoms = gpd.read_file('outputs/segmentation/latest/objects.gpkg', layer='candidate_boxes').set_index('candidate_id').geometry
    if not a.include_excluded:
        c = c[c.group != 'excluded']
    record = Path('outputs/object_review/imported_ids.json')
    done_before = set(json.loads(record.read_text())) if record.exists() else set()
    existing = {b['id'] for b in data['boxes']} | done_before
    centres = np.array([[b['x'] + b['width'] / 2, b['y'] + b['height'] / 2] for b in data['boxes']]).reshape(-1, 2)
    todo, skipped = [], Counter()
    for r in c.itertuples():
        bid = str(uuid.uuid5(NS, f'owlv2-{r.candidate_id}'))
        if bid in existing:
            skipped['already imported'] += 1
            continue
        x0, y0, x1, y1 = geoms[int(r.candidate_id)].bounds
        (px0, py0), (px1, py1) = inv @ (x0, y1), inv @ (x1, y0)
        w, h = max(1, round(px1 - px0)), max(1, round(py1 - py0))
        cx, cy = (px0 + px1) / 2, (py0 + py1) / 2
        if len(centres) and np.hypot(*(centres - [cx, cy]).T).min() * res <= a.radius:
            skipped['existing box within 1 m'] += 1
            continue
        box = dict(id=bid, x=round(cx - w / 2), y=round(cy - h / 2), width=w, height=h,
                   **{'class': target_class(r)}, source='model')
        todo.append(box)
    print('to import:', dict(Counter(b['class'] for b in todo)), '| skipped:', dict(skipped))
    if a.dry_run:
        return
    for name in sorted({b['class'] for b in todo} - set(data['classes'])):
        call('/api/annotations', {'image': image, 'add_class': name})
    for box in todo:
        call('/api/annotations', {'image': image, 'before': None, 'after': box})
        done_before.add(box['id'])
        record.write_text(json.dumps(sorted(done_before)))
    after = call('/api/annotations')
    print(f'done: {len(after["boxes"])} boxes in the label file, classes {after["classes"]}')


if __name__ == '__main__':
    main()
