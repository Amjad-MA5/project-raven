"""Import roadmarks detections (native-pixel JSON from `roadmarks detect`) into the running TIFF annotator.

Boxes arrive as editable `source: "model"` boxes through the annotator's validated edit API. Detections
whose centre lies within --radius metres of any existing box are skipped. Imported IDs are recorded so a
box you delete is never re-imported.

    pixi run python dashboard-detection/scripts/import_detections.py data/detection/detections/round.json [--min-score 0.25]
"""
import argparse, json, urllib.request, uuid
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data/detection"
NS = uuid.UUID("9b8e4d3a-1f2c-4e5b-8a7d-6c5b4a3f2e10")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("detections", type=Path)
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--radius", type=float, default=1.5)
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--record", type=Path, default=DATA / "imported_detection_ids.json")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"

    def call(path, body=None):
        req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    info, data = call("/api/info"), call("/api/annotations")
    res = info["resolution"][0]
    dets = [d for d in json.loads(a.detections.read_text())["detections"] if d["score"] >= a.min_score]
    seen = set(json.loads(a.record.read_text())) if a.record.exists() else set()
    centres = [(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2) for b in data["boxes"]]
    todo, near, again = [], 0, 0
    for d in sorted(dets, key=lambda d: -d["score"]):
        x0, y0 = int(round(d["x0"])), int(round(d["y0"]))
        w, h = max(1, int(round(d["x1"])) - x0), max(1, int(round(d["y1"])) - y0)
        cx, cy = x0 + w / 2, y0 + h / 2
        bid = str(uuid.uuid5(NS, f"{a.detections.stem}:{d['class']}:{x0}:{y0}:{w}:{h}"))
        if bid in seen:
            again += 1
            continue
        if any(((cx - u) ** 2 + (cy - v) ** 2) ** 0.5 * res <= a.radius for u, v in centres):
            near += 1
            continue
        centres.append((cx, cy))
        todo.append({"id": bid, "x": x0, "y": y0, "width": w, "height": h, "class": d["class"], "source": "model"})
    print(f"{len(dets)} detections: import {len(todo)}, near an existing box {near}, imported before {again}")
    if a.dry_run or not todo:
        return
    for name in sorted({b["class"] for b in todo} - set(data["classes"])):
        call("/api/annotations", {"image": data["image"]["id"], "add_class": name})
    a.record.parent.mkdir(parents=True, exist_ok=True)
    for b in todo:
        call("/api/annotations", {"image": data["image"]["id"], "before": None, "after": b})
        seen.add(b["id"])
        a.record.write_text(json.dumps(sorted(seen)))
    print(f"done: {len(call('/api/annotations')['boxes'])} boxes in the label file")


if __name__ == "__main__":
    main()
