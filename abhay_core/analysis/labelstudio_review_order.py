"""Order the K158 Label Studio projects for re-review: tiles with the most road edge first (posts, gully grates
and kerb items only occur there). Adds data.edge_m (metres of design road outline in the tile, from tiles.csv)
and data.review_order ("0001" = most edge) to every task, and a Data Manager tab "Review: road edge first"
sorted by review_order. Image and annotations are untouched.   Usage: labelstudio_review_order.py"""
import csv
from pathlib import Path
from urllib.parse import unquote
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8080"
edge = {int(r["tile_id"]): int(r["edge_m2"]) for r in csv.DictReader(open(ROOT / "analysis" / "out" / "tiles.csv"))}
token = (ROOT / "tools" / "labelstudio" / ".k158_admin").read_text().split()[2]
s = requests.Session(); s.headers["Authorization"] = f"Token {token}"

def call(method, path, **kw):
    r = s.request(method, URL + path, timeout=120, **kw); r.raise_for_status(); return r.json() if r.content else None

TITLE = "Review: road edge first"
for p in call("GET", "/api/projects", params={"page_size": 100})["results"]:
    if not p["title"].startswith("K158 "): continue
    d = call("GET", "/api/tasks", params={"project": p["id"], "page_size": 5000})
    tasks = d["tasks"] if isinstance(d, dict) else d
    tid = lambda t: int(Path(unquote(t["data"]["image"].split("?d=")[-1]).replace("\\", "/")).stem.split("_")[1])
    tasks.sort(key=lambda t: (-edge.get(tid(t), 0), tid(t)))
    for rank, t in enumerate(tasks, 1):
        call("PATCH", f"/api/tasks/{t['id']}", json={"data": {**t["data"], "edge_m": edge.get(tid(t), 0),
                                                             "review_order": f"{rank:04d}"}})
    for v in call("GET", "/api/dm/views", params={"project": p["id"]}):
        if v["data"].get("title") == TITLE: call("DELETE", f"/api/dm/views/{v['id']}")
    v = call("POST", "/api/dm/views", json={"project": p["id"], "data": {
        "title": TITLE, "ordering": ["tasks:data.review_order"], "filters": {"conjunction": "and", "items": []}}})
    print(f"{p['title']}: {len(tasks)} tasks ordered, top edge {edge.get(tid(tasks[0]), 0)} m, view {v['id']} "
          f"-> {URL}/projects/{p['id']}/data?tab={v['id']}")
