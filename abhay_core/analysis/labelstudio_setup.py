"""Create the K158 labelling projects in the local Label Studio (http://127.0.0.1:8080).
One project per split (train / val / test, split by road section in export_label_tiles.py), six rectangle
labels, tiles linked through local-files storage (served from disk, not copied).
Needs Label Studio started with LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true and
LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=<repo>/analysis/out/label_tiles, and --enable-legacy-api-token.
API token: line 3 of tools/labelstudio/.k158_admin.   Usage: labelstudio_setup.py"""
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
TILES = ROOT / "analysis" / "out" / "label_tiles"
URL = "http://127.0.0.1:8080"
LABELS = {"delineator_post": "#d9531e", "aeropoint": "#e2b35a", "manhole_cover": "#2a64c4",
          "gully_grate": "#74a6f2", "construction_machine": "#a47b47", "car": "#5c8a38"}
CONFIG = ('<View>\n  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>\n'
          '  <RectangleLabels name="label" toName="image">\n'
          + "".join(f'    <Label value="{n}" background="{c}"/>\n' for n, c in LABELS.items())
          + "  </RectangleLabels>\n</View>")
token = (ROOT / "tools" / "labelstudio" / ".k158_admin").read_text().split()[2]
s = requests.Session(); s.headers["Authorization"] = f"Token {token}"

def call(method, path, **kw):
    r = s.request(method, URL + path, **kw); r.raise_for_status(); return r.json()

existing = {p["title"] for p in call("GET", "/api/projects", params={"page_size": 100})["results"]}
for split in ("train", "val", "test"):
    title = f"K158 {split}"
    if title in existing:
        print(f"{title}: exists, skipped"); continue
    p = call("POST", "/api/projects", json={
        "title": title, "label_config": CONFIG,
        "description": f"K158 orthophoto 2026-11-05, 16 m tiles at 2.49 cm, split '{split}' (by road section)"})
    st = call("POST", "/api/storages/localfiles", json={
        "project": p["id"], "title": f"tiles {split}", "path": str(TILES / split),
        "regex_filter": r".*\.jpg", "use_blob_urls": True})
    call("POST", f"/api/storages/localfiles/{st['id']}/sync")
    n = call("GET", f"/api/projects/{p['id']}")["task_number"]
    print(f"{title}: project {p['id']}, {n} tasks -> {URL}/projects/{p['id']}")
