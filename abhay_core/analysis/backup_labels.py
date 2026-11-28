"""Back up every labelled K158 tile with its labels, from the local Label Studio (http://127.0.0.1:8080).
Writes backup/labels_<date_time>/ :
  images/<split>/tile_NNNNN.jpg   byte-identical copies of each tile that has a submitted annotation
  export/<split>.json             Label Studio's own JSON export (all tasks, annotations, drafts' predictions)
  label_studio.sqlite3            consistent copy of the whole Label Studio database (sqlite online backup)
  manifest.csv                    split, tile, sha256, n_boxes, labels   (sha256 re-checked against the source)
Usage: backup_labels.py"""
import csv, hashlib, json, shutil, sqlite3, time
from pathlib import Path
from urllib.parse import unquote
import requests

ROOT = Path(__file__).resolve().parents[1]
TILES = ROOT / "analysis" / "out" / "label_tiles"
DB = ROOT / "tools" / "labelstudio" / "data" / "label_studio.sqlite3"
URL = "http://127.0.0.1:8080"
B = ROOT / "backup" / time.strftime("labels_%Y-%m-%d_%H%M")
token = (ROOT / "tools" / "labelstudio" / ".k158_admin").read_text().split()[2]
s = requests.Session(); s.headers["Authorization"] = f"Token {token}"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

def get(path, **params):
    r = s.get(URL + path, params=params, timeout=120); r.raise_for_status(); return r

projects = {p["title"].split()[-1]: p["id"] for p in get("/api/projects", page_size=100).json()["results"]}
rows = []
for split in ("train", "val", "test"):
    pid = projects[split]
    (B / "images" / split).mkdir(parents=True); (B / "export").mkdir(exist_ok=True)
    (B / "export" / f"{split}.json").write_bytes(get(f"/api/projects/{pid}/export", exportType="JSON",
                                                     download_all_tasks="true").content)
    d = get("/api/tasks", project=pid, page_size=5000, fields="all").json()
    for t in (d["tasks"] if isinstance(d, dict) else d):
        if not t.get("total_annotations"):
            continue
        name = Path(unquote(t["data"]["image"].split("?d=")[-1]).replace("\\", "/")).name
        src, dst = TILES / split / name, B / "images" / split / name
        shutil.copy2(src, dst)
        h = sha(dst); assert h == sha(src), f"copy mismatch {dst}"
        res = [r for r in t["annotations"][-1].get("result", []) if r.get("type") == "rectanglelabels"]
        rows.append([split, name, h, len(res), ";".join(sorted(r["value"]["rectanglelabels"][0] for r in res))])

src_db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True); dst_db = sqlite3.connect(B / "label_studio.sqlite3")
src_db.backup(dst_db); dst_db.close(); src_db.close()
with open(B / "manifest.csv", "w", newline="") as fh:
    csv.writer(fh).writerows([["split", "tile", "sha256", "n_boxes", "labels"]] + rows)
for split in ("train", "val", "test"):
    n = sum(r[0] == split for r in rows); k = sum(r[3] for r in rows if r[0] == split)
    on_disk = len(list((B / "images" / split).glob("*.jpg")))
    exp = len(json.loads((B / "export" / f"{split}.json").read_text(encoding="utf-8")))
    print(f"{split}: {n} labelled tiles copied ({on_disk} files on disk), {k} boxes, export holds {exp} tasks")
mb = sum(f.stat().st_size for f in B.rglob("*") if f.is_file()) / 1e6
print(f"backup: {B}  ({mb:.0f} MB, all {len(rows)} image checksums match the source)")
