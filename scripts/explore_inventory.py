"""Step 1 – inventory of the raw data folder -> explore/inventory.csv"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
TYPES = {
    ".tif": "raster", ".tiff": "raster", ".jp2": "raster",
    ".laz": "pointcloud", ".las": "pointcloud", ".ply": "pointcloud", ".e57": "pointcloud",
    ".jpg": "image", ".jpeg": "image", ".png": "image",
    ".xml": "vector/landxml", ".dxf": "vector", ".shp": "vector", ".geojson": "vector", ".gpkg": "vector",
    ".xlsx": "reference", ".csv": "reference", ".pdf": "reference", ".docx": "reference",
    ".md": "doc",
}
rows = []
for p in sorted(ROOT.rglob("*")):
    if not p.is_file() or ".cache" in p.parts or p.name == ".DS_Store":
        continue
    m = re.search(r"(\d{4}-\d{2}-\d{2})", p.name)
    rows.append(dict(path=str(p), name=p.name, ext=p.suffix.lower(), size_bytes=p.stat().st_size,
                     size_gb=round(p.stat().st_size / 1e9, 3), type=TYPES.get(p.suffix.lower(), "other"),
                     date=m.group(1) if m else ("design" if "design" in p.parts else "")))
df = pd.DataFrame(rows)
Path("explore").mkdir(exist_ok=True)
df.to_csv("explore/inventory.csv", index=False)
print(df[["name", "type", "date", "size_gb"]].to_string(index=False))
print("\nBy extension:\n", df.groupby("ext").agg(count=("name", "size"), total_gb=("size_gb", "sum")))
print("\nBy date:\n", df.groupby("date")["name"].apply(list).to_string())
