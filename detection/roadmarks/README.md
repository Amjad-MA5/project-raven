# roadmarks

Finds road markings (currently arrows) on a georeferenced orthophoto, searching only inside a road map.
Input: **orthophoto GeoTIFF + road map**. Output: **boxes in the orthophoto's native pixels**, plus world
coordinates.

## Run

From `detection/`, using the repo's GPU environment (`pixi run -e detect …`; add `--frozen` if `pixi.toml`
is mid-edit):

```bash
python -m roadmarks detect \
  --ortho ortho.tif \            # any GeoTIFF, RGB(A), any CRS
  --roi road_mask.tif \          # raster (>0 = road; nodata ignored) or polygons (.gpkg/.geojson/.shp)
  --weights best.pt \            # Ultralytics YOLO detection weights
  --out out/arrows \             # writes out/arrows.json, .geojson, .csv
  --scale 2 --tile 640 --overlap 128 --roi-buffer 1.5 --conf 0.25
```

The scan must use the same `--scale` (downsampling factor) as training. `--overlap` (model pixels) must
exceed the largest object; at `scale 2` on a 2.5 cm ortho, 128 px is 6.4 m. To produce boxes for review in
the TIFF annotator, add `--annotator-image <annotator labels.json>`, which writes `out/arrows.annotator.json`
with `source: "model"`.

Training and evaluation commands are `dataset`, `augment`, `train` and `evaluate`. See `python -m roadmarks -h`
and `../README.md`.

## Integrate

```python
from roadmarks import Roi, OrthoTiler, YoloDetector, scan

roi = Roi.from_file("road_mask.tif", crs="EPSG:25832", buffer_m=1.5)
with OrthoTiler("ortho.tif", roi, scale=2, tile=640, overlap=128) as tiler:
    boxes = scan(tiler, YoloDetector("best.pt", conf=0.25))

for b in boxes:   # roadmarks.Box
    b.x0, b.y0, b.x1, b.y1     # native ortho pixels: x = column, y = row, top-left origin
    b.cls, b.score
    b.world(tiler.transform)   # (left, bottom, right, top) in the ortho CRS
```

- **Road map from memory:** `Roi(mask_bool_array, affine_transform, crs)`.
- **Your own model:** pass any object with `classes: list[str]` and
  `predict(list of RGB uint8 HxWx3) -> list of (N, 6) arrays [x0, y0, x1, y1, score, class_index]` in tile
  pixels. Tiling, coordinate mapping and de-duplication stay the same.
- **Writers:** `roadmarks.export.write_all(boxes, prefix, tiler.transform, tiler.src.crs)` writes JSON, GeoJSON
  and CSV.

**Copying to another code base:** take the whole `roadmarks/` folder. Requirements are `numpy`, `scipy`,
`rasterio`, `Pillow`, plus `ultralytics`/`torch` for `YoloDetector`, and `geopandas` only for vector road maps.
It has no imports from the rest of this repo.

**Privacy:** Ultralytics usage telemetry is switched off before a model loads. Nothing leaves the machine.
