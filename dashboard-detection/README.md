# dashboard-detection

A browser map of the K158 orthophotos with road-marking (arrow) detection: boxes and counts for each survey.

> Detections are **model output that needs review**, not surveyed quantities.

## Quick start

Run from the repository root. You need Linux with a CUDA 12+ driver, [Pixi](https://pixi.sh), and a Hugging Face
account with access to [`svaichu/bunte-geotiff`](https://huggingface.co/datasets/svaichu/bunte-geotiff) and
`facebook/sam3`.

```bash
dashboard-detection/scripts/dashboard.sh --download-data    # first run: install, log in, fetch the dataset (about 19 GB), start
dashboard-detection/scripts/dashboard.sh                    # later runs
pixi run dashboard-detection --port 8098                    # start directly
```

Open <http://127.0.0.1:8097/>. [`../dashboard-asphalt/`](../dashboard-asphalt/README.md) uses the same default port,
so give one of them another `--port` to run both.

## Data

Everything lives in the git-ignored `data/`, shared with `dashboard-asphalt`. Keep it local.

| File | Where it comes from | Option |
|---|---|---|
| `data/bunte-geotiff/…_261105_…tiff` (latest survey) | dataset | first argument |
| `data/bunte-geotiff/…_260115_…tiff` (earlier survey) | dataset | `--before` |
| `data/roadgraph/k158-261105/road_mask.tif` | built with `pixi run roadgraph build`; used if present | `--marks-roi` |
| `data/bunte-geotiff/roadgraph/k158_261105/road_mask.tif` | dataset; used otherwise | `--marks-roi` |
| `data/detection/weights/best.pt` | **not in the dataset**: [train it](TRAINING.md) or copy it there | `--marks-weights` |

The detector searches only inside the road map. Both surveys use the latest survey's map unless
`--marks-roi-earlier` is given. Another raster needs its own `--marks-roi`.

## Contents

| Path | Contents |
|---|---|
| `dashboard_detection/` | dashboard; [`marks.py`](dashboard_detection/marks.py) runs the detector in the background |
| [`roadmarks/`](roadmarks/README.md) | detector package: tiling, training, detection, evaluation, export |
| [`TRAINING.md`](TRAINING.md) | how the model is built, its scores and the experiment log |
| `labels/Arrows_labels.json` | annotator boxes, native pixels of the 2026-11-05 orthophoto |
| `scripts/` | `dashboard.sh`, and `import_detections.py` to review detections in the annotator |
| `tests/` | `pixi run test-detection` (synthetic data, stand-in detector) |

The road segmentation in this dashboard is an older version of the one in `dashboard-asphalt`: it has no road
area measurement or cut tool, and no later changes made there.
