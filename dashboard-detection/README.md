# dashboard-detection

A browser map of the K158 orthophotos that shows the **objects on the road** (currently arrows) a model detects,
counts them, and compares two survey dates.

> Everything the models report is an **unchecked proposal**, not a surveyed quantity.

- [Quick start](#quick-start)
- [Using the map](#using-the-map)
- [Compare surveys](#compare-surveys)
- [Detection methods](#detection-methods)
- [Road map](#road-map)
- [Limits](#limits)
- [For developers](#for-developers)

Run every command below from the **repository root**.

## Quick start

**You need:**

- Linux with a CUDA 12+ driver (the Pixi environments require it)
- [Pixi](https://pixi.sh)
- a Hugging Face account with access to the [`robotics-action-group/bunte-geotiff`](https://huggingface.co/datasets/robotics-action-group/bunte-geotiff) dataset
- model weights in `data/detection/weights/` (see [Detection methods](#detection-methods))

**With the helper script:**

```bash
dashboard-detection/scripts/dashboard.sh --download-data    # first run: install, log in, fetch the dataset (about 19 GB), start
dashboard-detection/scripts/dashboard.sh                    # later runs
```

**Or step by step:**

```bash
pixi install -e detect
pixi run hf auth login
pixi run hf download robotics-action-group/bunte-geotiff --repo-type dataset --local-dir data/bunte-geotiff
pixi run dashboard-detection
```

Open <http://127.0.0.1:8097/>. On a remote machine, forward port `8097` first (VS Code: **Ports** tab).
[`dashboard-asphalt`](../dashboard-asphalt/README.md) uses the same default port, so give one of them another
`--port` to run both.

Keep the imagery and everything derived from it local. `data/` is ignored by Git.

### Choose inputs

By default the dashboard compares the 2026-11-05 survey (latest) with the 2026-01-15 survey (earlier).

```bash
pixi run dashboard-detection survey.tif --roi road.tif                       # one raster, no comparison
pixi run dashboard-detection newer.tif --before older.tif --roi road.tif     # compare two georeferenced rasters
pixi run dashboard-detection --weights arrows-v2=path/to/best.pt             # weights from another place
pixi run dashboard-detection --port 8099                                     # another port
```

| Option | Meaning |
|---|---|
| `src` (first argument) | latest GeoTIFF, 8-bit |
| `--before FILE` | earlier GeoTIFF to compare with |
| `--roi FILE` | [road map](#road-map) to detect in; needed for any raster other than the default |
| `--roi-earlier FILE` | road map of the earlier survey (default: the same as `--roi`) |
| `--weights ID=FILE` | weight file of a method, repeatable |
| `--design FILE.xml` | LandXML surface, drawn as orange lines |
| `--port N` | default `8097` |

`scripts/dashboard.sh` passes these options through.

## Using the map

The selected method works through the road map of both surveys in the background, the part in view first. The side
panel counts the objects found per survey and class, in total and in view.

| To | Do this |
|---|---|
| Move | drag, arrow keys or `W` `A` `S` `D` (`Shift` for bigger steps), or click the overview map |
| Zoom | mouse wheel, double click, `+` and `-`; `0` shows the whole raster |
| Show or hide the boxes | checkbox or `H` |
| Hide weak detections | **Minimum score** slider (0.25 to 0.95) |
| See a box's class and score | hover over it |
| Show or hide design lines | checkbox or `O` |
| Change the model | **Method** menu |
| Share a place | copy the address; it ends in `#E=…&N=…&width=…` (map coordinates in metres) |

## Compare surveys

With two surveys loaded, the **View** menu offers:

| View | Shows |
|---|---|
| **Swipe** (default) | earlier on the left with its boxes (yellow), latest on the right with its boxes (pink); drag the handle |
| **Latest**, **Earlier** | one survey and its boxes |
| **Difference** | larger colour changes in amber, with the boxes of both surveys (earlier ones dashed) |

A different count between the surveys can come from the model as well as from the road: check the boxes.

## Detection methods

| Method (ID) | Scale | Weights file in `data/detection/weights/` |
|---|---|---|
| **Arrows · YOLO11n, 5 cm** (`arrows-v2`, default) | 5 cm/px | `arrows-v2.pt` |
| **Arrows · RoadTrafficMARKS, 12.5 cm** (`arrows-rtm`) | 12.5 cm/px | `arrows-rtm.pt` |

Both run locally. **The weights are not in Git or in the dataset**: copy them there or [train them](TRAINING.md). A
method without weights shows an error when selected; the others still work.

To add a method, see [METHODS.md](METHODS.md).

## Road map

Methods only look inside a road map: a raster (values above 0 are road) in the orthophoto's coordinate system, grown
by 1.5 m. For the default surveys the first of these is used:

1. `data/roadgraph/k158-261105/road_mask.tif`, built with `pixi run roadgraph build` (see
   [dashboard-asphalt](../dashboard-asphalt/README.md#whole-survey-road-graph))
2. `data/bunte-geotiff/roadgraph/k158_261105/road_mask.tif`, from the dataset

Both surveys use the November map unless `--roi-earlier` is given.

## Limits

- Objects outside the road map are not found.
- Objects larger than the tile overlap (6.4 m at 5 cm/px) can be missed.
- Results are held in memory, lost when the server stops, and cannot be exported. For files, use
  `pixi run roadmarks detect` ([roadmarks](roadmarks/README.md)).
- One viewer at a time: with two tabs open, the latest request steers the model and the order of the tiles.
- 8-bit rasters only.
- The server listens on `127.0.0.1` only and refuses other host names. It writes nothing to disk.

## For developers

Tests use synthetic data and stand-in models (no GPU or partner data):

```bash
pixi run test-detection
```

Rasters are read through [`tif-loader`](../tif-loader/README.md).

| Path | Contents |
|---|---|
| `dashboard_detection/__main__.py` | command line and method registry (`register_detectors()`) |
| `dashboard_detection/server.py`, `web/index.html` | HTTP API (tiles, detections) and the page |
| `dashboard_detection/object_detection/` | `harness.py` (method contract), `detector.py` (YOLO), `analyzer.py` (background scan and results) |
| `dashboard_detection/comparison.py`, `coverage.py`, `design.py` | survey comparison, where the raster has imagery, LandXML lines |
| [`roadmarks/`](roadmarks/README.md) | tiling and merging used by the dashboard; training, evaluation and batch detection |
| `labels/Arrows_labels.json` | annotated boxes, native pixels of the 2026-11-05 orthophoto |
| `scripts/` | `dashboard.sh`, and `import_detections.py` to review detections in the annotator |
