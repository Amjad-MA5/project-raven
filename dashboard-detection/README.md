# dashboard-detection

A browser map of the K158 orthophotos that shows the **objects on the road** (currently arrows) a model detects,
counts them, and compares two survey dates.

> Everything the models report is an **unchecked proposal**, not a surveyed quantity.

- [Quick start](#quick-start)
- [Using the map](#using-the-map)
- [Compare surveys](#compare-surveys)
- [Invoice counted objects](#invoice-counted-objects)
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

Keep source imagery and results in `data/`, which Git ignores. The optional OpenAI method sends masked tiles.

### Choose inputs

By default the dashboard compares the 2026-11-05 survey (latest) with the 2026-01-15 survey (earlier).

```bash
pixi run dashboard-detection survey.tif --roi road.tif                       # one raster, no comparison
pixi run dashboard-detection newer.tif --before older.tif --roi road.tif     # compare two georeferenced rasters
pixi run dashboard-detection --weights arrows-v2=path/to/other.pt            # other weights for a method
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
| `--contract FILE` | GAEB contract bill (X83, X84, X86) that prices [invoices](#invoice-counted-objects) |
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

## Invoice counted objects

The **Invoice** panel bills the detected objects per piece. **Count objects for invoice** is enabled once the latest
survey is fully scanned (about two minutes for both K158 surveys on an NVIDIA L4).

1. Set **Minimum score**, then click **Count objects for invoice**. This freezes every object on the road map at or above
   that score, numbered north to south. Changing the score or method drops the count.
2. Choose the **contract item** for each class. Only priced items per piece (`Stk`) are offered; for arrows in the
   example bill that is `05.0010`.
3. Choose the **billed quantity**:
   - **All counted objects**, including those that existed before.
   - **Newly detected since the earlier survey**: needs both surveys fully scanned when you count. An object is new if
     the earlier survey shows imagery there but no detection of its class (at any score) overlapping it or within 1.5 m.
     Objects without earlier imagery are not billed on this basis.
4. Check the list: click an object to see it on the map and untick wrong ones.
5. Set the invoice number and date, tick **I checked the counted objects on the map**, and click
   **Create draft invoice**.

| File | Content |
|---|---|
| Printable invoice (HTML) | parties, lines, net, VAT, total, position sketch and a table of every counted object; print it to PDF from the browser |
| GAEB X89 | the invoice for billing software |
| Measurement file (JSON) | the quantities in Raven's [input format](../processing-api/API.md) |
| Counted objects (GeoJSON) | boxes in map coordinates, each marked billed or not and why |

**Prices.** Without `--contract`, the K158 survey uses the example bill in `processing-api/examples/`, whose names and
prices are invented; the panel and the invoice say so. Pass your own:

```bash
pixi run dashboard-detection --contract path/to/contract.X86
```

The contract must name both parties with street, postcode and city. Other rasters need `--contract` to show the panel.

**Limits.** Every invoice is a draft:

- Quantities are model detections checked only by you. Objects the model **missed** cannot be added.
- "Newly detected" can be the model's doing: an object it missed in the earlier survey counts as new.
- No tax number, bank details or deduction of earlier payments, and no check against earlier invoices: the same object
  can be billed twice.
- Counts and invoices stay in memory (the last 50); download what you want to keep before stopping the dashboard.

The dashboard calls the billing code of [`processing-api`](../processing-api/README.md) directly; no second service is
needed.

## Detection methods

| Method (ID) | Scale | Weights file |
|---|---|---|
| **Arrows · YOLO11n, 5 cm** (`arrows-v2`, default) | 5 cm/px | `data/bunte-geotiff/best.pt`, from the dataset |

It runs locally. A method without weights shows an error when selected; the others still work.

### OpenAI Vision

For imagery authorized for OpenAI processing, start with:

```bash
pixi run dashboard-detection --openai-vision
```

Set `OPENAI_API_KEY` in the environment or repository `.env`. Select **Arrows · OpenAI Vision** in the
**Method** menu. The default is GPT-5.4 mini. Pass `--openai-vision MODEL` to choose another model that
supports image input and structured output in the Responses API.

The dashboard sends 640 × 640 chips at 5 cm/px with pixels outside the asphalt road map blacked out and no
added buffer. It starts with the current view and scans both loaded surveys in the background while selected.
Each uncached nonempty tile uses one API request. Completed results, including tiles with no arrows, are cached
in `data/detection/openai-cache/` and reused across restarts and surveys when the masked image and full model
request match. Without an API key, each survey scan can read cached results until it reaches an uncached tile.
Delete the cache directory to clear it.
Hover over an arrow to see its estimated paint condition
(**good**, **faded**, or **unassessable**) and model score. Boxes and scores are model estimates.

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
- Dashboard scan progress is held in memory and resets when the server stops. Only an [invoice's files](#invoice-counted-objects) can be
  downloaded; for detection files alone, use `pixi run roadmarks detect` ([roadmarks](roadmarks/README.md)).
- One viewer at a time: with two tabs open, the latest request steers the model and the order of the tiles.
- 8-bit rasters only.
- The server listens on `127.0.0.1` only and refuses other host names. OpenAI tile results are cached on disk.

## For developers

Tests use synthetic data and stand-in models (no GPU or partner data):

```bash
pixi run test-detection
```

Rasters are read through [`tif-loader`](../tif-loader/README.md).

| Path | Contents |
|---|---|
| `dashboard_detection/__main__.py` | command line and method registry (`register_detectors()`) |
| `dashboard_detection/server.py`, `web/index.html` | HTTP API (tiles, detections, invoices) and the page |
| `dashboard_detection/invoicing.py` | draft invoices for counted objects, using `processing-api/raven_api/` |
| `dashboard_detection/object_detection/` | `harness.py` (method contract), `detector.py` (YOLO), `analyzer.py` (background scan and results) |
| `dashboard_detection/comparison.py`, `coverage.py`, `design.py` | survey comparison, where the raster has imagery, LandXML lines |
| [`roadmarks/`](roadmarks/README.md) | tiling and merging used by the dashboard; training, evaluation and batch detection |
| `labels/Arrows_labels.json` | annotated boxes, native pixels of the 2026-11-05 orthophoto |
| `scripts/` | `dashboard.sh`, and `import_detections.py` to review detections in the annotator |
