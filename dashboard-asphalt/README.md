# dashboard-asphalt

A browser map of the K158 orthophotos that shows where a model detects **asphalt road surface**, compares two survey dates, and measures the change in detected road area. Detection is guided by the roads mapped in OpenStreetMap (OSM).

> Everything the models report is an **unchecked proposal**, not a surveyed quantity. Accuracy has not been measured: there are no road labels yet.

The folder is `dashboard-asphalt/`; the Python package (`raven_dashboard`) and the Pixi task (`dashboard`) keep their names.

- [Quick start](#quick-start)
- [Using the map](#using-the-map)
- [Compare surveys and measure road area](#compare-surveys-and-measure-road-area)
- [Invoice a measured area](#invoice-a-measured-area)
- [Segmentation methods](#segmentation-methods)
- [OpenStreetMap guide](#openstreetmap-guide)
- [Whole-survey road graph](#whole-survey-road-graph) (optional)
- [Limits](#limits)
- [For developers](#for-developers)

Run every command below from the **repository root**.

## Quick start

**You need:**

- Linux with a CUDA 12+ driver (the Pixi environments require it)
- [Pixi](https://pixi.sh)
- a Hugging Face account with access to the [`robotics-action-group/bunte-geotiff`](https://huggingface.co/datasets/robotics-action-group/bunte-geotiff) dataset and the `facebook/sam3` model

**With the helper script:**

```bash
dashboard-asphalt/scripts/dashboard.sh --download-data    # first run: install, log in, fetch the dataset (about 19 GB), start
dashboard-asphalt/scripts/dashboard.sh                    # later runs
```

The script installs anything missing (Pixi, the Codex CLI, the `sam3` environment), asks for a Hugging Face token if you are not logged in, and starts the dashboard. `--download-data` fetches the entire dataset into `data/bunte-geotiff/`: both orthophotos, the point clouds, the design meshes, the OpenStreetMap guides and the prebuilt November road graph. Files already up to date are skipped. Without the option, the script stops if the two TIFFs are absent. The first installation downloads several GB on top of the data.

**Or step by step:**

```bash
pixi install -e sam3
pixi run hf auth login
pixi run hf download robotics-action-group/bunte-geotiff --repo-type dataset --local-dir data/bunte-geotiff
pixi run dashboard
```

Open <http://127.0.0.1:8097/>. On a remote machine, forward port `8097` first (VS Code: **Ports** tab). The [OpenStreetMap guide](#openstreetmap-guide) comes with the dataset. The model loads in the background; the status line at the top left shows when it is ready.

Local methods keep imagery on this machine. Select OpenAI Vision only for imagery you can send to OpenAI. `data/` is ignored by Git.

### Choose inputs

By default the dashboard compares the 2026-11-05 survey (latest) with the 2026-01-15 survey (earlier).

```bash
pixi run dashboard survey.tif                           # one raster, no comparison
pixi run dashboard newer.tif --before older.tif         # compare two georeferenced rasters
pixi run dashboard survey.tif --design surface.xml      # draw the lines of a LandXML design
pixi run dashboard --port 8098                          # another port
```

| Option | Meaning |
|---|---|
| `src` (first argument) | latest GeoTIFF, 8-bit |
| `--before FILE` | earlier GeoTIFF to compare with |
| `--design FILE.xml` | LandXML surface, drawn as orange lines |
| `--roads FOLDER` | a [road graph](#whole-survey-road-graph) to show, or another OSM guide to use; built for the same raster |
| `--osm-xml FILE` | rebuild the [OpenStreetMap guide](#openstreetmap-guide) from a saved extract |
| `--before-mask`, `--after-mask` | precomputed road masks for both surveys (see below) |
| `--contract FILE` | GAEB contract bill (X83, X84, X86) that prices [invoices](#invoice-a-measured-area) |
| `--port N` | default `8097` |

Every raster needs a projected coordinate system in metres and at least one mapped road inside it, or the dashboard does not start.

`dashboard-asphalt/scripts/dashboard.sh` passes these options through.

## Using the map

The model segments only the parts of the view near mapped roads, one square piece at a time. Dashed squares are still being processed. Finished pieces are cached, so returning to a place is instant.

| To | Do this |
|---|---|
| Move | drag, arrow keys or `W` `A` `S` `D` (`Shift` for bigger steps), or click the overview map |
| Zoom | mouse wheel, double click, `+` and `-`; `0` shows the whole raster |
| Show or hide the road mask | checkbox or `H` |
| Make the mask more or less transparent | **Opacity** slider |
| Hide weak detections | **Minimum score** slider (0.30 to 0.95) |
| Show or hide design lines | checkbox or `O` |
| Change the model | **Method** menu |
| Share a place | copy the address; it ends in `#E=…&N=…&width=…` (map coordinates in metres) |

## Compare surveys and measure road area

With two surveys loaded, the **View** menu offers:

| View | Shows |
|---|---|
| **Swipe** (default) | earlier on the left, latest on the right, each with its own live road mask when a segmentation model is selected. Drag the handle |
| **Latest**, **Earlier** | one survey |
| **Difference** | larger colour changes in amber |
| **Newly detected road** | pixels detected as road only in the latest survey (appears once an area has been compared) |

Hatched areas lack imagery for the comparison. **Difference** compares colours only: light, shadows and seasons change them as much as construction does.

### Measure a road section

You select the section with "cuts", lines drawn across the road. It can be long, curved or branched.

1. Zoom to one end of the section and wait for the blue road mask to appear.
2. Click **Draw first cut** and drag a line all the way across the mask, starting and ending outside it.
3. Click inside the mask on the side you want to measure.
4. Pan or zoom to where the section ends and **Draw second cut** there.
5. **Add another cut** across every other road leaving the section (up to 20 cuts). **Undo cut** removes the last one.
6. Click **Measure area**.

The edges of the road mask close the sides of the region. The map moves freely between cuts; while you are drawing one, use the wheel or keys to move.

A white polygon appears around the region, with its area for the latest survey. It outlines the mask the map has already computed and segments nothing, however large the region. The polygon stays within 0.5 m of the mask edge, and gaps in the mask under 10 m² count as road. The panel also shows the area of the mask pixels, so you can see how closely the polygon fits.

The whole region needs a mask first, which the map computes for what you show on screen. If parts are missing, red boxes mark them: show them, wait for the mask and click **Measure area** again. A box on a road you do not want means that road needs a cut.

For change since the earlier survey, then click **Compare with earlier survey**.

The selected method segments both surveys using the current minimum score. The hybrid method fills enclosed vehicle-sized gaps and restores detected vehicle pixels enclosed by the selected mask. Other detected vehicle pixels are excluded from the area calculation. SAM 3 processes the selected view without the OSM guide or vehicle-gap filling. OpenAI Vision uses one fixed grid near mapped roads for both surveys and reuses chips already analyzed on the map. The panel reports:

- road area in each survey,
- newly detected road and road no longer detected,
- net change,
- the area covered by both surveys.

The comparison covers the measured region and 15 m around it, and is limited to 16 model pieces (about 225 m square). Larger regions can be measured but not yet compared. Its latest-survey area can differ from **Measure area**, since the two do not always treat vehicle gaps the same way.

Read the result with care. Misalignment between the surveys and differences in segmentation show up as change, especially along road edges, so check with **Swipe**. Resurfacing an existing road does not count as new road.

### Precomputed comparison

To show a whole-survey comparison at startup, pass `--before-mask` and `--after-mask` (each a `road_mask.tif` from the [road graph build](#whole-survey-road-graph)). For the default surveys they are picked up automatically if both exist:

```
data/roadgraph/k158-260115/road_mask.tif
data/roadgraph/k158-261105/road_mask.tif
```

## Invoice a measured area

After **Measure area**, an **Invoice** panel appears under the measurement.

1. Tick the contract items to bill on this area. Only priced items in m² are offered. A photo shows only the surface, so tick lower layers only if they are confirmed on site.
2. Choose the **billed quantity**:
   - **Whole measured area**: the area of the white polygon, including road that existed before.
   - **Newly detected since the earlier survey**: available after **Compare with earlier survey** for the same cuts, method and score. It bills the newly detected pixels.
3. Set the invoice number and date, tick **I checked the outline on the map**, and click **Create draft invoice**.

| File | Content |
|---|---|
| Printable invoice (HTML) | parties, lines, net, VAT, total, measurement figures and outline; print it to PDF from the browser |
| GAEB X89 | the invoice for billing software |
| Measurement file (JSON) | the quantities in Raven's [input format](../processing-api/API.md) |
| Outline (GeoJSON) | the measured polygon in map coordinates, the invoice's evidence |

**Prices.** Without `--contract`, the K158 survey uses the example bill in `processing-api/examples/`, whose names and prices are invented; the panel and the invoice say so. Pass your own:

```bash
pixi run dashboard --contract path/to/contract.X86
```

The contract must name both parties with street, postcode and city. Invoicing needs two surveys, like area measurement.

**Limits.** Every invoice is a draft:

- Quantities are unchecked model detections; confirming the outline is the only check.
- No tax number, bank details or deduction of earlier payments, and no check against earlier invoices: the same road can be billed twice.
- Gaps under 10 m² count as road. DIN 18317 (asphalt layers) deducts openings over 1 m², so check larger fittings yourself.
- Invoices stay in memory (the last 50); download what you want to keep before stopping the dashboard.

The dashboard calls the billing code of [`processing-api`](../processing-api/README.md) directly; no second service is needed.

## Segmentation methods

| Method | Runs | Output | Setup |
|---|---|---|---|
| **SAM 3 with OSM guide** (default) | locally; imagery stays on this machine | pixel mask | Hugging Face access to `facebook/sam3` |
| **SAM 3 + OpenAI Vision · GPT-5.4 mini** | local segmentation and remote review of annotated image chips | selected SAM 3 mask and tile-level marking condition | set `OPENAI_API_KEY` in the environment or repository `.env` for uncached chips |

Select **SAM 3 + OpenAI Vision** from **Method**. A single local SAM 3 pass produces the full asphalt mask and, when it differs substantially, a higher-confidence candidate. GPT reviews their numbered outlines in one image, selects a candidate or rejects them all, and rates the predominant markings as **good**, **faded**, **absent**, or **unassessable**. Hover over the mask to see the rating. The selected SAM 3 pixels drive the area calculation.

The dashboard skips OpenAI review on tiles where SAM 3 finds no asphalt. Selected masks and marking ratings are cached in `data/asphalt-vision/`, so the map and area calculation can reuse them without rerunning either model. The hybrid method uses a separate cache format from the earlier GPT polygon method.

**SAM 3 + OpenAI Vision · Strict asphalt** reviews numbered portions of SAM 3 masks independently. It keeps only regions GPT identifies as visibly finished asphalt and rejects soil, graded roadbeds, gravel, concrete, and ambiguous or mixed regions. One request reviews up to 16 regions per tile and rates markings on the accepted pavement. The method uses a separate cache key under `data/asphalt-vision/`. It can omit real asphalt where the image is ambiguous or a reviewed region contains mixed surfaces.

All live methods work at a fixed 10 cm per pixel on the K158 imagery, whatever the map zoom. Without a GPU, SAM 3 runs on the CPU and is far slower (not tried).

The live map of all methods covers only the surroundings of mapped roads. To add a method, see [METHODS.md](METHODS.md).

## OpenStreetMap guide

The dashboard loads the guide at startup and uses it for all live segmentation methods.

- Only pieces within 10 m of a mapped road centreline are processed, so **roads missing from OpenStreetMap are not found**.
- SAM 3 also detects vehicles, and short gaps they leave in the road mask are filled.
- The **Method** menu has **OSM reference graph**, which shows the mapped roads and construction ways. It is not offered when `--roads` shows a segmented road graph.

The road mask and areas still come from the imagery. [OpenStreetMap attribution and license](https://www.openstreetmap.org/copyright).

### How it is loaded

At startup the dashboard looks for the guide of the raster:

| Raster | Guide folder |
|---|---|
| 2026-11-05 survey (default) | `data/bunte-geotiff/roadgraph/k158_261105_osm` (in the dataset) |
| 2026-01-15 survey | `data/bunte-geotiff/roadgraph/k158_260115_osm` (in the dataset) |
| any other | `data/roadgraph/osm/<raster file name without extension>` |

If the folder has no guide, or one made for a raster of another size or position, the dashboard builds it: it sends the outline of the raster's area to the Overpass service and downloads the roads there. If that fails, the dashboard stops with an error.

A guide shows OpenStreetMap as it was when it was built, not on the survey date. To rebuild one from today's map, delete its folder and the download cache `cache/` in the repository root, then restart. For the K158 surveys, running the dataset download again restores a missing guide from the dataset instead. A rebuilt guide stays local until someone uploads it.

### Start without Overpass

Pass a saved extract with `--osm-xml`; the guide is rebuilt from it and nothing is requested from Overpass. This download covers the K158 site:

```bash
mkdir -p data/osm
curl -fL 'https://api.openstreetmap.org/api/0.6/map?bbox=7.340,53.071,7.388,53.102' \
  -o data/osm/k158.osm
pixi run dashboard --osm-xml data/osm/k158.osm
```

Later starts reuse the guide, so `--osm-xml` is needed only once.

## Whole-survey road graph

The dataset already contains a graph of the November survey, so you can show it without building one:

```bash
pixi run dashboard --roads data/bunte-geotiff/roadgraph/k158_261105
```

A batch run segments the entire orthophoto and saves the result. Roads are split into **stretches** at junctions and turns, each with length, mean width, area and score. Use it when you need files or figures that persist.

```bash
O=data/bunte-geotiff/24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff
X=data/bunte-geotiff/K158N-DGM-OKD-V2.xml
pixi run roadgraph build $O --out data/roadgraph/k158 --design $X    # GPU; about 12 minutes on an L4
pixi run dashboard --roads data/roadgraph/k158 --design $X
```

`--design` is optional. To add the design comparison to a graph that is already built (no GPU, about 1 minute):

```bash
pixi run roadgraph design $O data/roadgraph/k158 --design $X
```

In the dashboard, hover over a stretch to see its figures.

### Build options

| Option | Effect |
|---|---|
| `--levels 16,4`, `--level 2\|4\|8` | the coarse level finds roads, the fine level draws them |
| `--veto pixel\|component\|none` | how the coarse level filters fine detections (default `pixel`) |
| `--no-trace` | do not follow roads onward from open ends |
| `--close-m`, `--hole-m2`, `--min-width-m`, `--min-area-m2` | mask cleaning |
| `--turn-deg` | heading change that starts a new stretch (default 30) |
| `--design FILE.xml` | compare with the planned pavement |
| `--clip-to FILE.xml`, `--clip-buffer-m` | keep only road inside a design mesh, for quantities of the project alone |
| `--window x0,y0,x1,y1` | process part of the raster (pixel coordinates) |
| `--resume` | continue an interrupted run |

`pixi run roadgraph build --help` lists all options.

### Output files

| File | Content |
|---|---|
| `graph.json` | read by the dashboard |
| `road_graph.gpkg` | GIS layers `stretches`, `centrelines`, `nodes` (EPSG:25832) |
| `road_mask.tif` | road mask; value 2 marks a bridged gap |
| `labels.tif`, `confidence*.tif`, `agreement.tif` | per-pixel intermediate results |
| `stats.json`, `trace_log.json` | totals and tracing log |

### Design comparison

`--design` expects the mesh of the **finished pavement** (LandXML from RIB Civil CAD); for K158 that is `K158N-DGM-OKD-V2.xml`. It leaves the road graph unchanged and adds:

- per stretch, `design_share` (portion on the planned pavement) and `design_area_m2`;
- totals in `stats.json`: planned pavement, how much of it is seen as road, road outside the design;
- `design.tif` (1 planned and seen, 2 planned and not seen, 3 road outside the design) and the layer `design_not_seen` in the GeoPackage;
- in the dashboard, the share in the hover text and the filter **only roads on the planned pavement**.

Interpret it as follows:

- **Not seen** mixes unbuilt pavement with pavement the model missed (narrow paths, shadows).
- **Seen** does not mean paved or accepted. A bridge deck counts as road for a planned road below it.
- The K158 mesh does not cover the bridge deck, so `--clip-to` with it removes the road on the bridge.
- That the `OKD` mesh is the pavement surface (and `EP` the earthwork formation) is our inference, not documented by the supplier: 99.9 % of `OKD` slopes are under 9 %, `EP` includes embankments and lies a median 0.50 m below `OKD`, and the `OKD` outline follows the new pavement edges in the 2026-11-05 orthophoto. Neither file holds alignments or named lines.

## Limits

**Detection**

- Cycle paths and side tracks may be missed. Vehicles, shadows and trees can hide road surface.
- Results can step at the edges of the square pieces.
- The hybrid method depends on the available SAM 3 candidates. Review can reject all candidates, leaving the tile with zero detected asphalt.
- In the road graph, measured on the full K158 run with default settings: bare fields and the railway are detected as road; a narrow verge between road and cycle path gets filled in (`--close-m`, `--hole-m2`), breaking some straight roads into short stretches; the coarse level's veto drops road it cannot see.

**Application**

- Live SAM 3 masks are held in memory. The hybrid method caches SAM 3 masks and marking ratings on disk. Use the road graph for a georeferenced mask export.
- One viewer at a time: with two tabs open, the latest request steers processing.
- 8-bit rasters only.
- The server listens on `127.0.0.1` only and refuses other host names. OpenAI Vision writes its cache under `data/`.

## For developers

Tests use synthetic data and a stand-in model (no GPU or partner data):

```bash
pixi run test-dash
```

Rasters are read window by window through [`tif-loader`](../tif-loader/README.md).

| Path under `raven_dashboard/` | Contents |
|---|---|
| `__main__.py` | command line, OSM guide loading and method registry (`register_segmenters()`) |
| `server.py`, `web/index.html` | HTTP API (tiles, masks, tracks) and the page |
| `comparison.py`, `area.py` | survey comparison and region area calculation |
| `invoicing.py` | draft invoices for measured areas, using `processing-api/raven_api/` |
| `design.py` | LandXML lines and meshes |
| `road_tracking/` | `harness.py` (method contract), `detector.py` (SAM 3, OpenAI Vision), `grid.py` (pieces), `analyzer.py` (queue and cache), `osm_guide.py`, `turns.py` and `tracker.py` (stretch splitting and joining) |
| `roadgraph/` | batch road graph and OpenStreetMap graph |

**Pieces ("chips").** The raster is cut into a fixed grid. The model sees 1008 × 1008 pixels at 10 cm/px; only the central 756 × 756 (75.6 m square) is kept, so results tile without overlap and the 12.6 m margin gives the model context.
