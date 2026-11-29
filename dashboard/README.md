# dashboard

Navigate the K158 orthophotos in the browser while the selected model segments the **asphalt road surface** in view. All detected asphalt pixels appear as one combined mask. The rasters are read by window through [`tif-loader`](../tif-loader/README.md).

```bash
pixi install -e sam3                  # once: PyTorch + Transformers
pixi run hf auth login                # once: access to svaichu/bunte-geotiff and facebook/sam3
mkdir -p data/bunte-geotiff
pixi run hf download svaichu/bunte-geotiff --repo-type dataset --local-dir data/bunte-geotiff \
  --include "24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
pixi run hf download svaichu/bunte-geotiff --repo-type dataset --local-dir data/bunte-geotiff \
  --include "24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
scripts/dashboard.sh --download-data  # fetches both K158 TIFFs, then starts on port 8097
scripts/dashboard.sh --port 8098      # starts with TIFFs already in data/bunte-geotiff/
pixi run dashboard                    # starts with the same default TIFF pair
pixi run dashboard other.tif --port 8098
pixi run dashboard other.tif --design surface.xml   # optional LandXML overlay
pixi run dashboard newer.tif --before older.tif     # compare any two georeferenced TIFFs
```

The default pair is the 2026-11-05 and 2026-01-15 K158 orthophotos under `data/bunte-geotiff/`. The dashboard opens in **Swipe** mode. `scripts/dashboard.sh --download-data` downloads only these two rasters; without the option, the script expects them to be present already. For another pair, pass the newer TIFF as `src` and the older one with `--before`.

On a remote machine, forward the port (VS Code → **Ports** → `8097`). The default method loads in the background. The menu also offers **OpenAI Vision · GPT-5.4 mini**; set `OPENAI_API_KEY` in the server environment before choosing it. The method selection is per browser session.

### OpenStreetMap road graph

The OSM guide uses mapped centerlines to focus road-mask segmentation and fill short
vehicle gaps where image road pixels connect across an OSM corridor. It does not split the
detected road area into separate stretches.

The workspace already includes an OSM graph for the November K158 survey, so start with:

```bash
pixi run -e sam3 dashboard --roads data/roadgraph/k158-osm --port 8103
```

To create or refresh that reference graph, build the OSM graph only. This does not run the
road segmentation model:

```bash
pixi run -e sam3 roadgraph osm data/bunte-geotiff/*261105*.tiff --out data/roadgraph/k158-osm
pixi run -e sam3 dashboard --roads data/roadgraph/k158-osm --port 8103
```

The builder queries OSM through Overpass, uses OSMnx to preserve road junctions and way IDs,
and clips centerlines to the GeoTIFF's rectangular extent in EPSG:25832. Give the builder
`--osm-xml path/to/extract.osm` to reuse a snapshot or work offline. For example, the OSM map
API provides an extract covering the K158 site.

```bash
mkdir -p data/roadgraph/k158-osm
curl -fL 'https://api.openstreetmap.org/api/0.6/map?bbox=7.340,53.071,7.388,53.102' \
  -o data/roadgraph/k158-osm/source.osm
pixi run roadgraph osm data/bunte-geotiff/*261105*.tiff --out data/roadgraph/k158-osm \
  --osm-xml data/roadgraph/k158-osm/source.osm
```

The dashboard starts with **SAM 3** when an OSM guide is available. SAM 3 is prompted for asphalt
pavement and its visible outer edge. Segmentation uses a fixed 10 cm/px scale, independent of map zoom. Each
registered method processes visible chips in batches and caches results. With OSM guidance enabled, every inference method only
processes visible chips within 10 m of an OSM centerline; it does not run coarse preview passes or
process adjacent chips ahead of the view. The guide can fill short gaps beneath detected vehicles
where the image road mask connects across the mapped corridor. Roads absent from the OSM graph are
not searched. Choose **OSM reference graph** in the Model menu to inspect mapped centerlines and
construction ways. The graph can include features outside valid survey imagery and reflects OSM
coverage and tagging at extraction time. Image detections remain the source of the road mask and
area measurement. [OpenStreetMap attribution and license](https://www.openstreetmap.org/copyright)

## Using it

See [METHODS.md](METHODS.md) for the provider contract and steps to add another segmentation method.

| Action | How |
|---|---|
| Move | drag, arrow keys or `W` `A` `S` `D` (`Shift` for bigger steps), or click the small overview map |
| Zoom | wheel, double click, `+` `−`; `0` shows the whole raster |
| Show or hide the road mask | the checkbox or `H`; adjust **opacity** with the slider |
| Filter | the **minimum score** slider (0.30 to 0.95, instant) |
| Choose a segmentation method | SAM 3 runs locally; OpenAI Vision · GPT-5.4 mini returns approximate road areas |
| Compare surveys | choose **Swipe**, **Latest**, **Earlier**, or **Difference**; drag the swipe handle or use its slider |
| Share a place | the address bar holds `#E=…&N=…&width=…` (EPSG:25832 metres) |

**Difference** colors larger RGB changes amber to make them easier to spot. It is an imagery comparison, not a construction-change measurement: lighting, shadows, and seasonal appearance can also change between flights. The map marks areas without shared imagery with a hatch.

Dashed squares mark visible chips still being segmented. Only a chip's completed fixed-scale mask is shown; masks stay in memory, so revisiting a place reuses cached results. The overview map shows road found so far.

## Road graph (precomputed)

Instead of segmenting the area in view, one batch run can build a **road graph of the whole orthophoto**: stable *stretches* (cut at junctions and turns) with a length, mean width, area and score each, no dependence on chip edges, and kept on disk.

```bash
O=data/bunte-geotiff/24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff
X=data/bunte-geotiff/K158N-DGM-OKD-V2.xml
pixi run roadgraph build $O --out data/roadgraph/k158 --design $X    # GPU; about 12 minutes on an L4
pixi run roadgraph design $O data/roadgraph/k158 --design $X         # add the design comparison to a built graph (no GPU, 1 minute)
pixi run dashboard --roads data/roadgraph/k158 --design $X
```

| Option of `build` | Effect |
|---|---|
| `--levels 16,4`, `--level 2\|4\|8` | coarse level finds roads, fine level draws them |
| `--veto pixel\|component\|none` | how coarse support filters fine road (default: per pixel) |
| `--no-trace` | do not follow roads from open ends |
| `--close-m`, `--hole-m2`, `--min-width-m`, `--min-area-m2` | mask cleaning |
| `--design FILE.xml` | compare with the planned pavement (below) |
| `--clip-to FILE.xml`, `--clip-buffer-m` | keep only road within a design mesh: quantities of the project alone |
| `--window x0,y0,x1,y1`, `--resume` | part of the raster; continue an interrupted run |

Output folder: `graph.json` (read by the dashboard), `road_graph.gpkg` (layers `stretches`, `centrelines`, `nodes`, in EPSG:25832), `labels.tif`, `road_mask.tif` (2 = bridged gap), `confidence*.tif`, `agreement.tif`, `stats.json`, `trace_log.json`.

### Design surfaces (LandXML from RIB Civil CAD)

`--design` takes the mesh of the **finished pavement**, for K158 `K158N-DGM-OKD-V2.xml`. The road graph is not changed; added are:

- per stretch `design_share` (part lying on the planned pavement) and `design_area_m2`;
- totals in `stats.json`: planned pavement, how much is seen as road, road outside the design;
- `design.tif` (1 planned and seen, 2 planned and not seen, 3 road outside) and the GeoPackage layer `design_not_seen`;
- in the dashboard, the share in the banner and hover text and the filter **only roads on the planned pavement**.

"Not seen" mixes unbuilt pavement with pavement the model missed (narrow paths, shadows); "seen" does not mean paved or accepted, and a bridge deck counts as road for a planned road below it. The K158 OKD mesh does not cover the bridge deck itself, so `--clip-to` with it cuts the road on the bridge.

That OKD is the pavement surface and EP the earthwork formation is inferred from the meshes, not documented by the supplier: 99.9 % of OKD slopes under 9 %, EP includes embankments and lies a median 0.50 m below OKD, and the OKD outline follows the new pavement edges in the 2026-11-05 orthophoto. Neither file holds alignments or named lines.

### Road graph limits

- Model output measured on a mask, not surveyed quantities; accuracy has not been measured.
- On the full K158 run with default settings: bare fields and the railway are detected as road; a narrow verge between road and cycle path gets filled in (`--close-m`, `--hole-m2`), which breaks some straight roads into short stretches; the pixel veto drops road the coarse level cannot see.

## How it works

- Each provider returns a shared confidence mask and may return instance labels or occlusions. SAM 3 uses an asphalt-pavement prompt. OpenAI Vision · GPT-5.4 mini returns approximate polygons, which the adapter rasterizes into the shared mask format.
- **Turns always start a new instance, whichever model is used.** Whatever the model returns, `turns.py` cuts each instance on its skeleton: wherever the centre line has bent more than 30 degrees from where the stretch began (a sharp corner or a long gradual bend), and at every junction. Stretches under 8 m are absorbed by a neighbour. The cut only relabels pixels; confidence and the road/not-road decision are untouched. Tune with `TurnConfig(turn_deg=..., min_len_m=...)`, or `Analyzer(..., split_turns=False)` for raw model instances.
- **Each instance has its own colour, and a road keeps it across chips.** `tracker.py` joins instances of neighbouring chips (same detail level) that meet at the shared edge with headings within `turn_deg`, so a road crossing a chip edge stays one track with one id and one colour. Track ids are the page colours (golden-angle hue, so neighbours differ).
- `/api/tracks?model=<id>` returns tracks for the selected provider; `/api/tracks.geojson?model=<id>` returns the centre lines as GeoJSON. Lengths are along the centre line of the segmented area, not surveyed quantities.
- **Add a method** by implementing the `RoadModel` contract in `harness.py` and registering it in `register_segmenters()`; `METHODS.md` documents the output format, metadata, and registration steps.
- The raster is cut into a fixed grid of **chips** of 1008 × 1008 model pixels at 10 cm/px. Map zoom changes which chips are visible, not the segmentation scale.
- Only the central 756 × 756 pixels of each result are kept (75.6 m square); these cores tile the raster without overlap, and the surrounding 12.6 m margin gives the model context.
- One worker processes one visible chip at a time. Results are cached by chip and reused when revisiting a place. With the OSM guide enabled, only chips near mapped centerlines are queued.

## Limits

- **Road proposals are unchecked model output, not quantities.** No accuracy has been measured: there are no road labels yet.
- Model instance IDs are local to each chip; the tracker joins them across edges only within one detail level, and judges a bend spread over a chip edge only by the heading at the edge. Results can still step at square edges.
- Cycle paths and side tracks may be missed; coarse levels can miss narrow roads. Vehicles, shadows, and trees can obscure road surfaces.
- OpenAI Vision uses approximate polygon coordinates. Selecting it sends the analyzed image chips to OpenAI. SAM 3 keeps imagery local.
- Live results are lost when the server stops, with no export; use the road graph for files and area figures.
- One viewer at a time: with two tabs, the latest request steers the analysis.
- 8-bit rasters only. Without a GPU, SAM 3 runs on the CPU, which is far slower (not tried).

The server binds to `127.0.0.1`, refuses other Host names, loads no outside scripts and writes no files (only the `roadgraph` command writes).

## Files

`raven_dashboard/road_tracking/`: `grid.py` (fixed-scale chips), `analyzer.py` (provider queue and mask cache), `detector.py` (built-in SAM 3 and OpenAI Vision providers), `turns.py` (optional turn splitting), `tracker.py` (track ids, quantities, GeoJSON), `harness.py` (provider contract and adapters). `raven_dashboard/`: `design.py` (LandXML lines and meshes), `server.py` (tiles, masks and API), `web/index.html` (the page). `roadgraph/`: `mosaic.py`, `multiscale.py`, `clean.py`, `skeleton.py`, `graph.py`, `stretches.py`, `assign.py`, `trace.py`, `planned.py` (design comparison), `export.py`, `roads.py` (loaded graph), `pipeline.py`, `report.py` (overlays and comparison).

### Measure newly detected road area

Start the dashboard with both orthophotos. In the Survey comparison panel, draw a cut across the
displayed asphalt mask, click the side to include, then draw a second cut across the road. The mask
edge closes the sides of the selected region. Add more cuts to move the far boundary, then click
**Finish region** and **Calculate area in region**. The selected inference method segments both surveys at
the shared analysis scale. The page shows progress while it builds the two road masks, then
reports the road area in each survey, newly detected area, area no longer
detected, net area change and shared image coverage inside the selected region.

```sh
pixi run -e sam3 dashboard
```

The **Newly detected road** view highlights pixels classified as road only in the
latest survey. Both orthophotos must cover a pixel for it to contribute. Swipe
lets you check apparent additions near existing pavement, where alignment or
segmentation differences can affect the estimate. Resurfacing an existing road
does not add to its detected footprint.

For a precomputed comparison, pass `--before-mask` and `--after-mask` when
starting the dashboard. The default K158 mask paths are
`data/roadgraph/k158-260115/road_mask.tif` and
`data/roadgraph/k158-261105/road_mask.tif`.
