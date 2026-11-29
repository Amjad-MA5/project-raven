# dashboard

Navigate the K158 orthophotos in the browser while the selected model proposes **road instances** in the area you are viewing. One instance represents a continuous road stretch; a turn or junction starts a new instance. The rasters are read by window through [`tif-loader`](../tif-loader/README.md).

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

On a remote machine, forward the port (VS Code → **Ports** → `8097`). SAM 3 loads in the background. The Model menu also offers **OpenAI Vision · GPT-5.4 mini**; set `OPENAI_API_KEY` in the server environment before choosing it. The model selection is per browser session.

### OpenStreetMap road graph

Build a mapped centerline graph for the November K158 orthophoto and use it to guide SAM 3.

```bash
pixi run roadgraph osm data/bunte-geotiff/*261105*.tiff --out data/roadgraph/k158-osm
pixi run dashboard --roads data/roadgraph/k158-osm --port 8103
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

The dashboard starts in **SAM 3 with OSM guide** mode. SAM 3 runs only at 10 cm/px for visible
chips near OSM roads. It does not analyze coarse zoom levels or adjacent chips ahead of the view.
It matches detected road stretches to nearby OSM edges and uses those edge IDs to keep matched stretches joined across image chips.
SAM 3 also detects cars, vans, trucks and buses. Their pixels are removed from the road result,
then filled as road where the image road mask connects across a short gap inside a matched OSM
corridor. Choose **OSM reference graph** in the Model menu to inspect mapped centerlines
and construction ways. The graph can include features outside valid survey imagery and reflects
OSM coverage and tagging at extraction time. Unmatched image detections are retained. Road width
and pavement area still come from the imagery segmentation. [OpenStreetMap attribution and license](https://www.openstreetmap.org/copyright)

## Using it

| Action | How |
|---|---|
| Move | drag, arrow keys or `W` `A` `S` `D` (`Shift` for bigger steps), or click the small overview map |
| Zoom | wheel, double click, `+` `−`; `0` shows the whole raster |
| Show or hide road instances | the checkbox or `H`; adjust **opacity** with the slider |
| Filter | the **minimum score** slider (0.30 to 0.95, instant) |
| Choose a road model | SAM 3 runs locally; OpenAI Vision · GPT-5.4 mini returns polygon proposals |
| Compare surveys | choose **Swipe**, **Latest**, **Earlier**, or **Difference**; drag the swipe handle or use its slider |
| Share a place | the address bar holds `#E=…&N=…&width=…` (EPSG:25832 metres) |

**Difference** colors larger RGB changes amber to make them easier to spot. It is an imagery comparison, not a construction-change measurement: lighting, shadows, and seasonal appearance can also change between flights. The map marks areas without shared imagery with a hatch.

Dashed squares are areas still being segmented; until one is ready, it shows what another detail level found there. Masks stay in memory, so going back to a place is immediate. The overview map shows road found so far.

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

## Road markings (detector in the background)

Danny's road-marking detector (`roadmarks`, YOLO11n trained on arrows at 5 cm) runs in the background from the
moment the server starts, on both surveys, whatever road model is selected. In **Swipe**, the earlier survey's
boxes are drawn left of the divider and the latest survey's on the right. The **Road markings** panel shows the
counts per survey, in total and in the view, how far the scan has got, a score slider (default 0.60; the detector
keeps everything from 0.25) and **M** to show or hide the boxes. Hovering over a box shows its class, score and date.

```bash
pixi run -e detect dashboard-detector --port 8097        # or: scripts/dashboard_detector.sh --port 8097
```

Everything comes from this repository: the detector is `detection/roadmarks`, and the environment is pixi's
`detect` (PyTorch, SAM 3, ultralytics; `pixi install -e detect`, several GB). `PYTHON=/path/to/python` runs an
existing environment with those packages instead. Two kinds of files are not in git and must be put in place:

- **The detector weights:** `data/detection/weights/arrows-v2.pt` (YOLO11n arrows at 5 cm, raven's
  `outputs/detection/runs/v2_n_bal/weights/best.pt`), or `MARKS_WEIGHTS=...`.
- **The orthophotos:** under `data/bunte-geotiff/` or `data/raw/challenges/eyes-in-the-sky/orthophotos/`, or
  `MARKS_LATEST=...` / `MARKS_EARLIER=...`. From the private dataset, with an account that has access:
  `pixi run hf auth login`, then `pixi run hf download svaichu/bunte-geotiff --repo-type dataset --local-dir
  data/bunte-geotiff --include "*GeoTIFF*"`.

**Road map: the dashboard's own segmentation.** By default (`--marks-roi live`) the detector looks only at the road
that the selected segmentation model has found so far, so it gives no hits on yards, fields or parked cars off the
road:

- Every chip segmented with the selected model, at score 0.5 or more (`--marks-roi-score`), is painted onto a
  0.4 m grid and grown by 1.5 m.
- The model sees only those pixels; the rest is blacked out. A box counts only if its centre is on that map.
- The map grows while you look along the road, because the analyzer also segments the chips around each view.
  Newly reached tiles are scanned, tiles whose road changed are scanned again, and the counts follow.
- Switching the model switches the map. Boxes off the new map disappear.
- Until a model has segmented some road, the panel says it is waiting.
- The earlier survey uses the same map (the latest survey's road), since the dashboard segments the latest raster.
- The counts therefore cover only the road segmented so far. They are not a whole-site figure until the whole road
  has been segmented.
- The precomputed road graph (`--roads`) is not used as a road map.
- A fixed road map works too: `MARKS_ROI=<raster (>0 = road) or polygons>` (and `MARKS_ROI_EARLIER`). For example,
  `outputs/segmentation/latest/pavement.tif` reproduces the batch detections in
  `outputs/detection/detections/dated/` (172 boxes on 2026-11-05). On that site-wide pavement map it also finds
  cars and pallets in paved yards.

Other options: `--marks-scale` (downsampling, default 2 as in training and the batch runs), `--marks-gsd 0.05`
(read each raster at 5 cm instead of a fixed scale), `--marks-conf` (lowest score kept, 0.25).

`GET /api/marks/export?date=latest|earlier[&score=]` returns every box of one survey in world coordinates, with
the orthophoto's file name and size, the road map and the scan state. The processing API (`processing-api/` on
`main`, pipeline `k158` with `"source": "dashboard"`) takes its counts from there instead of scanning again.

**Cost.** The site-wide pavement map has 1,627 + 2,112 tiles: about 7 minutes for both surveys on one RTX 4090. A
live map costs time only for the road segmented so far. Results stay in memory; nothing is written.

**Limits.** These are unchecked model output: arrows only, trained on K158 (test AP 0.85, precision 1.00, recall
0.79 at score 0.6). On 2026-01-15 (2.1 cm/px) the counts depend on the downsampling: the same site-wide map gives
145 boxes at scale 2 and 105 at 5 cm, against 119 in the batch run, so treat January counts with care.

## How it works

- SAM 3 uses the prompt `road segment: one continuous stretch between turns or junctions` and preserves its returned instance masks. The OpenAI option asks GPT-5.4 mini for one polygon per road stretch, splitting at turns and junctions, then rasterizes those polygons. The OpenAI polygons are approximate; this model is not a pixel-mask segmenter.
- **Turns always start a new instance, whichever model is used.** Whatever the model returns, `turns.py` cuts each instance on its skeleton: wherever the centre line has bent more than 30 degrees from where the stretch began (a sharp corner or a long gradual bend), and at every junction. Stretches under 8 m are absorbed by a neighbour. The cut only relabels pixels; confidence and the road/not-road decision are untouched. Tune with `TurnConfig(turn_deg=..., min_len_m=...)`, or `Analyzer(..., split_turns=False)` for raw model instances.
- **Each instance has its own colour, and a road keeps it across chips.** `tracker.py` joins instances of neighbouring chips (same detail level) that meet at the shared edge with headings within `turn_deg`, so a road crossing a chip edge stays one track with one id and one colour. Track ids are the page colours (golden-angle hue, so neighbours differ).
- `/api/tracks?model=sam3` returns every track (id, pieces, length m, area m2, mean score, centre lines in EPSG:25832); `/api/tracks.geojson?model=sam3` returns the centre lines as GeoJSON. Lengths are along the centre line of the segmented area, not surveyed quantities.
- **Any model plugs in** via `harness.py`: `load()` plus `segment(rgb, floor) -> RoadSegmentation`, or subclass `PolygonRoadModel` and return outlines from `propose()`. `check_model(model)` validates an adapter before it goes into `Analyzer(..., segmenters={"name": model})`; set `display_name` for the model menu.
- The raster is cut into a fixed grid of **chips** of 1008 × 1008 model pixels at 5, 10, 20 or 40 cm/px. **auto** picks the level from the size of the view (zoomed right out, 40 cm/px); fix it with the **detail** menu.
- Only the central 756 × 756 pixels of each result are kept (38, 76, 152 or 305 m). These squares tile the raster without overlap; the surrounding margin gives the model context.
- One worker processes one chip at a time. The newest view goes to the front, nearest the centre first; when the view is finished, the surrounding chips are done ahead.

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

`raven_dashboard/road_tracking/`: `grid.py` (chips), `analyzer.py` (queue and mask cache), `detector.py` (SAM 3 and OpenAI Vision providers), `turns.py` (split at turns and junctions), `tracker.py` (track ids across chips, quantities, GeoJSON), `harness.py` (plug in any model). `raven_dashboard/`: `marks.py` (road-marking detector in the background), `live_roi.py` (live road map), `design.py` (LandXML lines and meshes), `server.py` (tiles, masks and API), `web/index.html` (the page). `roadgraph/`: `mosaic.py`, `multiscale.py`, `clean.py`, `skeleton.py`, `graph.py`, `stretches.py`, `assign.py`, `trace.py`, `planned.py` (design comparison), `export.py`, `roads.py` (loaded graph), `pipeline.py`, `report.py` (overlays and comparison).
