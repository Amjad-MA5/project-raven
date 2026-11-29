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

### SegFly + 3D (raven engine)

The Model menu also lists **SegFly + 3D (raven engine)**. It runs the raven surface-fusion pipeline (`raven/surface_fusion.py` on branch `danny`) on every chip you look at:

1. SegFly-Firefly (DINOv3 ViT-B/16) labels the orthophoto at about 2.5 cm/px as asphalt, gravel, bare soil, vegetation or other. Coarse detail levels are read at most 4096 px per chip, so 20 and 40 cm/px chips run at about 5 and 10 cm/px. Pixels it calls vehicle or truck are removed from the road.
2. The cleaned flight surface of the raster's survey date and the EP/OKD layer model are sampled from raven's 0.5 m grid. raven's `fuse` crosses material and height into a build state per pixel: asphalt finished, partial package, base complete, subgrade reached, side states, and review cases.
3. **Road** = visibly paved pixels. On the planned pavement (OKD), a paved pixel counts only where its height lies inside the asphalt layer. Paved-looking pixels at the unbound-base top, below the asphalt package or above design are vetoed. Outside the design corridor and on the bridge there is no height reference, so paved pixels stay road, unchecked.

```bash
RAVEN_ROOT=/path/to/project-raven scripts/dashboard_segfly3d.sh            # SegFly + 3D first in the menu
RAVEN_ROOT=/path/to/project-raven scripts/dashboard_segfly3d.sh other.tif --raven-date 2026-01-15 --port 8098
```

New machine: follow [SEGFLY3D_SETUP.md](SEGFLY3D_SETUP.md) (weights, data, cached grids, one-command check). The script runs the dashboard in raven's pixi `detect` environment (PyTorch) and passes `--raven`. If no raster is given and `data/bunte-geotiff/` is missing, it uses raven's own orthophotos: 2026-11-05, compared with 2026-01-15. The raven checkout needs its cached grids (`pixi run python -m raven ingest`) and the SegFly-Firefly and DINOv3 clones under `surface_fusion.model_dir` in `config/raven.yaml`. The flight date comes from the raster's file name (`…_261105_Bestand…` or `…2026-11-05…`); `--raven-date` overrides it. Without `--raven` (or `RAVEN_ROOT`) the entry is still listed, and choosing it explains how to start.

With this model, **colour by build state (B)** paints raven's fused states (the colours of `raven fuse`) and outlines the road in white. The legend lists the area of each state found so far at the current detail level. The banner shows road that was height-checked on the planned pavement, road elsewhere, and paved-looking area vetoed by height. Hover a pixel for its state. Loading takes about 15 s on an RTX 4090 (models and flight heights); a 5 cm/px chip takes a few seconds. Like `raven fuse`, the results are informational (raven assumptions V4, V5, V7 and T2) and do not feed billed quantities. SegFly is CC BY-NC-SA 4.0.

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

- SAM 3 uses the prompt `road segment: one continuous stretch between turns or junctions` and preserves its returned instance masks. The OpenAI option asks GPT-5.4 mini for one polygon per road stretch, splitting at turns and junctions, then rasterizes those polygons. The OpenAI polygons are approximate; this model is not a pixel-mask segmenter.
- **Turns always start a new instance, whichever model is used.** Whatever the model returns, `turns.py` cuts each instance on its skeleton: wherever the centre line has bent more than 30 degrees from where the stretch began (a sharp corner or a long gradual bend), and at every junction. Stretches under 8 m are absorbed by a neighbour. The cut only relabels pixels; confidence and the road/not-road decision are untouched. Tune with `TurnConfig(turn_deg=..., min_len_m=...)`, or `Analyzer(..., split_turns=False)` for raw model instances.
- **Each instance has its own colour, and a road keeps it across chips.** `tracker.py` joins instances of neighbouring chips (same detail level) that meet at the shared edge with headings within `turn_deg`, so a road crossing a chip edge stays one track with one id and one colour. Track ids are the page colours (golden-angle hue, so neighbours differ).
- `/api/tracks?model=sam3` returns every track (id, pieces, length m, area m2, mean score, centre lines in EPSG:25832); `/api/tracks.geojson?model=sam3` returns the centre lines as GeoJSON. Lengths are along the centre line of the segmented area, not surveyed quantities.
- **Any model plugs in** via `harness.py`: `load()` plus `segment(rgb, floor) -> RoadSegmentation`, or subclass `PolygonRoadModel` and return outlines from `propose()`. A model that needs to know where the chip lies (SegFly + 3D) implements `segment_window(source, chip, rgb, valid, floor)` instead. It can return extra per-pixel uint8 maps in `RoadSegmentation.layers`, served at `/layer/<model>/<name>/<level>/<i>/<j>.png`, and running totals through `summary(level)`, which the page receives as `extra`. `check_model(model)` validates an adapter before it goes into `Analyzer(..., segmenters={"name": model})`; set `display_name` for the model menu.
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

`raven_dashboard/road_tracking/`: `grid.py` (chips), `analyzer.py` (queue and mask cache), `detector.py` (SAM 3 and OpenAI Vision providers), `segfly3d.py` (SegFly + 3D through the raven engine), `turns.py` (split at turns and junctions), `tracker.py` (track ids across chips, quantities, GeoJSON), `harness.py` (plug in any model). `raven_dashboard/`: `design.py` (LandXML lines and meshes), `server.py` (tiles, masks and API), `web/index.html` (the page). `roadgraph/`: `mosaic.py`, `multiscale.py`, `clean.py`, `skeleton.py`, `graph.py`, `stretches.py`, `assign.py`, `trace.py`, `planned.py` (design comparison), `export.py`, `roads.py` (loaded graph), `pipeline.py`, `report.py` (overlays and comparison).
