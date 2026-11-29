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
- Results are lost when the server stops. There is no export or area figure.
- One viewer at a time: with two tabs, the latest request steers the analysis.
- 8-bit rasters only. Without a GPU, SAM 3 runs on the CPU, which is far slower (not tried).

The server binds to `127.0.0.1`, refuses other Host names, loads no outside scripts and writes no files.

## Files

`raven_dashboard/`: `grid.py` (chips), `analyzer.py` (queue and mask cache), `detector.py` (SAM 3 and OpenAI Vision providers), `turns.py` (split at turns and junctions), `tracker.py` (track ids across chips, quantities, GeoJSON), `harness.py` (plug in any model), `design.py` (optional LandXML lines), `server.py` (tiles, masks and API), `web/index.html` (the page).
