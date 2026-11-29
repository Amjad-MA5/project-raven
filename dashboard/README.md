# dashboard

Navigate the K158 orthophoto in the browser while SAM 3 segments the **road** in the area you are looking at. The raster is read by window through [`tif-loader`](../tif-loader/README.md).

```bash
pixi install -e sam3                  # once: PyTorch + Transformers
pixi run hf auth login                # once: a token with access to svaichu/bunte-geotiff and facebook/sam3
pixi run hf download svaichu/bunte-geotiff --repo-type dataset --local-dir data/bunte-geotiff   # once: about 17 GB
pixi run dashboard                    # 2026-11-05 K158 orthophoto on http://127.0.0.1:8097/
pixi run dashboard other.tif --port 8098
pixi run dashboard other.tif --design surface.xml   # draw the lines of a LandXML surface
pixi run dashboard newer.tif --before older.tif     # compare any two georeferenced TIFFs
```

`scripts/dashboard.sh` does these steps in one go. The default raster is `data/bunte-geotiff/24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff`. When the 2026-01-15 TIFF is also present in `data/bunte-geotiff/`, the dashboard opens in **Swipe** mode with both dates; for another pair, pass the newer TIFF as `src` and the older one with `--before`.

On a remote machine, forward the port (VS Code → **Ports** → `8097`). The map works at once; SAM 3 loads in the background (about 20 s on the Colab VM with the weights already downloaded).

## Using it

| Action | How |
|---|---|
| Move | drag, arrow keys or `W` `A` `S` `D` (`Shift` for bigger steps), or click the small overview map |
| Zoom | wheel, double click, `+` `−`; `0` shows the whole raster |
| Show or hide the road | the checkbox or `H`; **opacity** slider |
| Filter | the **minimum score** slider (0.30 to 0.95, instant) |
| Compare surveys | choose **Swipe**, **Latest**, **Earlier**, or **Difference**; drag the swipe handle or use its slider |
| Show or hide the design lines | the checkbox or `O` |
| Share a place | the address bar holds `#E=…&N=…&width=…` (EPSG:25832 metres) |

**Difference** colors larger RGB changes amber to make them easier to spot. It is an imagery comparison, not a construction-change measurement: lighting, shadows, and seasonal appearance can also change between flights. The map marks areas without shared imagery with a hatch.

Dashed squares are areas still being segmented; until one is ready, it shows what another detail level found there. Masks stay in memory, so going back to a place is immediate. The overview map shows all road found so far.

## How it works

- On an Ampere or newer GPU (such as an L4), the vision encoder runs with FlashAttention-2; the status line says so. On older GPUs (such as a T4) or without the `flash-attn` package, it uses PyTorch's SDPA. The other parts of SAM 3 always use SDPA, because their masks came out wrong with FlashAttention-2 (Transformers 5.24.1). On the L4, both take about 0.26 s per chip.
- The raster is cut into a fixed grid of **chips** of 1008 × 1008 model pixels at 5, 10, 20 or 40 cm/px. **auto** picks the level from the size of the view (zoomed right out, 40 cm/px); fix it with the **detail** menu.
- SAM 3 gets the text prompt `road`. The score of a pixel is that of the best road mask covering it.
- Only the central 756 × 756 pixels of each mask are kept (38, 76, 152 or 305 m). These squares tile the raster without overlap; the surrounding margin gives the model context.
- One worker segments one chip at a time. The newest view goes to the front, nearest the centre first; when the view is finished, the surrounding chips are done ahead.

## Design lines (orange)

With the default orthophoto, the lines of `data/bunte-geotiff/K158N-DGM-OKD-V2.xml` are drawn if the file is there: the surface's outer edges and holes (thick) and its breaklines (thin; thinner still when zoomed out). OKD appears to be the planned finished pavement surface (the dataset does not define the name). It shows the **plan, not what has been built**, and the file does not say which line is a pavement edge, a lane division or a kerb. Only the position seen from above is drawn, not the height. The file declares no coordinate system; the raster's (EPSG:25832) is assumed.

## Limits

- **Masks are unchecked model output, not quantities.** No accuracy has been measured: there are no road labels yet.
- Cycle paths and side tracks are sometimes missed, and results differ between detail levels. Coarse levels miss narrow roads.
- Vehicles on the road are usually left out of the mask, and so is road hidden by shadows or trees where the model does not see it.
- Masks of neighbouring squares are computed separately, so a road can step or stop at a square's edge.
- Results are lost when the server stops. There is no export and no area figure.
- One viewer at a time: with two tabs, the latest request steers the analysis.
- 8-bit rasters only. Without a GPU, SAM 3 runs on the CPU, which is far slower (not tried).

The server binds to `127.0.0.1`, refuses other Host names, loads no outside scripts and writes no files (data terms, see the [root README](../README.md)).

## Files and tests

`raven_dashboard/`: `grid.py` (chips), `analyzer.py` (queue and mask cache), `detector.py` (SAM 3), `design.py` (LandXML lines), `server.py` (tiles, masks and API), `web/index.html` (the page).

```bash
pixi run test-dash                    # synthetic GeoTIFF and a stand-in segmenter: no GPU, no network, no partner data
```
