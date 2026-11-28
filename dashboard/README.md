# dashboard

Navigate the K158 orthophoto in the browser while SAM 3 marks things of interest in the area you are looking at. The raster is read by window through [`tif-loader`](../tif-loader/README.md).

```bash
pixi install -e sam3                  # once: PyTorch + Transformers
pixi run hf auth login                # once: a token with access to facebook/sam3
pixi run dashboard                    # K158 orthophoto on http://127.0.0.1:8097/
pixi run dashboard other.tif --port 8098
```

On a remote machine, forward the port (VS Code → **Ports** → `8097`). The map works at once; SAM 3 loads in the background (about 20 s on the Colab VM with the weights already downloaded).

## Using it

| Action | How |
|---|---|
| Move | drag, arrow keys or `W` `A` `S` `D` (`Shift` for bigger steps), or click the small overview map |
| Zoom | wheel, double click, `+` `−`; `0` shows the whole raster |
| Choose what to look for | tick, remove or add text prompts (at most 16; English phrases such as `road roller`) |
| Filter | the **minimum score** slider (0.30 to 0.95, instant) |
| Inspect | click an outline, or a row of the list to centre on it; the list shows area in m² and score |
| Hide outlines | `H` |
| Share a place | the address bar holds `#E=…&N=…&width=…` (EPSG:25832 metres) |

Dashed squares are areas still being analysed (`3/10` = prompts done). Results stay in memory, so going back to a place is immediate. Zoomed far out, nothing new is analysed; markers show what was found there before.

## How it works

- The raster is cut into a fixed grid of **chips** of 1008 × 1008 model pixels at 2.5, 5 or 10 cm/px (25, 50 or 101 m). **auto** picks the finest level that suits the size of the view; fix it with the **detail** menu. Small things need fine detail; vehicles and piles were also found at 10 cm/px.
- Neighbouring chips overlap, and a chip only reports objects whose centre lies in its own core square, so an object in an overlap is listed once.
- One worker encodes each chip once and then runs one prompt at a time. The newest view goes to the front, nearest the centre first; when the view is finished, the surrounding chips are analysed ahead.
- When several prompts mark the same object (an excavator is also a `construction vehicle`), the page shows the best-scoring one.

## Limits

- **Detections are unchecked suggestions, not quantities.** No accuracy has been measured: there are no labels or reference quantities yet. `construction material` in particular also marks things such as churned soil.
- The area in m² is the mask's area in the image from above, cut off at the chip's edge. An object wider than the chip overlap (6, 13 or 25 m by level) can be cut off or listed twice.
- Results differ between detail levels, and are lost when the server stops. There is no export.
- One viewer at a time: with two tabs, the latest request steers the analysis.
- 8-bit rasters only. Without a GPU, SAM 3 runs on the CPU, which is far slower (not tried).

The server binds to `127.0.0.1`, refuses other Host names, loads no outside scripts and writes no files (data terms, see the [root README](../README.md)).

## Files and tests

`raven_dashboard/`: `grid.py` (chips), `analyzer.py` (queue and cache), `detector.py` (SAM 3), `geometry.py` (mask outlines), `server.py` (tiles and API), `web/index.html` (the page).

```bash
pixi run test-dash                    # synthetic GeoTIFF and a stand-in detector: no GPU, no network, no partner data
```
