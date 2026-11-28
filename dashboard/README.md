# dashboard

Navigate the K158 orthophoto in the browser while SAM 3 segments the **road** in the area you are looking at. The raster is read by window through [`tif-loader`](../tif-loader/README.md).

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
| Show or hide the road | the checkbox or `H`; **opacity** slider |
| Filter | the **minimum score** slider (0.30 to 0.95, instant) |
| Share a place | the address bar holds `#E=…&N=…&width=…` (EPSG:25832 metres) |

Dashed squares are areas still being segmented; until one is ready, it shows what another detail level found there. Masks stay in memory, so going back to a place is immediate. The overview map shows all road found so far.

## How it works

- The raster is cut into a fixed grid of **chips** of 1008 × 1008 model pixels at 5, 10, 20 or 40 cm/px. **auto** picks the level from the size of the view (zoomed right out, 40 cm/px); fix it with the **detail** menu.
- SAM 3 gets the text prompt `road`. The score of a pixel is that of the best road mask covering it.
- Only the central 756 × 756 pixels of each mask are kept (38, 76, 152 or 305 m). These squares tile the raster without overlap; the surrounding margin gives the model context.
- One worker segments one chip at a time. The newest view goes to the front, nearest the centre first; when the view is finished, the surrounding chips are done ahead.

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

`raven_dashboard/`: `grid.py` (chips), `analyzer.py` (queue and mask cache), `detector.py` (SAM 3), `server.py` (tiles, masks and API), `web/index.html` (the page).

```bash
pixi run test-dash                    # synthetic GeoTIFF and a stand-in segmenter: no GPU, no network, no partner data
```

## TIFF bounding-box annotator

### Set up

Use a Linux x86-64 machine with Git, Pixi, and read access to the survey files. To get this branch in a
separate folder, run the following once. If you already have the annotator worktree on the K158 machine,
start with `cd /root/project-raven-annotator` and skip the clone.

```bash
git clone --branch feature/tiff-box-annotation --single-branch https://github.com/Amjad-MA5/project-raven.git project-raven-annotator
cd project-raven-annotator
pixi install --locked -e default
```

If Pixi is installed under your home directory and your shell cannot find it, run
`export PATH="$HOME/.pixi/bin:$PATH"`. The default environment supports labeling and comparison.
The optional live road overlay uses `pixi run -e sam3 annotate` with the SAM 3 model available.

### Launch

For one local 8-bit TIFF, run `pixi run annotate /absolute/path/to/latest.tif`. To compare surveys, add
`--before /absolute/path/to/earlier.tiff`. Comparison uses the CRS and transform in each GeoTIFF.
Both commands run from the annotator repository root.

On the K158 machine, this opens the November 5 survey together with the January 15 survey:

```bash
cd /root/project-raven-annotator
export PATH="$HOME/.pixi/bin:$PATH"
surveys=/root/project-raven/data/raw/challenges/eyes-in-the-sky/orthophotos
pixi run annotate "$surveys/K158_2026-11-05.tif" \
  --before "$surveys/24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
```

Open [the annotator](http://127.0.0.1:8098/) in your browser. On a remote machine, forward port
`8098` using the VS Code **Ports** tab, or run `ssh -N -L 8098:127.0.0.1:8098 user@server`
from your laptop. Keep the server terminal open while labeling and press Ctrl+C there to stop it.
The server accepts `--port` if you need another port. The original dashboard command is `pixi run dashboard` on port 8097.

### Label and save

In **Label** mode, click an object to center a box on it. Drag a corner or edge handle to resize the box.
Drag the **round handle** above the selected box to rotate it around its center, or enter an angle in
**Rotation (°)** and press Enter. Positive angles turn clockwise. The square handles resize along the
box’s rotated edges. At an image boundary, the editor shifts the center just enough to keep all corners inside.
The next click uses the last resized dimensions. Click a box to select it, drag its body to move it, or press
**Delete** to remove it. Scroll to zoom, click the overview to jump, or switch to **Navigate** to drag the map.

Use **+ New class** to add a name to this TIFF. It becomes the **Class for new boxes**.
Each new box displays its class on the map. To label an existing box, click it and change
**Selected box class**. Choose **Unassigned** to clear its label. The saved JSON includes a
`classes` list and a `class` field on each assigned box. Older annotations open as unassigned.

Completed edits autosave to the JSON file printed at startup, under the Git-ignored `dashboard/labels/` directory.
Use `--labels-dir /path/to/labels` to choose a different directory. Reopen the same TIFF with the same labels
directory to resume. The image key includes the resolved TIFF path, size, and modification time.
Each box stores a stable ID, integer `width` and `height`, and the top-left position `x`, `y` before rotation,
all in original raster pixels. Its optional `angle` is clockwise degrees around the center
`(x + width/2, y + height/2)`. A missing angle means 0°. Positions can be fractional after rotation or resizing. If a save fails, keep the tab open,
address the reported error, and click **Retry**.

### Compare two surveys

**Swipe** shows the earlier flight on the left and the latest on the right. Drag the divider on the map or use
the slider in **Survey comparison**. Switch to **Earlier** or **Latest** to see either date across the whole map.
Both surveys use the latest TIFF's map grid. Pan, zoom, boxes, and class labels stay registered as you switch.

**Difference** blends stronger RGB changes toward amber over a dim grayscale view of the latest survey.
Hatching marks pixels without valid imagery from both dates. Compare highlighted features in Swipe to identify
construction: shadows, seasonal vegetation, lighting, and small survey offsets can also produce color change.
Boxes and classes save against the latest survey, including while reviewing earlier imagery.
