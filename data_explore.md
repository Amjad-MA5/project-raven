# Data Exploration Guide – Eyes in the Sky (Johann Bunte)

> **For Claude Code.** Read this whole file before running anything.
> Your job is to **understand the data, not to build the solution.** At the end, write a report
> (`explore/REPORT.md`) that the team will use to decide how to build the solution. Then **stop**.

---

## 0. Context

- **Challenge:** turn drone flights over a road construction site into billable quantities.
  - Quantities: **counts** (manholes, drains/gullies, …), **lengths** (curbs, pipes, road edges), **volumes** (earthworks cut/fill, stockpiles).
  - **Change** between two flights (what was built / moved between date A and date B).
  - A **quantity report** for billing.
- **We received:** drone flights of a real site on several dates + **reference quantities** from Johann Bunte (ground truth).
- **Hardware:** remote Linux machine with an NVIDIA GPU.
- **Time pressure:** this is a 48 h hackathon. **Timebox exploration to ~2–3 hours.** Prefer quick, decisive findings over exhaustive analysis.

---

## 1. Rules (read carefully)

1. **Never modify, move or delete anything in the raw data folder.** Treat it as read-only. Write all outputs to `explore/`.
2. **The data is confidential (real construction site).** Do not upload it anywhere: no external APIs, no public repos, no Hugging Face. Do not commit data files to git (add `data/`, `explore/cache/` to `.gitignore`).
3. **Files may be huge** (orthophotos of several GB, point clouds with hundreds of millions of points):
   - **Never load a full-resolution orthophoto into memory.** Use `rasterio` windowed reads and decimated reads (`out_shape=`) or overviews.
   - Read point clouds in **chunks** (`laspy` `chunk_iterator`) or use `pdal info --summary` / header-only reads.
   - Check `free -h`, `df -h` and `nvidia-smi` first, and stay well within limits.
4. **Run long jobs inside `tmux`** and log to files in `explore/logs/`.
5. **Save every figure** to `explore/figs/` with a descriptive name. The team cannot see your screen.
6. **When something is unclear or surprising, write it down in "Open questions"** in the report. Don't guess silently.
7. **Do not start building the detection model, volume pipeline or report generator.** Small sanity tests are fine (e.g. a zero-shot detector on 5 tiles), but no solution engineering.

---

## 2. Setup

```bash
# Check the machine
nvidia-smi
free -h
df -h
python3 --version

# Environment (adjust if conda is available; conda is easier for PDAL/GDAL)
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install rasterio geopandas shapely pyproj numpy pandas scipy scikit-image \
            opencv-python-headless matplotlib tqdm openpyxl pdfplumber \
            "laspy[lazrs]" open3d exifread pillow
# Optional (only if needed later): ultralytics sahi torch torchvision
# PDAL is easiest via conda:  conda install -c conda-forge pdal python-pdal

python -c "import torch; print('CUDA:', torch.cuda.is_available())" 2>/dev/null || echo "torch not installed yet (fine for exploration)"

mkdir -p explore/{figs,logs,cache,samples}
```

Record the environment (GPU model, VRAM, RAM, disk, Python version) at the top of the report.

---

## 3. Step-by-step exploration

### Step 1 – Inventory (≈15 min)

Find the data folder (ask the user if not obvious; likely `data/` or `data/raw/`).

- Walk the folder tree and list **every file**: path, extension, size.
- Save as `explore/inventory.csv` and print a summary by extension (count, total size).
- Classify files:
  | Type | Typical extensions |
  |---|---|
  | Orthophoto | `.tif`, `.tiff`, `.jp2`, `.ecw` |
  | Elevation model (DSM / DTM / DEM) | `.tif` (single band, float) |
  | Point cloud | `.las`, `.laz`, `.ply`, `.e57`, `.xyz` |
  | Raw drone images | `.jpg`, `.JPG`, `.dng` (with EXIF/GPS) |
  | Vector / CAD | `.shp`, `.geojson`, `.gpkg`, `.dxf`, `.dwg`, `.kml`, `.xml` (LandXML) |
  | Reference quantities | `.xlsx`, `.csv`, `.pdf`, `.docx` |
  | Project files | `.psx` (Metashape), `.p4d` (Pix4D), ODM folders |
- **Group files by flight date.** Infer the date from the folder/file names or metadata. Produce a table: flight date → files.

**Key question to answer:** *Are we given processed products (orthophoto + DSM/point cloud) or only raw images?*
If **only raw images** → stop and report immediately (see Step 9). This changes the plan.

### Step 2 – Raster metadata (≈20 min)

For **every raster** (`rasterio.open`, header only):

- CRS (EPSG code), resolution / GSD (m/px), width × height, bounds, band count, dtype, nodata value, compression, tiled?, overviews present?
- For orthophotos: band meaning (RGB? RGBA? alpha as mask?).
- For elevation rasters: is it **DSM** (surface incl. machines/vegetation) or **DTM** (bare ground)? Look at names and values. Report min/max/mean height (on a decimated read, excluding nodata).

Save as `explore/raster_metadata.csv`.

Then for each flight:
- Make a **decimated thumbnail** (max ~2000 px on the long side) of the ortho → `explore/figs/ortho_<date>_thumb.png`.
- Make a **hillshade + colour-mapped height** thumbnail of the DSM → `explore/figs/dsm_<date>_thumb.png`.

**Check:**
- Do all flights share the **same CRS**? The same GSD? Are they on the **same pixel grid** (same transform + shape)?
- How much do their footprints overlap? Plot all flight boundaries on one figure → `explore/figs/footprints.png`. Compute the overlap area in m².

### Step 3 – Point clouds (≈20 min, if present)

For every point cloud (header + sampled read):
- Point count, bounds, CRS (from header/VLRs), point format, scales/offsets.
- Available dimensions: RGB? intensity? **classification** (ground = 2)? return number?
- Point density (points/m²) = count / footprint area.
- Classification histogram if present.
- Make a top-down density / height image from a random sample (e.g. 1–5 M points) → `explore/figs/pc_<date>_top.png`.

Note whether the point clouds and the DSMs seem to be the same data (DSM derived from point cloud?).

### Step 4 – Raw images (only if present, ≈10 min)

- Count images per flight; read EXIF for a sample: camera model, focal length, image size, GPS lat/lon/alt, timestamp.
- Estimate flight altitude and approximate GSD.
- Plot image GPS positions per flight → `explore/figs/raw_positions_<date>.png`.
- Note: are there GCP files (ground control points) or RTK/PPK flags?

### Step 5 – Reference quantities (≈20 min) ⭐ very important

Open every reference file (Excel → `pandas`/`openpyxl`, PDF → `pdfplumber`).

- List **every billing item**: ID / LV position, description (German is fine, add an English translation), unit (Stk/pcs, m, m², m³), quantity, which flight / date interval it refers to.
- Do the references have **locations** (coordinates, station/chainage, area names) or only totals?
- Classify each item by how it could be measured from drone data:
  | Item | Unit | Measurable from | Difficulty (1–5) | Notes |
  |---|---|---|---|---|
  | e.g. Schachtabdeckung | Stk | ortho detection | 2 | |
- Save as `explore/reference_items.csv` and put the table in the report.

**This table decides what we build.** Flag the items that are (a) easy and (b) high value.

### Step 6 – Alignment between flights (≈20 min) ⭐ very important

Change detection and volumes only work if flights line up. Measure it:

1. **Horizontal shift (ortho):** pick 5–10 windows spread across the overlap area that look *stable* (existing road, buildings, kerbs that exist in both flights). For each, read the same geographic window from flight A and B at the same resolution, convert to grayscale, and run `skimage.registration.phase_cross_correlation`. Report the shift in **metres** (dx, dy) per window and overall.
2. **Vertical offset (DSM):** compute DSM(B) − DSM(A) on a decimated common grid (resample if grids differ). Plot the histogram of differences → `explore/figs/dsm_diff_hist.png`. On stable areas the difference should be ≈ 0. Report median and NMAD (robust std) of the difference in areas with |diff| < 0.5 m.
3. Make a **difference map** (red = fill/raised, blue = cut/lowered, white ≈ 0) → `explore/figs/dsm_diff_<A>_<B>.png`. This is also our first "change" visual.

**Conclusion to write:** *Aligned well enough (< ~5 cm horizontal, < ~3–5 cm vertical)?* If not: how big is the offset, and is it a constant shift (easy) or a tilt/warp (harder)?

### Step 7 – Look at the target objects (≈30 min)

Goal: know how the objects look and how big they are in pixels, so we can choose tile size and model.

- Using the full-resolution ortho (windowed reads), **find and crop examples** of:
  - manhole covers (Schachtdeckel, round, roughly 60–80 cm diameter)
  - drain / gully grates (Straßenablauf / Gullydeckel, rectangular, roughly 30×50 to 50×50 cm)
  - curbs (Bordsteine), pipes, stockpiles, excavation areas, machines/vehicles
  - If references have locations, use them to find objects. Otherwise browse a grid of crops.
- Save crops to `explore/samples/<class>/` and a contact sheet → `explore/figs/object_examples.png`.
- Measure: **object size in pixels** at native GSD. Recommend a **tile size and overlap** for detection (e.g. 640 or 1024 px tiles, 20 % overlap).
- Note difficulties: shadows, occlusion by machines, covers under dirt/sand, look-alikes (round lids, utility covers, puddles), covers not yet installed in early flights.
- Check the **curb height step** in the DSM: take 2–3 profiles across a known curb and plot height vs. distance → `explore/figs/curb_profiles.png`. Is the ~10–15 cm step visible above the DSM noise?

### Step 8 – Quick sanity tests (optional, ≤20 min total)

Only if time allows and the GPU works:
- Run a zero-shot detector (e.g. OWLv2 or Grounding DINO via `transformers`) with prompts like *"manhole cover"*, *"storm drain grate"* on **5–10 tiles** that contain objects. Save visualisations → `explore/figs/zeroshot_*.png`. Report: does it find them at all? How many false positives?
- This is a feasibility check, **not** the solution.

### Step 9 – Write the report and stop

Write `explore/REPORT.md` with these sections:

```markdown
# Exploration Report – Eyes in the Sky

## TL;DR (5 bullets max)
## Environment (GPU, VRAM, RAM, disk)
## Data inventory (table: flight date → files, sizes, types)
## Processed vs raw (what we have; is photogrammetry needed?)
## Raster & point cloud metadata (CRS, GSD, grid, overlap)
## Alignment between flights (shift in m, vertical offset, verdict)
## Reference quantities (table of billing items + measurability + difficulty)
## Target objects (examples, pixel sizes, recommended tile size, pitfalls)
## Curb visibility in DSM (yes/no, profile evidence)
## Zero-shot sanity test (if run)
## Recommendations
   - Which quantities to tackle first (ranked by value × feasibility)
   - Detection approach + tile size
   - Volume approach (which areas, DSM vs DTM, masking needs)
   - Alignment fix needed? Which method?
   - Compute estimate (time per flight for detection / differencing)
## Open questions for Johann Bunte / the team
## Files produced (list of everything in explore/)
```

Then **stop and tell the user** the report is ready, with the TL;DR in your final message.

---

## 4. Useful code snippets

```python
# Decimated read of a huge raster (never load full-res)
import rasterio
from rasterio.enums import Resampling
with rasterio.open(path) as src:
    scale = 2000 / max(src.width, src.height)
    out_shape = (src.count, int(src.height * scale), int(src.width * scale))
    arr = src.read(out_shape=out_shape, resampling=Resampling.average)

# Read a geographic window at native resolution
from rasterio.windows import from_bounds
with rasterio.open(path) as src:
    win = from_bounds(xmin, ymin, xmax, ymax, transform=src.transform)
    crop = src.read(window=win)

# Pixel <-> world coordinates
row, col = src.index(x, y)
x, y = src.xy(row, col)

# Point cloud header + chunked read
import laspy
with laspy.open(path) as f:
    print(f.header.point_count, f.header.mins, f.header.maxs, f.header.parse_crs())
    for chunk in f.chunk_iterator(5_000_000):
        ...  # sample / aggregate

# Robust spread (NMAD) of DSM difference
import numpy as np
d = diff[np.isfinite(diff) & (np.abs(diff) < 0.5)]
nmad = 1.4826 * np.median(np.abs(d - np.median(d)))
```

---

## 5. Definition of done

- [ ] `explore/inventory.csv`, `explore/raster_metadata.csv`, `explore/reference_items.csv`
- [ ] Thumbnails of every flight (ortho + DSM), footprints plot
- [ ] Alignment numbers + DSM difference map + histogram
- [ ] Object examples with pixel sizes + recommended tile size
- [ ] `explore/REPORT.md` with recommendations and open questions
- [ ] Nothing in the raw data folder was changed; no data left the machine
