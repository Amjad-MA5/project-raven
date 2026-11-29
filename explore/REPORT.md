# Exploration Report – Eyes in the Sky (K158, Johann Bunte)

_Exploration run 2026-11-27, ~1.5 h, on the laptop. All numbers reproducible with `scripts/explore_*.py` (conda env `raven`)._

> **Archived 2026-11-29.** The one-off `scripts/explore_*.py` scripts, the viewer and the JSON/CSV summaries cited
> below were removed from the repo. Get them from git history at commit `3d91b71`. Still in use:
> `scripts/explore_corridor_scan.py` (OWLv2 candidates), `scripts/explore_design.py` (its LandXML parser) and
> `explore/scan_review_labels.csv` (read by `raven segment`, the backend and the preview).

## TL;DR
1. **Processed products, no photogrammetry needed.** 3 photogrammetric point clouds (01/2025, 01/2026, 11/2026, ~105–150 pts/m² on ~1 km² corridor), 1 orthophoto (11/2026 only, 2.49 cm/px), 2 LandXML design surfaces (EP = subgrade, OKD = finished asphalt). **No DSM rasters → we grid them ourselves (takes ~20 s per flight).** **Reference quantities not yet received.**
2. **Flights are already co-registered** (Propeller, likely GCP-based): horizontal shift **0–6 cm**, vertical offset **−1…+3 cm (NMAD 4–5 cm)** on hard stable surfaces, no tilt. **No alignment fix needed** beyond an optional constant vertical bias per pair.
3. **Design and point clouds share CRS + height datum** (EPSG:25832, NHN-like heights ≈ 0–12 m). On 2026-11-05 **68 % of the OKD road area is within ±5 cm of design** → "as-built vs design" progress and volumes work out of the box. Earthworks are the big quantity: raw net fill inside EP ≈ **+187k m³ (01/25→01/26)** and **+148k m³ (01/26→11/26)** (unmasked, indicative only).
4. **Countable objects are rare.** Rural road draining into verges/ditches: no gullies found, only a few utility covers on traffic islands and an open manhole shaft. Objects are 25–40 px at native GSD → **640 px tiles (16 m) with 20 % overlap**. OWLv2 zero-shot fails on 24 m tiles and finds objects only weakly (score 0.14–0.17) on 8 m tiles → usable as pre-labeller at most.
5. **Curbs are visible in the point cloud:** 8–12 cm steps vs ~1 cm surface noise at junction islands → curb length via DSM step + ortho edge is feasible.

**Recommended build order:** (1) earthwork volumes + design-progress (m³, m²) from point clouds, (2) quantity report + map, (3) curbs (m), (4) object counts only if Bunte's list makes them worth it.

> **Update 2026-11-28 – full-data pass** (local ortho; details in the section "Full-data pass" at the end)
> - **Road layers are visible as peaks** when comparing as-built to design: finished asphalt about 2 cm below the asphalt design (OKD), a gravel/base top at 29 cm below OKD (01/2026), and subgrade at 50 cm. In the design road footprint, the asphalt-level area grew from **10k m² (01/2026) to 54k m² (11/2026)**.
> - **Layer-cake quantity preview** (01/26→11/26): earthworks fill ≈ 128k m³, unbound base ≈ 5.5k m³, asphalt ≈ 11k m³ (≈ 27k t if 29 cm). Fill passes the closure check (direct vs sum of intervals within 1.4 %).
> - **Orthophoto and point cloud agree to ~1 cm.** Sharpness is uniform. 1,498 / 2,331 tiles of 640 px in the corridor (0 / 20 % overlap).
> - **Corridor scan (2,601 tiles, OWLv2):** only tens of real drainage objects. 4 curb gullies, 4 inlet grates, 2–6 manhole risers under construction, 3 covers, 3 pipe outlets, plus **5 GCP targets** (so GCPs were used) and lots of pipe material on site. Zero-shot cannot rank them, so a trained detector or a drainage plan is needed for counts.
> - **Curbs from point-cloud steps alone: not reliable**, and they miss the low curbs. Downgrade to difficulty 4.

## Environment
| | Exploration (now) | Training (later) |
|---|---|---|
| Machine | Apple M1 Pro, 8 cores, 16 GB RAM, ~136 GB free disk, no NVIDIA GPU (MPS only) | remote Linux + NVIDIA GPU |
| Python | 3.11 (conda env `raven`, `environment.yml`, conda-forge, `--solver=libmamba`) | same `environment.yml` + CUDA torch wheel + `requirements-cv.txt` |
| Key libs | GDAL/rasterio 1.4.4, PDAL 3.5.3, laspy 2.7.0 (lazrs), geopandas | |
- macOS caveat: pip torch + conda-forge GDAL in one process → duplicate `libomp` → segfault. Zero-shot test ran in base anaconda env on exported PNG tiles. On Linux use one env, and install torch before GDAL-heavy imports, or split processes the same way.
- No `tmux` on the laptop; long jobs ran with `nohup` and logged to `explore/logs/`.

## Data inventory
Source: gated HF dataset `ctrl-rwth/hackathon-2026` → `data/raw/challenges/eyes-in-the-sky/` (gitignored). `explore/inventory.csv`.

| Flight / date | Files | Size | Notes |
|---|---|---|---|
| 2025-01-22 | `pointclouds/K158_2025-01-22.laz` | 1.22 GB | 142.1 M pts, pre-construction (fields, old roads) |
| 2026-01-15 | `pointclouds/K158_2026-01-15.laz` | 1.10 GB | 143.1 M pts, earthworks in progress (sand embankments, ramps) |
| 2026-11-05 | `pointclouds/K158_2026-11-05.laz`, `orthophotos/K158_2026-11-05.tif`, `preview_2026-11-05.jpg` | 0.97 GB + 8.2 GB | 108.2 M pts, new road mostly paved (no markings yet) |
| design | `design/K158N-DGM-EP-V31.xml`, `design/K158N-DGM-OKD-V2.xml` | 12 + 2 MB | LandXML 1.2, RIB Civil 27.2 |
| reference | — | — | **"coming"** – not on HF yet |

## Processed vs raw
Processed products only: no raw images, no Metashape/Pix4D project, no GCP file. **Photogrammetry not needed.** Point clouds come from **Propeller** (header: software/system id "Propeller"). Single return only, so they're photogrammetric. Point spacing is ~10 cm, coordinates are rounded to 1 cm (2026) or 1 mm (2025), and the points do not sit on a regular grid.

## Raster & point cloud metadata
**Orthophoto** (`explore/raster_metadata.csv`, `figs/ortho_2026-11-05_thumb.png`): EPSG:25832, **2.49 cm/px**, 110,984 × 113,547 px, RGBA uint8 (alpha = valid mask), LZW, 256 px tiles, overviews 2…128. Valid area ≈ **1.32 km²**. Can be **streamed from HF** with GDAL `/vsicurl` + token (`scripts/explore_ortho.py`). Thumbnails and crops take seconds without downloading 8 GB.

**Point clouds** (`explore/pointcloud_metadata.csv`, `explore/cache/pcstats_*.json`):
| | 2025-01-22 | 2026-01-15 | 2026-11-05 |
|---|---|---|---|
| Points | 142.1 M | 143.1 M | 108.2 M |
| LAS / PF | 1.4 / 7 (XYZ, RGB 16-bit, gps_time) | same | same |
| CRS (WKT) | EPSG:25832 + VERT_CS "unknown" (compound) | unnamed TM, identical params to 25832 | EPSG:25832 |
| Covered area (0.5 m cells) | 0.948 km² | 1.022 km² | 1.030 km² |
| Density on covered area | **150 pts/m²** | **140 pts/m²** | **105 pts/m²** |
| Classification | 2: 96 %, 0: 4 %, 7: 0.04 % | all 2 | all 2 |
| Intensity / gps_time | all 0 / all 0 | all 0 / all 0 | all 0 / all 0 |
| z range (cells, p0.1–p99.9) | −0.3 … 17 m | −0.3 … 19 m | −0.4 … 25 m |

- **Classification is meaningless** (everything labelled "ground" incl. trees, buildings, vehicles). If we need bare earth, we must filter ourselves (PDAL SMRF/CSF, or simple zmin-based grids inside the work area).
- README densities (15–27 pts/m²) are count / bounding box; the real corridor density is 5–7× higher.
- **No DSM rasters provided** → `scripts/explore_pc_grid.py` builds a common 0.5 m grid for all flights (zmax, zmin, zmean, count, RGB) in **~20 s per flight** (lazrs parallel, chunked, ~2 GB RAM). Same grid for all flights → pixel-aligned differencing.
- **Footprints** (`figs/footprints.png`, `explore/footprints.json`): pairwise overlap 0.84–0.91 km², **all three ≈ 0.82 km²**. The 2026-11-05 cloud extends further at the north end.
- **Design surfaces** (`figs/design_*.png`, `explore/design_summary.json`): EP 179,288 m² (39,547 faces, 719 breaklines / 124 km), OKD 72,395 m² (5,777 faces, 63 breaklines / 8.6 km). Coordinates stored **N E Z** (swap!), no CRS tag, but fits the point clouds (see below). TINs are triangle soups (dedupe vertices). Each file has a second line-only "surface" `K158N-Linien-*`. **OKD − EP = 0.50 m median** (= pavement structure).

## Alignment between flights
`scripts/explore_alignment.py`, `scripts/explore_alignment_fine.py` → `explore/alignment*.json`, `figs/dsm_diff_*.png`, `figs/dsm_diff_hist.png`, `figs/alignment_fine_*.png`.

**Vertical:** zmean(B) − zmean(A) on 0.5 m grid, outside the design EP boundary + 25 m.
| Pair | All stable cells (|dz|<0.5): median / NMAD | **Hard surfaces** (smooth, flat, |dz|<0.3, ~8 ha): median / NMAD | Plane tilt |
|---|---|---|---|
| 2025-01 → 2026-01 | +1.8 / 5.7 cm | **+2.9 / 4.5 cm** | ≤ 0.01 m/km |
| 2026-01 → 2026-11 | +1.4 / 6.6 cm | **−1.1 / 4.0 cm** | ≤ 0.06 m/km |
| 2025-01 → 2026-11 | +2.9 / 9.1 cm | **+1.7 / 5.4 cm** | ≤ 0.11 m/km |
Per-200 m block medians mostly within ±5 cm. The few ±10–25 cm blocks are fields and vegetation (crop growth, ploughing), not misregistration.

**Horizontal:** phase correlation of 0.1 m rasters (point colour + hillshade) in 60 m windows. On windows with real structure (existing motorway with lane markings, windows 0 and 2), all pairs agree within **0–6 cm** (e.g. 01/26→11/26: (0.00, +0.06) m hillshade, (0.00, +0.06) m colour). Windows over fields give random results because the texture changed.

**Verdict: aligned well enough** (≤ ~5 cm H, ≤ ~3 cm V bias). No co-registration needed for volumes. Optional: subtract the per-pair median dz on hard surfaces (1–3 cm). On 0.18 km² of EP that's ±2–5k m³, so do it.

**First change visuals:** `figs/dsm_diff_2026-01-15_2026-11-05.png`. The interchange embankments rise > +2 m, the road corridor shows the pavement layer, and a few cut areas (blue) appear. The ±0.2 m panel shows stable surroundings.

## As-built vs design (bonus finding)
`scripts/explore_design_vs_pc.py` → `explore/design_vs_pc.json`, `figs/design_vs_asbuilt*.png`. Design TINs rasterised on the same 0.5 m grid (`explore/cache/design_{EP,OKD}_0.5m.tif`).

| Date | vs OKD: median / within ±5 cm / >10 cm below | vs EP: median | Volume below design EP / OKD |
|---|---|---|---|
| 2025-01-22 | −1.13 m / 3 % / 84 % | −0.63 m | 314k m³ / 159k m³ |
| 2026-01-15 | −0.38 m / 14 % / 72 % | 0.00 m | 145k m³ / 83k m³ |
| 2026-11-05 | **−0.02 m / 68 % / 15 %** | +0.39 m | 17k m³ / 9k m³ |

- **The datums match.** By 11/2026 the asphalt sits on the OKD surface within ±5 cm, so the design and the point clouds share both CRS and height datum.
- Remaining "below OKD" in 11/2026 is mainly the NE–SW crossing road (≈ 0.5 m below OKD = asphalt not yet laid) and a few gravel sections. Visible in `figs/design_vs_asbuilt_interchange.png`.
- Dark red squares at the interchange are **bridge decks** (point cloud sees the deck above the road underneath). Mask them for volumes.

**Rough change volumes inside EP footprint** (unmasked zmean, includes machines and the pavement layer, indicative only):
| Interval | Fill (>+5 cm) | Cut (<−5 cm) | Net |
|---|---|---|---|
| 2025-01 → 2026-01 | 204k m³ | 17k m³ | **+187k m³** |
| 2026-01 → 2026-11 | 169k m³ | 21k m³ | **+148k m³** |
| 2025-01 → 2026-11 | 354k m³ | 19k m³ | **+335k m³** |

## Reference quantities
**Not received yet** (README: "coming"). `explore/reference_items.csv` lists **hypothesised** billing items, to be replaced by Bunte's LV positions:

| Item (DE) | EN | Unit | Measurable from | Difficulty | Value |
|---|---|---|---|---|---|
| Bodenaushub / Dammschüttung | Earth cut / embankment fill | m³ | point clouds + EP | **2** | **high** |
| Planum herstellen | Subgrade prepared | m² | point clouds vs EP | 2 | medium |
| Asphaltschichten | Asphalt layers | m² / t | point clouds vs OKD (+ ortho) | **2** | **high** |
| Frostschutz-/Schottertragschicht | Unbound base course | m² / m³ | DSM between EP and OKD + ortho texture | 3 | medium |
| Bordstein | Curbs | m | DSM step (8–12 cm) + ortho edge | 3 | medium |
| Schacht / Schachtabdeckung | Manholes / covers | pcs | ortho detection | 3 | medium (few instances) |
| Straßenablauf | Gullies | pcs | ortho detection | 4 | low–medium (none seen) |
| Mulden / Gräben | Ditches | m / m³ | DSM + breaklines | 3 | medium |
| Oberboden / Böschung | Topsoil, slopes | m² | ortho + DSM slope | 3 | low–medium |
| Markierung | Road markings | m / m² | ortho | 2 | low (new road unmarked) |

**Easy + high value:** earthwork volumes, asphalt/subgrade areas vs design.

## Target objects
`figs/object_examples.png`, `explore/samples/<class>/`, `figs/browse_*.png`, `figs/ortho_area_*.png`, `figs/junction_details.png`.

| Object | Real size | Pixels at 2.49 cm | Seen where |
|---|---|---|---|
| Rect. utility / cable cover | ~0.8 × 0.6 m | ~32 × 24 px | traffic islands, NW junction |
| Small round lids | ~0.2–0.3 m | 8–12 px | next to utility covers |
| Manhole shaft (no lid yet) | Ø ~0.9 m (ring ~1.5 m) | ~36 px (60 px) | gravel area NE of interchange (391140, 5882570) |
| Curb | ~0.15 m wide | ~6 px wide | islands, ramps |
| Excavator / vehicles | 3–10 m | 120–400 px | interchange |
| Material pallets (curb/paving stones) | ~1.2 m | ~50 px | storage NE of interchange |

- **Recommended tiles:** 640 px (≈ 16 m) with 20 % overlap at native GSD. Limit to road corridor (OKD/EP + 10 m buffer ≈ 0.2–0.25 km²) → ≈ **1,500–2,500 tiles** instead of ~12,000 for the full ortho.
- **Pitfalls:** long shadows (low November sun, poles and signal masts cast shadows over the road); temporary **yellow X markings** and paving-stone patterns as look-alikes; covers not yet installed (open shafts); bridge decks; unpaved/gravel areas; vehicles parked on the road.
- **Objects are rare.** In 75 random 12 m crops on the design road area no manhole or gully was found. The road drains into verges and ditches. Counting may matter less than volumes and areas, so check with the reference list.
- **Change for objects:** only 1 ortho (11/2026). Object change between dates must use the **point-cloud RGB at ~10 cm** (`figs/tile_*`; covers ~6–8 px, weak) or be reported only for the latest date.

## Curb visibility in DSM
**Yes.** `figs/curb_profiles.png`, `figs/curb_zoom_junction_nw.png`, `explore/curb_profiles.json`: profiles across traffic-island curbs (NW junction, 2026-11-05, 0.1 m grid from raw points) show **steps of 9 cm, 7–11 cm, 10–12 cm**. Noise on the asphalt is ~0.5–1 cm. Heights come in 1 cm steps in 2026, so the profiles look like staircases. Curbs are also clear in a detrended height map, where the islands stand +5–15 cm proud.

## Zero-shot sanity test
OWLv2 (`google/owlv2-base-patch16-ensemble`, MPS, ~0.7 s per tile). Weights downloaded from the public hub; no data uploaded. `figs/zeroshot_*.png`, `explore/zeroshot*.json`.
- **24 m tiles (960 px):** fails. Boxes whole islands as "curb", misses the shaft and covers, and flags trucks as vehicles (ok).
- **8 m tiles (320 px):** finds the open shaft (0.14) and one island cover (0.17), misses a second cover, and gives no false positives on empty road or field. Scores are very low → **pre-labelling helper only**; a fine-tuned YOLO on hand labels is needed if counts matter.

## Recommendations
**Quantities to tackle first (value × feasibility):**
1. **Earthworks cut/fill per interval** (m³). Same-grid DSM differencing inside EP, with masks for bridge decks, machines (zmax−zmin roughness / ortho), and vegetation outside the work area. Plus **remaining volume to design** (EP − DSM).
2. **Pavement / subgrade progress vs design** (m², % complete per section): |DSM − OKD| < 5 cm → asphalt done; near EP → subgrade done; in between → base course. Cheap, accurate, very billable.
3. **Quantity report + map** (Excel / PDF / interactive map with diff heatmaps and evidence crops).
4. **Curbs (m):** DSM step detector (8–12 cm) on a 0.1 m grid + ortho edges → polylines.
5. **Counts (manholes/covers):** only if Bunte's reference list contains them. Then hand-label (OWLv2 pre-labels at 8–16 m tiles), fine-tune YOLO on 640 px tiles in the corridor.

**Detection approach:** YOLOv8/11 + SAHI-style slicing, 640 px tiles, 20 % overlap, corridor mask only. Georeference boxes, dedup by 0.5 m radius.

**Volume approach:** use the point clouds (not the ortho), gridded at 0.25–0.5 m.
- zmean for surfaces; zmin or SMRF if vegetation matters.
- Restrict to the EP boundary (from LandXML) and mask bridge decks and machines.
- Apply the per-pair vertical bias (1–3 cm, from hard surfaces).
- Report uncertainty as NMAD × area (≈ 4 cm × 0.18 km² ≈ ±7k m³ worst-case systematic; random part is much smaller).

**Alignment fix:** not needed. Optional constant dz per pair, estimated on hard stable surfaces outside the work area.

**Compute estimate:**
- Gridding one flight takes ~20 s on the laptop.
- Differencing and design comparison take seconds.
- OWLv2 runs at 0.7 s per 320–960 px tile on MPS. A corridor pass (~2k tiles) is ~25 min on the laptop and a few minutes on a GPU.
- YOLO inference on 2k tiles takes < 1 min on a GPU.
- Nothing needs the GPU except detector training.

## Open questions for Johann Bunte / the team
1. **Reference quantities:** which LV positions, which interval (01/25→01/26? 01/26→11/26?), totals only or with locations/stations? How were they measured?
2. Confirm **EP = Erdplanum** and **OKD = Oberkante Decke**. Why is EP V31 (10/2026) newer than OKD V2 (07/2026)? Is either outdated?
3. **Height datum:** point clouds look like NHN (DHHN2016) and match the design within cm. Please confirm. The 2025 cloud carries an "unknown" VERT_CS.
4. Were GCPs used (Propeller AeroPoints)? Are the stated accuracies available?
5. Are **orthophotos for 2025-01 and 2026-01** available? Object change between dates needs them; the point-cloud RGB at ~10 cm is weak for small covers.
6. Which **pairs** should be compared for billing? Is there a billing period?
7. Are manholes and gullies actually billed on this project? We see very few. Are there **as-built plans** (Kanal-/Leitungspläne) with manhole positions we could match?
8. Are bridges (deck over railway/road) part of the scope? They need masking for earthworks.
9. Is the jury evaluating on a hidden flight? Should the pipeline run live?
10. Can derived figures (orthophoto crops) appear in the public pitch or repo?

## Files produced
- **Tables/JSON:** `inventory.csv`, `raster_metadata.csv`, `pointcloud_metadata.csv`, `reference_items.csv` (hypothesis), `design_summary.json`, `footprints.json`, `alignment.json`, `alignment_fine.json`, `design_vs_pc.json`, `curb_profiles.json`, `zeroshot.json`, `zeroshot_small.json`
- **Figures (`explore/figs/`):**
  - Design: `design_*.png`, `design_overlay.png`
  - Point clouds: `pc_<date>_top.png`, `dsm_<date>_thumb.png`, `footprints.png`
  - Alignment: `dsm_diff_<A>_<B>.png` (3 pairs), `dsm_diff_hist.png`, `alignment_windows.png`, `alignment_fine_windows.png`, `alignment_fine_examples.png`
  - As-built vs design: `design_vs_asbuilt.png`, `design_vs_asbuilt_interchange.png`
  - Orthophoto: `ortho_2026-11-05_thumb.png`, `ortho_area_*.png`, `browse_0..2.png`, `junction_details.png`, `interchange_details.png`, `object_examples.png`
  - Curbs: `tile_*_2026-11-05.png`, `curb_zoom_junction_nw.png`, `curb_profiles.png`
  - Zero-shot: `zeroshot_*.png`
- **Samples:** `explore/samples/{covers,manholes,curbs,materials,machines,stockpiles,surfaces,drainage,structures}/*.png`
- **Cache (gitignored):** `explore/cache/grid_<date>_0.5m_{zmax,zmin,zmean,count,rgb}.tif` (common grid, reusable for the volume pipeline!), `design_{EP,OKD}_0.5m.tif`, `sample_<date>.npz` (2 % random points), `tile_*_2026-11-05.npz`, `zs_tiles/`
- **Scripts:** `scripts/explore_{inventory,pc_headers,pc_grid,pc_viz,alignment,alignment_fine,design,design_vs_pc,pc_tiles,curb_profiles,ortho,ortho_crops,zeroshot}.py`
- **Logs:** `explore/logs/`
- Raw data folder untouched (read-only use); no data uploaded anywhere. Orthophoto streamed from HF with the user's token only.

---

## Full-data pass (2026-11-28)
The orthophoto is now local (8.2 GB, SHA-256 verified). Point clouds and design files were already complete in the first pass, so all earlier numbers stand. This pass adds the analyses that were too slow over the network.

### Inventory of imagery ("how many images")
| Image source | Count | Details |
|---|---|---|
| Raw drone photos | **0** | none delivered |
| Orthophoto mosaic | **1** (2026-11-05 only) | 110,984 × 113,547 px = 12.6 Gpx canvas, **2.1 Gpx valid**, 1.31 km², 2.49 cm/px |
| …as 640 px detection tiles | 5,427 valid / **1,498 in corridor** (no overlap) | 8,477 / **2,331** with 20 % overlap; tile = 15.9 m |
| Point-cloud colour ("pseudo-ortho") | 3 (one per date) | ~10 cm effective, usable for every date |
| Preview JPG | 1 | illustration only |
`explore/ortho_full.json`, `figs/ortho_coverage.png`. The orthophoto covers 0.28 km² more than the 2026-11-05 point cloud. It covers 100 % of the design EP area and 99.9 % of OKD.

### Ortho quality and registration
- Sharpness (`figs/ortho_sharpness.png`): the "blurriest" tiles are just smooth asphalt or water. There are no blurred mosaic areas.
- **Ortho ↔ point cloud 2026-11-05:** dE −1.2 cm, dN +0.5 cm, identical in all 16 test windows (`explore/ortho_pc_registration.json`). Detections in the ortho can be combined with point-cloud heights directly.
- Time-series views of the same 200 m boxes on all dates: `figs/timeseries_*.png`.

### Road layer states vs design (core finding)
`scripts/explore_layers.py` → `explore/layers.json`, `figs/layers_hist.png`, `figs/layers_state_maps.png`, `figs/cross_sections.png`.
- Depth below OKD on the core carriageway (design structure > 45 cm) shows **clear peaks**:
  - 11/2026: **+2 cm** (asphalt; possibly the surface course missing, or a 1–2 cm bias), small peaks at 15, 23, 50 cm.
  - 01/2026: −2 cm (already-finished sections and tie-ins), **29 cm** (gravel/base top), 52 cm (subgrade).
  - → Layer interfaces can be read from the data: EP → +21–23 cm (unbound base top) → +48–50 cm (asphalt top). **Needs Bunte's cross-section (Regelquerschnitt) to name and confirm the layers.**
- Area of the design road footprint (68k m²) by state:

| State (depth below OKD) | 01/2025 | 01/2026 | 11/2026 |
|---|---|---|---|
| asphalt level (−5…12 cm) | 1.8k m² | 10.0k m² | **54.5k m²** |
| upper base (12–22 cm) | 1.3k | 3.5k | 1.3k |
| gravel / base top (22–40 cm) | 2.7k | 11.2k | 1.5k |
| subgrade level (40–60 cm) | 3.2k | 3.2k | 2.7k |
| below subgrade (> 60 cm) | 34.2k | 28.8k | 3.7k |
| above design (> 5 cm) | 3.5k | 4.2k | 1.2k |
| rough (vegetation/vehicles) | 20.7k | 6.5k | 3.1k |

- Main transitions 01/26 → 11/26: below subgrade → asphalt **22.2k m²**, gravel → asphalt 10.4k m², upper base → asphalt 3.2k m², subgrade → asphalt 2.0k m².
- Cross-sections show the interchange ramps going from field (01/2025) to part-filled (01/2026) to full embankment and pavement matching EP/OKD (11/2026). **Bridge zones are multi-level** (e.g. 01/2026 shows a structure at 13.3 m) and must be masked.
- Colour vs state (`figs/colour_vs_state.png`): in 01/2026 asphalt is clearly darker than gravel or sand (brightness 0.48 against 0.67–0.77). In 11/2026 (low sun) asphalt and gravel have the same brightness, and only sand separates (by saturation). **Geometry is the primary signal; colour is a tie-breaker.**
- Outside the paved road (slopes, shoulders, ditches; 111k m²), 11/2026 is mostly **10–40 cm above EP** (48k m²), which looks like topsoil on slopes (`explore/sides_vs_EP.json`).

### Layer-cake quantity preview (NOT billing values)
`scripts/explore_quantities_preview.py` → `explore/quantities_preview.json`, `figs/quantities_preview_maps.png`.
How it works:
- Each 0.5 m cell's change is split into earthworks (below EP), unbound base (EP … OKD − 0.29 m) and asphalt (top 0.29 m, **assumed**).
- Vehicles and gaps are filled from neighbours, using slope-corrected roughness; bridges are masked (5.7k m²).
- The per-pair vertical bias is removed.

| Quantity | 01/25 → 01/26 | 01/26 → 11/26 |
|---|---|---|
| Earthworks fill (below EP) | 166k m³ | 128k m³ |
| Earthworks cut | 6.1k m³ | 1.9k m³ |
| Unbound base placed | 3.1k m³ | 5.5k m³ |
| Asphalt placed | 3.5k m³ (8.6k t) | 11.0k m³ (27.0k t) |
| Area brought to subgrade / base / asphalt level | 44k / 20k / 11k m² | 62k / 28k / 40k m² |
| ± per 1 cm vertical bias | ±1.7k m³ | ±1.7k m³ |

- **Closure check:** fill 01/25→11/26 measured directly is 290k m³, against 294k m³ as the sum of intervals (1.4 %). ✅
- Cut and asphalt do not close (2.3k vs 8.0k; 12.4k vs 14.5k), because material was moved back and forth within an interval. **Bill per consecutive flight interval, never first → last.**

### Corridor object scan (OWLv2 zero-shot, 2,601 × 12 m tiles, 30 min on M1)
`scripts/explore_corridor_scan.py` → `explore/scan_detections.csv`, `explore/scan_candidates.csv`, `explore/scan_review_labels.csv` (my visual labels), `figs/scan_review_0..3.png`.
- 169 raw detections → 152 unique candidates. Visual review of the top 90:
  - **Real objects:** 4 curb gullies, 4 inlet grates, 2 manhole risers under construction (+4 possible), 3 utility/valve covers, 3 pipe outlets/culverts, 2 possible bridge drains.
  - **Other:** 5 **GCP targets**, 24 material items (pipes, manhole rings, big bags), 39 false alarms.
- Real objects score as low as false alarms (0.10–0.25), so zero-shot is useful only for pre-labelling.
- **Conclusion:** the corridor holds tens of drainage objects, not hundreds. Counting is feasible with a small labelled set plus a fine-tuned detector, but the totals are small. Pipe material on site shows the drainage works in progress.

### Curbs on all dates (point-cloud steps)
`scripts/explore_curbs_dates.py` → `figs/curbs_dates.png`, `explore/curbs_dates.json`. A naive step detector finds island curbs on 11/2026 but also cars, ridges and field edges, and it misses the low curbs along the new ramps. **Curbs need the ortho plus heights (latest date only). Change between flights from the point cloud alone is weak.**

### Viewer
`explore/viewer/index.html` has a new layer, **"Road build state (vs design)"**, with per-date areas and a quantity-preview table. Regenerate with `scripts/make_viewer.py`.
