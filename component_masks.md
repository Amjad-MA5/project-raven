# Task: Component masks from the orthophoto → per-component quantities

> **For Claude Code.** Read this whole file before writing code.
> The **quantity engine already exists** (height vs. design, layer split, interval timing, masks).
> Your job: add a **component layer** that tells us *where* each component is (from the **2026-11-05** orthophoto)
> and split the engine's quantities **per component**. You do **not** recompute quantities differently.

---

## 0. Ground rules

1. **Every billed number comes from the engine's geometry.** The classifier only decides *which component* a pixel/region belongs to. Areas come from rasters/polygons, volumes from the engine's per-cell layer volumes.
2. **Do not change the engine's logic or its existing outputs.** If you need per-cell values the engine doesn't expose, add a small export function; do not re-implement the calculation.
3. **Data is confidential.** Local processing only. No external APIs, no uploads, no data in git.
4. **The orthophoto is 8.2 GB.** Never load it fully. Read windows only, and only inside the work area.
5. **Timebox:** v0 (Steps 1–7) in **≤ 90 min**, then stop and report. v1 (Step 8) only after the team confirms.
6. All outputs go to `outputs/components/`. All parameters (thresholds, resolutions, densities, thicknesses) go in `config.yaml` under `components:`. Print the values used.

---

## 1. Read the repo first (≤ 10 min)

Find and write down in `outputs/components/NOTES.md`:
- The engine's **grid**: CRS, resolution, transform, extent, file paths.
- Where the engine stores, **per cell and per interval** (01/25→01/26, 01/26→11/26, 01/25→11/26): earthworks cut/fill (below EP), base course volume (EP → bottom of asphalt), asphalt volume/area, and the **timing** (which interval a layer was built in).
- Existing masks: bridges, machines/vehicles, outside-design zones, stockpiles/above-design.
- Design footprints (EP, OKD) and any named design lines / breaklines.
- Layer thicknesses and asphalt density currently used (and whether they came from Bunte).

If anything in this list is missing, write it down and ask before building around it.

---

## 2. Work area and resolutions

- **Work area** = EP footprint ∪ engine's outside-design zones, + 5 m buffer, minus nodata. Process the orthophoto **only** here.
- **Classification resolution: 5 cm** (read the ortho decimated ×2 from 2.49 cm). Snap windows so that **5 × 5 cm pixels nest exactly into the engine grid cells** (e.g. 0.25 m = 5 × 5 px). If the engine grid is 0.5 m, use 10 × 10.
- **3D features** come from the 2026-11-05 point cloud gridded at **0.1 m** (reuse existing gridding script if available), upsampled to 5 cm by nearest neighbour.
- Process in tiles of ~50 × 50 m with ~2 m overlap; stitch without seams.

---

## 3. Features (per 5 cm pixel, then aggregated per region)

From the orthophoto (RGB):
- Lab or HSV colour, brightness, saturation
- **ExG** = 2G − R − B (vegetation)
- Texture: local standard deviation and Laplacian variance in ~0.5 m windows
- **Periodicity** (for paving stones): strength of the strongest non-DC peak of a local FFT / autocorrelation in ~1 m windows

From 3D (2026-11-05):
- `dz_okd = z − OKD`, `dz_ep = z − EP` (inside the design footprint, NaN outside)
- Slope (degrees)
- **Relative height** = z − median(z in a 3 m window), to find raised islands and sidewalks
- **Curb step map**: height steps of 5–20 cm over ≤ 0.3 m horizontal distance (0.1 m grid)
- **Above-ground** = z − local ground estimate (for vehicles, machines, stockpiles)

---

## 4. Regions

- Build **superpixels** (SLIC) on the 5 cm ortho tiles, target size ~0.5 m (~100 px), compactness tuned so segments follow road edges and curbs.
- Aggregate features per region (mean, std, percentiles). Classification happens **per region**; that's faster and cleaner than per pixel.

---

## 5. v0 classes and rules

| Class | Rule of thumb (tune thresholds on labels, Step 6) |
|---|---|
| `carriageway` | Paved look (low saturation, smooth, dark–mid grey), inside OKD footprint, `abs(dz_okd) < 0.08 m`, part of a wide continuous strip |
| `raised_paved` | Paved look, relative height +0.05…+0.25 m, enclosed or bounded by curb steps (islands, sidewalks, cycle path if raised) |
| `unpaved` | Everything else in the work area: gravel, shoulders, soil, grass, slopes, ditches |
| `vehicle` (helper) | above-ground > 0.5 m and compact. **Re-assign** to the surrounding majority class before measuring |
| `bridge` (helper) | Reuse engine's bridge mask; excluded from all quantities |

Clean-up: remove regions < 1 m², fill holes < 2 m², majority filter at class borders.
**Print every threshold you choose and why.**

---

## 6. Labels and evaluation (humans label, you prepare)

- Sample **300 region centroids**, stratified by v0 class and spread over the whole corridor.
- Export them as `outputs/components/labels/label_points.gpkg` (EPSG:25832) with fields `id`, `pred_v0`, `class` (empty), plus a **contact sheet** `labels/sheets/*.png` (64 crops per sheet, 3 × 3 m each, ID printed) so labelling can also happen without QGIS.
- Allowed values for `class`: `carriageway`, `raised_paved`, `paving_stones`, `gravel_shoulder`, `vegetation_soil`, `slope`, `ditch_water`, `concrete`, `other`.
- When labels exist: split 70/30 (spatially, by tile, to avoid leakage), report v0 **accuracy + confusion matrix** on the 30 %. Save to `outputs/components/eval_v0.json`.

---

## 7. Coverage fractions → per-component quantities

1. Rasterise the final class map at 5 cm → `outputs/components/classes_5cm.tif` (Cloud-Optimised GeoTIFF, uint8, colour table).
2. Aggregate to the **engine grid** as **fractions per class** (block mean of one-hot masks). Fractions must sum to 1 in every valid cell.
3. For each **component × interval × layer**:
   - **volume** = Σ (engine per-cell layer volume × class fraction)
   - **area (final state)** = from the 5 cm raster (pixel count × 0.05²) **and** from polygons; report both
   - **asphalt t (estimate)** = asphalt volume × density from config, flagged `estimate` unless the thickness/density came from Bunte
   - interval assignment comes **from the engine's timing**, not from the orthophoto
4. Polygons: vectorise each class → `outputs/components/components.gpkg` (one layer per class, attributes: area_m2, perimeter_m, section/station if the engine has an axis).

### Lengths
- **Curbs:** boundary between `carriageway` and `raised_paved` **where** the curb step map confirms a 5–20 cm step → simplify (0.05 m) → `curbs.gpkg`, total length in m.
- **Road length:** length of the carriageway along the design axis (or the skeleton of the carriageway polygon if no axis), plus % of each 50 m section that is paved at OKD.

### Hard checks (write to `outputs/components/checks.json`, fail loudly)
- Σ over components = engine totals, per interval and per layer (tolerance 0.1 %)
- Fractions sum to 1 (tolerance 1e-6)
- Carriageway area vs. design OKD area (report the ratio)
- Share of the OKD footprint classified `carriageway` or `raised_paved`
- No quantities inside the bridge mask

### Outputs
- `outputs/components/component_quantities.csv` with columns:
  `component, interval, area_m2_raster, area_m2_polygon, earthworks_fill_m3, earthworks_cut_m3, base_m3, asphalt_m2, asphalt_t_est, length_m, mean_confidence, notes`
- A **new sheet "Per component"** in the existing Excel report (do not change the other sheets)
- Figures in `outputs/components/figs/`: corridor overview of classes; zooms on **3 junctions** with class overlay + curb lines; fraction map of one interval's asphalt by component
- `NOTES.md`: assumptions, thresholds, open issues

**→ Stop here and report:** the quantity table, checks.json summary, eval (if labels exist), and the top 3 problems you saw.

---

## 8. v1 (only after the team confirms)

1. Replace rules with a **random forest** (or gradient boosting) on the region features, trained on the human labels; report the confusion matrix on the held-out tiles and keep whichever is better (rules or RF).
2. Split `unpaved` into `gravel_shoulder`, `vegetation_soil`, `slope` (slope > ~15°), `ditch_water`.
3. Split `raised_paved` into `paving_stones` (periodic texture) vs. `asphalt/concrete`.
4. If the design lines have names (road edge, curb, island…), use them as **priors**: report where the classified boundary deviates > 0.3 m from the design line.
5. Optional: **demolished old road**. Find areas that were asphalt in the 2025 point cloud (colour + flat + old-road heights) and are no longer road in 2026 → `demolition.gpkg`, m².

---

## Definition of done (v0)
- [ ] `NOTES.md` with engine summary and thresholds
- [ ] `classes_5cm.tif`, `components.gpkg`, `curbs.gpkg`
- [ ] `component_quantities.csv` + "Per component" sheet in the Excel report
- [ ] `checks.json`: all hard checks pass
- [ ] `labels/label_points.gpkg` + contact sheets ready for the team
- [ ] Figures for the 3 junctions
- [ ] Engine untouched, no data left the machine