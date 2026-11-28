# Raven Site view Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a Site tab to Raven that shows the K158 flights, design, cut / fill, progress, measurements, cross-sections,
a road progress strip and a "Can we bill this?" panel, fed by a site bundle, and links the map to the bill.

**Architecture:** A Python exporter turns our analysis outputs into a site bundle (`site.json` + int16 grids + orthophoto
JPEG tiles + Raven `measurements.json`). Raven loads the bundle, keeps all grids in typed arrays, and computes heatmaps,
states, totals, sections and profiles in pure TS functions (`frontend/src/site/*.ts`); React components draw images on a
canvas and vectors in SVG in EPSG:25832 metres.

**Tech Stack:** Python 3.12 (numpy, scipy, rasterio, Pillow) · React 18 + TypeScript + Vite · vitest · lucide-react.

**Spec:** `docs/superpowers/specs/2026-11-28-raven-site-view-design.md`

## Global Constraints

- No new runtime npm dependencies; map = canvas + SVG. No reprojection: all coordinates EPSG:25832 metres.
- Every new UI string in **both** `en` and `de` in `frontend/src/i18n.ts`; works in light and dark theme.
- Nothing derived from the dataset in git: `frontend/public/local-site/` is git-ignored; pushes go to `abhay_core` only.
- Numbers as in `analysis/compare.py`: state tolerance `TOL = 0.05` m; change deadband default `0.10` m; flight-vs-flight
  change is `dz − bias` with `bias` = median of `dz` on cells outside the footprint with `|dz| < 0.5`; NMAD =
  `1.4826 · median(|dz − bias|)` on the same cells; target surface = OKD where OKD exists, else EP; footprint = OKD ∪ EP.
- Five states (ids as in `compare.py`): 0 at OKD, 1 pavement layers, 2 at EP, 3 above design, 4 below EP; 5 = no data /
  outside footprint.
- Quality limits: reuse `ALIGNMENT_OFFSET_LIMIT_M` (0.02), `ALIGNMENT_NOISE_LIMIT_M` (0.03), `COVERAGE_LIMIT_PCT` (95)
  from `frontend/src/lib/risks.ts`.
- Strip cells every 20 m of station; bill sections every 200 m; station 0 = north end of the axis.
- Bill items written by the exporter, nothing else: `01.0020` cut m3, `01.0030` fill m3, `01.0040` subgrade area m2,
  `02.0010`, `02.0020`, `02.0030` asphalt layer areas m2. Previous flight 2026-01-15, current 2026-11-05, first 2025-01-22.
- Build freeze 2026-11-29 10:00. Tasks 1–7 are the must-haves; Task 8 ships whatever is done.

## Review Focus

1. A flight without an orthophoto (2 of 3 K158 flights) must still show a shaded surface, not a blank map → Task 4 test
   `hillshade ignores no-data cells`.
2. No-data cells in either surface inside a measured area must be left out, not counted as zero change → Task 3 test
   `cutFill skips cells where either surface is missing`.
3. A polygon with fewer than 3 points, or partly outside the grid, must give zeros / a clipped result, never throw →
   Task 3 test `polygon edge cases`.
4. A point beyond either end of the axis must be reported as off-axis, not clamped to station 0 or the end → Task 3 test
   `stationOf flags points beyond the axis ends`.
5. A flight pair with no quality entry must show "not checked", never green → Task 3 test `verdict without quality`.

---

### Task 1: Site bundle exporter

**Files:**
- Create: `abhay_core/analysis/export_site_bundle.py`
- Modify: `frontend/.gitignore` (add `public/local-site/`)

**Interfaces:**
- Produces (files in `<out>/`): `site.json` exactly as in the spec's "site bundle" (version 1, `grid` with top-left
  `x0`, `y0`, `encoding: "int16-cm"`, `base_z`), `okd.i16`, `ep.i16`, `dem_<date>.i16` ×3, `mask_<date>.u8` ×3,
  `ortho_ov.jpg` + `ortho_t_<row>_<col>.jpg`, `measurements.json` (Raven format, see `README.md` "Input format").
- Raster files: raw little-endian, row 0 = **north** (top) row, `height × width` values.

- [ ] **Step 1: Write the self-check** `selftest()` in the script, run by `--selftest`, on a 40 × 30 synthetic grid
  with a straight north–south axis: asserts (a) `to_i16` / decode round-trip within 0.005 m and `-32768` for NaN;
  (b) `axis_from_okd` stations increase from north to south and span the road length ±2 m; (c) Σ section quantities +
  off-axis remainder = footprint total for cut, fill and each area item (exact); (d) `quality()` returns the bias of a
  synthetic +0.02 m shift to ±0.001 m.
- [ ] **Step 2: Run it, expect failure**: `D:/Cluade_WS/Hackathon_CTRL/.venv/Scripts/python.exe abhay_core/analysis/export_site_bundle.py --selftest` → NameError / AssertionError.
- [ ] **Step 3: Implement** with these functions (bodies are the builder's):
  - `load_dem(npz_path) -> np.ndarray` float32, `sumz / cnt` where `cnt >= MINPTS` (same `MINPTS` as `compare.py`), else NaN.
  - `to_i16(z: np.ndarray, base_z: float) -> np.ndarray` int16, rows flipped so row 0 = north.
  - `axis_from_okd(okd: np.ndarray, x0: float, y0: float) -> np.ndarray` shape (N, 3) `[x, y, station]` every 1 m:
    track the main road from its north end — per 5 m step take the median of OKD cells within 15 m of the previous
    centre, ahead in the travel direction; stop when no cells are ahead; smooth with an 11 m moving average. Junction
    legs branch off and are left out.
  - `station_of(axis, xs, ys) -> (station, offset, on_axis)` vectorised projection (on_axis false beyond either end).
  - `machine_mask(dem, okd, ep) -> np.ndarray` uint8: connected blobs (scipy `ndimage.label`) of cells > 1.0 m above
    `max(target, dem_first)` and < 2,000 m².
  - `quality(dem_a, dem_b, foot) -> dict` bias_m, nmad_m, coverage_pct (share of footprint cells with both finite).
  - `states(dem, okd, ep) -> np.ndarray` uint8, exactly `compare.py`'s rules.
  - `measurements(dems, okd, ep, foot, axis, masks) -> list[dict]`, per 200 m section and per item:
    - `01.0020` / `01.0030`: cut / fill of `(dem_current − dem_first) − bias(first, current)` with deadband 0.10, mask
      cells excluded; `qty_previous` the same against `dem_previous`; `uncertainty = |bias| × counted area`.
    - `01.0040`: area of states 0, 1, 2. `02.0010`: cells with `z ≥ okd − 0.10 − TOL`; `02.0020`: `z ≥ okd − 0.04 − TOL`;
      `02.0030`: state 0 — all on OKD cells; `qty_previous` from `dem_previous`; `uncertainty` = boundary cells × 1 m².
    - `02.0020` and `02.0030` rows get `status: "check"`, note "Schichten von 4–6 cm liegen unter der Höhenauflösung
      von ±5 cm".
    - Off-axis remainder: one row per item, `station_from = station_to =` last station, `status: "check"`, note
      "außerhalb der Hauptachse (Einmündungen)". Check in `frontend/src/lib/risks.ts` that equal stations raise no
      critical risk; if they do, use `[last − 1, last]`.
    - `method` strings as in `frontend/public/example/K158_Aufmass_Beispiel.json`; `evidence_ref` "Site <from>–<to>".
  - Ortho: `ortho_ov.jpg` at 1 m/px over the footprint bbox + 50 m; tiles of 256 m at 0.125 m/px (2048 px) only where
    the tile touches footprint cells dilated by 30 m; JPEG quality 82; read with rasterio windowed + `out_shape`.
  - CLI: `export_site_bundle.py <analysis_out_dir> <ortho.tif> <out_dir>`.
- [ ] **Step 4: Self-check passes**: same command → `selftest ok`.
- [ ] **Step 5: Export K158**: `cd D:/Cluade_WS/Hackathon_CTRL && .venv/Scripts/python.exe raven-abhay_core/abhay_core/analysis/export_site_bundle.py analysis/out hackathon-2026/challenges/eyes-in-the-sky/orthophotos/K158_2026-11-05.tif raven-abhay_core/frontend/public/local-site`
  → prints totals; the footprint cut / fill for 2026-01-15 → 2026-11-05 (no mask, deadband 0.10) equals `compare.py`'s
  20,976 / 166,776 m³ within 1 %; `git status` shows no file under `public/local-site/`.
- [ ] **Step 6: Commit** script + `.gitignore`: `git commit -m "feat(site): export K158 site bundle"`.

### Task 2: Bundle loading

**Files:**
- Create: `frontend/src/site/bundle.ts`, `frontend/src/site/bundle.test.ts`

**Interfaces:**
- Produces:
  - `type Ring = [number, number][]`; `type AxisPoint = [number, number, number]` (x, y, station);
    `interface SiteObject { cls: string; x: number; y: number; score: number; flight: string }`.
  - `interface SiteBundle { project; grid: GridSpec; design: { okd: Float32Array; ep: Float32Array; outlineOkd: Ring[]; outlineEp: Ring[]; axis: AxisPoint[] }; flights: Flight[]; quality: PairQuality[]; objects: SiteObject[]; measurements?: MeasurementSet }`
  - `GridSpec { cellM: number; x0: number; y0: number; width: number; height: number }` (x0 / y0 = top-left).
  - `Flight { id: string; date: string; dem: Float32Array; mask?: Uint8Array; image?: { overview: ImageRef; tiles: ImageRef[] } }`, `ImageRef { url: string; bounds: [number, number, number, number] }`.
  - `PairQuality { from: string; to: string; biasM: number; nmadM: number; coveragePct: number }`.
  - `decodeI16(buf: ArrayBuffer, baseZ: number): Float32Array` (NaN for −32768, value / 100 + baseZ).
  - `loadBundleFromUrl(baseUrl: string): Promise<SiteBundle>` and `loadBundleFromFiles(files: FileList): Promise<SiteBundle>` (object URLs for images); both throw `SiteBundleError(code)` with codes `no_site_json`, `bad_version`, `missing_file`, `size_mismatch`.
  - `measurements` parsed with the existing `parseMeasurementJson`.

- [ ] **Step 1: Tests**: `decodeI16` maps `[−32768, 0, 150, −20]` with base 100 to `[NaN, 100, 101.5, 99.8]`;
  `loadBundleFromFiles` with a fake `FileList` missing `site.json` throws code `no_site_json`; a raster of the wrong
  byte length throws `size_mismatch`.
- [ ] **Step 2: Run** `npm test -- bundle` → fail.
- [ ] **Step 3: Implement** in `bundle.ts`.
- [ ] **Step 4: Run** `npm test -- bundle` → pass; `npm run typecheck` → no errors.
- [ ] **Step 5: Commit** `feat(site): load site bundles`.

### Task 3: Site maths

**Files:**
- Create: `frontend/src/site/grid.ts`, `frontend/src/site/grid.test.ts`

**Interfaces:**
- Consumes: `SiteBundle`, `GridSpec`, `PairQuality` (Task 2); limits from `lib/risks.ts`.
- Produces:
  - `change(a: Float32Array, b: Float32Array, bias: number): Float32Array` (`b − a − bias`, NaN if either NaN).
  - `cutFill(dz: Float32Array, cells: Uint8Array /* 1 = counted */, deadband: number, mask?: Uint8Array): { cutM3: number; fillM3: number; netM3: number; areaM2: number }` — cut positive number; × `cellM²`.
  - `footprint(okd, ep): Uint8Array`; `polygonCells(grid, ring): Uint8Array` (cell centres, even-odd rule).
  - `classify(dem, okd, ep, tol = 0.05): Uint8Array` (ids 0–5).
  - `stationOf(axis: AxisPoint[], x: number, y: number): { station: number; offset: number; onAxis: boolean }`.
  - `sectionCells(grid, axis, foot, from: number, to: number): Uint8Array`.
  - `sectionQuantities(bundle, from: number, to: number): Record<string /* oz */, { previous: number; cumulative: number }>` — same rules as the exporter (Task 1 step 3).
  - `profile(bundle, station: number, flightIds: string[], half = 30, step = 0.5): { offsets: number[]; okd: number[]; ep: number[]; flights: Record<string, number[]> }` bilinear.
  - `verdict(q?: PairQuality): { level: 'ok' | 'warn' | 'none'; reasons: ('offset' | 'spread' | 'coverage')[] }`.

- [ ] **Step 1: Tests** on a 4 × 4 grid (`cellM` 1, x0 0, y0 4):
  - `cutFill` with dz `[-0.3, -0.05, 0.2, 0.5, …]`, deadband 0.1 → cut 0.3, fill 0.7; with mask on the 0.5 cell →
    fill 0.2.
  - `cutFill skips cells where either surface is missing`: a NaN in `a` at a counted cell changes neither sum nor area.
  - `classify` reproduces each of the five `compare.py` cases for one cell each.
  - `polygon edge cases`: 2-point ring → all zero; ring half outside the grid → only the inside cells.
  - `stationOf flags points beyond the axis ends`: axis `(0,0,0)–(0,100,100)`; `(5,50)` → station 50, offset 5,
    onAxis true; `(0,120)` → onAxis false.
  - `verdict without quality` → level `none`; nmad 0.076 → `warn` with reason `spread`; 0.01/0.02/97 → `ok`.
  - When `frontend/public/local-site/site.json` exists (skip otherwise): `sectionQuantities` for every section equals
    the exporter's `measurements.json` row within 0.5 (m³ or m²).
- [ ] **Step 2: Run** `npm test -- grid` → fail.
- [ ] **Step 3: Implement** in `grid.ts`.
- [ ] **Step 4: Run** `npm test` (all suites) → pass.
- [ ] **Step 5: Commit** `feat(site): grid maths for volumes, states, stations and profiles`.

### Task 4: Map canvas

**Files:**
- Create: `frontend/src/site/SiteMap.tsx`, `frontend/src/site/render.ts`, `frontend/src/site/render.test.ts`
- Modify: `frontend/src/styles.css` (Site map section)

**Interfaces:**
- Consumes: Tasks 2–3.
- Produces:
  - `render.ts`: `hillshade(dem: Float32Array, grid: GridSpec): ImageData`; `heatmap(dz: Float32Array, cells: Uint8Array, deadband: number, range = 2): ImageData` (cut blue, fill red, transparent within deadband / outside);
    `stateImage(states: Uint8Array): ImageData` (colours as `compare.py`'s legend, 5 transparent).
  - `<SiteMap bundle layers view onView swipe onSwipe tool onShape highlight />` where
    `view = { cx: number; cy: number; mPerPx: number }`, `layers: { image: boolean; design: boolean; cutfill: boolean; progress: boolean; mask: boolean }`,
    `swipe: { a: string; b: string; x: number /* 0–1 */ } | null`, `export type Tool = 'pan' | 'distance' | 'area' | 'volume' | 'section'`,
    `onShape(shape: { kind: Tool; ring: Ring } | { kind: 'section'; x: number; y: number })`, `highlight?: { from: number; to: number }`.
  - Drag pans, wheel zooms at the cursor (0.05–20 m/px), the swipe divider is draggable; detail tiles load only when
    `mPerPx < 0.6` and visible.

- [ ] **Step 1: Test** `hillshade ignores no-data cells`: NaN cells → alpha 0, finite neighbours → alpha 255, no throw.
- [ ] **Step 2: Run** `npm test -- render` → fail. **Step 3: Implement.** **Step 4:** → pass.
- [ ] **Step 5: Check in the browser** (`npm run dev`, temporary mount of `SiteMap` until Task 5): K158 overview
  visible, pan / zoom smooth, tiles appear when zoomed in, heatmap and states align with the design outline.
- [ ] **Step 6: Commit** `feat(site): canvas map with layers and swipe`.

### Task 5: Site tab in Raven

**Files:**
- Create: `frontend/src/site/SiteView.tsx`, `frontend/src/site/BillCheck.tsx`
- Modify: `frontend/src/App.tsx` (tab `'site'` first; bundle state; background load; bundle measurements → `set`),
  `frontend/src/i18n.ts` (en + de keys), `frontend/src/styles.css`

**Interfaces:**
- Consumes: Tasks 2–4.
- Produces: `<SiteView bundle onOpenFolder onShowInBill(range) />`; App state `bundle: SiteBundle | null`,
  `bundleError`; `Tab = 'site' | 'quantities' | 'risks' | 'export'`.
- Layout as the spec's sketch: layers + tools left, map centre, right panel = flight A / B pickers, deadband slider
  (0–0.30 m, step 0.01, default 0.10), totals (cut / fill / net, raw and clean or "no mask"), state areas, and
  `BillCheck` (verdict with reasons and the ± it adds).
- Load: on start, `fetch(`${BASE_URL}local-site/site.json`)`; 404 → no bundle, no error. Without a bundle the tab
  shows an empty state with an "Open site folder" button (`<input type="file" webkitdirectory>`). With a bundle, its
  `measurements` replace the example set; after the import → processing walk-through `showBill` opens tab `site`.
  Flights picked in import are matched to bundle flights by the `YYYY-MM-DD` date in the file name and preselected as
  A (previous) / B (current); no match → the bundle's last two flights.

- [ ] **Step 1: Check in the browser** (DE and EN, light and dark): start → example bill opens on Site; flight pickers
  change the heatmap; deadband 0.10 with pair 2026-01-15 / 2026-11-05 and no mask shows cut ≈ 20,976 and fill
  ≈ 166,776 m³ (Task 1 step 5 numbers); BillCheck shows amber "spread 7.6 cm"; without `local-site` the empty state
  appears and the other tabs still work.
- [ ] **Step 2: Run** `npm test` and `npm run build` → pass.
- [ ] **Step 3: Commit** `feat(site): Site tab with layers, totals and bill check`.

### Task 6: Measure tools and cross-section

**Files:**
- Create: `frontend/src/site/CrossSection.tsx`
- Modify: `frontend/src/site/SiteView.tsx`, `frontend/src/i18n.ts`

**Interfaces:**
- Consumes: `onShape` (Task 4), `cutFill`, `polygonCells`, `profile`, `stationOf` (Task 3).
- Produces: `<CrossSection data={ReturnType<typeof profile>} station={number} />` (SVG; OKD, EP dashed, flight lines
  in their picker colours; offset axis −30…+30 m, height axis auto).
- Distance → length in m; area → m²; volume → cut / fill / net of the current pair inside the ring with the current
  deadband and mask switch; section tool → profile at the clicked point's station (off-axis click → message).

- [ ] **Step 1: Check in the browser**: a 100 m distance along a known straight shows 100 ± 1 m; a volume polygon
  around the whole footprint matches the totals panel; a section on the north leg shows OKD 0.5 m above EP.
- [ ] **Step 2: Commit** `feat(site): measure tools and cross-sections`.

### Task 7: Road strip and bill ↔ map

**Files:**
- Create: `frontend/src/site/RoadStrip.tsx`
- Modify: `frontend/src/site/SiteView.tsx`, `frontend/src/components/QuantitiesTable.tsx` (a "show on map" icon
  button per section row), `frontend/src/App.tsx`, `frontend/src/i18n.ts`

**Interfaces:**
- Consumes: `classify`, `sectionCells`, `sectionQuantities` (Task 3); Raven `Focus` and `Measurement.stationFrom/To`.
- Produces: `<RoadStrip states={Uint8Array} bundle stationStep={20} onPick(station) onRange(from, to) highlight />`;
  `QuantitiesTable` prop `onShowOnMap?(from: number, to: number)`; `SiteView` prop `focusRange?: { from; to }`.
- Strip cell colour = dominant state of the cells in that 20 m station; click → section tool at that station; drag →
  range; "show in bill" → `setFocus({ oz, rowIds })` for rows overlapping the range and switch to `quantities`.
  "Show on map" from the bill → tab `site`, view fitted to the range, strip and map highlight it, right panel shows
  `sectionQuantities` for the range (previous / to date / period), matching the bill row.

- [ ] **Step 1: Check in the browser**: section 0+200–0+400 in the bill and "show on map" show the same `01.0020`
  numbers; a strip range focuses the right bill rows.
- [ ] **Step 2: Commit** `feat(site): road progress strip and bill-to-map links`.

### Task 8: Look, docs and ship

**Files:**
- Modify: `frontend/src/styles.css`, Site components as needed, `README.md` (new "Site view and site bundle" section
  pointing to the spec's contract), `abhay_core/README.md` (code table row for the exporter)

- [ ] **Step 1: Visual pass with the ui-ux-pro-max design skill**: keep Raven's fonts, brand and both themes; the map
  canvas stays dark; check contrast of legends and the strip in both themes; keyboard focus visible on all new
  controls; `aria-label` on icon buttons.
- [ ] **Step 2: Run** `npm test`, `npm run typecheck`, `npm run build` → all pass.
- [ ] **Step 3: Demo walk-through** in the browser at 1920 × 1080: start → import → processing → Site → swipe →
  heatmap → volume polygon → section → strip → bill → GAEB export; DE then EN.
- [ ] **Step 4: Check** `git status` / `git diff --stat origin/abhay_core` lists no file under `public/local-site/`,
  no `.jpg`, `.i16`, `.u8`, `.tif`, `.laz`.
- [ ] **Step 5: Commit** `feat(site): visual pass and docs`; push to `origin abhay_core` only after the user confirms.

### Task 9 (only if time before 10:00): extras

- As-built curve layer from `analysis/out/sam2_curve/leg.csv` (exporter adds `curves` to `site.json`; map draws the
  west edge, panel shows built vs design radius per section).
- Object markers from `objects` (beta badge).
