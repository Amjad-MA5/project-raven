# Raven Site view: design

Date 2026-11-28 · branch `abhay_core` · pitch 2026-11-29 ~13:00 (build freeze ~10:00, then rehearsal)

## Intent

Win the CTRL Hackathon 2026 pitch (challenge "Eyes in the Sky", K158 road relocation) with one product that goes
**drone flight → site map → bill**. Raven (`frontend/` on `main`) already does the bill: contract BoQ, VOB-style risk
checks, GAEB X31 / X89 export. It has **no map**, and the judges will compare against tools like Propeller, which is
mostly a map. The Site view adds Propeller's core map features and our add-ons, fed by real K158 numbers.

## Goals

Must-have (Propeller parity), in build priority order:

1. **Site map**: per flight an image (orthophoto where one exists, else a hillshade of the flight's surface), design
   outlines (road top OKD, subgrade EP) on top, layer switches, pan / zoom.
2. **Flight picker + swipe compare**: pick flight A and B; a draggable vertical divider shows A left, B right.
3. **Cut / fill heatmap** (B − A, or B − design) with a deadband slider (default 0.10 m), legend, cut / fill / net totals.
4. **Progress-to-design layer**: per 1 m cell one of five states (at OKD, pavement layers, at EP, above design,
   below EP), ±0.05 m tolerance, with an area per state.
5. **Measure**: distance, area, and cut / fill volume inside a drawn polygon (same deadband).
6. **Cross-section** at any station: design OKD and EP and both flights along the perpendicular to the axis.
7. **Machine mask**: switch shows / hides masked cells; totals show raw and clean (mask excluded) side by side.

Add-ons (what Propeller shows nothing of publicly):

8. **Road progress strip**: a bar along the whole axis, one cell per 20 m station, coloured by the dominant state;
   click a station → cross-section; drag a range → highlight.
9. **Bill ↔ map**: from a bill row, "show on map" zooms to its station range; from a strip range, "show in bill"
   focuses the bill rows that overlap it.
10. **"Can we bill this?" panel**: flight-to-flight bias and spread (NMAD) on stable ground, design coverage, verdict
    (green / amber / red against the same limits Raven's risk checks use: offset > 2 cm or spread > 3 cm, coverage < 95 %).
11. **Real quantities into the bill**: the reference exporter (below) writes Raven's measurement JSON from the K158
    numbers for the contract items it can measure, so the bill opened after the map shows the same numbers.

If time allows, in this order: as-built curve layer (SAM 2 north-leg edge and radii), object markers (beta, from the
detector), a tilted 3D look of the heatmap.

## Non-goals

- No 3D point-cloud viewer, no world basemap, no hydrology, no machine telemetry, no user accounts.
- No processing in the browser beyond sampling and summing the grids it is given. The team's backend (with its model)
  produces the data; this work only consumes it.
- No change to Raven's billing, risk or GAEB logic.

## Anti-goals (a failure even if it technically works)

- The demo depends on Wi-Fi, a server, or a long wait on stage.
- Numbers on the map and in the bill disagree.
- Any dataset-derived file (images, grids, bundles, exports) ends up in git (hackathon data terms; the user's rule:
  no raw images, video or point clouds uploaded). Pushes go to `abhay_core` only.
- Raven's existing views regress (start, import, processing, bill, DE / EN, light / dark).

## Constraints

- Raven stack: React 18 + TypeScript + Vite, `lucide-react` icons, own CSS (`styles.css`), DE / EN strings in `i18n.ts`,
  light / dark via `data-theme`. **No new runtime dependencies** (the map is canvas + SVG).
- Everything in **EPSG:25832 metres**; no reprojection.
- Laptop: 8 GB RAM. The Site view must load and pan smoothly with the K158 bundle (≈ 2.7 × 2.8 km site).
- Only one orthophoto exists (2026-11-05); the other two flights are point clouds only.
- Agent build time ≈ one night. Every goal is a cut line: 1–7 first, then 8–11.

## Approaches

1. **Pre-rendered bundle shown in a canvas / SVG view in site metres** (chosen). The backend's output is a folder (the
   "site bundle", below); Raven draws images on a canvas and vectors in SVG, computes heatmaps, totals and profiles
   from the grids. Offline, exact metric measurement, no dependencies. No world map around the site.
2. MapLibre on a world basemap. Looks closer to Propeller, but adds a dependency, WGS84 reprojection, internet for the
   basemap and geodesic measurement; ≈ 2–3 h more. Rejected for time and stage risk.
3. Separate 3D point-cloud app. Splits the story into two products; 1 GB LAZ streaming by tomorrow is unrealistic.
   Rejected.

Picked by: the user agreed ("for now that's look good") after the layout sketch; the approach is the agent's call
because the user handed over the how ("focus on frontend side").

## Decided by the user

- Build into Raven, frontend only; the backend and its model already exist and are the team's.
- Data comes from the drone flights via the backend; the app must not depend on layers made by hand.
- Feature list and layout as sketched (map centre, layers left, "Can we bill?" right, road strip below).
- Use the ui-ux-pro-max design skill for the visual design.

## Placement in Raven (agent's call)

- New results tab **Site**, first in the tab row (`site | quantities | risks | export`). After processing, the app opens
  on Site. The start page's "example" path loads the local K158 bundle if present.
- Bill ↔ map reuses Raven's existing `Focus` (`{ oz, rowIds }`) and the measurements' `stationFrom` / `stationTo`.
- Visual design: keep Raven's brand, fonts and both themes; the map canvas itself stays dark in both themes for image
  contrast. Direction set with ui-ux-pro-max during implementation.

## The site bundle (contract the backend fills)

A folder with `site.json` plus binary and image files it references by relative path. Raven loads it from
`frontend/public/local-site/` (git-ignored) or from a folder the user picks (`<input webkitdirectory>`).

```jsonc
{
  "version": 1,
  "crs": "EPSG:25832",
  "project": { "name": "K158 Verlegung", "number": "24-0698" },
  "grid": {                       // one shared 1 m grid for every raster below
    "cell_m": 1.0,
    "x0": 389090.0, "y0": 5884570.0,   // top-left corner of the top-left cell
    "width": 2660, "height": 2820,
    "encoding": "float32"         // little-endian, NaN = no data ("int16-cm" + "base_z" also read)
  },
  "design": {
    "okd": "okd.f32", "ep": "ep.f32",                  // design surfaces on the grid
    "outline_okd": [[[x, y], ...]], "outline_ep": [[[x, y], ...]],   // polygons, metres
    "axis": [[x, y, station_m], ...]                   // main road axis, stations increasing
  },
  "flights": [
    {
      "id": "2026-11-05", "date": "2026-11-05",
      "dem": "dem_2026-11-05.f32",                     // flight surface on the grid
      "mask": "mask_2026-11-05.u8",                    // optional: 1 = machine / stockpile / vehicle
      "image": {                                       // optional; else Raven shades the DEM
        "overview": { "href": "ortho_ov.webp", "bounds": [xmin, ymin, xmax, ymax] },
        "tiles":    [{ "href": "ortho_t_03_07.webp", "bounds": [xmin, ymin, xmax, ymax] }]
      }
    }
  ],
  "quality": [                                         // per flight pair
    { "from": "2026-01-15", "to": "2026-11-05", "bias_m": 0.018, "nmad_m": 0.076, "coverage_pct": 97.6 }
  ],
  "objects": [ { "class": "car", "x": 0, "y": 0, "score": 0.9, "flight": "2026-11-05" } ],  // optional
  "measurements": "measurements.json"                  // optional: Raven's existing measurement format
}
```

Sizes: float32 at 1 m ≈ 30 MB per raster; K158 = 2 design + 3 flight rasters ≈ 150 MB, loaded once (cm-quantized
int16 halves that but moves cells across the ±5 cm layer edges, so the map would disagree with the bill). Orthophoto: one
overview at ≈ 1 m/px plus 256 m detail tiles at ≈ 0.125 m/px (2048 px), loaded only when visible and zoomed in.

**Reference exporter** (`abhay_core/analysis/export_site_bundle.py`, agent's call): builds this bundle from our
existing outputs (`analysis/out/*.npz`, `design_rasters.npz`, the orthophoto) so the demo runs tonight. It also writes
`measurements.json` for the contract items it can measure, per 200 m section of the axis:
`01.0020` cut (m³), `01.0030` fill (m³), `01.0040` area at EP (m²), `02.0010`–`02.0030` area at OKD (m²), with
`method`, `uncertainty` and `evidence_ref` (station range on the map). The team's backend can produce the same files;
the README gets a short "site bundle" section so they can.

## Numbers the view computes (must match the backend's / `compare.py`)

- Change = DEM_B − DEM_A (or DEM_B − OKD). Deadband: cells with |change| < deadband count as 0. Cut = Σ negative,
  fill = Σ positive, × 1 m² per cell. Clean = same with mask cells (either flight) excluded.
- Progress state per cell from DEM vs OKD / EP with ±0.05 m tolerance, same five classes as `compare.py`.
- Station of a point = projection onto the axis polyline; cross-section = samples every 0.5 m along the perpendicular,
  ±30 m, bilinear from the grids.
- Polygon measures: point-in-polygon over cell centres.
- Unit tests (vitest) for: grid decode, deadband sums, polygon sum, station projection, state classification —
  each against a tiny hand-made grid.

## Settled after the builder check

- **Data and order of work (answered).** The K158 outputs live in the main checkout, `D:/Cluade_WS/Hackathon_CTRL/analysis/out/`
  (not in the worktree): `design_rasters.npz` (`okd`, `ep`, float64) and `K158_<date>.npz` (`cnt`, `sumz`, `minz`) on
  **one shared grid** `grid = [X0, Y0, NX, NY]`, 2,820 rows × 2,660 columns, 1 m, **row 0 at Y0 = the south edge**
  (the exporter flips to the bundle's top-left origin). Flight DEM = `sumz / cnt` where `cnt > 0`. Python:
  `D:/Cluade_WS/Hackathon_CTRL/.venv` (numpy, scipy, rasterio). The exporter runs from there, writes to
  `raven-abhay_core/frontend/public/local-site/`, and is built **first**; the frontend's tests use a small synthetic
  fixture.
- **Region rule (agent's call).** Every total (map, strip, bill) counts only cells inside the **design footprint**
  (OKD ∪ EP), like `compare.py`'s "inside design". A footprint cell belongs to the station of its projection onto the
  axis; cells that project beyond the axis ends or lie on junction legs not covered by the axis go to an
  **"off main axis"** remainder, shown on the map and as its own note in the bill. So map total = Σ bill sections +
  remainder, always.
- **Bill quantities (agent's call).** `flights.previous` = 2026-01-15, `flights.current` = 2026-11-05 (the default
  picker pair, so "show on map" reproduces the period number). Volumes: `qty_cumulative` = first flight (2025-01-22) →
  current, `qty_previous` = first → previous, period = difference. Areas: cell area in the state at the current /
  previous flight. `uncertainty`: volumes |bias| × counted area of the section; areas section perimeter of the state
  × 1 m.
- **Measurements file (user decided: "Not measured yet").** The bundle's `measurements.json` **replaces** the example
  set and holds only measured items (`01.0020`, `01.0030`, `01.0040`, `02.0010`–`02.0030`); the other five contract
  items show "not measured yet" (counts are pitched as the next step). Station 0 = the north end of the bundle's axis.
- **App flow (agent's call).** The bundle loads in the background at start if `public/local-site/site.json` exists,
  otherwise when the user opens a folder. The Site tab is always shown; without a bundle it shows an empty state with
  "Open site folder". After the import → processing walk-through the app opens on Site when a bundle is loaded; flights
  picked in import are matched to bundle flights by the date in the file name, else ignored. With a bundle, its
  measurements become Raven's measurement set.
- **Quality verdict.** Same limits as `risks.ts` (offset 0.02 m, spread 0.03 m, coverage 95 %), same severity: over a
  limit = amber (warning), as Raven does. A pair without a `quality` entry shows "not checked". **User decided: show it
  honestly.** The K158 pair (spread 6–8 cm) shows amber with the reason and the ± it adds to the quantities; pitch line
  "Raven tells you when not to bill blindly".
- **Machine mask (agent's call).** B − A: union of both flights' masks; B − design: B's mask only. A flight without a
  mask: the clean column reads "no mask" instead of a number.

## Left to the builder

- Canvas / SVG structure, pan / zoom maths, tile loading, colour ramps (cut blue, fill red, as is usual), strip
  rendering, exact component split.
- How the folder picker and the `public/local-site/` fetch are wired; loading states and error messages (DE / EN).
- How the reference exporter derives the axis (e.g. from the OKD footprint centreline; junction legs may be left out
  and must then be named on screen) and the machine mask (e.g. blobs > 1 m above max(OKD, DEM_A) and < 2,000 m²).
- Hillshade parameters, overview resolution, tile size.
- Which extras get built if the must-haves land early.
