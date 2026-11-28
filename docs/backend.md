# Raven backend handoff

Raven is a local batch library. The CLI and Python API produce the same bundle. A successful command prints the path to its manifest on stdout. Logs go to stderr. Treat a nonzero exit or Python exception as a failed operation.

## Run and read

```sh
pixi run python -m raven analyze --config config/raven.yaml
pixi run python -m raven review-apply --run RUN_DIRECTORY --decisions batch.json
pixi run python -m raven export --run RUN_DIRECTORY --revision r0000
```

```python
import json
from raven.backend import analyze, review_apply, export

manifest_file = analyze("config/raven.yaml")
run = manifest_file.parent
manifest = json.loads(manifest_file.read_text())
statement = run / manifest["artifacts"]["lv_csv"]
cases = json.loads((run / manifest["artifacts"]["cases"]).read_text())
```

Use the **whole run directory** when moving a bundle. Resolve all artifact and image paths against its root, including paths found in a pinned manifest under `revisions/` or `exports/`. Each run gets a new ID. Analysis uses a private, temporary ingest cache and publishes the bundle when its checks succeed. The existing quantity command and its latest report work independently.

## Contract 1.0

| Artifact key | Content |
|---|---|
| `lv_csv`, `workbook`, `pdf` | German LV summary and evidence. Blank quantities or target fields mean unavailable or inapplicable. Prices and contractual positions require external records. |
| `measurement_index` | Stable line IDs such as `P1/fill`, engine raster path, conversion scale, and review case IDs. Integrate positive raster values on valid cells using cell area and scale. |
| `allocations_csv` | Nonzero rows keyed by period, item, station and final component. `stations_csv` and `components_csv` also include measured zeroes. Values retain native precision. |
| `cases` | Stable case ID, projected polygon, reason, question, suggested/allowed labels, amounts by line ID, station IDs, evidence date and current decision. |
| `objects`, `objects_csv`, `station_assets_csv` | Dated candidates, reviewed samples, positions, scores where available, and coverage scope. The JSON includes footprint bounds, dated confirmations, and a crop path. Object counts are limited to reviewed target classes. |
| `spatial`, `station_cells`, `axis_progress`, `line_samples` | GIS axes, station segments and assignment polygons, plus reviewed sample linework and coverage where available. Length samples have their own scope. Axis progress is sampled at metre intervals using engine height-state codes; their names are in `analysis` (255 = outside / unavailable). |
| `initial_fractions`, `review` | Baseline component fractions per engine cell and revision GeoPackage with reviewed polygons, object points and relational quantity tables. Combine the frozen fractions with the chosen revision's case geometries for a reviewed map. |
| `engine`, `endpoint`, `dated_states_csv`, `profiles` | Original engine quantities, separate direct start-to-end comparison, snapshot areas and located cross-sections. Profile CSV includes raw-datum cleaned heights, EP, OKD, and an interpolation flag for each date. |
| `checks`, `analysis`, `revision_record` | Reconciliation to unrounded measurements, item definitions, processing stages and review history. Optional segmentation quality results are linked when available. |

The engine exports signed earthwork change, cut held for review, bridge-excluded measured layers and review zones. In the statement, `cut_below` and `cut_above` are parts of `cut`. Estimated asphalt tonnes and cubic metres describe the same material. Never sum these rows together. Outside-design flags remain in the engine report. Cumulative placed material sums the two consecutive periods. For construction-stage area the period columns report new transitions and cumulative actual is the latest state. Baseline and remaining geometric needs use the corresponding design horizon. A road that existed in the first scan can contribute to final coverage.

November's orthophoto attributes quantities to the location's eventual component. The visual baseline groups paved pixels within the designed road as a carriageway candidate and paved pixels elsewhere as other paved. Its 0.25 m pixels nest in the 0.5 m measurement cells. Unsupported or interpolated final surfaces retain unknown coverage. A case footprint awaiting review carries a pending allocation. A selected 8 m footprint may include cells outside quantity support; their quantity contribution is zero. Installing an asset between flights requires separate evidence.

For this site's optional spatial reference the config names an ignored GeoPackage under `backend.reference`. The axes layer needs a unique `branch_id` and a directed LineString in the project CRS. Chainage starts at its first vertex. Each branch restarts at zero. Station boundaries are every 100 m, including the final partial segment. Assign cell centres to their closest axis. Differences of at most 2 m between the two closest branches go to `junction`; cells beyond 80 m go to `unassigned`. This convention makes junctions and omissions explicit. Missing reference data produces an unassigned breakdown. The optional `lines` (LineString) and `posts` (Point) layers use the fields `id`, `kind`, `coverage_id`, `date` and `status`. Use the survey date in YYYY-MM-DD format. Each `coverage_id` identifies a polygon in the `coverage` layer.

## Resolve a case

Cases, splits and crops use the projected coordinate system in the manifest (EPSG:25832 for the site). Geometry dictionaries use GeoJSON geometry syntax in that CRS. Crop bounds are west, south, east, north. All dated images and the transparent PNG overlay for one case share those bounds and orientation. Multiply horizontal pixel fraction by the width and add west; subtract vertical pixel fraction times the height from north. Apply the final component overlay only to its labelled survey date. A missing dated image is JSON null.

```python
case = next(c for c in cases if c["kind"] == "component")
batch = {
    "run_id": manifest["run_id"],
    "expected_revision": manifest["revision"],
    "request_id": "field-review-001",
    "decisions": [{"case_id": case["case_id"], "action": "label", "label": "paved_path"}],
}
preview = review_apply(run, batch, dry_run=True)  # before/after rows, no revision written
receipt = review_apply(run, batch)
updated = json.loads(receipt.read_text())
```

Add `--dry-run` to the review CLI to print the proposed per-station, component, period and item changes as JSON before saving. Object decisions appear in the proposed state.

Use a fresh request ID for each distinct batch. The same ID and identical content return the original receipt, including after subsequent revisions. A stale expected revision or a reused ID with different content raises `ValueError`. Reload the current manifest before submitting a new decision. Only one decision per case is allowed within a batch. Decisions apply together under a per-run file lock on the local filesystem.

| Action | Additional fields and effect |
|---|---|
| `accept` | Confirm the suggested final component for the whole footprint. |
| `label` | Supply `label` from the case's allowed values. |
| `split` | Supply `parts`, a list of at least two objects with `label` and projected Polygon or MultiPolygon `geometry`. They must cover the original region without gaps or overlap. Each measured cell is apportioned by actual intersection area. |
| `confirm` | Object case only. Supply `survey` and `label` from the case. The selected date must have an image. Confirmation updates visibility for that date. Installation time stays unknown. |
| `segmentation_review` | A component’s visual outline is disputed. Supply a `reason`. Its surface class stays pending until a replacement label or split is submitted. The case geometry marks the window to inspect. |
| `defer`, `geometry_review` | Optionally give a reason. The component amount remains pending. Geometry review flags the underlying measurement for follow-up. |

The component label `ongoing_construction` records the observed construction stage on the final survey. The object label `patchwork` records a dated surface repair and excludes that proposal from drainage counts. `overlay` preserves the model evidence. Where a review supplies a final-survey observation or flags the segmentation, `review_overlay` links a PNG of the revision’s footprint in the same crop coordinates. The component CSV includes review labels in use even when the original component raster predates those labels.

Undo by submitting the current run ID, expected revision, new request ID, and `restore_revision` instead of `decisions`. This creates another revision. Older receipts and evidence remain available. Exporting an old revision creates a standalone export manifest in the same run without changing the current revision. Subtotals reconcile to frozen measurements within 0.1% per period and item. This tolerance tests bookkeeping.

## Native surfaces

The site config enables the native candidate in `analyze` when the dated orthophoto and baseline annotations are available. To add it to an existing bundle run `pixi run python -m raven segment-native --run RUN_DIRECTORY`. The stage reads the original RGBA windows and all survey returns in and around the study windows. A decision tree fitted on the seven development sections uses native colour and local texture. A neighbourhood median stabilises the prediction. Measured local heights, height steps, slope and design proximity separate candidate surface types. The second band of `native_candidate` records the number of original returns in a roughly 25 cm neighbourhood, capped at 255. Band 1 holds class codes. Zero is outside image or analysis coverage. See `native_grid` for the exact source affine, class names, image hash and processing windows.

The manifest provides `native_surface` (reviewed raster), `native_components` (reviewed polygons), `native_station_areas` (observed final area and unobserved ledger support), `native_allocations` (candidate allocations of the frozen engine items) and `native_areas` (study-wide pixel and polygon cross-checks). The study extent includes a 5 m buffer around measured support and outside-design zones, plus evaluation sections. Station quantities use the engine support. Each ledger cell receives its actual area overlap with the native lattice. Reviewed polygons take precedence inside their exact edges. The display raster represents edge pixels by their centres. The `finish` item remains the height-based transition. Class names and `selected_surface` identify the candidate and selected outputs separately.

The private geographic registry lives under `data/labels/backend/native/` keyed by project, date and orthophoto SHA-256. Geometries from matching surveys carry into subsequent native runs. The selected observation layer is frozen in each bundle. After a review changes a run, the next manifest marks the native stage for refresh. Run `segment-native` again to publish revised native products. Historical exports keep their pinned links.

Use a **copy** of `native_blind_pack` for independent labelling. The `points` layer accepts centre labels. For the reserved `sections`, draw paved polygons in `pavement`, put genuinely ambiguous areas in `ignore`, and enter the section ID on each feature. Mark a section reviewed after inspecting the entire window, including a window with zero paved area. The separate outline task GeoPackage and its native georeferenced crop are for correcting disputed geometry. A partition can be submitted using the existing split action.

Run `pixi run python -m raven surface-score --run RUN_DIRECTORY --labels RETURNED_COPY.gpkg` to publish the blind comparison. Both predictions are evaluated on the native lattice over identical covered reference pixels. Boundary error is a symmetric mean edge distance in metres. A one-sided missing boundary receives the window diagonal as its penalty. Returning all reserved boundary windows, higher overlap and lower error are required to select the candidate. The independent class-point confusion and per-class support are reported separately.

## Synthetic example

```sh
pixi run python -m examples.backend_example /tmp/raven-example
```

Supply a **new directory**. This command creates invented point clouds, two design TINs and a demonstration axis, then runs the ordinary backend. The resulting run directory under `results/backend/` is the shareable example bundle. It exercises missing orthophotos, direct endpoint measurements and review using cloud colour. The tests use the same generator to check split areas, retry, stale revisions, restore and historical export. Keep all real bundles, local labels and derived imagery private.
