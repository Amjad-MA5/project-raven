# Continue_Dev – handoff for the next machine / agent

_Written 2026-11-28 ~11:00 CET on the Mac (16 GB, M1 Pro), for the RunPod GPU pod. Branch `danny`._
Hackathon "Eyes in the Sky" (Johann Bunte), submission **Sun 2026-11-29 13:00**. Read this file first, then
`ASSUMPTIONS.md`, then `explore/REPORT.md` only where needed.

## 0. Ground rules (non-negotiable)
- **Data is confidential.** Never commit or upload raw data or anything derived from it (grids, images, renders,
  screenshots, outputs). `data/`, `outputs/`, `explore/figs/`, `explore/cache/` are git-ignored – keep it that way.
  No public hosting, no Hugging Face uploads, no hosted viewers.
- **Never modify the raw files** in `data/raw/`. Derived data goes to `data/derived*/`.
- **External APIs (OpenAI etc.) for testing only** (ASSUMPTIONS T1): send small crops or derived numbers, never the
  full files; final pipeline needs Bunte's OK and a local fallback.
- Commit only when the user asks; never push to someone else's branch (`vaish/data` belongs to a teammate – read-only).

## 1. Setup on the pod (Linux + NVIDIA)
See [`SETUP.md`](SETUP.md): Pixi environments (`default`, GPU `detect`), Hugging Face + sciebo data with
checksums, private backup restore and rebuild. On the current pod, `data/` and `outputs/` are symlinks into the
persistent volume `/workspace/raven-data/`. The Pixi environments live on the container disk, because the volume
refuses the package cache's file operations, so after a pod reset run `pixi install` again.

## 2. What exists (P1 = height-vs-design engine, done)
| Path | What |
|---|---|
| `config/raven.yaml` | every assumption-bearing setting (layers, masks, alignment, flags), assumption IDs in comments |
| `raven/ingest/` | `pointcloud.py` (chunked laspy → zmean/zmin/zmax/zstd/count/rgb grids), `design.py` (LandXML N/E/Z swap, triangle-soup TIN → raster, footprints) |
| `raven/engine/surface.py` | slope-corrected roughness mask, tall-narrow-object mask (>2.5 m above a 10 m grey opening), nearest fill ≤ 5 m |
| `raven/engine/align.py` | vertical bias per flight pair on hard stable ground outside the work area (+25 m buffer) |
| `raven/engine/layers.py` | layer cake: earthworks below EP; road layers top-down from OKD (asphalt 0.29 m, unbound base = rest); sides topsoil EP..EP+0.30; above design; **every lowering = excavation**, layers are only ever "placed" |
| `raven/engine/quantities.py` | items per interval (value, ±, range, billable, assumption IDs), per-flight status, above-design split (original ground vs added material) |
| `raven/engine/flags.py` | bridge mask, review zones: change OUTSIDE design, material ABOVE design (GeoJSON) |
| `raven/pipeline.py`, `raven/qa.py` | run orchestration, `quantities.json/.csv`, `summary.md`, `overview.png`, rasters, zones |
| `raven/validate.py` | accuracy checks (section 4 below) |
| `ASSUMPTIONS.md` | assumption register (🔴/🟡/✅) + questions for Bunte – keep it updated when a number depends on a new assumption |
| `explore/` | exploration report, small JSON/CSV summaries, `scan_review_labels.csv` (90 hand-reviewed object candidates), local viewer code |

Key data facts: EPSG:25832; LAS 1.4 PF7, RGB 16-bit, all class 2, no intensity/gps_time; the original raw delivery includes an ortho only for 2026-11-05
(2.49 cm/px, co-registered with that cloud to ~1 cm); EP and OKD 0.50 m apart; grid origin xmin 389098, ymax 5884564.

## 3. Reproduction baseline (v0.1.0, run 2026-11-28)
| | 01/25 → 01/26 | 01/26 → 11/26 |
|---|---|---|
| Earthworks fill / cut | 170.1k / 17.0k m³ | 128.8k / 17.1k m³ |
| Base course placed | 2.9k m³ | 5.4k m³ |
| Asphalt placed | 2.9k m³ / 7.1k t | 10.2k m³ / 25.0k t (22.7–27.0k at ±3 cm) |
| Road area finished | 8.0k m² | 35.8k m² (31.6–38.2k) |
| Not billed: added above design / change outside design | 9.7k / 9.8k m³ | 10.7k / 24.7k m³ |
Road finished: 3.5 % → 17.6 % → 72.4 % (of 67,430 m²). Status-vs-interval closure within ~1 %.

## 4. Baseline accuracy (from `python -m raven validate`, 2026-11-28)
1. **Noise on stable hard ground:** 4.4 cm per cell, but it is **spatially correlated**: the mean over 25–50 m blocks
   still scatters 3.0–3.7 cm; only at 100 m does it drop to 0.9–1.7 cm. ⇒ the current `residual_sigma_m: 0.01`
   (1 cm × area) **understates** uncertainty for patch-sized quantities.
2. **Inside the design area, road finished in both flights (should not move):** median **−2.2 cm** (01/26→11/26,
   10,062 m²) and −2.6 cm (01/25→01/26, 1,046 m²), although the bias measured outside the work area is ~0.
3. **As-built asphalt vs design OKD (11/2026):** median **−2.1 cm**, NMAD 2.5 cm (5–95 %: −7.0 … +2.2 cm).
   Points 2+3 together: either a ~2 cm vertical error of the 11/2026 flight *inside* the work area (spatially
   varying bias), or real settlement of new embankment. Unresolved – see next steps.
4. **Injected objects into the real 11/2026 surface (23 sites each):** 100 m³ pad → 100.0 (99.6–100.3);
   −150 m³ trench → −150.0; flat heap 314 → 312.5 m³; **steep stockpile (35°) 158 → 146 m³ (−8 %, tall-object mask
   clips the tip)**; truck → 0 (median; 95th pct 15 m³ residue). The pipeline itself is exact.
5. **Method sensitivity (change vs baseline):** fill ±2.5 % for every variant (robust). Asphalt/base ±3 % (5 % for
   zmin). Grid 1.0 m vs 0.5 m ≤ 3 % on billable items. **Fragile:** finished area (−24…−30 % with zmin, because the
   ±5 cm tolerance band meets the 2 cm offset), topsoil (−13…−20 % with zmin), cut (+27 % without the tree mask =
   tree clearing counted as cut; ±7–10 % with fill distance 2/10 m), above design (±10–40 %).

Honest confidence today: fill ≈ ±4 %, asphalt/base ≈ ±10–15 % (thickness assumption L1 dominates, then the 2 cm
offset), cut ≈ ±10–25 %, finished area ≈ ±25 %, topsoil ≈ ±20 %.

## 5. Next steps, in order
**Finish P1.** Section 9 records implementation and validation of steps 2–6. The following list preserves the original investigation order.
1. **Investigated on the pod, attribution still open.** See section 8 before selecting an alignment tie. Original checks: (a) dz on **bridge decks** 01/26→11/26 (rigid, no settlement; currently masked –
   use `flags.bridge_mask`), (b) dz on other in-design hard surfaces on old ground vs new embankment, (c) fit a
   low-order trend (plane/quadratic) to stable residuals – doming/tilt? If flight error: add an in-work-area tie
   (finished road in both flights / bridge decks) to the bias; if settlement: report it, don't correct it.
2. Replace `residual_sigma_m × area` with a scale-aware uncertainty from section 4.1 (e.g. per 50 m block σ≈3.5 cm,
   blocks independent + common term from the 200 m block IQR).
3. Finished-area robustness: report with tolerance sensitivity (±3/5/8 cm) and/or classify after the offset fix.
4. Cut: separate vegetation/tree clearing (tall-object cells in A that are gone in B) from soil cut – likely a
   separate billing item (clearing) anyway.
5. Steep stockpiles: exempt wide-based objects from the tall-object mask (only matters for non-billable above-design).
6. Add the validate outputs to `summary.md` / bill as an "accuracy" section.

**Then the plan:** P2 bill (Excel by item + per road section via chainage from the design, + map with evidence) –
MVP by Sat 14:00 · P3 lengths (finished road length from chainage; curbs stretch) · P4 validation (= `validate.py`
+ cross-sections + M3C2 on one area) · P5 German invoice text / plain-language Q&A · P6 candidate checker on the 90
labels · P7 materials inventory (pitch bonus).

## 6. Objects (P6/P7) – where things stand
- Corridor scan (OWLv2 zero-shot, 2,601 tiles of 12 m) + 90 hand-reviewed candidates in `explore/scan_review_labels.csv`:
  4 gullies, 4 inlet grates, 2(+4) manholes, 3 covers, 3 outlets, 5 GCP targets, 24 material items, 39 false positives.
  Zero-shot can't rank them; the list is **not exhaustive** (no recall measurable).
- Teammate branch `origin/vaish/data` has `vlm-eval/vlm_mark.py`: numbered candidates on a tile, an OpenAI vision model
  votes 3× (majority), with control/synthetic tests – a ready-made P6 checker; evaluate it against our 90 labels.
  Also `laz-loader/` (fast windowed .laz reads), SNAP / segment-lidar (SAM 3) GUIs – unvalidated on construction.
- Labelling plan (agreed direction): label for **evaluation**, not training – a complete inventory of manhole covers,
  gullies/inlets, outlets (points) and curbs (lines) in a few defined corridor stretches, in QGIS on the ortho,
  saved as GeoPackage in EPSG:25832 under `data/labels/` (git-ignored). Too few instances on one site to train a
  detector; use labels to measure recall/precision of candidate generator + checker.
- Buried items (pipes) are invisible after backfill – only visible in a flight where the trench is open.

## 7. Gotchas met
- Pod RAM: the full 0.5 m pipeline peaks ~4–8 GB; 0.25 m grids need ~4× – fine with ≥ 48 GB, not on the 16 GB Mac.
- `pgrep -f "<pattern>"` matches the waiting shell's own command line → wait loops never end. Use a pid file / `$!`.
- macOS-only: pip torch + conda GDAL → duplicate libomp segfault. On Linux test `import torch, rasterio` together.
- laspy `LazrsParallel` + `fork` (DataLoader workers) can deadlock (teammate's finding) – use single-threaded lazrs in workers.
- Ortho: never read it whole (12.6 Gpx); use rasterio windows/overviews (`out_shape=` picks an overview).
- LandXML points are N E Z (swap); line-only "Linien" surfaces have no faces; TINs are triangle soup.

## 8. Linux pod verification (Pixi)

The existing pod environment runs the commands in section 1 with `pixi run` in front of each Python command. The local executable is `/root/.pixi/bin/pixi` if it is absent from PATH. The active branch is `danny`.

`pixi run python -m raven ingest` rebuilt all three flights and both design grids. `pixi run python -m raven run` reproduced both columns of section 3 at the displayed precision, including both sensitivity ranges and the finished-road percentages. `pixi run python -m pytest -q tests` passed all six tests. The local run is `outputs/run_20261128-102223/`. For the closure check, compare the decrease in remaining fill with interval fill minus the *below-subgrade* cut component. The total cut also includes excavation above subgrade.

### Finish P1, step 1 — investigation before any correction

The raised crossings in the bridge mask sample multiple levels. Both the cell means and the upper envelopes changed substantially between January and November. The same finding extends into the adjacent design gaps. These crossings cannot serve as rigid vertical references for this interval.

The negative road residual persists when selecting finished road from January alone. It also appears on hard road near its earlier grade. Road on raised ground shows a larger pooled drop, but the groups occupy different stretches and the difference changes sign with spatial matching. A plane fit to the exterior controls explains little of the road residual. A quadratic predicts held-out regions less accurately. The in-work-area visual GCP labels lie on surfaces that underwent construction.

**Decision.** Keep the production alignment pending independent survey evidence. A3 (spatial alignment), L4 (absolute finish versus design) and L5 (settlement) remain open. The next discriminating evidence is repeat levelling or per-flight survey checkpoint residuals at permanent marks near the road, and settlement records on the raised sections.

The confidential [local diagnostic report](outputs/p1_offset/report.md) contains the bridge audit, road cohorts, spatial holdouts, sensitivities and Pixi reproduction commands. The diagnostic tables live under `outputs/p1_offset/` and the extracted controls under `data/derived/`.

## 9. P1 measurement updates and site report

Run `pixi run python -m raven run --validate` for the full local report. The standard `run` includes interval accuracy and tolerance checks. The extended run also writes a matching `validation/accuracy.md` with injection checks and method and grid-size sensitivity. Section 3 remains the reproduction baseline for engine v0.1.0.

- Volume uncertainty uses actual occupied areas within correlation blocks. The local component uses the NMAD of exterior block means. A common component uses the 200 m block-median IQR divided by 1.349, subject to the configured floor. The block errors combine in quadrature with the common error (U1). The run records both calibration terms, sample counts and fallback usage.
- The finished-area scenarios apply allowable shortfalls of 3, 5 and 8 cm to both dates and retain the existing upper limit for above-design material. The central result uses the configured production threshold. The interval report also measures the height change on directly observed road finished on both dates.
- The cut line excludes estimated lowering beneath disappeared tall objects. Both the footprint and the withheld volume have review rows and evidence rasters (M7). Smooth mound crests can survive the tall-object filter when their observed side slopes are continuous across its window (M6). The ordinary roughness mask still applies.
- `quantities.xlsx` contains measured work, review items, accuracy, finish scenarios and spatial quantities. `site_report.pdf` shows the two intervals with earthworks maps over the dated local orthophoto where available. `survey_squares.geojson` contains the workbook's georeferenced 100 m square totals. The squares use metric grid coordinates. Official chainage and contractual items require Bunte's alignment and bill of quantities.

Keep the workbook, reports, maps and validation files together under the ignored run directory. The earlier offset investigation and outstanding A3/L4/L5 survey questions remain applicable.

Verification on the pod completed with both the standard command and the full `--validate` run. All 13 tests passed. The full run includes the 1 m regrid, method variants and known-volume injections. Its two PDF pages, workbook links and spatial square totals were checked against the JSON and CSV quantities. The [verified local report](outputs/run_20261128-105829-823178/summary.md) links the PDF, workbook and GIS evidence. [Full validation results](outputs/run_20261128-105829-823178/validation/accuracy.md)

## 10. Tighter road-height inspection

Run `pixi run python -m raven precision` for the opt-in inspection. The [local precision report](outputs/precision/latest/precision.md) links its GIS rasters, tolerance scenarios and dated orthophoto review sheets. This command writes into the ignored precision output folder and leaves the billing run and its alignment intact.

The inspection evaluates the design TIN on a grid with half the production cell width. It compares the existing grid, direct fine-cell means, design-slope centring, local height smoothing and, when available for the same flight, RGB-guided smoothing. Estimator selection uses development squares. Disjoint point halves in held-out spatial squares test prediction and known-height injections test patch recovery. A second seeded partition checks sensitivity to sampling. The two-sided ±2 cm map requires consensus across both splits and flags insufficient support and disagreement. The separate 1/2/3/5 cm interval scenarios use the billing definition of allowable shortfall. Common-footprint and full-footprint results are reported separately.

The imagery is used locally for edge tests and visual review. Flight-wide vertical error is shared by point halves and by the corresponding orthophoto. Surveyed permanent checkpoints and Bunte's contractual tolerance remain the evidence needed to change the billing threshold (U2, A3, L4, L5).

The [verified experiment](outputs/precision/run_20261128-113136-826156_26vhwna3/precision.md) includes both seeded partitions and the signed patch injections. The three GeoTIFF histograms reconcile to the reported class areas, all eight CSV scenarios match the JSON, and all three orthophoto review pages were verified. All 20 tests passed. For this run, geometry alone was selected for the height estimates. The image provided additional evidence at edges and in the review sheets. The results support a tighter inspection threshold while absolute survey accuracy remains open.

## 11. Earthworks across the survey series

The quantity workbook now includes an **Earthworks by phase** sheet. The Markdown summary and the `earthwork_activity` field in `quantities.json` show fill, excavation and their gross activity across consecutive surveys. Excavation above and below design subgrade are breakdowns of the cut total. The project total excludes outside-design flags, withheld cut and pavement placement. Material reused on site can appear in both cut and fill. Intervening work can be invisible within a survey interval.

The reports in the verified billing run were refreshed from its existing interval measurements. The workbook reconciles to the JSON for each phase and the total. All 21 tests passed.

## 12. Offline pipeline walkthrough

Open [the private HTML walkthrough](outputs/pipeline.html) directly in a browser. Regenerate it after a completed quantity run with `pixi run python -m raven.preview`. Survey images, overlays and interval statements are embedded. The workbook, PDF, GIS and precision-report links point to their individual local run folders. Keep the generated HTML under ignored `outputs/`.

Select an interval, switch between its dated survey images, and inspect a 100 m square for local quantities. Earthworks and newly finished road overlays sample the run's evidence rasters for display. Square and statement quantities use the measured outputs at their original resolution. The orthophoto is available for its own date. Reviewed candidate crops document visibility on that flight.

The next build after this review is segmentation of visible pavement, road surfaces and individual drainage objects. Evaluate on completely labelled, held-out corridor sections, then reconcile objects across dates with visibility checks and human review. Remaining product work includes private scan intake and job execution, audited review decisions, and a mapping from measured quantities to approved contract items, units, rates and stationing. Independent survey checks and reference quantities remain open.

For the current pod session, open the running viewer on [localhost port 8000](http://127.0.0.1:8000/). Remote editor sessions can forward port 8000 privately.

## 13. Local quantity checks using German pavement examples

Run `pixi run python -m scripts.check_reference_scenarios outputs/latest` to print a CSV for both intervals. Pass a frozen run directory to reproduce an earlier comparison. The check uses the run's saved configuration, dated evidence masks and bias, with the matching cached design and flight grids. It recalculates the configured asphalt, fill and cut quantities and checks them against the recorded statement to rounding precision. The direct-observation column sums only cells with usable observations on both dates. Comparing this column with the total measures reliance on interpolation. Survey accuracy and the material present at a given height still need independent evidence.

For L1, the comparison uses two published asphalt packages from a German B85 design. The northeast ramp uses 22 cm (4 cm surface and 18 cm asphalt base, page 9). The northwest ramp uses 26 cm (4 cm surface, 8 cm binder and 14 cm asphalt base, page 15). Compare both with the configured site estimate at the same assumed density. These scenarios indicate the effect of package choice. Each section's applicable package and mix remain open. [B85 Mönlas pavement design, Unterlage 14.3](https://www.regierung.oberpfalz.bayern.de/mam/service/planfeststellung_strassen/verfahren_aktuell/b85_kreuzungsumbau_moenlas/u_14_03_bemessung_oberbau_nach_rsto_12_24_-_methode_1.2.pdf)

A separate Saarland resurfacing tender specifies a symmetric ±1 cm height tolerance for the wearing and binder courses under its Deckenbuch / levelling provision. That condition concerns measured surface elevation. The pipeline's finish rule is a progress indicator, and B5 (contract billing tolerance) remains open. [Saarland tender 25-0076SB, sheet 44](https://www.dtvp.de/Satellite/public/company/project/CXP4Y6H52HD/de/documents/serviceDescription/Baubeschreibung.pdf)

The [private comparison CSV](outputs/reference_checks/run_20261128-105829-823178/comparison.csv) records the completed check. The later interval's excavation has the largest proportional dependence on interpolated ground among the earthwork rows. Inspect those cells first when reviewing cut.

## 14. November visible pavement and drainage review

Run `pixi run python -m raven segment` and then `pixi run python -m raven.preview`. Open [the segmentation view](http://127.0.0.1:8000/#segmentation). The page links to a dated mask, error sheets, candidate footprints, visual reference points and scores. Segmentation is an optional single-survey stage. Billing still uses the interval geometry engine.

The pavement baseline uses RGB and neighbourhood texture from the November orthophoto at 0.25 m per cell. The class includes paved carriageways and paved paths. Survey transparency becomes no data. The reproducible seed is fixed and only development sections are used to fit the trees. Review files stay under ignored `data/labels/pavement/`: `manifest.json` identifies the date, source orthophoto and candidate CSV, and `review.gpkg` contains projected layers named `sections`, `pavement`, `ignore` and `objects`. Each feature has a section ID. Sections specify development, test or object_challenge as their split. Training and test polygons are spatially disjoint. Pavement polygons and object centre points were visually interpreted by the coding assistant. The review excludes ambiguous surfaces and occlusions outlined in the ignore layer. Outputs are private under `outputs/segmentation/`; each completed run has its own directory and the latest link updates after scoring.

Six reserved sections were scored. See the [private results](outputs/segmentation/latest/segmentation.json) and [section error sheets](outputs/segmentation/latest/review.pdf) for overlap, missed area and extra area. Exposed grey soil is the largest observed source of extra area. An independently labelled set of additional road sections, including bare soil and heavy shadow, is needed for evaluating the next model revision.

Object evaluation reuses the existing deduplicated corridor proposals. It matches proposal centres one-to-one within 0.75 m to visually identifiable gullies, inlet grates and manholes or risers. The ordinary holdouts had no identifiable target objects. Three additional sections chosen around known detections are reported separately, with selection bias. Earlier cloud RGB crops support manual comparison; installation times remain unknown. Do not infer a site inventory or extend these results to buried assets.

## 15. Backend quantity and review handoff

Run `pixi run python -m raven analyze --config config/raven.yaml` to measure all three surveys and publish a private run directory. Use the path printed by the command to find its manifest. Resolve artifact paths against the run directory. The bundle includes the two consecutive measurement intervals, a separate start-to-end comparison, per-station quantities, dated surface states, sample line and point observations, and review cases with matching dated crops and projected geometry. The PDF, Excel, CSV and GeoPackage carry the same revision.

The [backend integration guide](docs/backend.md) covers the Python entry points, CLI, manifest keys and review decision formats. A review can assign a component, split a region by actual area, confirm object visibility on a particular survey, or defer a decision. Preview the quantity change before applying a batch. A saved decision creates a revision. A previous revision can be restored or exported using its frozen measurements. Component review preserves the underlying cut, fill and road quantities. Geometry disputes remain flagged for measurement review.

The [verified private site manifest](outputs/backend/run_4bdfb01663b747bfbbafbc3d132e2d34/manifest.json) links the initial statement and review queue. Both intervals reconcile to the engine and to the station and component exports. The PDF, workbook, CSV and GIS handoff were checked. On a disposable copy of the bundle, verification covered a partial-cell split and a dated object confirmation, including preview, save, retry, undo and historical export. The original site's cases remain available for review. All 24 tests passed on Pixi.

Open [the statement](http://127.0.0.1:8000/pipeline.html#results) or [the review cases](http://127.0.0.1:8000/pipeline.html#cases) in the private HTML walkthrough. Regenerate it with `pixi run python -m raven.preview` on the machine with the survey image grids. It selects the latest completed backend analysis matching the configured project and flights, then reads that run's current revision. Pass `--backend-run RUN_DIRECTORY` to select a specific run. Earlier engine-only runs remain viewable when a matching backend run is absent. The selector under Surveys exposes the January 2025 cloud image in the first interval.

The station and component tables, cumulative statement and dated review crops use the selected revision. The final-survey overlay can be toggled to inspect the source image. Displayed rows and crop images were compared to the frozen exports. All review cases, downloads, small-screen layout and offline rendering were exercised in local Chromium.

The [site review history](outputs/backend/run_4bdfb01663b747bfbbafbc3d132e2d34/revisions/r0001-867f02d4/revision.json) records the first human November corrections. The HTML uses the current revision for case overlays and displays flagged segmentation windows separately from reviewed surface labels. Original model overlays and unrounded height measurements remain available as evidence. A disputed outline can be resolved later through a labelled split in project coordinates. Dated patchwork reviews exclude the corresponding proposals from asset counts.

For an integration fixture, run `pixi run python -m examples.backend_example /tmp/raven-example` with a fresh destination directory. Its clouds, design and route are generated from scratch. The site bundle and reviewed spatial references remain private.

Chainage is provisional on each traced branch. Asset lengths and counts identify their coverage and review status. Absolute elevations, contract items, rates and material layer assumptions still need independent evidence for a payable statement. See D6, V2 and B1–B5 in [the assumptions register](ASSUMPTIONS.md).

## 16. Native-resolution November surfaces

The native surface candidate reads original orthophoto pixels and uses native-resolution crops for boundary review. The separate display overview uses the reviewed raster. The [backend guide](docs/backend.md) documents private geographic label reuse, exact pixel/ledger intersections, native artifacts and commands for generating or scoring a candidate. The original segmentation model stays selected pending independent blind reference outlines and the two promotion checks.

The [verified site revision](outputs/backend/run_4bdfb01663b747bfbbafbc3d132e2d34/revisions/r0004-f0623b00/manifest.json) and [local native map](http://127.0.0.1:8000/pipeline.html#native) are ready. The candidate improved pooled pavement overlap and had higher mean boundary error on the same six holdout footprints. All 2,208 station, period and measurement combinations reconcile to the frozen ledger within the configured tolerance. The final blind pack contains 300 sample points and 12 tracing windows. Every reserved 100 m block is spatially disjoint from the existing labelled sections. All 30 tests passed, including a fresh synthetic backend run with a native orthophoto, geographic review import, scoring a returned pack and pinned historical export. The site pack still awaits independent human labels.

## 17. Supplemental survey imagery

The January 2026 GeoTIFF and both supplemental JPEG bundles are stored alongside the original November GeoTIFF in the private orthophotos directory. The incoming paths are compatibility links. The [delivery manifest](data/incoming/bunte-sciebo/manifest.json) records paths, transfer hashes and how existing files were matched. The 2025 survey still has point-cloud imagery only. Existing pipeline runs use the original inputs.

## 18. Session 2026-11-28 evening (Claude Code): 2D-change experiment, labelling tools, road-marking boxes

Rebuild instructions are in [`SETUP.md`](SETUP.md). Labels, scores and both agents' transcripts are in the private
backup archive (§3 of SETUP), not in git.

- **Experiment labeller.** `raven/experiment/labeler.{py,html}` is a local web tool for the Codex experiment pack in
  `outputs/experiment/`. It has point labels with native-resolution texture crops, and patch painting/polygon/fill
  tools that write a gap-free, overlap-free partition to `gt_patches.gpkg`. Run
  `pixi run python -m raven.experiment.labeler`.
- **Experiment result (scored after the 60-minute window).** All 210 points and the six reference patches were
  human-labelled. 95 m² (2.5 %) of patch gaps were filled with the nearest human class, marked
  `label_source = agent:nearest-fill`. The decision rules select C (RF + DINOv2), but only because of January, where
  the reference has two classes. On November, B and C tie (macro F1 0.446). Asphalt area is −15 % (fall back to 3D
  areas). 2D–3D agreement 85.4 %. Fix alignment first. Point-level leave-one-tile-out scores also tie B and C. The
  largest confusion is gravel versus bare soil, so check that labels are consistent. Details:
  `outputs/experiment/RESULTS.md`, `RESULTS_points.md`.
- **Drainage candidates into the annotator.** `scripts/object_review_list.py` builds a click-through list of the 152
  OWLv2 proposals. `scripts/import_model_boxes.py` imports 83 of them into the running TIFF annotator as editable
  boxes with `source: "model"`. The annotator branch `feature/tiff-box-annotation-model-boxes` adds the optional
  `source` field (`model` / `model-checked`), dashed unchecked boxes, **C** to confirm, `[` `]` to step through, and
  class colours. After the user's audit, the label file holds 60 boxes: 49 Arrows, 5 Manhole, 4 Gully, 1 Bike Symbol,
  2 unassigned.
- **Road-marking detector: built, in [`detection/`](detection/README.md) (portable package `roadmarks`).**
  Inputs are the orthophoto and a road map (the November pavement mask, grown by 1.5 m; pixels outside are blanked).
  It scans tiles, downsampled 2× (5 cm) or 5× (12.5 cm), and returns boxes in native ortho pixels, plus
  JSON/GeoJSON/CSV and annotator boxes. The dataset exports YOLO, COCO JSON and Pascal VOC, with a spatial split
  where the stricter split owns overlapping pixels. Arrows only (49 labelled). The clearest gain came from a
  balanced training stream (test AP 0.59 → 0.69 at 5 cm, precision 1.00). Public RoadTrafficMARKS (Zenodo,
  CC-BY-4.0, ~12k aerial arrows) used alone gives test AP 0.71 at 12.5 cm. Fine-tuning on our ~30 arrows and
  copy-paste augmentation did not improve test. Larger models (yolo11s/m) were running on 2026-11-29. Results and
  commands: `detection/README.md`. The run outputs are in `outputs/detection/` and the public data in
  `/workspace/external/`.

## 19. Zero-shot surface models and height fusion (2026-11-29, V4/V5)

`pixi run -e detect python -m raven fuse` runs SegFly-Firefly (DINOv3 ViT-B/16, CC BY-NC-SA 4.0) at 2.5 cm on the
November orthophoto, strictly inside the design corridor (EP or OKD, bridge excluded), and crosses the visible
material with the cleaned flight height against EP/OKD (`layers.classify`, L1/L4 tolerances). Outputs under ignored
`outputs/surface_fusion/latest_<date>/`: `material_0p5m.tif`, `pavement_25cm.tif` (same format as the segmentation
pavement mask), `fused_state_0p5m.tif` (legend in `fused.json`), `review_zones.geojson`, quick-look PNG.
Informational only (T2). The model clones live in `/root/external/` (container disk: re-clone after a pod reset;
the network volume refuses `git clone`). If `pixi install -e detect` hangs after installing, call
`.pixi/envs/detect/bin/python` directly.

- **Bake-off** (`scripts/explore_surface_models.py`, results `outputs/segfly/bakeoff/`): SegFly 2.5 cm wins by the
  fixed rule — November test sections IoU 0.929 (current RGB/texture model 0.740), November patch macro F1 0.57,
  asphalt area +1.6 %. SegFormer (Semantic Drone Dataset) peaks at 0.863 and calls the January site paved-area;
  the ensemble does not beat SegFly. January stays weak for every model.
- **Fusion, November corridor (180k m²):** 46.6k m² paved and finished by height (96 % of the geometric finished
  area); 6.2k m² paved between the base top and OKD − 5 cm (partial package / L4 evidence); 2.0k m² paved below the
  package; 10.1k m² paved outside the road design (review); 64 review zones. Paved within 3/5/8 cm of OKD:
  34.9k / 46.6k / 50.9k m². Inside the corridor the test-section IoU is 0.914 (old model 0.740).
- **January phantom asphalt** sits outside the road footprint or metres below the package, so the fusion flags it
  for review instead of calling it finished (1 m² of finished asphalt across three January tiles).
- **Detector ROI:** all 38 labelled arrows inside the corridor are on the new pavement mask; 11 of 49 arrows lie
  outside EP/OKD and are lost by the strict corridor rule.
- Open: about 39k m² of "above design", mostly vegetated side slopes above EP + topsoil + 10 cm — check the side
  design (L2/M4) before reading it as stockpile.

## 20. Volumes and road area with orthophoto help (2026-11-29, M8, V6, V7)

Site sequence (confirmed by the site team): 2025-01-22 before construction (fields, old roads); 2026-01-15 under
construction, gravel, **and the north-west stretch already asphalted without markings**; 2026-11-05 road built.
`raven fuse --date 2026-01-15` and `--date 2026-11-05` must exist before `raven run` (both use `latest_<date>`).

- **M8 machine mask (off):** `scripts/validate_volumes.py`. SegFly's vehicles are mostly moving cars that the
  multi-view cloud already averages out; every item moves ≤ 1 % and ≤ 0.1 × ±. Material attribution per volume
  (end-date top) is in `outputs/volumes/latest/`: 93 % of asphalt placed is visibly asphalt; 89 % of material added
  > 0.3 m above design by November is vegetated (grassed slopes, not stockpiles); 1.2k m³ of "topsoil" lies under
  paved paths in EP-only areas (raise with Bunte).
- **V6 visible-pavement gate (on):** `layers.visible_pavement`. Asphalt and "finished" only where that date's
  orthophoto is paved; unpaved rise into the asphalt band is unbound base; asphalt laid over gravel already in the
  band counts. Interval 1 asphalt 2,934 → 2,274 m³, interval 2 10,175 → 10,358 m³ (`scripts/validate_pavement_gate.py`).
- **V7 road area (on, informational):** `road_area` in the config, items "Road area newly paved (orthophoto)" etc.
  per interval and `rasters/road_area_<A>_<B>.tif` (0.25 m classes). Per 10 m piece, chained per date so area is
  counted new once. The HTML report (`scripts/surface_fusion_report.py`) shows the classes at the problem windows.
- **V8 markings (on):** `pixi run python -m raven markings` (both orthophoto dates, ~7 min each) writes
  `markings_25cm.tif`. Rule from the site team: white markings = top course laid. Marked new road counts as finished
  at any height inside the asphalt layer; marked road outside the layer is an existing road at another level.
  Jan 2026→Nov 2026 finished road 38.0k m² (33.3–38.3k at 3–8 cm on unmarked pieces), 19.0k m² of it marked.
  As-built asphalt thickness on marked pieces that started at the base top: median 23.9 cm (IQR 22.0–26.8) vs the
  assumed 29 cm (L1). Doubt review image: `outputs/surface_fusion/doubts.jpg`.

## 21. Final pipeline (decided 2026-11-29)

One command, in the `detect` environment: `pixi run -e detect python -m raven all` (≈ 30 min; `--reuse` keeps the
existing fusion and markings outputs and takes ≈ 3 min). Order: ingest → per orthophoto date `fuse` (SegFly
2.5 cm) + `markings` → `run` → `scripts/surface_fusion_report`. Outputs: the usual `outputs/latest/` (quantities,
workbook, site PDF, rasters) and `outputs/surface_fusion/report.html`.

Decisions: SegFly 2.5 cm (V4) · visible-pavement gate on (V6) · machine mask off (M8) · road area per 10 m piece
chained per date (V7) · white markings = top course laid, decided over 30 m (V8) · finished tolerance 5 cm, range
3–8 cm on unmarked road · asphalt package stays 29 cm in config until Bunte confirms (as-built evidence 23.9 cm, L1).
The billed "Road area finished to design surface" is now the orthophoto area on the 0.5 m raster (ties between 0.25 m
sub-cells alternate, unbiased); "Road area finished – height only, 0.5 m (cross-check)" keeps the old engine value.

| Final figures | 2025-01 → 2026-01 | 2026-01 → 2026-11 |
|---|---:|---:|
| Earthworks fill / cut | 170.1k / 16.8k m³ | 128.8k / 17.2k m³ |
| Unbound base placed | 3.6k m³ | 6.0k m³ |
| Asphalt placed | 2.3k m³ / 5.6k t | 10.4k m³ / 25.4k t |
| Road area finished (billed) | 11.9k m² (10.8–12.3k) | 38.1k m² (33.3–38.3k) |
| Height-only cross-check | 7.3k m² | 34.9k m² |
