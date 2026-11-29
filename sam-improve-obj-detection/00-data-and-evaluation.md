# 00 · Data and evaluation protocol

Shared by both phases. Build this first (WP1, WP2); nothing in Phase 1 or Phase 2 is interpretable without it.

## 1. Class registry

One row per class, in `configs/classes.yaml`. Everything downstream iterates over this file; no class name is hard-coded elsewhere.

| Field | Meaning |
| --- | --- |
| `name` | must equal the class string in the annotation-tool labels (e.g. `broken-white-line`) |
| `prompts` | candidate text prompts, English noun phrases; the best one is chosen in experiment E0 |
| `kind` | `count` (billed in `Stk`: manholes, gullies) or `length` (billed in `m`: kerbs, markings) |
| `unit`, `oz_hint` | billing unit and optional contract item number, only used for the output contract (section 7) |
| `nominal_size_m` | rough object size in metres, measured from the labels (median of the long and short side), used to pick the match radius and chip level |

Rules: do not guess sizes; compute them from the labelled boxes. A class with fewer than the minimum labels (section 3) is registered but skipped, and the report says so.

## 2. Reading the labels (WP1)

1. Read `annotation-tool/labels/*.json` **(read: schema `image{id,name,width,height}`, `boxes[{id,x,y,width,height,class,angle}]`, `classes[]`)**. Coordinates are full-resolution raster pixels.
2. Read `annotation_tool/` (front-end code in `web/` and `annotations.py`) to settle two things and write them into `labels.py` as comments and unit tests: is `(x, y)` the box centre or a corner, and is `angle` in degrees clockwise or counter-clockwise from the +x axis. Verify by drawing the boxes over a crop of the orthophoto and **looking at the picture**. Do not infer it from the numbers alone.
3. Convert each box to (a) a rotated polygon in raster pixels, (b) its axis-aligned enclosing box (for SAM 3 box prompts), (c) world coordinates with the raster's affine transform (EPSG:25832, metres). Keep all three.
4. Labels belong to one orthophoto (`image.id`, a SHA-256 of the file). Labels made on the 2026-11-05 raster are not valid for the 2026-01-15 raster; the second date is used only for the consistency check in `01` E9.

## 3. Label budget and labelling protocol

The evaluation needs **exhaustively labelled regions**: inside a region every instance of the class is labelled, so unlabelled detections there are false positives. Labels collected only around interesting objects cannot measure precision or count error.

- **Regions.** Record them in `regions.geojson` (polygons in EPSG:25832, one property `split`: `train`, `val` or `test`). The annotation tool does not store regions; the labeller must say which areas they covered completely. Detections outside every region are ignored by the scorer.
- **Region shape.** Contiguous corridor stretches of about 200 m length (the example measurement file in the Raven repo uses 200 m sections **(read)**), including the full road width plus verges, chosen to include hard cases: shadows, patched asphalt, other covers, parked machines, stockpiles.
- **Minimum budget (proposal)**: test ≥ 100 instances and val ≥ 50 instances **per class**, spread over at least 3 regions each; train pool as large as the labeller can afford. Fewer than that gives intervals too wide to separate configurations; the report must show them.
- **Independence.** Test regions are at least 100 m away from any train or val region, along the road and across it, so that tiles and context windows do not overlap **(proposal)**.
- **Pre-labelling is allowed only for the train pool.** Candidate boxes from SAM 3 (Phase 1 outputs) may be loaded into the annotation tool to be corrected by a human. Val and test regions are labelled without model suggestions, or every suggestion is audited box by box; otherwise the measured recall is inflated.
- **Hard negatives.** Within regions, no extra work is needed (everything unlabelled is negative). Outside regions, also record a few look-alike areas as `train` regions with zero instances; Phase 2 needs them.

## 4. Tiling and splits (WP1)

- The manifest lists every analysis chip: `chip_id`, `level`, `i`, `j`, raster window, world bounds, `split`, `n_gt`, `valid_fraction`. Build it with `raven_dashboard.road_tracking.grid.Chip` and `Coverage` so the geometry equals the dashboard's (1008 px chip, 126 px margin, 756 px core).
- Chip levels to support: 1, 2, 4 (raster px per model px). The shipped `LEVELS` start at 2; passing `level=1` to `Chip` is the only change needed **(read; check by test)**.
- A chip belongs to a split if its **core** lies inside a region of that split. Margins may overlap neighbouring areas (context only); predictions whose centre falls outside the core are dropped, as the dashboard does.
- Splits are by region, never by chip, never random over the whole corridor (neighbouring chips share objects and context).
- Save `splits.json` with region ids, counts per class and the git commit of the labels file. Freeze it before any experiment is run.

## 5. Metrics

All metrics are computed on **regions** (not on chips), after merging chip results into one detection list per region (section 6).

**Detection quality**
- Matching: Hungarian assignment between predicted and labelled **rotated** polygons, accepted at rotated-IoU ≥ 0.5; a second pass accepts centre distance ≤ 0.5 × `nominal_size_m` for small objects where IoU is unstable. Report both; the IoU result is primary. Polygons need `shapely` (add the dependency). Predicted masks are converted to the minimum-area rotated rectangle of the mask polygon.
- Precision, recall, F1 at a fixed score threshold, and the full PR curve with AP at IoU 0.5. Threshold selection is in section 6.

**Billing metrics (these decide Gate A and Gate B)**
- `count` classes: per 200 m block, signed error `n_pred − n_gt`. Report the mean absolute error, the share of blocks with exact count, the share within ±1, and the total signed error summed over all blocks (bias; the sum is what drives the invoice).
- `length` classes: per block, relative error of the summed length along the object's long axis, and the total relative error.
- Uncertainty: block-level bootstrap (resample blocks, 2,000 draws) for 95 % intervals on every number above. Chips inside a block are correlated; never bootstrap chips.

**Proposed acceptance thresholds (proposal; confirm with the user, replace with Bunte's reference quantities when they exist):**

| Quantity | Target on validation |
| --- | --- |
| Precision (billing credibility: over-counting is disputed) | ≥ 0.95 |
| Recall | ≥ 0.90 |
| `count`: blocks within ±1 piece | ≥ 90 % |
| `length`: total relative error | ≤ 5 % (the same limit Raven uses for its uncertainty warning **(read)**) |
| Total signed count error over all blocks | within ±2 % |

## 6. From chip outputs to region results

1. **Raw cache.** The runner stores, per `(chip_id, level, config_hash)`, up to 100 detections with score ≥ 0.05: score, mask polygon (simplified), rotated box, centroid in raster px and in world metres. Thresholds and merging are then offline analysis; the GPU is not re-run to change them.
2. **Merging across chips.** Keep a detection only if its centroid lies in its chip's core; then remove duplicates across levels or overlapping windows by suppressing detections whose centroids are within 0.5 × `nominal_size_m` in world coordinates, keeping the higher score. Counting depends on this step. Unit-test it with a synthetic object placed on a core boundary, which must be counted once.
3. **Threshold.** One score threshold per class per configuration, chosen on **validation** regions to maximise F1 subject to the precision target; the same number is applied on test. Report the threshold.
4. **Score semantics.** Record which score is used (`pred_logits` after sigmoid, or multiplied by the presence score) and keep that fixed within a comparison.

## 7. Output contract towards Raven (hook only)

Nothing is wired in here, but results are stored so that they can be: one row per `(class, block)` with `oz` (from the class registry or left empty), `unit` (`Stk` or `m`), `station_from`, `station_to` (empty until the design alignment is available), `qty_cumulative`, `uncertainty` (the validation block-level MAE for the class), `method` (e.g. `SAM 3 + 3 Exemplare, Stufe 2`), `evidence_ref` (path to a PNG crop with detections drawn), `status`. The required fields and the integer rule for `Stk` are in the Raven README, "Input format for the processing team" **(read)**. Counts must be whole numbers.

## 8. Harness interface and tests (WP2)

```
evaluate(detections: DetectionTable, labels: LabelTable, regions: Regions, cls: ClassSpec,
         threshold: float) -> Metrics          # all numbers of section 5, with CIs
sweep(detections, labels, regions, cls)        # PR curve, threshold chosen per section 6
```

Unit tests (synthetic raster and labels, no GPU, no network):
- a prediction identical to a label scores precision = recall = 1;
- a duplicate on a chip boundary is merged once, a missing object lowers recall, an extra one lowers precision;
- rotated boxes: a box rotated by 90° with swapped sides still matches; a wrong angle convention fails the test (this guards the label reader);
- a detection outside every region is ignored;
- the bootstrap resamples blocks, not chips (check that a single-block input gives a degenerate interval and says so).

## 9. Result files

- `results/<phase>/<experiment>/summary.csv`: one row per configuration (columns: config hash, prompt, K, level, threshold, precision, recall, F1, AP50, MAE count, within ±1, total signed error, length error, with CI columns).
- `results/<phase>/<experiment>/config.yaml`, `log.txt`, `qualitative/`: a gallery of the 12 worst false positives and 12 worst misses per configuration, each with the chip, the labels and the detections drawn.
- Large artefacts (raw cache, checkpoints, adapters) are git-ignored; every summary names the commit and the cache keys it was computed from.
