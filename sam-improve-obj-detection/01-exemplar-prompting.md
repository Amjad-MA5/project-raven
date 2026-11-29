# 01 · Phase 1: exemplar prompting (no training)

Question: **how far can SAM 3 be improved on our class(es) by changing only the prompt?** Prompt means the text phrase, positive and negative **box exemplars** drawn on the same chip, the chip scale, and how results are merged. No weights change.

Prerequisites: WP1 to WP3 done (`00-data-and-evaluation.md`; `runner.py`). Read the SAM 3 facts in `README.md` section 7 first.

## 1. Mechanics the runner must support (WP3)

- **Input** is one chip (1008 × 1008 RGB uint8 from `Chip.window`, read with `tif_loader`, nodata masked) plus a prompt config: `text` (optional), `boxes` (pixel `xyxy` in chip coordinates), `labels` (1 positive, 0 negative). With the Hugging Face API: `processor(images=…, text=…, input_boxes=[[…]], input_boxes_labels=[[…]], return_tensors="pt")`, then `post_process_instance_segmentation(outputs, threshold=0.05, mask_threshold=0.5, target_sizes=[[1008, 1008]])` **(source: HF docs; check against the installed version, `help(Sam3Processor.__call__)`)**. Use a low floor (0.05) and keep all scores; thresholds are chosen offline (`00` section 6).
- Reuse the model-loading and precision handling of `Sam3Road.load()` (FlashAttention-2 when available, fp16 autocast, cast `pred_*` outputs to float before post-processing). `Sam3Road` precomputes the text embedding and calls the model with `text_embeds`; for text-only runs you may keep that path, for box prompts use the processor path. Measure that both give the same detections on text-only prompts (tolerance: identical instance count and IoU > 0.99 between masks) **before** comparing results across the two code paths.
- Box coordinates: exemplar boxes are given in **chip pixels** (after the level resampling), converted from labelled raster pixels as `(x_raster − chip_x0) / level`. Unit-test this conversion; an off-by-one in level or margin silently ruins every exemplar run.
- Labelled rotated boxes become **axis-aligned enclosing boxes** for prompting. For thin, rotated objects (lane markings, kerbs) this box is mostly background; see E6.
- Batch several chips per forward pass if memory allows; log the images per second so the experiment grid can be sized (WP0 measured a baseline).
- Cache key: `(chip_id, level, sha1(prompt config))`; the config contains the text, the boxes, the labels and the score floor. Never overwrite a cache entry.

## 2. Simulating a person (how exemplars are chosen in experiments)

In deployment a person draws the exemplar boxes on the chip, so every experiment that uses them must say how that was simulated, and must be repeatable.

- **Oracle exemplars.** Choose K labelled instances **from the same chip** (an exemplar cannot cross chips through the documented API), by one of: `random`, `largest`, `highest-contrast`, `central`. Draw 20 random selections per K and report median and inter-quartile range; one lucky draw proves nothing.
- **Free hits.** The exemplar instances are found by construction. Keep them in the scored ground truth (in deployment the person draws them and Raven bills them too), but report recall and the count error **with and without** the exemplar instances, so a gain is not an artefact of the free hits. Account the effort: K boxes per chip, multiplied by the number of chips that contain the class in a 200 m block, is the labour cost of that configuration; report it as boxes per 200 m block.
- **Simulated interaction (E4).** Start from text only. Each round: take the highest-scoring false positive (no match in the labels) and add a **negative** box on it; take one missed labelled instance (no detection above the threshold; prefer the one whose best sub-threshold detection scores highest) and add a **positive** box on it; re-run; up to 5 rounds. The curve of F1 against the number of boxes drawn is the main user-facing result: it says how much effort buys how much accuracy. The paper's plateau after about 4 exemplars **(source)** is the expectation to compare against.
- The same simulator is used on val and, once the configuration is frozen, on test (section 5). Tuning decisions (K, rule, threshold, level) are made on val only.

## 3. Experiments

Run in this order. Each writes `results/phase1/<id>/summary.csv` with the columns of `00` section 9. Variants that are not listed as optional are required.

| ID | Prompt | Varies | Question | Cost |
| --- | --- | --- | --- | --- |
| **E0** | text only | 10+ candidate phrases per class (singular/plural, with and without context words such as "on asphalt", synonyms) | Baseline. Which phrase is best? How far is zero-shot from the targets? | low |
| **E1** | best E0 text | chip `level` ∈ {1, 2, 4}, margin 126 vs 252 px | Which scale does SAM 3 need for this class? **Fix the level after this.** | low |
| **E2** | text + K positive exemplars | K ∈ {1, 2, 3, 5}, selection rule, 20 draws | Does an exemplar help over text alone, and how much per box? | medium |
| **E3** | exemplars only | K ∈ {1, 3}, no text | Sanity check of the paper's finding that exemplar-only is worse than text + exemplar (ambiguity) **(source)**. Run on val only. | low |
| **E4** | text + positives + negatives | simulated interaction, 0 to 5 rounds | Effort-versus-accuracy curve; are negatives worth drawing? | medium |
| **E5** | text, then self-chosen exemplars | round 1 text only; take the top-k detections with score ≥ s as positive exemplars (k ∈ {1, 3, 5}, s ∈ {0.7, 0.8, 0.9}); round 2 text + those exemplars; optionally one more round | Can the model bootstrap itself without a person? Watch for error reinforcement: if the first round's top detections include false positives, round 2 amplifies them. | medium |
| E6 *(optional)* | as E2/E5 | **orientation normalisation**: rotate the chip so the road axis (or the exemplar's angle) is horizontal before prompting, rotate results back | For elongated rotated classes the axis-aligned exemplar box is mostly background. Does normalising help? Skip for compact classes (manholes, gullies). | medium |
| E7 *(optional)* | text + exemplars from a **bank** | paste N reference crops (with padding, same level) into a reserved strip of the chip (≤ 15 % of its area), box them as positive exemplars, discard detections inside the strip | Cross-chip exemplars without a person per chip. Caveats: seams and scale of the pasted crops, less area for the real scene. Only try if E2 helps and a person per chip is impractical. | medium |
| E8 *(optional spike, time-box ½ day)* | saved prompt embedding | run a prompt on a reference chip, store the prompt tokens, reuse on another chip (the two-pass idea of facebookresearch/sam3 issue #317) | Is there a supported way to carry a concept between images? Abort when the HF model does not expose the prompt tokens without patching the library. | high |
| **E9** | frozen config | see section 5 | Final numbers on test, plus the date-consistency check | low |

Rules for the grid: sweep one factor at a time from the previous best, record every setting tried, and cap the whole grid with a GPU-hour budget agreed with the user after WP0's throughput measurement (suggestion: 4 GPU-hours, **proposal**).

## 4. Analyses to include in the report

1. **Main table**: best configuration of each experiment, with precision, recall, F1, count MAE, share of blocks within ±1, total signed error, and 95 % intervals; baseline E0 in the first row.
2. **Effort curves**: F1 and count MAE versus the number of boxes drawn (E2 and E4), median with inter-quartile band.
3. **Scale curve** (E1): F1 versus level, per class.
4. **Failure gallery**: 12 worst false positives and 12 worst misses of the best configuration, drawn on the chips. Group them by cause (shadow, patched asphalt, look-alike object, partial object at chip edge, object under machinery). The grouping is what Phase 2 will be asked to fix.
5. **Calibration**: reliability of the score (binned precision against score) on validation. A well-calibrated score lets Raven set `uncertainty` from the score.
6. **Merging effects**: the same detections with and without cross-chip de-duplication; the difference in total count is the double-counting risk.
7. **Cost**: images per second, GPU memory, and the labour (number of boxes) per 200 m block for the best configuration.

## 5. Freezing, test and date consistency (E9)

1. Write the chosen configuration (text, level, margin, exemplar rule and K, threshold) to `results/phase1/frozen_config.yaml`.
2. Exemplars on test. Report two numbers: (a) **assisted**: exemplars drawn by the simulator of section 2 from the chip's own labels, with and without the free hits; (b) **unassisted**: the label-free self-prompting rule of E5 (or text only if E5 did not help). The first says what the tool delivers with a person in the loop, the second what it delivers without one.
3. Evaluate once on the test regions. Append the run to `results/test_evals.md`.
4. **Date consistency (label-free).** Run the same configuration on the 2026-01-15 orthophoto over the same blocks. Objects that exist in both flights should be found in both; list blocks where the earlier count exceeds the later one. These are either detector noise or removed objects (a real finding), and must be reviewed by a person before any change-based number goes into a bill. Needs the 2026-01-15 file in `data/bunte-geotiff/` **(read: present)**; if the two rasters are not co-registered at object level, say so and skip.

## 6. Gate A (decision)

- All validation targets of `00` section 5 met by the frozen config → report, hand over `frozen_config.yaml`, stop (Phase 2 optional).
- Some met → say which ones fail and in what way (from the failure gallery). Start Phase 2 only if the failure causes are the kind that training data can fix (appearance and context), not label problems or physically hidden objects.
- Gains from exemplars within the interval of text-only → report "exemplar prompting does not help for this class", and start Phase 2 with E0's best text prompt as the baseline.

## 7. Pitfalls specific to this phase

- **Exemplar boxes live in the chip they were drawn on.** A box taken from chip A cannot be reused on chip B through the documented API **(source)**; E7 and E8 exist only to test workarounds.
- **Chip resampling.** Boxes and masks are in model pixels; confuse level and raster pixels and every result is wrong by a constant factor. Draw the prompt boxes onto the chip image and look at it for each class before any run.
- **Presence score versus instance score.** SAM 3 has a presence head that suppresses everything when it judges the concept absent. Empty chips (no object) are common here; check that thresholds work on them, and report false positives per empty chip.
- **Rotated labels, axis-aligned prompts.** The exemplar box is the enclosing box of a rotated rectangle; for a lane marking at 45° it covers about twice the object's area.
- **Small objects at level 4.** Objects below roughly 10 model pixels are likely lost; E1 should show it. Do not run the whole corridor at one level just because it is cheap.
- **Free hits and effort.** Exemplar instances inflate recall and the person's effort is not free. Always report both with/without numbers and the number of boxes drawn (section 2).
- **fp16 overflow or NaN scores** on some chips: count and log chips with non-finite outputs; do not silently drop them.
- **Throughput on the 17 % valid area.** Use `Coverage` so empty raster is never sent to the GPU.

## 8. Deliverables of Phase 1

- Code: `sam_improve/runner.py`, `exemplars.py`, `eval/`, the experiment driver `python -m sam_improve.phase1 --exp E2 --class <name>`, tests.
- `results/phase1/REPORT.md`: the analyses of section 4, the decision of section 6, a short "how to use the winning configuration" paragraph a site manager's tool can follow (for example "draw 3 boxes on a typical example in the chip, then press Run").
- `results/phase1/frozen_config.yaml` and the cache keys that produced the numbers.
- A new `AGENT.md` section (README rule 8).
