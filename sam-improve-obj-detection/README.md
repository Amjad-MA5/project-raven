# sam-improve-obj-detection

Plan for improving SAM 3 object detection on the K158 orthophoto, first with **exemplar prompting** (no training), then with **few-shot fine-tuning**.

## Current implementation status · 2026-11-29

See the [arrow experiment](results/arrows/README.md) for `Arrows` commands and results.

The implementation is focused on the existing `broken-white-line` labels. It adds annotation geometry conversion, SAM 3 text/box/text-plus-box inference, a level-1 raster scanner, a raw per-chip cache, duplicate merging, GeoJSON export, a region manifest builder and a region-level evaluation harness. SAM 3 has been run on the three chips containing the current labels; these results are exploratory only.

The three JSON boxes are **positive examples, not exhaustive annotations**. There are no labelled validation or test regions yet, so precision, recall, length error, score threshold selection and Phase 1 Gate A cannot be established. The whole-raster scanner is implemented but has not been run. The measured L4 rate implies about 3.1–4.1 GPU-hours just for 4,028 valid level-1 chips, before raster reads, model startup and result writing.

The code was developed in the isolated worktree `/root/project-raven-sam-improve` on branch `vaish/sam-improve-obj-detection` (commit `c681a5b`), then copied into this checkout. The TIFF and ignored annotation JSON remain local files.

### Run it

From the repository root:

```bash
pixi run -e sam3 sam-improve labels
pixi run -e sam3 sam-improve infer-label-chips --mode text --level 1
pixi run -e sam3 sam-improve infer-label-chips --mode text-box --level 1
pixi run -e sam3 sam-improve merge \
  --raw sam-improve-obj-detection/results/phase1/exploration-text-box \
  --score 0.05 --out sam-improve-obj-detection/results/phase1/merged
```

`infer-label-chips` runs only the chips containing the annotated examples. To propose detections over raster bounds, use `infer-bbox --bbox X0 Y0 X1 Y1`; the whole TIFF is `--bbox 0 0 110984 113547`. Level 1 is the native 2.49 cm/pixel scale needed for these 0.6 m-wide marks. Each scan streams through chips and caches raw output by TIFF identity, chip, level and prompt configuration, so reruns resume. `merge` keeps detections whose centroids land in their chip core and suppresses overlaps in map coordinates; optional size bounds are available, but need validation labels before they can be trusted.

Before tuning or making billing claims, draw exhaustive 200 m corridor regions in `sam-improve-obj-detection/configs/regions.template.geojson` and set each feature's `properties` to `{"id":"...", "block_id":"...", "split":"train|val|test"}`. Keep test regions unprompted and separate from train/val. Then build `manifest.json`/`splits.json` with `build-manifest`, merge a scan's raw chip caches, select a threshold only on `val` with `evaluate --choose-threshold`, and apply that frozen threshold once on `test`. The proposed minimum is 50 labelled instances on validation and 100 on test across at least three regions each.

The exploratory measurements and current environment are in [`results/wp0_env.md`](results/wp0_env.md) and [`results/phase1/exploratory.md`](results/phase1/exploratory.md). Raw caches and preview images are local artifacts and are git-ignored.

- Audience: an implementing agent. Written 2026-11-29 on the `science-colab` VM, repo `/root/project-raven` (remote `Amjad-MA5/project-raven`).
- Base: the pushed head of `vaish/road-tracking`. At the start of writing it was `83a00b8` and local only; by the end it was `b5e49d9` and tracked `origin/vaish/road-tracking`. **Another agent was editing the same checkout at that time** (uncommitted changes in `dashboard-asphalt/raven_dashboard/{analyzer,detector,grid}.py`, `pixi.toml`, `pixi.lock`, and new `roadgraph/` files). Re-read `detector.py` and `grid.py` before reusing them: section 3 below describes them as they were on 2026-11-29 and may be out of date.
- The implementation was first built in a separate worktree to avoid disturbing the dashboard work, then copied into this checkout at the user's request. Keep future changes additive under this folder; the TIFF and annotation labels remain local/ignored inputs. Run `pixi install` after changing the environment.
- Tags follow `AGENT.md`: **(read)** = read from the repo or its docs while writing this plan, **(source)** = from a cited paper or doc, **(proposal)** = a default chosen here, change it if the user says so, **(unverified)** = not checked, check before relying on it.

| File | Content |
| --- | --- |
| `README.md` | this file: goal, open questions, what exists, work packages, ground rules |
| [`00-data-and-evaluation.md`](00-data-and-evaluation.md) | labels, tiling, splits, metrics, result formats, the output contract towards Raven. Both phases depend on it; build it first. |
| [`01-exemplar-prompting.md`](01-exemplar-prompting.md) | **Phase 1**: text, box exemplars and their combinations, no weight updates |
| [`02-few-shot-finetuning.md`](02-few-shot-finetuning.md) | **Phase 2**: few-shot fine-tuning, only if the Phase 1 gate says so |

## 1. Goal

Make SAM 3 find the **countable and measurable objects that become billing lines** (counts in `Stk`, lengths in `m`) on the K158 orthophoto more accurately than its zero-shot text prompt does, and know by how much.

"Better" is defined in billing terms, not only in mAP: counts per 200 m road section must be right, because Raven bills counted items in whole pieces and flags uncertainty above 5 % of the quantity (Raven README, "Checks before billing") **(read)**. Details in `00-data-and-evaluation.md` section 5.

Why it matters: the challenge README suggests detecting and counting drains and manholes in the orthophoto, and the Raven front end already has `Stk` and `m` items per section **(read: AGENT.md section 1, Raven README)**.

Non-goals (leave hooks, do not build): wiring detections into the dashboard UI, change detection between flights, point-cloud fusion, design-alignment stationing, the road graph work in `road_graph_plan.md`, and any change to the Raven front end.

## 2. Open questions for the user (ask early, do not block on them)

1. **Which class or classes?** The only label file in the repo (`annotation-tool/labels/…261105….json`) has **3 boxes of one class, `broken-white-line`** **(read)**. The challenge and Raven point to manholes, gullies and kerbs. The plan is class-agnostic: every class is a row in a class registry (`00` section 1). Start with whatever the user names; if there is no answer, run `broken-white-line` (it is the only one with labels) and manhole/gully as soon as someone has labelled them.
2. **Acceptance thresholds.** `00` section 5 proposes defaults. The reference quantities from Johann Bunte (AGENT.md section 3, "coming") should replace them when they exist.
3. **Who labels, and how much?** Both phases need exhaustive labels in held-out blocks. `00` section 3 gives the minimum label budget. If nobody can label, Phase 1 can still run on a small set but cannot make claims about counts.
4. **May checkpoints and adapters go to a private Hugging Face repo?** The VM is wiped when the machine changes; only pushed code survives. Do not upload anything before the user says yes.

## 3. What exists (reuse, do not rewrite) **(read)**

| Path | What it gives you |
| --- | --- |
| `dashboard-asphalt/raven_dashboard/detector.py` | `Sam3Road`: loads `facebook/sam3` with Transformers (`Sam3Model`, `Sam3Processor`), FlashAttention-2 on Ampere+ (L4 yes, T4 no), fp16 autocast, `post_process_instance_segmentation`. It precomputes the **text** embedding once; it has **no box-exemplar path**. |
| `dashboard-asphalt/raven_dashboard/grid.py` | Chip geometry: `CHIP=1008` (SAM 3 input), `MARGIN=126`, `CORE=756`; `Chip(level,i,j)` with `level` = raster px per model px. Shipped `LEVELS=(2,4,8,16)`; `Chip` itself accepts other integers, so level 1 (native 2.49 cm/px) is available for small objects. `Coverage` skips empty raster. |
| `tif-loader/` (`TifSource`) | Windowed reads of the 8 GB BigTIFFs with affine transform, CRS and valid mask. Never load a raster whole. |
| `annotation-tool/` | Browser tool for labelled **rotated boxes** on the orthophoto (`python -m annotation_tool <tif> --before <older tif>`, port 8098). Labels: one JSON per image in `annotation-tool/labels/`, with `image{width,height}`, `boxes[{id,x,y,width,height,class,angle}]` in **full-resolution raster pixels**, and `classes[]`. Whether `x,y` is the centre or a corner, and the angle convention, must be read from `annotation_tool/` before use. |
| `pixi.toml`, env `sam3` | Python 3.13, PyTorch ≥ 2.8, `transformers>=5,<6`, torchvision, flash-attn, rasterio, scikit-image, pillow. Run as `export PATH=/root/.pixi/bin:$PATH; pixi run -e sam3 …`. |
| Data in `data/bunte-geotiff/` (git-ignored) | Orthophotos `…260115…tiff` (8.6 GB) and `…261105…tiff` (8.2 GB), 110,984 × 113,547 px, 0.0249 m/px, EPSG:25832, RGBA, about 17 % of the bounding box has data. Design XMLs are there too. |
| `AGENT.md`, `README.md` | Environment gotchas: 60 s command cap (run long jobs detached and poll a log), port 8080 is taken, storage is wiped on machine change. |

Machine when this was written: 12 CPUs, 54 GB RAM, **NVIDIA L4 (23 GB)**, 199 GB free **(read)**. The runtime changes between sessions (a T4 with 15 GB was seen the day before), so run `nvidia-smi` first and size batch sizes and precision to what you find. T4 has no bf16 or FlashAttention-2 **(source: compute notes)**.

## 4. Work packages and gates

| WP | What | Depends on | Output (all under this folder) |
| --- | --- | --- | --- |
| WP0 | Branch, env check, data check, throughput measurement of the current `Sam3Road` on one chip | – | `results/wp0_env.md` |
| WP1 | Read the label format, build the class registry, regions, tile manifest and the train/val/test split | WP0, labels | `00` artifacts: `manifest.parquet`, `splits.json`, `regions.geojson` |
| WP2 | Evaluation harness with synthetic tests | WP1 | `sam_improve/eval/`, tests |
| WP3 | SAM 3 runner: text, boxes, text+boxes, raw-output cache | WP0 | `sam_improve/runner.py`, cache layout |
| WP4 | Phase 1 experiments E0 to E9 | WP2, WP3, labels | `results/phase1/` |
| WP5 | Phase 1 report and **Gate A** | WP4 | `results/phase1/REPORT.md` |
| WP6 | Phase 2 framework spike (time-boxed) | Gate A says "go" | `results/phase2/spike.md` |
| WP7 | Dataset export, training runs | WP6 | `results/phase2/` |
| WP8 | Phase 2 evaluation, report, **Gate B**, packaging | WP7 | `results/phase2/REPORT.md` |

**Gate A** (end of Phase 1): if the best Phase 1 configuration meets the acceptance thresholds on the **validation** blocks, freeze it, evaluate once on test, and stop. Phase 2 then becomes optional. Otherwise report the gap and start WP6.
**Gate B** (end of Phase 2): the fine-tuned model must beat the frozen Phase 1 best on test by more than the paired-bootstrap interval, and must not damage the existing `road` prompt (`02` section 7). If not, say so and keep Phase 1.

## 5. Ground rules

1. **Everything must be reproducible from scripts and pushed.** The VM is wiped when the machine changes; only what is committed and pushed survives. Commit at each WP. Push the branch `vaish/sam-improve-obj-detection` at milestones **after asking the user once** whether pushing to `Amjad-MA5/project-raven` branches is wanted. Never push to `main`.
2. **Additive changes only.** New code lives in this folder, and `git add` only paths under it (never `git add -A` in the shared checkout: it would sweep in another agent's work). Do not edit `dashboard-asphalt/`, `annotation-tool/`, `tif-loader/` or `snap/`; import from them. Another user (`ubuntu`) may work in `/root/project-raven/snap`: leave it alone. If a change to a shared module is unavoidable, make it a separate commit and say so in the report.
3. **Package naming follows the repo:** folder with hyphens, importable package with underscores: `sam-improve-obj-detection/sam_improve/`. Tests in `sam-improve-obj-detection/tests/`, run with `python -m pytest sam-improve-obj-detection/tests -q -p no:cacheprovider`. Add a pixi task `test-sam-improve` and add it to `tasks.test.depends-on`. New dependencies (probably `shapely`, `scipy`, `pandas`/`pyarrow`, `peft` for Phase 2) go into `feature.sam3` and the lock file is regenerated; name them in the commit message.
4. **Long jobs run detached** (`( setsid nohup … > log 2>&1 < /dev/null & )`) and write `DONE`/`FAILED` markers; remote commands are capped at 60 s. Experiments must be resumable: the raw-output cache is keyed by `(tile id, level, prompt config hash)` and skipped when present.
5. **Test discipline.** The test blocks are touched only when a configuration has been frozen on validation. Every test evaluation is appended to `results/test_evals.md` with date, config hash and git commit. No tuning of thresholds, prompts or exemplar choices on test.
6. **Secrets.** `.env` holds an `OPENAI_API_KEY` and `~/.cache/huggingface` holds a token. Never print, log or commit them. SAM 3 weights are gated on Hugging Face; `Sam3Road.load()` already shows the error text for missing access.
7. **Report what failed.** Negative results (an exemplar variant that does not help) go into the report with the numbers. Do not tune on the test set to rescue a variant.
8. **Update `AGENT.md`** with a short section (`5.x`) at the end: what was built, how to run it, what was learned, in the existing **(checked)/(unverified)** style.

## 6. Planned layout

```
sam-improve-obj-detection/
  README.md  00-data-and-evaluation.md  01-exemplar-prompting.md  02-few-shot-finetuning.md
  configs/            class registry, experiment grids (YAML is fine inside the repo)
  sam_improve/
    labels.py         read annotation-tool JSON -> boxes in raster px and world coordinates
    tiling.py         manifest, splits, chip extraction (uses raven_dashboard.road_tracking.grid.Chip and tif_loader)
    runner.py         SAM 3 with text / boxes / both; raw-output cache
    exemplars.py      exemplar selection and simulated interaction (Phase 1)
    eval/             matching, metrics, count/length errors, bootstrap, plots
    train/            Phase 2 only
  tests/              synthetic rasters and labels; no network, no GPU needed
  results/            small summaries are committed; caches and checkpoints are git-ignored
```

## 7. Facts about SAM 3 these plans rely on

- SAM 3 segments **all instances of a concept** given a short noun phrase and/or **image exemplars**, where an exemplar is a bounding box with a positive or negative label **(source: SAM 3 paper, arXiv 2511.16719)**.
- An exemplar box is encoded from its position, its label and ROI-pooled features **of the image being processed**. Exemplars are therefore boxes on the same image as the detection, not a separate reference photo. Moving an exemplar between images is not part of the documented API; a GitHub issue (facebookresearch/sam3 #317) suggests a two-pass workaround that saves the prompt embedding **(source)**.
- Exemplar-only prompting is ambiguous and scored below text-only on the paper's benchmark; text plus a box scored best. In the paper's interactive protocol, exemplars beat text-only by +21.6 cgF1 points after 3 exemplars, and gains plateau after about 4 because exemplars cannot repair poor masks **(source: paper, appendix F.2 and section 6)**.
- The model reaches state-of-the-art 10-shot results when fine-tuned on ODinW13 and RF100-VL; those runs fine-tune without the mask loss and report box mAP **(source: paper)**. Meta's repo ships training code (`sam3/train/train.py`, Hydra configs, `README_TRAIN.md`) **(source)**.
- The Hugging Face API takes pixel `xyxy` boxes and a label per box (1 positive, 0 negative) in the same processor call as text and image: `processor(images=…, text=…, input_boxes=[[box,…]], input_boxes_labels=[[1,0,…]])` **(source: HF Transformers SAM3 docs)**. Check the signature against the installed Transformers version (`help(Sam3Processor.__call__)`) before relying on it **(unverified for the version in `pixi.lock`)**.
- Model input is 1008 × 1008. A 0.6 m object is about 24 px wide at the orthophoto's native 2.49 cm/px (level 1) and about 12 px at level 2, the finest level the dashboard uses; the one labelled class in the repo is 24 × 140 px at native resolution **(read)**. Scale (the chip `level`) is therefore a first-order variable in every experiment.
