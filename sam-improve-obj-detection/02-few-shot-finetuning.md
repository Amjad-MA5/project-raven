# 02 · Phase 2: few-shot fine-tuning

Question: **how much better does SAM 3 get when its weights are adapted with a few dozen to a few hundred labelled instances of our class, compared with the best Phase 1 prompt?**

Start only after Gate A (`01` section 6) says so. Reuse WP1 to WP3 unchanged: same classes, regions, splits, metrics, merging and cache layout (`00-data-and-evaluation.md`). Phase 2 adds training, not a new evaluation.

## 1. Why this should work, and where it may not **(source)**

- The SAM 3 paper reports state-of-the-art **10-shot** detection on ODinW13 and RF100-VL after fine-tuning, ahead of in-context prompting in Gemini and ahead of object-detection specialists; Meta's release post says it adapts quickly to new concepts and visual domains when fine-tuned on small amounts of annotated data. Those results are on natural-image benchmarks. Nadir drone imagery of road surfaces is far from SAM 3's training distribution **(unverified for our classes)**, which is the reason to fine-tune and also the reason not to trust the benchmark gains.
- A study that fine-tuned SAM 3 on remote-sensing targets used 100, 200 and 300 objects per target, and found worse results when the prompt format at inference differed from the one used in training. A medical-imaging study found adapter-based fine-tuning more stable than full fine-tuning on small data, and detector-only fine-tuning weaker than both. Both are single studies in other domains; treat them as hypotheses for E-runs R1 to R3 below, not as expected outcomes.

## 2. Spike: which training stack? (WP6, time-box ½ day)

Two routes exist; decide by a measurement, not by preference. Write the outcome to `results/phase2/spike.md`.

| | Route A: Meta's training code (`facebookresearch/sam3`, `sam3/train/train.py`, Hydra configs, `README_TRAIN.md`) | Route B: Hugging Face `Sam3Model` + own loop (+ `peft`) |
| --- | --- | --- |
| For | The recipe behind the paper's few-shot numbers; loss and matching already implemented; COCO-style data | The dashboard already loads `Sam3Model`; no format conversion at deployment; adapters (LoRA) load on top of unchanged base weights |
| Against | Needs the `sam3` package (Python/PyTorch versions to check against the pixi env) and its own checkpoint format; the dashboard would need a converter or a second loader | **(unverified)** `Sam3Model.forward` may not return a training loss; you may have to write the set-matching (Hungarian) loss, box and presence losses yourself |

Spike steps:
1. Read `README_TRAIN.md` and the example config of the repo (few-shot/ODinW and Roboflow configs). Note the data format, which losses it uses, whether it needs multi-GPU, and its Python and CUDA requirements. Try to install it in a **separate** pixi feature or a throw-away environment; the main environments must stay untouched.
2. Check whether `Sam3Model` can produce a loss (`help(Sam3Model.forward)`, look for `labels`/`loss` arguments in the Transformers source for the installed version).
3. Run **one** training step of the cheapest viable route on a toy batch of 8 chips and record: peak GPU memory at batch size 1 and 2, step time, precision used (bf16 on L4; fp16 on T4, with a loss scaler), and whether gradient checkpointing is needed.
4. Decision: pick the route that completes a step within the VM's memory. If **both** do, prefer **Route A** for the experiments (it is the paper's recipe) and note that deployment through the HF loader needs a weight conversion, which is a separate, later task that this plan does not include. If only Route B works, say that the recipe is a re-implementation and carries more risk.
5. Record the finding in `AGENT.md` style: **(checked)** for what ran, **(unverified)** for everything else.

## 3. Data (WP7)

Build from the same labels and splits as Phase 1; add nothing from val or test regions to the training set.

- **Chips**: the level chosen in E1 (and optionally one level either side as augmentation), 1008 px, from train regions only. Boxes: axis-aligned enclosing boxes of the rotated labels, in chip pixels, as COCO annotations (`bbox`, `category_id`, `iscrowd=0`); one category per class. The category's **text prompt** is the E0 winner for that class, fixed for all training and inference.
- **Empty chips are mandatory.** Include chips with no instance (roads without objects, the hard negatives recorded under `00` section 3) at about 1:1 with positive chips **(proposal)**, with an empty annotation list. Counting precision depends on the model learning to output nothing.
- **Masks**: first train **without a mask loss**, as the paper's few-shot runs do **(source)**. Counts need boxes only. If a class needs masks (length of a kerb, area of a patch), generate pseudo-masks from the labelled boxes with SAM 3's own box-prompted visual segmentation, have a person check a sample of 30, and add a mask loss in a **second** run so the effect is measured separately.
- **Augmentation**: flips and 90° rotations (nadir imagery has no up), brightness/contrast/gamma jitter, scale jitter ±20 % (flight height and resampling vary), light blur. No colour inversion, no cut-and-paste of objects into new backgrounds in the first round.
- **Nested subsets** for the learning curve: N ∈ {10, 25, 50, 100, 200} labelled instances, each smaller set a subset of the next, drawn at region level where possible so subsets differ in context and not only in count. Three random nestings (seeds) for N ≤ 50, one or two above **(proposal)**; Meta's `README_TRAIN.md` aggregates three seeds and notes that a few jobs diverge, in which case it uses the last checkpoint before divergence **(source)**; log divergences, do not hide them.
- **Prompt format during training**: two variants, both evaluated at inference with matching format. **T** = text only. **TX** = text plus 0 to 3 random positive exemplar boxes from the same chip, with probability 0.5 of none. Variant TX keeps Phase 1's exemplar prompting usable after fine-tuning. Do not evaluate a model with a prompt format it was not trained on, except as a labelled ablation.

## 4. Training runs (WP7)

| Run | Trainable | Notes |
| --- | --- | --- |
| **R0** | nothing | The frozen Phase 1 best. All gains are measured against it. |
| **R1** | detection heads only (backbone, text encoder frozen) | Cheapest; the medical study suggests it can fall short **(source)**. |
| **R2** | LoRA adapters (rank 16, alpha 32, **proposal**) on the vision backbone attention + detector | Preferred first try on 23 GB; weights of the base model stay intact, so the dashboard's road model is unaffected. Needs Route B (`peft`), or the equivalent in Route A if its code allows. |
| **R3** *(optional)* | all weights | 848 M parameters **(source)**: weights, gradients and AdamW state in fp32 add up to roughly 13.6 GB (848 M × 16 bytes) before activations, so this may not fit on 23 GB, and likely not on 15 GB. Try only if the spike measured enough headroom; N = 50 and 100 only. |

Hyper-parameters: **start from the repo's few-shot config** (Route A) or from the values it uses (Route B), and record every deviation. Suggested search around it, on validation only **(proposal)**: learning rate for the new parameters ∈ {1e-4, 5e-5}, backbone/adapters ×0.1 of that, 30 to 100 epochs on the smallest set with early stopping on validation F1 evaluated every few epochs, weight decay as in the repo, bf16 autocast on L4. One run per cell of the grid is enough for N ≥ 100; three seeds below.

Logistics:
- Runs are launched detached (`setsid nohup …`), write `DONE`/`FAILED`, a loss/metric log and the best-validation checkpoint to `results/phase2/<run>/` (git-ignored; adapters are small, full checkpoints are 3.4 GB **(source: HF model files)**).
- Because the VM can vanish, **upload adapters and the config to a private Hugging Face repo only after the user agreed** (README, open question 4), and say which repo in the report. Until then copy them into the artifact store via the agent harness.
- Sizing: from the spike's step time, estimate GPU-hours for the full grid before launching; agree the budget with the user. A first pass with N ∈ {10, 50, 200} and R2 only is the minimum useful result.

## 5. Evaluation (WP8)

Use the Phase 1 harness unchanged:
1. Per run: validation F1 and billing metrics at the threshold chosen on validation; the frozen threshold is applied to test **once per final candidate**; append to `results/test_evals.md`.
2. **Learning curve**: validation and test F1, count MAE and total signed count error against N, one line per run type (R1, R2, R3), with the R0 line and the targets of `00` section 5 drawn in. Seeds as bands.
3. **Paired comparison** with R0 on test regions: per-block difference in absolute count error, block-level bootstrap interval. Gate B uses this interval.
4. **Failure gallery** of the best model, compared with Phase 1's: which failure causes disappeared, which remain, which are new.
5. **Prompt-format check**: T-trained model with text prompt, TX-trained model with text and with text + K exemplars. Report whether exemplars still add anything after fine-tuning.
6. **Robustness**: test blocks stratified by condition (shadow, wet surface, new asphalt, old asphalt, machinery present) when labels allow; report the worst stratum, not only the mean.
7. **Date shift**: the fine-tuned model on the 2026-01-15 orthophoto, with the label-free consistency check of `01` section 5.4. Training only saw 2026-11-05 imagery, so this is a domain-shift probe.

## 6. Optional second round: assisted labelling

If the learning curve is still rising at N = 200 and the targets are not met:
1. Run the best model over **unlabelled train-pool regions** and export candidate boxes to the annotation tool format (same JSON schema as `annotation-tool/labels/*.json`; write to a **new** file, never into the live labels file, which the tool locks).
2. A person corrects the candidates (faster than labelling from scratch); retrain with the larger pool.
3. Val and test regions stay labelled by hand, as in `00` section 3. State in the report how many labels came from assisted correction.

## 7. No-regression checks (part of Gate B)

- **Road prompt**: the dashboard's `road` prompt, run with the fine-tuned model (or adapter enabled) and with the base model on 20 val chips from the K158 corridor; compare the mean IoU between the two road masks. Mean IoU below 0.9, or any chip with a collapsed road mask, fails the gate unless adapters are loaded only for the object class (then say so and demonstrate that the base model is untouched). Threshold is a **proposal**.
- **Empty chips**: false positives per 100 chips with no instance, versus R0. It must not increase.
- **Generic concepts**: five unrelated prompts ("car", "building", "tree", "person", "road marking") on 20 chips each; counts must stay in the same range as the base model (a sign of catastrophic forgetting if they drop to zero). Report, no hard threshold.

## 8. Gate B and hand-over

- **Pass**: the best fine-tuned configuration beats R0 on test by more than the paired interval on at least the count metrics, meets (or comes closer to) the targets of `00` section 5, and passes section 7.
- **Fail**: report numbers, keep Phase 1's frozen config as the recommendation, list what more data or what different approach (for example a dedicated detector, Phase 1 + human review of every detection) the failure analysis points to.
- **Hand-over**: `results/phase2/REPORT.md` (learning curves, paired comparison, galleries, cost in GPU-hours and labels), the adapter or checkpoint location and loading snippet, the exact inference config (text, level, margin, prompt format, threshold, merging), an `AGENT.md` section, and a short list of what a dashboard integration needs (`Sam3Objects` provider with the same shape as `Sam3Road`: load, then `detect(rgb, floor)`; detections with world coordinates and scores; the output contract of `00` section 7). The integration itself is out of scope.

## 9. Risks

| Risk | Mitigation |
| --- | --- |
| Too few labels: curves are noisy and the gate cannot be decided | Say so in the report; widen the label pool before running R3; never decide on test |
| Overfitting to a few regions | Region-level subsets; stratified val; early stopping; adapters |
| Divergent runs at small N **(source: `README_TRAIN.md` notes this)** | Log every run, keep the last good checkpoint, report divergences |
| Training stack mismatch (Route A vs HF) | The spike decides; conversion cost is stated, not assumed |
| Memory on 23 GB or 15 GB | Gradient checkpointing, batch 1 with accumulation, bf16 (L4) or fp16 with a scaler (T4), adapters |
| Forgetting the road concept the dashboard needs | Adapters only for the object class; section 7 |
| Box-only training yields poor masks for linear classes | Second run with pseudo-masks and a mask loss, measured separately |
| VM replaced mid-run | Commit and push scripts; upload adapters (with permission); resumable runs |
