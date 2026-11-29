# SAM 3 arrow experiment

The annotation class is `Arrows`. The imported label file contains 49 arrow boxes. The median annotated sides are 5.179 m and 1.793 m. The experiment uses native-resolution chips and counts arrows as individual objects.

Run from the repository root:

```bash
pixi run -e sam3 sam-improve labels --class Arrows \
  --annotation-image-name K158_2026-11-05.tif

for mode in text box text-box; do
  pixi run -e sam3 sam-improve infer-label-chips --class Arrows \
    --annotation-image-name K158_2026-11-05.tif --mode "$mode"
done
```

The labels use the filename `K158_2026-11-05.tif` for the November orthophoto. The override accepts that original name while checking the raster dimensions. The default text prompt is `white directional arrow painted on asphalt`.

Each mode writes its summary, raw proposals and previews under its own `infer-label-chips-<mode>/` directory here. The proposal floor is 0.05. Box-prompted runs use the arrows in each chip as exemplars. Overlap with those same arrows is an in-sample diagnostic. Exhaustively labelled regions are needed for precision and recall.

## Zero-shot results · 2026-11-29

SAM 3 ran text-only on 34 native-resolution chips containing all 49 annotated arrows. Predictions were matched one-to-one within each chip using the IoU of their axis-aligned raster bounding boxes with the annotation boxes.

| Minimum confidence | Proposals | Matched at IoU ≥ 0.30 | Matched at IoU ≥ 0.50 |
| ---: | ---: | ---: | ---: |
| 0.05 | 1,346 | 43/49 (87.8%) | 23/49 (46.9%) |
| 0.25 | 159 | 37/49 (75.5%) | 16/49 (32.7%) |
| 0.50 | 86 | 36/49 (73.5%) | 15/49 (30.6%) |

These figures measure recall on the annotated arrows. The chips were selected around known positives and lack exhaustive annotations, so unmatched proposals cannot be classified reliably and precision and mAP are unavailable. The run took an average of 1.69 s per chip for inference and detection geometry on an NVIDIA L4. Raw predictions and overlays are in `infer-label-chips-text/`.
