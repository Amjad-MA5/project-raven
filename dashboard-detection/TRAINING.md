# Road-marking detector (K158)

The portable package is [`roadmarks/`](roadmarks/README.md); its README covers **how to run and integrate**.
This page covers how the K158 model is built and evaluated. Data, tiles, weights and results stay under the
git-ignored `data/`.

```
ortho.tif ─┐                ┌─ tiles (640 px, overlap 128) ─ detector ─ boxes per tile
road map ──┴─ ROI (+1.5 m) ─┤                                            │ to native px, drop
                            └─ pixels outside the ROI set to black       │ edge-cut boxes, NMS
                                                                         ▼
                                          detections .json / .geojson / .csv (+ annotator boxes)
```

## Pipeline

Run from the repository root.

```bash
P="pixi run roadmarks"
O=data/bunte-geotiff/24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff
R=data/bunte-geotiff/roadgraph/k158_261105/road_mask.tif
L=dashboard-detection/labels/Arrows_labels.json                  # audited annotator boxes
D=data/detection

$P dataset  --ortho $O --roi $R --labels $L --classes Arrows --scale 2 --out $D/datasets/arrows_s2
$P augment  --data $D/datasets/arrows_s2 --images 400           # optional copy-paste tiles (train split only)
$P train    --data $D/datasets/arrows_s2 --model $D/weights/yolo11n.pt --project $D/runs --name s2_n \
            --pos-repeat 8 --neg-keep 0.3 [--synthetic]
$P evaluate --data $D/datasets/arrows_s2 --weights $D/runs/s2_n/weights/best.pt --splits train val test \
            --out $D/eval/s2_n.json
$P detect   --ortho $O --roi $R --weights $D/runs/s2_n/weights/best.pt --out $D/detections/s2_n --annotator-image $L

# try the new weights in the dashboard (without --weights it loads the dataset's data/bunte-geotiff/best.pt)
pixi run dashboard-detection --weights arrows-v2=$D/runs/s2_n/weights/best.pt
```

The scores below were measured with the road map of the original work (`raven segment`, not in this branch).
With the road map above, tiles and splits differ, so expect different numbers.

Public pretraining data: `python -c "from roadmarks.external import roadtrafficmarks as f; f(SRC, OUT)"` converts
[RoadTrafficMARKS](https://zenodo.org/records/8166118). It is CC-BY-4.0, so credit the SROADEX project when
sharing derived models. The converter merges its 8 arrow types into `Arrows` and keeps native pixel size
(about 10–12 cm per pixel) by packing four 256 px tiles into each 640 px image. Use it with our data at
`--scale 5` (12.5 cm).

## Dataset rules

- **Labels:** complete inside the ROI. Marks on old roads outside the ROI may be unlabelled, so they are blanked.
- **Spatial split:** square blocks (`--block`: 64 m at scale 2, 160 m at scale 5) are assigned to the split furthest
  below its share of labelled boxes (70 / 15 / 15). Where tiles of two splits overlap, the stricter split owns
  the pixels (test > val > train), and they are blanked in the other tile. No pixel is shared.
- **Edge cuts:** boxes less than half visible in a tile are blanked rather than left unlabelled.
- **Exports:** YOLO, COCO JSON (rotated outline as `segmentation`) and Pascal VOC XML, all from the same PNG tiles.
  The tile name `r<row>_c<col>_s<size>` gives the native window.
- **Evaluation:** `evaluate` rescans each split's tiles like real use and matches boxes one-to-one in native
  pixels (IoU ≥ 0.3). Each box counts only in the split that owns its pixels.

## Model in use

**`v2_n_bal`** (weights: `best.pt` in the dataset, with its training settings in `args.yaml`): yolo11n at 5 cm (`--scale 2`), balanced training on
76 audited arrows, best confidence about 0.6. On its held-out test area: **AP 0.85, precision 1.00, recall 0.79**
(11 of 14 arrows, no false alarms). The recall-first alternative for building review queues is `runs/rtm_pre`
(12.5 cm, `--scale 5`, trained only on RoadTrafficMARKS).

## Label-more loop (how v2 was made)

```bash
$P detect --ortho $O --roi $R --weights $D/runs/rtm_pre/weights/best.pt --scale 5 --conf 0.25 --out $D/detections/round
pixi run python dashboard-detection/scripts/import_detections.py $D/detections/round.json   # annotator running
# audit in the annotator: ] next, C confirm, Delete wrong; then rebuild + retrain (about 10 min on local disk):
$P dataset ... --labels <audited labels.json> --out $D/datasets/arrows_s2_vN
$P train --data $D/datasets/arrows_s2_vN --model $D/weights/yolo11n.pt --pos-repeat 8 --neg-keep 0.3 --name vN_n_bal
```

`import_detections` skips detections within 1.5 m of an existing box and never re-imports deleted ones.

## Experiment log (49 audited arrows unless noted; validation 7–10, test 11–13 arrows)

Average precision (AP) at IoU 0.3, then precision / recall at the best-F1 confidence. One arrow changes recall
by 8–14 points.

| Run | Model | GSD | Training data | Val AP | Test AP | Test P / R |
|---|---|---|---|---:|---:|---|
| `arrows_n` | yolo11n | 5 cm | ours, unbalanced | 0.69 | 0.59 | 0.71 / 0.45 |
| `arrows_n_bal` | yolo11n | 5 cm | ours, balanced | 0.86 | 0.69 | 1.00 / 0.64 |
| `arrows_n_bal_syn` | yolo11n | 5 cm | ours, balanced + copy-paste | 0.91 | 0.59 | 0.58 / 0.64 |
| `s5_ours` | yolo11n | 12.5 cm | ours, balanced + copy-paste | 0.86 | 0.62 | 0.59 / 0.77 |
| `rtm_pre` | yolo11n | 12.5 cm | RoadTrafficMARKS only | 0.75 | 0.71 | 0.61 / 0.85 |
| `s5_rtm_ft` | yolo11n | 12.5 cm | RoadTrafficMARKS, then ours | 0.84 | 0.63 | 0.50 / 0.77 |
| `s2_bal_syn_s` | yolo11s | 5 cm | ours, balanced + copy-paste | 0.83 | 0.61 | 0.58 / 0.64 |
| `s2_bal_syn_m` | yolo11m | 5 cm | ours, balanced + copy-paste | 0.93 | 0.61 | 1.00 / 0.45 |
| `rtm_pre_s` | yolo11s | 12.5 cm | RoadTrafficMARKS only | 0.66 | 0.50 | 0.37 / 0.85 |
| `s5_rtm_ft_s` | yolo11s | 12.5 cm | RoadTrafficMARKS, then ours | 0.94 | 0.66 | 0.73 / 0.62 |

The 5 cm and 12.5 cm datasets use different split blocks, so their val/test areas differ.
- **Balancing:** repeating arrow tiles and sampling empty road gave the clearest gain.
- **Public data:** transfers to this site without fine-tuning (small model).
- **Larger models (11s, 11m):** no consistent test gain. Validation and test move in opposite directions, which
  points to the 31 training arrows and the 11–13 test arrows as the limit, not model capacity.
- **More labels beat everything else.** With 76 arrows, `v2_n_bal` scores test AP 0.85 against 0.79 for
  `arrows_n_bal` on the same new split, even though that split favours the old model (it was trained on some
  of those arrows).

| Run (76 arrows, new split) | Model | GSD | Val AP | Test AP | Test P / R |
|---|---|---|---:|---:|---|
| `arrows_n_bal` (old, 49 arrows) | yolo11n | 5 cm | 0.86 | 0.79 | 0.85 / 0.79 |
| **`v2_n_bal`** | yolo11n | 5 cm | 0.82 | **0.85** | **1.00 / 0.79** |

## Tests

`pixi run test-detection` runs on synthetic data. For the detector it checks the native-pixel round trip, overlap
de-duplication, ROI blanking, that the YOLO, COCO and VOC exports agree; it also covers the dashboard (see [README.md](README.md#for-developers)).
