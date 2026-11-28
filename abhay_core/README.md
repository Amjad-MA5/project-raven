# abhay_core — design-vs-flight analysis, object labelling and first detector for K158

Work on branch `abhay_core` for the CTRL Hackathon 2026 challenge **Eyes in the Sky** (partner Johann Bunte, road
relocation K158, project 24-0698): turning drone flights into billable quantities, the change between flights, and
quantity reports. This folder documents the analysis side: comparing the flights with the design surfaces, cutting the
orthophoto into labelling tiles, a local labelling setup, model pre-labels, a first object detector, and road-curve
measurement with SAM 2.

> **Data terms.** The partner data is for the hackathon and non-commercial research only. **Nothing from the dataset is
> in this repository**: no orthophotos, tiles, point clouds, images, videos, labels or model weights. Only text and
> code-level descriptions. Everything here runs locally; the labelling tool listens on your own machine / LAN only.

---

## 1. What the data says (measured)

All data is ETRS89 / UTM 32N (**EPSG:25832**). Three flights: **2025-01-22**, **2026-01-15**, **2026-11-05**
(point clouds); one orthophoto, **2026-11-05 at 2.49 cm/px**. Design: two LandXML TIN surfaces, **OKD-V2** (top of
asphalt, *Oberkante Deckschicht*) and **EP-V31** (subgrade, *Erdplanum*).

**Design surfaces** (rasterised to 1 m):

| Surface | Faces | Footprint | Note |
|---|---|---|---|
| OKD-V2 | 5,777 | 7.24 ha | every face is its own TIN patch (no shared vertices) |
| EP-V31 | 39,547 | 17.92 ha | same |
| OKD − EP | | 6.92 ha overlap | build-up median 0.50 m → design pavement volume ≈ **31,400 m³** |

**Progress state per flight** (1 m cells, ±5 cm tolerance):

| State | 2025-01-22 | 2026-01-15 | 2026-11-05 |
|---|---|---|---|
| at road top (OKD) | 0.19 ha | 1.05 ha | **4.91 ha** |
| pavement layers (EP…OKD) | 0.66 ha | 1.16 ha | 0.99 ha |
| at subgrade (EP) | 0.52 ha | 1.46 ha | 0.65 ha |
| above design (cut left / stockpile / machine) | 4.41 ha | 6.42 ha | 10.01 ha |
| below EP (fill left) | 12.32 ha | 8.09 ha | 1.63 ha |
| cloud − OKD on road area, median | −1.155 m | −0.409 m | **−0.024 m** |

**Change between flights** (bias-corrected on stable ground outside the design, level of detection 0.10 m):

| Period | Bias / NMAD outside design | Inside design: cut | Inside design: fill |
|---|---|---|---|
| 2025-01-22 → 2026-01-15 | +0.015 m / 0.062 m | 17,269 m³ | 202,021 m³ |
| 2026-01-15 → 2026-11-05 | +0.018 m / 0.076 m | 20,976 m³ | 166,776 m³ |

Caveat: these volumes are **raw** — they still include machines, stockpiles, vegetation and vehicles. That is the reason
for the object detection below: masking machines / vehicles and counting billable items (posts, drainage).

---

## 2. Orthophoto → labelling tiles

- Corridor = design road top (OKD) + 2 m buffer → **913 tiles of 16 m × 16 m** (643 × 643 px at 2.49 cm).
- Tiles with < 20 % image coverage are skipped → **910 tiles**.
- **Split by road section, never at random** (neighbouring tiles would leak between splits): tile centres are projected
  on the corridor's main axis and cut into 10 equal-count bands; band 3 = val, band 7 = test, the rest = train.

| Split | Tiles |
|---|---|
| train | 730 |
| val | 89 |
| test | 91 |

## 3. Classes and how to box them (2.49 cm per pixel, 1 m ≈ 40 px)

| Label | What it looks like from above | Box |
|---|---|---|
| `delineator_post` | white dot of ~4 px at the road edge with a long dark shadow (~2.4 m in November sun) | post base + first ~20 px (0.5 m) of shadow — always the same way |
| `aeropoint` | black-and-white checkerboard, 544 mm ≈ 22 px | the whole square |
| `manhole_cover` | round metal disc 0.6–0.8 m (24–32 px), usually in the lane | the whole disc |
| `gully_grate` | small barred rectangle at the kerb, 12–20 px | the whole grate |
| `construction_machine` | excavator, roller, dumper, … | whole machine incl. arm/bucket, no shadow |
| `car` | cars and vans (~180 × 72 px) | vehicle body only, no shadow |

Rules: tight boxes (2–3 px margin), box the visible part if ≥ ⅓ of the object is in the tile, leave out what you are
unsure about, and **submit empty tiles too** (they teach "nothing here").

## 4. Labelling setup (local Label Studio)

- **Label Studio 1.23.2** in its own venv, data on local disk, tiles served through *local-files storage* (not copied).
- Notes that cost time:
  - pin `sentry-sdk<3` (3.x crashes Label Studio 1.23 with `Unknown option 'send_default_pii'`);
  - API token auth needs `--enable-legacy-api-token`;
  - do **not** set `LABEL_STUDIO_HOST` when sharing on the LAN: it makes every page call that fixed host, and a browser
    opened on another address loops back to the start page (401 on `/api/current-user/whoami`);
  - start with `--internal-host 0.0.0.0` and allow inbound TCP 8080 for the **local subnet only**.
- One project per split (`K158 train` / `K158 val` / `K158 test`), six rectangle labels on hotkeys 1–6.
- A Data Manager tab **"Review: road edge first"** orders tiles by metres of design road edge in the tile (posts,
  gullies and kerb items only occur there). Already-submitted tiles are opened from the list and saved with **Update**.
- Hosted labelling tools (CVAT cloud, Roboflow, Label Studio cloud) were **not** used — they would upload the data.

## 5. Pretrained models tried before labelling (no training)

| Model | Result on K158 |
|---|---|
| YOLOv8s-OBB (DOTA) | ~half of 17 detections real; false "ship / plane / harbor"; misses machines |
| Grounding DINO tiny (text prompts) | ~1 in 3 correct; found an AeroPoint, a car, a post; **every manhole / grate box false** |
| DETR ResNet-50 (COCO) | real vehicles at 0.85–0.98, but "train" at 0.9+ on whole road windows; no class for posts or covers |

## 6. Pre-labelling (drafts for people to correct)

DETR (cars) + Grounding DINO (AeroPoints, posts, machines), each box filtered by the object's real size at 2.49 cm/px,
same-label overlaps merged; no drafts for manholes / grates. Pushed to Label Studio as predictions
(`model_version = prelabel-detr-dino-v1`). CPU only, ~12–15 s per tile.

| Split | Tiles | Draft boxes | Tiles without a draft |
|---|---|---|---|
| train | 730 | 137 | 624 |
| val | 89 | 29 | 66 |
| test | 91 | 17 | 77 |

`construction_machine` was 82 % of all drafts and many were site clutter (pallets, frames, panel stacks). The drafts
saved little time: most tiles still had to be labelled from scratch.

## 7. Labels as submitted (first pass)

| Split | Boxes | car | aeropoint | construction_machine | delineator_post | manhole_cover | gully_grate |
|---|---|---|---|---|---|---|---|
| train | 118 | 26 | 30 | 52 | 8 | 2 | 0 |
| val | 36 | 2 | 10 | 20 | 4 | 0 | 0 |
| test | 14 | 3 | 7 | 4 | 0 | 0 | 0 |

Honest status: median **2 s per tile** and ~85 % of tiles identical to the drafts — this pass was not a careful check.
Posts, manholes and gully grates are heavily under-labelled (the road edge is several km long). A backup of every
labelled tile + Label Studio export + database copy (with SHA-256 manifest) is kept **locally, not in git**.

## 8. First detector (YOLO11n, CPU)

- Dataset from the label backup: YOLO txt labels, images hard-linked; train list = all 105 tiles with boxes + 105
  random empty tiles (Ultralytics advises few background images; all 625 made a CPU epoch 3.5× slower).
- Flips (horizontal + vertical — valid for nadir imagery) on top of the default mosaic / scale / colour augmentation.
- ~2.3 min per epoch on 8 CPU cores. A first run would have early-stopped on a lucky epoch-1 score, so training was
  continued from the epoch-18 weights without early stopping, to 58 epochs in total.

Two checkpoints, `conf = 0.001` (val 36 boxes, test 14 boxes):

| Weights | Split | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| epoch 22 | val | 0.51 | 0.38 | 0.25 | 0.09 |
| epoch 22 | test | 0.23 | 0.43 | **0.34** | **0.20** |
| epoch 55 (`best.pt`, best on val) | val | 0.58 | 0.43 | **0.37** | **0.14** |
| epoch 55 (`best.pt`, best on val) | test | 0.09 | 0.25 | 0.09 | 0.04 |

Training longer raised the val score and **dropped the test score**: epoch 55 was picked because it scored best on val,
and with only 36 val boxes that choice mostly fits val's noise. Per class on test, car fell from mAP50 0.92 (epoch 22,
3 cars, recall 1.00) to 0.19, and construction_machine from weak to ~0. Posts, manholes and gully grates are not
detected by either checkpoint (8 / 2 / 0 training examples). With 14 test boxes neither number is reliable; the limit
is the labels, not the model or the number of epochs.

## 9. Road curves with SAM 2 (no training)

SAM 2.1 hiera-small, prompted with points on the design centreline (positive) and 15 m to either side (negative),
200 m windows at 10 cm, stitched along the **north leg** (one road, above the first junction).

- Road mask vs design road top: IoU **0.72–0.86** per window.
- Curvature from local quadratic fits over 80 m of an 11 m-smoothed line. Measured on the **west lane edge**, which stays
  **0.35 m** (median) from the design edge — the centreline (mid-point of the two edges) is *not* used, because a side
  strip that is in the mask on one stretch and not on the next moves it by 2 m and fakes a bend.

| Section (station from north end) | Built (SAM 2) | Design (OKD) |
|---|---|---|
| 0–480 m | straight | straight |
| 500–1,030 m, main curve | mean R **1,237 m**, min 1,014 m | mean R **1,242 m**, min 958 m |

Plain-road curves on K158 are gentle (R ≈ 1,200 m); the tight curves (R 20–80 m) are at junctions and ramps, which this
method does not handle yet (needs proper centreline tracing).

---

## 10. Lessons learned

1. **Labels decide everything.** Pre-labels from zero-shot models are sparse and noisy at 2.5 cm; a fast "accept the
   drafts" pass produces a dataset with almost none of the billable small items.
2. **Split by road section**, not randomly, or neighbouring tiles leak between train and test.
3. **Use the design.** Posts and gullies only occur along the design road edge; machines are easier as height blobs
   above the design surface in the point cloud; AeroPoints are easier by template matching or the surveyor's GCP list.
4. **CPU is enough to try things, not to iterate.** The GTX 1650 here needs an NVIDIA driver ≥ 580 for the CUDA 13
   PyTorch builds; on CPU a YOLO11n epoch on 210 tiles takes ~2.3 min.
5. **Curvature needs a stable line.** Fit curvature on a road edge that does not change with what is paved beside it;
   circle fits on short, jittery centrelines give 5–40 /km of pure noise on a straight road.

## 11. Next steps

1. Re-review val and test properly (road-edge tiles first, ~20–40 s per tile), then label posts, manholes and gully
   grates in train — target ≥ 100–200 boxes per class; delete clutter boxes from `construction_machine`.
2. Retrain, then use the model's detections as new drafts (active learning); repeat.
3. Restrict post / gully detection to a band along the design road edge; take machines from the point cloud.
4. Extend the SAM 2 curve measurement to the rest of the corridor (junctions and ramps need centreline tracing).
5. Feed the detected objects and the masked volumes into the quantity report (`frontend/` on `main`).

## Code (`analysis/`)

Every script takes the partner data path as an argument and writes to `analysis/out/` (git-ignored). Run order:

| Step | Script | What it does |
|---|---|---|
| 1 | `grid_clouds.py <pointcloud dir>` | stream each LAZ once → 1 m grids (count, mean z, min z) |
| 2 | `compare.py <eyes-in-the-sky dir>` | rasterise OKD / EP, progress states per flight, bias-corrected cut / fill between flights |
| 3 | `ortho_tiles.py <ortho.tif>` | corridor tiles (OKD + 2 m), `tiles.csv` with road-edge metres per tile |
| 4 | `export_label_tiles.py <ortho.tif>` | 16 m JPEG tiles at native 2.49 cm, train / val / test split by road section |
| 5 | `labelstudio_setup.py` | one Label Studio project per split, six labels, local-files storage |
| 6 | `prelabel.py <split> …` | DETR + Grounding DINO drafts pushed as predictions (resumable) |
| 7 | `labelstudio_review_order.py` | "Review: road edge first" tab in every project |
| 8 | `backup_labels.py` | tiles + export + DB copy + SHA-256 manifest to `backup/` |
| 9 | `make_yolo_dataset.py <backup dir>` | YOLO txt labels, balanced train list, `data.yaml` |
| – | `try_pretrained.py`, `try_detr.py` | zero-shot tests of YOLOv8-OBB, Grounding DINO, DETR (section 5) |
| – | `try_sam2_curve.py <ortho.tif> [--leg]` | SAM 2 road mask and curve radii (section 9) |
| 10 | `export_site_bundle.py <out dir> <ortho.tif> <bundle dir>` | site bundle for the front end's Site tab: float32 grids, design, axis, ortho tiles, quantities incl. `qty_final` (`--selftest` checks it) |
| – | `site_pipeline.py <bundle dir> <design.xml>… -- <flight.laz>=<YYYY-MM-DD>…` | any road site: LandXML TIN surfaces + 2–3 flights → the same bundle, no K158 constants (`--selftest`) |
| – | `raven_server.py [8765]` | local processing server for the front end's import (127.0.0.1 only; jobs in the system temp folder); the Vite dev server proxies `/api` to it |

Any site, live: start `raven_server.py`, then `npm run dev` in `frontend/`. In the import step, pick the design LandXML
and 2–3 flights (same coordinate system); the server grids every point, rasterises the design, traces the centre line,
masks machines and stockpiles by height and returns the bill with built so far, final at completion and remaining.

Training: `yolo detect train data=analysis/out/yolo/data.yaml model=yolo11n.pt imgsz=640 batch=8 device=cpu fliplr=0.5 flipud=0.5`.
The Label Studio scripts read the API token from `tools/labelstudio/.k158_admin` (line 3), which is never committed.

## Environment used

Windows 11, 8 GB RAM, 8 CPU cores, GTX 1650 (unused, driver too old for CUDA 13). Python 3.12 with torch 2.15 (CPU),
ultralytics 8.4, transformers 5.24, rasterio, laspy, numpy, scipy; Label Studio 1.23.2 in a separate venv.
