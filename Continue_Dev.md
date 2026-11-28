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
```bash
git clone git@github.com:Amjad-MA5/project-raven.git && cd project-raven && git checkout danny
# conda: install Miniforge if missing (https://github.com/conda-forge/miniforge), then
conda env create -f environment.yml --solver=libmamba && conda activate raven
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # match the pod's CUDA (nvidia-smi)
python -c "import torch, rasterio; print(torch.cuda.is_available())"   # torch + GDAL in ONE process – check early
pip install -r requirements-cv.txt        # only when CV work starts (ultralytics, sahi, transformers)

# data (gated HF dataset, needs approved account): hf auth login, then
export HF_HUB_DISABLE_XET=1               # Xet resume stalled on the Mac; plain HTTP resumed fine
hf download ctrl-rwth/hackathon-2026 --repo-type dataset --local-dir data/raw \
  --include "challenges/eyes-in-the-sky/design/*" --include "challenges/eyes-in-the-sky/pointclouds/*"
# ortho (8.2 GB, only needed for object work):  --include "challenges/eyes-in-the-sky/orthophotos/*"
# repeat --include per pattern (with one --include, extra patterns are read as file names)
# ortho SHA-256 starts 813505315e… ; pointclouds: 2025-01-22 1,217,071,509 B, 2026-01-15 1,101,998,383 B, 2026-11-05 965,143,013 B

python -m raven ingest     # ~1 min: point clouds -> 0.5 m grids, LandXML -> rasters (data/derived/)
python -m raven run        # ~45 s: quantities -> outputs/run_<ts>/ and outputs/latest/
python -m raven validate   # ~6 min: accuracy checks -> outputs/validation/accuracy.md (+ 1.0 m grid variant)
python -m pytest -q tests  # 6 synthetic engine tests
```
Put `data/` on the pod's network volume if the pod may be stopped (container disk is wiped).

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

Key data facts: EPSG:25832; LAS 1.4 PF7, RGB 16-bit, all class 2, no intensity/gps_time; ortho only for 2026-11-05
(2.49 cm/px, co-registered with that cloud to ~1 cm); EP and OKD 0.50 m apart; grid origin xmin 389098, ymax 5884564.

## 3. Current results (run 2026-11-28)
| | 01/25 → 01/26 | 01/26 → 11/26 |
|---|---|---|
| Earthworks fill / cut | 170.1k / 17.0k m³ | 128.8k / 17.1k m³ |
| Base course placed | 2.9k m³ | 5.4k m³ |
| Asphalt placed | 2.9k m³ / 7.1k t | 10.2k m³ / 25.0k t (22.7–27.0k at ±3 cm) |
| Road area finished | 8.0k m² | 35.8k m² (31.6–38.2k) |
| Not billed: added above design / change outside design | 9.7k / 9.8k m³ | 10.7k / 24.7k m³ |
Road finished: 3.5 % → 17.6 % → 72.4 % (of 67,430 m²). Status-vs-interval closure within ~1 %.

## 4. Accuracy (from `python -m raven validate`, 2026-11-28)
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
**Finish P1 (user wants it nailed before P2):**
1. Resolve the −2 cm offset: (a) dz on **bridge decks** 01/26→11/26 (rigid, no settlement; currently masked –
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
- Ortho: never read it whole (12.6 Gpx); use rasterio windows/overviews (`scripts/explore_ortho.py:open_ortho`).
- LandXML points are N E Z (swap); line-only "Linien" surfaces have no faces; TINs are triangle soup.
