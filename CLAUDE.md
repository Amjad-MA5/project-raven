# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Project Raven computes billable construction quantities (earthworks, base course, asphalt, finished area, with uncertainty and assumption IDs) for the K158 road site. It compares three drone point-cloud flights against LandXML design surfaces. Hackathon "Eyes in the Sky" (Johann Bunte). **Read `Continue_Dev.md` first.** It is the running handoff log: baseline numbers, validation results, open investigations and gotchas. Then read `ASSUMPTIONS.md` where a number depends on an assumption.

## Hard rules

- **The data is confidential.** Never commit, upload or publicly host raw data or anything derived from it: grids, images, renders, screenshots, `outputs/`, `data/`, `explore/figs/`, `explore/cache/`. This includes artifacts and external services. Keep these paths git-ignored.
- Never modify files in `data/raw/`. Derived data goes to `data/derived*/`.
- External APIs (e.g. OpenAI vision) are for testing only, with small crops or derived numbers. The final pipeline needs a local fallback (ASSUMPTIONS T1).
- `origin/vaish/data` belongs to a teammate and is read-only. Work happens on `danny`.
- When a reported number starts depending on a new assumption, add it to `ASSUMPTIONS.md`, put the setting in `config/raven.yaml` with its assumption ID in a comment, and record the ID on the quantity item.

## Commands

The environment is Pixi (linux-64, conda-forge). If `pixi` is not on PATH, use `/root/.pixi/bin/pixi`. `environment.yml` (conda env `raven`) is the alternative for macOS.

```sh
pixi run python -m pytest -q tests                      # synthetic tests, no site data needed
pixi run python -m pytest -q tests/test_engine.py::test_cut_and_above_design   # single test
pixi run python -m raven ingest [--force]               # point clouds + LandXML -> cached grids in data/derived/ (~1 min)
pixi run python -m raven run [--validate]               # quantities -> outputs/run_<ts>/ + outputs/latest/ (~45 s; --validate adds injections/sensitivity/1 m grid, ~6 min)
pixi run python -m raven validate [--no-coarse]         # standalone accuracy checks -> outputs/validation/accuracy.md
pixi run python -m raven precision                      # opt-in ±2 cm road-height inspection -> outputs/precision/
pixi run python -m raven segment                        # Nov orthophoto pavement/drainage segmentation (needs data/labels/pavement/)
pixi run -e detect python -m raven all [--reuse]                     # FINAL pipeline: ingest -> fuse + markings per orthophoto date -> run -> HTML report (~30 min; --reuse skips existing GPU outputs)
pixi run -e detect python -m raven fuse [--model segfly] [--date D]  # zero-shot surface material x height vs EP/OKD in the corridor -> outputs/surface_fusion/latest_<date>/ (V4/V5)
pixi run python -m raven markings [--date D]                         # white lane markings per orthophoto date -> latest_<date>/markings_25cm.tif (V8)
pixi run -e detect python -m scripts.surface_fusion_report           # private offline HTML report -> outputs/surface_fusion/report.html
pixi run -e detect python -m scripts.explore_surface_models          # model bake-off on the private references
pixi run python -m raven analyze --config config/raven.yaml               # versioned backend bundle -> outputs/backend/run_<id>/
pixi run python -m raven review-apply --run DIR --decisions batch.json [--dry-run]
pixi run python -m raven export --run DIR --revision r0000
pixi run python -m raven segment-native --run DIR | surface-score --run DIR --labels GPKG
pixi run python -m raven.preview [--backend-run DIR]    # offline HTML walkthrough -> outputs/pipeline.html
pixi run python -m scripts.check_reference_scenarios outputs/latest     # recompute statement vs reference asphalt packages
pixi run python -m examples.backend_example /tmp/raven-example          # fully synthetic backend fixture (fresh dir)
```

There is no linter or build step. Raw data comes from the gated HF dataset `ctrl-rwth/hackathon-2026` into `data/raw/`. See `Continue_Dev.md` §1 for the download command and `HF_HUB_DISABLE_XET=1`.

## Architecture

**Config.** `config/raven.yaml` holds every assumption-bearing setting: flights, design files, grid, layer stack, masks, alignment, uncertainty and backend references. `raven.config.load_config` resolves paths relative to the repo root when the YAML lives in `config/`. Intervals are consecutive flight pairs (`cfg.intervals()`). `Grid.from_config` defines the single common 0.5 m grid (EPSG:25832) that every raster shares.

**P1 engine** (`raven/ingest`, `raven/engine`, `raven/pipeline.py`). This is the billing core. All other stages build on it.
1. `ingest/pointcloud.py` grids each LAZ chunk-wise into zmean/zmin/zmax/zstd/count/rgb. `ingest/design.py` rasterises the LandXML TINs: EP = subgrade, OKD = asphalt top. Results are cached in `data/derived/` and reused unless `--force`.
2. `engine/surface.clean_surface` masks rough cells (vehicles, vegetation) and tall narrow objects, then nearest-fills up to 5 m.
3. `engine/align` removes per-pair vertical bias measured on hard stable ground outside the work area.
4. `engine/layers` builds the layer cake. Below EP is earthworks. Road layers run top-down from OKD (asphalt thickness L1, unbound base = rest). Sides get topsoil. Above design is not billed. Every lowering counts as excavation; layers are only ever "placed".
5. `engine/quantities` produces per-interval items (value, ±, range, billable, assumption IDs) with scale-aware block uncertainty (U1). `engine/flags` adds the bridge mask and review zones (outside design, above design).
6. `pipeline.run` writes `quantities.json/.csv`, `summary.md`, `quantities.xlsx` (`workbook.py`), `site_report.pdf` (`field_report.py`), rasters, zones and `survey_squares.geojson`, then updates `outputs/latest`. `evidence_hook` and `publish_latest` are the seams the backend uses.

**Downstream stages** (each optional, each writes its own folder under ignored `outputs/`):
- `validate.py`: synthetic injections into the real surface, method/grid sensitivity, noise on stable ground. Its `Ctx` is reused by `precision*.py`, which runs a half-cell-width grid with point-split repeatability and RGB edge weighting.
- `segmentation*.py`: RGB/texture tree model on the November orthophoto at 0.25 m, scored on spatially disjoint held-out sections from `data/labels/pavement/review.gpkg`. Informational only; billing still uses the geometry engine.
- `backend*.py`: `backend.analyze` reruns the pipeline with a private temporary ingest cache, then publishes a self-contained run bundle. The bundle holds a manifest, a German LV statement, station/component allocations, review cases with dated crops, and revisions. `review_apply` and `export` create and pin revisions. Contract 1.0 artifact keys are documented in `docs/backend.md`; keep that doc in sync when the bundle changes. `backend_spatial` handles chainage/stations from the optional reference GeoPackage. `backend_evidence` handles components/labels.
- `native_*.py`: native-resolution orthophoto surface candidate that plugs into a backend run (`segment-native`, `surface-score`).
- `surface_fusion.py`, `markings.py`, `road_area.py` (final pipeline, 2026-11-29): SegFly zero-shot surface material per orthophoto date at 2.5 cm inside the EP/OKD corridor, white lane markings, and the road area built per interval (per 10 m piece, chained per date). `quantities.interval` takes the dated paved masks (V6: asphalt and "finished" only where visibly paved). `road_area.finalize_finished` makes the orthophoto area the billed "Road area finished to design surface" (marked = top course laid, unmarked = within 5 cm of OKD) on the 0.5 m raster; the height-only value stays as a cross-check line. `run` and `analyze` need `raven fuse` + `raven markings` outputs for the orthophoto dates (`raven all` runs everything); without them the engine falls back to geometry only.
- `preview.py`: builds the offline HTML walkthrough (template `raven/pipeline_preview.html`) from the latest engine or backend run.

**`detection/`** is the road-marking detector, a standalone package (`roadmarks`) with no imports from `raven`, kept portable on purpose. Run it from `detection/` with `pixi run -e detect python -m roadmarks dataset|augment|train|evaluate|detect`. Its tests are `pixi run -e detect python -m pytest -q detection/tests`. It reads the ortho plus a road map (the `raven segment` pavement mask) and writes boxes in native ortho pixels. See `detection/roadmarks/README.md` (run/integrate) and `detection/README.md` (datasets, split, results).

`scripts/explore_corridor_scan.py` (OWLv2 candidates → `explore/scan_review_labels.csv`, read by `raven segment`, the backend and the preview) and its parser `scripts/explore_design.py` are the only exploration scripts kept. The others, the old viewer and the JSON/CSV summaries behind `explore/REPORT.md` were removed on 2026-11-29 and are in git history (commit `3d91b71`). `scripts/explore_surface_models.py` is the current surface-model bake-off.

## Data gotchas

- LandXML points are N E Z (swap to E N Z). TINs are triangle soup. Line-only surfaces have no faces.
- Point clouds are the top surface. Everything is class 2 and classification is meaningless.
- Never read the 12.6 Gpx orthophoto whole. Use rasterio windows or overviews.
- The full 0.5 m pipeline peaks at ~4–8 GB RAM. 0.25 m grids need ~4×.
- `laspy` `LazrsParallel` with `fork` workers can deadlock. Use single-threaded lazrs in workers.
- Wait loops with `pgrep -f` match their own shell. Use `$!` or a pid file.
