# snap/: SNAP in the browser, fed by laz-loader tiles

A web version of the interactive GUI of **SNAP** ([neu-3dvi/SNAP](https://github.com/neu-3dvi/SNAP), MIT, 3DV 2026) for the K158 point clouds. It runs on the GPU machine, you open it in a
browser. The GUI's model half (`iterative_gui_demo.py: SegmentationModel`) is ported without Qt/PyVista, its actions are kept (click prompts with a live mask, Segment Everything, text search,
clear), and tiles come from `laz-loader` (`LazSource`) instead of one small file. Nothing here changes `laz-loader/`, `viz/` or the repo's root `pixi.toml`.

    snap/
      pixi.toml  pixi.lock     own pixi workspace for the TESTS and the mock engine (CPU). Not the repo's root environment (see "Why a separate environment")
      run_webapp.py            starts the server
      snapweb/                 bridge.py (laz-loader tile -> SNAP input, masks -> every original point), engine_snap.py (real model), engine_mock.py (CPU stand-in),
                               postproc.py (Segment Everything loop, NMS, text ranking), app.py (sessions, jobs, export), server.py (stdlib HTTP)
      static/                  index.html, app.js (no libraries, small WebGL point renderer), style.css
      tests/                   test_bridge.py, test_backend.py, test_engine_plumbing.py, test_ui.py + test_ui.js (jsdom), synth_scene.py (synthetic LAZ)
      docs/                    result JSONs written by the last test run (checks and measured details)

## Run

Mock engine (CPU, no SNAP model; a banner says so; for trying the interface):

    export PATH=/root/.pixi/bin:$PATH
    git clone --depth 1 https://github.com/neu-3dvi/SNAP.git /root/SNAP       # once per machine: its transforms define the input pipeline
    cd /root/project-raven/snap && pixi install
    pixi run python run_webapp.py --laz /path/to/K158_2026-11-05.laz --snap-root /root/SNAP --engine mock --port 8081

Real engine (**not run yet**, see below), inside SNAP's own environment, with `laz-loader/` on the path (default `--loader-dir ../laz-loader`) and `laspy`, `lazrs` installed in it:

    python run_webapp.py --laz K158_2026-11-05.laz --snap-root /root/SNAP --ckpt /root/SNAP/checkpoints/SNAP_Aerial.pth --no-flash --port 8081

Use another port than 8080 (Colab's own app holds it). The server binds to 127.0.0.1: forward the port to your browser (VS Code Ports tab, or `ssh -L`). The first start builds laz-loader's
chunk index (47-55 s once per file, a sidecar in `laz-loader/.cache/index/`). Pick a tile on the density map (double-click loads it). The SNAP Aerial checkpoint is a Google Drive file
(id `1VnRuXuLfxs-CTG5_bAbJ5MO7Kd-MSCAK`, `gdown`); it has not been downloaded here.

## Controls (same as SNAP's GUI)

| | |
|---|---|
| right-click or shift-click | add a prompt point; a light-blue live mask follows every click |
| N / F | New Object (close the click set) / Finalize & Segment (one mask per set; several clicks in a set are averaged to one point, as the GUI does) |
| E | Segment Everything (Aerial: prompt grid 20 m, 3 rounds, min 50 points, NMS IoU 0.02, min predicted IoU 0.5; editable) |
| T or Enter in the box | text search over the cached Segment Everything masks; the best turns red, the next four are logged with their similarity |
| C / M | clear clicks / clear masks |
| Export | `<file>_tileNNNN_<time>.npz` (one instance id per ORIGINAL laz-loader point of the tile, tile row order, plus origin) and `.csv` (label, IoU, points, UTM bounding box, centroid) in `--export-dir` (default `snap/exports/`, git-ignored) |

## Differences from the GUI, on purpose

1. Finalized masks accumulate until M (the GUI replaces them at each Finalize).
2. The text query is embedded as `segment <query>` by default (tick box to switch off): SNAP's training code builds its class targets from `segment {class}`, the GUI embeds the raw query and
   classifies masks with `a point cloud of a {class}`. `--label-template` sets the class wording (default `segment {c}`). Which wording works better has not been measured.
3. The checkpoint load is checked: the GUI uses `strict=False` and drops the report, so a wrong file runs on random weights silently. Here more than 5 % missing keys stops the start.
4. `--no-flash` (automatic on a GPU older than Ampere or without `flash_attn`; the Colab T4 is Turing) overrides SNAP's hard-coded `enable_flash=True` without editing the SNAP clone.
5. Points go through `bridge.prepare_tile`: tile-local float32 coordinates, colour in 0-255 (SNAP computes c/127.5-1; the loader's torch path gives 0-1), SNAP's own transforms (GridSample 0.33 m,
   one random point per voxel), and the point-to-voxel map is kept so masks are written back to every point. Do not thin points in the loader (`voxel=`, `max_points=`) before this step.

## Tests

    cd /root/project-raven/snap && export PATH=/root/.pixi/bin:$PATH
    pixi run test            # bridge 20 + backend/HTTP 29 + engine plumbing 10 checks, about 30 s on the 2-CPU VM, writes docs/*_results.json
    pixi run test-ui         # 35 checks of the real static/app.js in jsdom against a live server (installs jsdom once, needs network)
    pixi run test --snap /other/SNAP

| Part | Status |
|---|---|
| tile -> SNAP input, point-to-voxel map, identity with SNAP's `DemoDatset.process_data` on the same tile and seed, colour guards, write-back, NMS | **tested** (synthetic LAZ through the real laz-loader 0.2.0 and SNAP's real transform code; `docs/bridge_results.json`) |
| HTTP layer (Host and Content-Type checks, body cap, path handling, jobs, 8 parallel requests), sessions, export in UTM | **tested** with the mock engine (`docs/backend_results.json`) |
| Segment Everything loop, NMS, text ranking (numpy port of the GUI code) | **tested** with the mock engine only |
| SnapEngine tensor plumbing, checkpoint guard, the 22 Aerial class names | **tested** with a stand-in model that returns the shapes the GUI code implies (`docs/engine_results.json`) |
| browser logic: events, shortcuts, picking, camera maths, API use, recolouring, export | **tested** in jsdom with stubbed canvases (`docs/ui_results.json`) |
| the real SNAP model, CLIP, the checkpoint | **NOT RUN.** The first GPU start is the real test |
| WebGL rendering in a real browser | **NOT RUN** (the headless-Chromium T4 recipe in the compute notes would do it) |
| real K158 data (colour scale of the 16-bit RGB, tile sizes, speed) | **NOT RUN.** The tests use a synthetic scene; the 2026-11-05 `.laz` was not on the VM when this was built |

Known limits: text search always returns a best mask even when nothing matches (read the similarity); mask labels come from a fixed list (STPLS3D + DALES names, 22 for Aerial, no excavator or
stockpile); SNAP was trained on urban airborne LiDAR, so small construction machinery at a 0.33 m grid is a domain-gap risk; picking scans all voxels on the CPU per click (meant for 50-70 m tiles,
about 100 k voxels); the weight licence is not stated in the SNAP repo (training data includes non-commercial sets, check before billing use).

## Why a separate environment

SNAP's model needs Python 3.10, torch 2.4.1 + CUDA 12.4, spconv, torch-cluster/scatter, CLIP and (off a T4) flash-attn; the repo's root environment is Python 3.13 with torch 2.14. They cannot be solved
together, and `pixi.lock` of the root should not change for an experiment. `snap/pixi.toml` therefore only holds what the tests and the mock engine need (numpy, scipy, laspy, lazrs, a CPU torch, nodejs).
Building SNAP's own stack under pixi (conda + pypi dependencies) has not been tried; SNAP's `environment.yaml` lists its pinned conda packages.

## Pins

SNAP commit `59fa79b3948e2a9aec4e69efccb1f0677bdb4295` (2026-05-09), the one the tests ran against. laz-loader 0.2.0 (repo commit `8917bc2`). The port follows `iterative_gui_demo.py` of that commit
(SegmentationModel, segment_everything with its Aerial constants, find_best_mask_from_text, NMS); SNAP's licence (MIT, (c) 2025 neu-vi) applies to those ported parts.

## Security

Binds to 127.0.0.1 and rejects other Host headers; POST needs `application/json`; the browser can only pick tiles of the one configured file, never a path; exports are served by exact name from one
folder; request bodies are capped at 2 MB. There is no login: do not use `--allow-remote` on an open network, use a tunnel.
