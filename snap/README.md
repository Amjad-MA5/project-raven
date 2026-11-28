# snap/: SNAP in the browser, fed by laz-loader tiles

A web version of the interactive GUI of **SNAP** ([neu-3dvi/SNAP](https://github.com/neu-3dvi/SNAP), MIT, 3DV 2026) for the K158 point clouds. It runs on the GPU machine, you open it in a
browser. The GUI's model half (`iterative_gui_demo.py: SegmentationModel`) is ported without Qt/PyVista, its actions are kept (click prompts with a live mask, Segment Everything, text search,
clear), and tiles come from `laz-loader` (`LazSource`) instead of one small file. Nothing here changes `laz-loader/`, `viz/` or the repo's root `pixi.toml`.

    snap/
      pixi.toml  pixi.lock     own pixi workspace: `default` = tests + mock engine (CPU), `engine` = the real SNAP model (GPU). Not the repo's root environment (see "Why a separate environment")
      run_webapp.py            starts the server
      download_checkpoint.py   downloads and verifies SNAP_Aerial.pth (pinned SHA-256, weights_only check, atomic install, refuses to overwrite a different file)
      snapweb/                 bridge.py (laz-loader tile -> SNAP input, masks -> every original point), engine_snap.py (real model), engine_mock.py (CPU stand-in),
                               postproc.py (Segment Everything loop, NMS, text ranking), app.py (sessions, jobs, export), server.py (stdlib HTTP)
      static/                  index.html, app.js (no libraries, small WebGL point renderer), style.css
      tests/                   test_bridge.py, test_backend.py, test_engine_plumbing.py, test_ui.py + test_ui.js (jsdom), synth_scene.py (synthetic LAZ)
      docs/                    result JSONs written by the last test run (checks and measured details)

## Run

Index the point cloud once, separately (laz-loader's chunk index: one streaming pass that never holds the file in memory; **49 s for the 108 M-point K158 2026-11-05 file on the 2-CPU VM**, a 201 KB sidecar in `laz-loader/.cache/index/` that the `ll` command and this app share):

    pixi run index /root/project-raven/data/hackathon-2026/challenges/eyes-in-the-sky/pointclouds/K158_2026-11-05.laz       # [--force] [--no-sha] [--cache-dir DIR]
    pixi run index-info <same file>                                                                                        # is there a valid index?

`run_webapp.py` does **not** build it on its own: without a sidecar it stops within a second, before any model is loaded, and prints this command (`--build-index` makes it build the index itself, as `ll serve --build-index` does). The sidecar's name carries a fingerprint of the file, so a file that changed never matches an old sidecar.

Mock engine (CPU, no SNAP model; a banner says so; for trying the interface):

    export PATH=/root/.pixi/bin:$PATH
    git clone --depth 1 https://github.com/neu-3dvi/SNAP.git /root/SNAP       # once per machine: its transforms define the input pipeline
    cd /root/project-raven/snap && pixi install
    pixi run python run_webapp.py --laz /path/to/K158_2026-11-05.laz --snap-root /root/SNAP --engine mock --port 8081

Real engine (GPU), in the pixi environment `engine` of this folder (Python 3.10, torch 2.4.1+cu121, spconv, torch-scatter, CLIP, timm; about 5.7 GB; built and run on the Colab T4 on 2026-11-28):

    pixi install -e engine
    pixi run -e engine download-checkpoint        # 199 MB from Google Drive to /root/SNAP/checkpoints/SNAP_Aerial.pth; --out PATH to change; see download_checkpoint.py
    pixi run -e engine python run_webapp.py --laz /root/project-raven/data/hackathon-2026/challenges/eyes-in-the-sky/pointclouds/K158_2026-11-05.laz \
        --snap-root /root/SNAP --ckpt /root/SNAP/checkpoints/SNAP_Aerial.pth --no-flash --port 8081
    # check the model without a browser (prints checks, writes a JSON; --dump saves voxels and masks for rendering):
    pixi run -e engine python tests/real_engine_check.py --snap /root/SNAP --ckpt /root/SNAP/checkpoints/SNAP_Aerial.pth --loader ../laz-loader \
        --laz <K158 .laz> --tile 2212 --out docs/real_engine_k158.json

Use another port than 8080 (Colab's own app holds it). The server binds to 127.0.0.1: forward the port to your browser (VS Code Ports tab, or `ssh -L`). The point cloud must have been indexed
first (see above). Pick a tile on the density map (double-click loads it). The SNAP Aerial checkpoint is a Google Drive file
(id `1VnRuXuLfxs-CTG5_bAbJ5MO7Kd-MSCAK`); `download_checkpoint.py` fetches it with `gdown`, compares the SHA-256 with the pinned one (`0c5870513430d5d3c5412911a4203fdebfc6cce7292c422c5f601b45fa44b79f`), refuses a tiny (error page) or mismatching download and leaves an existing different file alone unless `--force`; the file is a plain weights file and is loaded with `weights_only=True`. If the SNAP authors replace the file on Drive, the hash check fails on purpose: use `--accept-any-hash` (or `--sha256 NEW`) after looking at the new file.

## If the page stays blank, loading, or cannot be reached

What you should see: the left panel with a density map of the file, and in the big view the hint "Pick a tile on the map..." (double-click a tile on the map). A tile loads in a second or two.

- **A red message at the top of the left panel** says what failed on the page: no WebGL in this browser (check `chrome://gpu`), a shader error, or "Could not start ... is the server still running". The "Starting..." note stays only when the page's JavaScript never ran: press F12 and read the Console tab.
- **"Host not allowed" (a 403 page or JSON)** means the address in your browser's bar is not `localhost`/`127.0.0.1`, as with a forwarding service that gives you its own host name. The terminal running the server prints the refused name. Restart the server with `--allow-host NAME` (or a suffix such as `--allow-host .devtunnels.ms`), or open `http://localhost:PORT` through the port forward. The check exists against DNS-rebinding; only allow names you control.
- **Nothing answers**: the port is not forwarded to your machine (VS Code Ports tab), or the server is not running (`ss -ltn | grep 8081` on the VM).
- **The server prints one line per request** in the terminal where it runs; reload the page and look there to see whether the request arrives at all.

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
    pixi run test            # bridge 20 + backend/HTTP 38 + engine plumbing 10 + checkpoint download 15 checks, about 30 s on the 2-CPU VM, writes docs/*_results.json
    pixi run test-ui         # 37 checks of the real static/app.js in jsdom against a live server + 5 start-up failure scenarios (no WebGL, shader error, server unreachable); installs jsdom once, needs network
    pixi run browser-install # once per machine: headless Chromium (needs root: apt)
    pixi run python tests/browser_check.py --url http://127.0.0.1:8081     # 13 checks in a REAL browser against a running server (screenshots in browser_out/, git-ignored)
    pixi run test --snap /other/SNAP

| Part | Status |
|---|---|
| tile -> SNAP input, point-to-voxel map, identity with SNAP's `DemoDatset.process_data` on the same tile and seed, colour guards, write-back, NMS | **tested** (synthetic LAZ through the real laz-loader 0.2.0 and SNAP's real transform code; `docs/bridge_results.json`) |
| HTTP layer (Host and Content-Type checks, body cap, path handling, jobs, 8 parallel requests), sessions, export in UTM | **tested** with the mock engine (`docs/backend_results.json`) |
| Segment Everything loop, NMS, text ranking (numpy port of the GUI code) | **tested** with the mock engine only |
| SnapEngine tensor plumbing, checkpoint guard, the 22 Aerial class names | **tested** with a stand-in model that returns the shapes the GUI code implies (`docs/engine_results.json`) |
| browser logic: events, shortcuts, picking, camera maths, API use, recolouring, export | **tested** in jsdom with stubbed canvases (`docs/ui_results.json`) |
| the real SNAP Aerial model, CLIP and the checkpoint on the T4 | **run** (2026-11-28): `tests/real_engine_check.py` 11/11 checks on the synthetic scene (`docs/real_engine_synthetic.json`) and on K158 tile 2212 (`docs/real_engine_k158.json`); the server was also driven over HTTP with the real engine (load, click, Segment Everything, text search, export, a malformed request gets a 400). See "First real run" |
| accuracy of the segmentations and of the text search on construction scenes | **NOT measured.** There are no labels; one real tile (a bridge) was inspected by eye |
| the page in a real browser (headless Chromium, software WebGL), against the live server with the real model | **run** (2026-11-28): `tests/browser_check.py` 13/13 (`docs/browser_results.json`): starts in 0.4 s, tile drawn, right-click preview, N/F, E (about 1 s), text search, orbit and zoom, no page errors. Not run: a GPU-accelerated browser, other browsers, a person using it for real work |
| real K158 data | **one tile** (2212, the one with the most points): raw colour maximum 65535, so the 16-bit scaling holds, 554,910 points -> 60,601 voxels. Other tiles, other dates and the 142 M-point files were not run |

Known limits: text search always returns a best mask even when nothing matches (read the similarity); mask labels come from a fixed list (STPLS3D + DALES names, 22 for Aerial, no excavator or
stockpile); SNAP was trained on urban airborne LiDAR, so small construction machinery at a 0.33 m grid is a domain-gap risk; picking scans all voxels on the CPU per click (meant for 50-70 m tiles,
about 100 k voxels); the weight licence is not stated in the SNAP repo (training data includes non-commercial sets, check before billing use).

## Why a separate environment

SNAP's model needs Python 3.10, torch 2.4.1 + CUDA 12.4, spconv, torch-cluster/scatter, CLIP and (off a T4) flash-attn; the repo's root environment is Python 3.13 with torch 2.14. They cannot be solved
together, and `pixi.lock` of the root should not change for an experiment. `snap/pixi.toml` therefore only holds what the tests and the mock engine need (numpy, scipy, laspy, lazrs, a CPU torch, nodejs).
The real model therefore has its own pixi environment `engine` in this folder (`pixi.toml`, feature `engine`): conda Python 3.10, numpy<2, scipy, laspy, lazrs; PyPI torch 2.4.1 (the wheel carries CUDA 12.1 and runs on the Colab driver), torchvision, spconv-cu120, torch-scatter (PyG wheel by direct URL: pixi's `find-links` hid PyPI), timm, addict, CLIP (git, built without isolation against conda `setuptools<81`), gdown, huggingface_hub. flash-attn is not installed (`--no-flash`).

## First real run (2026-11-28, Tesla T4, SNAP Aerial checkpoint, `--no-flash`)

- **Loading.** 0 of 1162 model keys missing, no shape mismatches. The checkpoint holds 30 more tensors than the released model code defines (`merge_text.*`, `confidence_head.*`, `iou_token_queries`, `bg_query_feat`); the released decoder never uses them, so the released code may not reproduce everything the checkpoint was trained with. The pickle references only `collections.OrderedDict` and torch storages (checked before loading).
- **Speed and memory.** Features for one tile 1-2 s, 24 click decodes 0.3 s, Segment Everything 2.6 s, peak GPU memory about 2.9 GB (60 k voxels).
- **Synthetic scene (clean boxes, only a coordinate-chain check).** A click on the truck-sized box gives a mask with IoU 0.91 against the box, so the chain tile -> SNAP input -> model -> voxel ids is consistent. Predicted IoUs stay at or below 0.51, so Segment Everything with the GUI's 0.5 bar returns no masks there; labels are meaningless on boxes ("Vegetation").
- **K158 tile 2212** (the tile with the most points; 60 x 60 m; a bridge crossing, terrain about 10 m below the deck). Segment Everything keeps 5 masks (predicted IoU 0.72-0.82): the deck as one 20,626-voxel mask labelled `Buildings`, and four small masks of 183-341 voxels (3-11 m tall columns that hang below the deck level, 2-8 m across; labelled `Poles`, `clutter`, `clutter`, `Buildings`) which look like piers but were not checked against the orthophoto or design. 64% of the voxels (the terrain below) are in no mask. All 24 automatic click prompts, which sit on deck edges, return the deck or most of it. Every click mask contains the clicked voxel.
- **Labels.** Names come from the fixed list of 22 STPLS3D and DALES classes; a bridge deck gets `Buildings`.
- **Text search.** Works mechanically but is a weak signal here: for "building", "bridge", "pier" and "road" the best mask scored 0.29, 0.11, 0.13 and 0.05; the query "segment pier" has cosine 0.84-0.89 with every class phrase, and mask tokens have cosine 0.41 at most with their best class phrase. Tokens do differ between prompts (24 of 24 distinct); similar spots on one deck give near-identical tokens (mean cosine 0.95). Nothing here shows that free-text queries such as "excavator" or "stockpile" work.
- **Figure of this tile:** saved with the session artifacts (derived from partner data: keep screenshots out of the repo, `AGENT.md` 5.4).

## Pins

SNAP commit `59fa79b3948e2a9aec4e69efccb1f0677bdb4295` (2026-05-09), the one the tests ran against; checkpoint `SNAP_Aerial.pth` SHA-256 `0c5870513430d5d3c5412911a4203fdebfc6cce7292c422c5f601b45fa44b79f`. laz-loader 0.2.0 (repo commit `8917bc2`). The port follows `iterative_gui_demo.py` of that commit
(SegmentationModel, segment_everything with its Aerial constants, find_best_mask_from_text, NMS); SNAP's licence (MIT, (c) 2025 neu-vi) applies to those ported parts.

## Security

Binds to 127.0.0.1 and rejects other Host headers; POST needs `application/json`; the browser can only pick tiles of the one configured file, never a path; exports are served by exact name from one
folder; request bodies are capped at 2 MB. There is no login: do not use `--allow-remote` on an open network, use a tunnel.
