# AGENT.md — Project Raven (K158 drone-survey quantities)

Context for AI agents and humans working in this repo. Facts are tagged **(README)** = from the dataset's own challenge README,
**(checked)** = verified on the Colab VM on 2026-11-27, **(unverified)** = plausible but not confirmed. Update it as you learn more.

## 1. The problem

Hackathon challenge **"Eyes in the Sky"** (partner: Johann Bunte, road and infrastructure construction). **(README)**
Site managers often judge progress and quantities "by gut feeling or slow manual evaluation". Goal: **turn drone flights over a road
site into numbers a site manager can bill.**

- **Site:** relocation of the county road **K158** (project 24-0698, VA Weser-Ems), a corridor of about 2.8 × 2.8 km (bounding box), flown at three dates. **(README)**
- **Task:** work out what was built and moved *between two flights*, and what can be billed.
- **Deliverables:** (1) quantities from the flight data (counts, lengths, volumes); (2) the change between two flights; (3) a quantity report for site management and billing. **(README)**
- **Jury looks at:** accuracy of counts/lengths/volumes, reliable comparison between flights, quantities ready for billing, value for site management. **(README)**
- **Suggested approach (README, not a decision):** detect and count elements such as drains and manholes in the orthophoto; compare point clouds between dates for volumes. Other approaches welcome.
- **Not provided:** unit prices. "Billing" here means a billing-ready *quantity report*. Reference quantities from Johann Bunte for validation are "coming" **(README)**.

## 2. The dataset

Source: Hugging Face dataset `ctrl-rwth/hackathon-2026` (path `challenges/eyes-in-the-sky/`). Local copy: `data/hackathon-2026/` (git-ignored).
All coordinates are **ETRS89 / UTM zone 32N, EPSG:25832, metres**. **(README, checked)**

| File | Date | What it is | On the VM |
|---|---|---|---|
| `pointclouds/K158_2025-01-22.laz` | 2025-01-22 | 142 M pts, ~26 pts/m², RGB, 1.2 GB | not downloaded |
| `pointclouds/K158_2026-01-15.laz` | 2026-01-15 | 143 M pts, ~27 pts/m², RGB, 1.1 GB | not downloaded |
| `pointclouds/K158_2026-11-05.laz` | 2026-11-05 | 108 M pts, ~15 pts/m², RGB, 1.0 GB, **larger area** | downloaded (965,143,013 B) |
| `orthophotos/K158_2026-11-05.tif` | 2026-11-05 | GeoTIFF, 2.5 cm/px, 110,984 × 113,547 px, 8.2 GB | downloaded, SHA-256 verified |
| `design/K158N-DGM-EP-V31.xml` | design (exported 2026-10-21) | LandXML 1.2 design surface `EP`, TIN + breaklines | downloaded |
| `design/K158N-DGM-OKD-V2.xml` | design (exported 2026-07-07) | LandXML 1.2 design surface `OKD`, TIN + breaklines | downloaded |
| `preview_2026-11-05.jpg` | 2026-11-05 | small preview of the orthophoto | downloaded |

Download only what you need (README):
```bash
hf download ctrl-rwth/hackathon-2026 --repo-type dataset --local-dir data/hackathon-2026 \
  --include "challenges/eyes-in-the-sky/pointclouds/K158_2026-*" --include "challenges/eyes-in-the-sky/design/*"
# repeat --include per pattern: with huggingface_hub 2.5.0 a second pattern after one --include is read as a filename and --include is ignored (checked)
```

### Orthophoto (checked)
- BigTIFF (header magic 43), RGBA uint8, tiled 256×256, LZW + predictor 2, **7 internal overview levels** (2…128) — read windows/overviews with rasterio or GDAL; never load it whole (12.6 gigapixels).
- Bounds: E 389,036.4–391,799.9, N 5,881,752.2–5,884,579.6. Pixel size 0.0249 m.
- **Only about 17% of the bounding box has data** (alpha > 0); the rest is transparent nodata around an elongated, curved corridor. Mask with the alpha band for any area statistic.
- It shows **only the latest state (2026-11-05)**. For change between dates use the point clouds **(README)**.

### Point clouds (checked on 2026-11-05 file only)
- LAS 1.4, point format 7 (XYZ, RGB 16-bit, GPS time, intensity, return info, classification); LAZ-compressed.
- 108,174,739 points. Header X 389,098–391,740, Y 5,881,754–5,884,564, **Z −12.9…74.9 m → contains outliers; filter before using min/max.**
- **The header bounding box does not contain every point** — its max sides sit below the data by 1.1 µm (X) and 24.1 µm (Y); PotreeConverter aborts on it. See §5.1. The other two `.laz` files are **(unverified)** but may have the same problem.
- CRS in the file is the horizontal EPSG:25832 only — **no vertical datum is declared**.
- The first 2 M points read were all classification 2 (ground); classification across the whole file is **not yet checked**.
- Memory: XYZ as float64 alone is ~2.6 GB for 108 M points; the VM has ~13 GB RAM. Stream in chunks (`laspy` chunked reads, PDAL) rather than loading everything.
- The 2026-11-05 cloud is less dense (~15 vs ~26–27 pts/m²) and covers a larger area than the other two. Comparisons must account for this (gridding resolution, common footprint).

### Design surfaces (checked)
LandXML 1.2, exported from RIB Civil CAD 27.2. Each file holds a main TIN surface plus a `…Linien…` companion surface.
- **Coordinate order inside `<P>` and `<PntList3D>` is `Northing Easting Elevation`** (LandXML convention) — *not* X Y Z. Swap before using with the point clouds.
- `EP`: 118,641 points, 39,547 faces, 1,438 breaklines; N 5,881,871.5–5,884,282.1, E 389,817.0–391,650.6, Z −3.21…11.84.
- `OKD`: 17,331 points, 5,777 faces, 126 breaklines; N 5,881,871.5–5,884,282.0, E 389,818.9–391,649.5, Z 1.05…12.11.
- The README does not define what `EP` and `OKD` mean; do not assume (which layer of the new road each surface represents is **unverified**).

## 3. Open questions / risks
1. Do the point clouds, orthophoto and design share the same vertical datum and horizontal registration? Not verified — check with stable features (existing road, buildings) before computing volumes.
2. Which surface (`EP` or `OKD`) is the right reference for which billing item?
3. Reference quantities are still to come; until then validate against the design surfaces and plausibility checks.
4. Point-cloud classification quality (ground vs. non-ground) and outlier filtering across the full files.

## 4. Working environment
- **Compute:** a Colab VM reached over SSH (`ssh:science-colab`): 2 CPUs, ~13 GB RAM, a Tesla T4 GPU on the runtime seen on 2026-11-27 (check `nvidia-smi`; the runtime type can change; using it from headless Chromium needs the recipe in §5.6). **Storage is not persistent** — it is wiped when the machine changes, so everything must be reproducible from scripts. Python environments are managed with **pixi** only (`pixi.toml` at the repo root; `uv` is no longer used); use `gh` for GitHub.
- **Repo:** `/root/project-raven` (GitHub `Amjad-MA5/project-raven`; `data/`, `.pixi/`, `__pycache__/` are git-ignored). The **pixi** environment (`pixi.toml` + `pixi.lock`; `pixi install` once, then `pixi run test`, `pixi run ll …` for laz-loader, `pixi run viz …` for viz, `pixi run hf …`) has Python 3.13, laspy 2.7.0 + lazrs-python 0.9.0, rasterio 1.5.2, pyproj 3.8.0, numpy 2.5.5, huggingface_hub 2.5.0, pytest, playwright-python 1.65.2, pillow, PDAL ≥ 2.10.2 with python-pdal; the separate `torch` environment (`pixi run -e torch …`: pytorch-gpu 2.14.1, CUDA 12.9, about 11 GB) is only for `laz_loader/torch_data.py`. pixi is in `/root/.pixi/bin` (non-interactive shells do not read `~/.bashrc`: `export PATH=/root/.pixi/bin:$PATH`). The earlier uv venvs (`.venv`, `/root/browser-venv`) were deleted on 2026-11-27. GDAL CLI tools are in `/usr/bin`.
- **Gotchas:** port **8080 is already taken** by Colab's own app — use another port (8081 is used for the orthophoto viewer). Remote commands are capped at 60 s per call; run long jobs detached and poll.
- **Scripts:**
  - **`viz/` (preferred, 2026-11-27):** `python -m viz.ingest ...` plus the generic viewer `viz/webapp/index.html`; see §5.5. It supersedes the three scripts below, which are kept, not deleted.
  - *(superseded by `viz.ingest serve`)* `scripts/serve_range.py` — static server with HTTP Range + CORS; usage `serve_range.py DIR PORT BIND`. **(checked)** returns 206 for slice, suffix and open-ended ranges, 200 for full files, 416 out of range. Needed for Potree data and GeoTIFF streaming; plain `python -m http.server` ignores Range (answers 200).
  - `scripts/setup_potree.sh` — fetches the prebuilt PotreeConverter 2.1.2, downloads the 2026-11-05 cloud, repairs its header box, converts it and generates the viewer page (`-p`) into `/root/potree/site`. **(checked)** end to end on 2026-11-27: 108,174,739 points, site 3.8 GB, about 7 min on 2 CPUs; the page, its 17 JS/CSS files and ranged reads of `octree.bin` all return 200/206 over HTTP. Name is hard-coded to the 2026-11-05 cloud. Step-by-step: `README.md`.
  - `scripts/repair_las_bbox.py` — writes a copy of a LAS/LAZ with a correct header bounding box (see §5.1). The source file is never modified.
  - `serve_orthophoto.sh` — rebuilds and serves a browser viewer for the orthophoto (OpenLayers + geotiff.js, pinned versions) on 127.0.0.1:8081. Currently lives in `/root/ortho_work/` on the VM and as a saved artifact; **not yet committed to the repo**.
- **Viewing:** the servers bind to localhost on the VM; forward the port to your browser (e.g. VS Code Ports tab). Ports in use: 8080 Colab (not ours), 8081 orthophoto viewer, 8090 Potree point-cloud viewer. Tutorial for the point cloud: `README.md`.
- **Voxel51 / FiftyOne:** not suited to the full 8 GB mosaic (one file = one sample; browsers can't render TIFF). Useful *after* cutting the orthophoto into ~1024 px JPEG/PNG tiles with geo-metadata, for reviewing detections of drains/manholes. Not installed or tested here.

## 5. Learnings from the point-cloud viewing session (2026-11-27)

Goal of that session: view the 2026-11-05 point cloud in a browser (Potree) from the Colab VM. Result: **(checked over HTTP)** the site
is built and served; **(unverified)** a human has not yet confirmed it renders correctly in a browser.

### 5.1 Data facts
- **(checked)** The header bounding box of `K158_2026-11-05.laz` does not contain every point: its max sides sit below the data by 1.1 µm (X) and 24.1 µm (Y), the min sides are looser by 1.2 µm and 24.1 µm, Z is exact (points are stored with scale 0.0001). `PotreeConverter` refuses such files ("encountered point outside bounding box"). `viz.ingest` (earlier `scripts/repair_las_bbox.py`) streams all points, computes the true extents, pads by half a scale unit and writes a **copy** (the downloaded file stays byte-identical). Point count after the pass matched the header: 108,174,739. *(Earlier notes said "all six bounds off by 26–74 µm": that was the distance to the padded box, not the header's error.)*
- **(checked)** Size when unpacked: LAS 1.4, point format 7, 36 B/point → 3,894,292,499 B (3.894 GB), 4.03× the 965 MB LAZ. Potree's `octree.bin` is exactly 37 B/point =
  4,002,465,343 B (uncompressed encoding; Brotli encoding not tried). Converter peak RAM ≈ 2.7 GB.
- **(checked)** `metadata.json` has an empty `projection`. The converter has a `--projection` option; its use is **(unverified)**.

- **(checked 2026-11-27)** Octree vs the original `.laz`, compared as an order-independent checksum over every field of every point
  (`/root/potree/verify_octree.py` and `verify_followup.py`, about 3 min each on 2 CPUs). All 108,174,739 points are present exactly once, and
  intensity, return number, number of returns, classification, user data, scan angle, point source ID, GPS time (bit-exact doubles) and RGB are identical. Three caveats:
  1. **Positions are shifted by a uniform −0.05 mm on X, Y and Z.** `repair_las_bbox.py` pads the box by *half* a scale step, which puts the octree's integer grid half a step
     off the source's, and the converter floors. Distances, areas and volumes are unaffected; absolute coordinates move by 0.05 mm. **Fixed in `viz.ingest` (§5.5):** half-step padding plus a half-step correction of `offset` in `metadata.json` makes positions bit-exact (verified on all 108,174,739 points). Padding by a *whole* step is not the fix: it puts the minimum back on the grid and the converter then rounds about half the points one step (0.1 mm) down (measured).
  2. The octree's "classification flags" byte holds only the four class flags (synthetic, key point, withheld, overlap). Scanner channel, scan direction flag and edge of flight line are
     **not stored**. In this `.laz` they are constant (0, 1 and 0 for every point), so nothing is lost here; it could matter for other files.
  3. The CRS is not carried over (`projection` is empty).
  Use the `.laz`, not `octree.bin`, as the source of truth for analysis; the octree is a viewing copy.

### 5.2 Tooling facts
- **(checked)** **PotreeConverter 2.1.5 does not build on this VM** (Ubuntu 24.04): it needs `<print>` (C++23, g++ ≥ 14; g++-14 14.2 installs from apt), and then still fails in
  `indexer.cpp` on `__debugbreak` (MSVC-only) and on `nlohmann::json` → `std::string` ambiguous assignments. Releases 2.1.3–2.1.5 ship Windows binaries only.
  **Use the prebuilt 2.1.2 Linux zip**: `chmod +x` it (unzip drops the exec bit) and put its folder on `LD_LIBRARY_PATH` (bundled `liblaszip.so`).
  `-p NAME` generates a ready viewer page plus libs, so no separate Potree download is needed.
- **(checked)** Potree 2.0 data is read by HTTP Range requests; Python's `http.server` ignores them. Use `scripts/serve_range.py`.
- **(checked)** `hf download` on huggingface_hub 2.5.0: repeat `--include` per pattern (see §2). The dataset README's multi-pattern example does not work as written.
- **(checked)** FiftyOne 1.22.1 contains **no LAS/LAZ/COPC reader** (searched its Python source and web-app bundle). Point clouds must be `.pcd` (`.ply` only as mesh).
  Third-party listings claiming `.las/.laz` support are wrong for the viewer. If used: crop + downsample, **subtract an origin** (float32 at northing ≈ 5.88 M resolves only ≈ 0.5 m)
  and keep the offset. How it copes with a multi-million-point single cloud is **(unverified)**.
- Viewers considered: Potree (chosen; self-hosted, streams), CloudCompare (desktop; M3C2 for change between dates), QGIS 3D (layers line up in EPSG:25832), hosted COPC viewers
  (avoid — the data terms forbid passing raw files outside the team).

### 5.3 Workflow pitfalls (agent and human)
- Over SSH, `pgrep -f PATTERN` / `pkill -f PATTERN` can match **their own command line**: they report a job as RUNNING when it is not, or kill their own shell.
  Use a bracket pattern (`pgrep -f "[s]erve_range.py"`), a pidfile, or — best — explicit `DONE` / `FAILED` markers in a log (`setup_potree.sh` writes both).
- Confirm a server by **HTTP behaviour** (200 page, 206 on a ranged read), not by process presence.
- Never repair or edit downloaded originals; repair a copy.
- Long jobs: start detached (`nohup … &`), poll the log; the notes in §4 say remote calls are capped at about 60 s.
- The wipe-on-switch VM means files only survive if committed **and pushed**. `scripts/`, `.gitignore`, `README.md` and `AGENT.md` went into commit `81305d3` on branch `vaish/data`; `viz/`, `tests/` and the later edits to `README.md` / `AGENT.md` were **not yet committed** when this was written.
- `pgrep -f` / `pkill -f` self-match again: even a bracket pattern like `[b]rowser_check.py` matches when the same text appears elsewhere in the same command line (a `pkill` killed its own shell this way a second time). List processes with `ps` and filter in Python, or use pid files.
- Browsers normalise `..` out of a URL before sending it, so path-traversal tests need raw requests (`http.client`), not a browser.
- Tool output is capped at about 64 KB: pull binary files in chunks (`dd ... | base64`), not in one go.
- Float noise: offsets near a northing of 5.9 million resolve only about 1 nm (≈1e-5 steps). A check that an offset is a whole number of steps needs a tolerance around 1e-3 steps; a first version used 1e-6 and failed only on the real file (round-number test offsets hid it), so the tests now include real-sized offsets.

### 5.4 Open items
1. A person has not used the viewer yet: mouse navigation, the measurement tools, the **zoom** button and speed on a real GPU are untested (only scripted checks in headless Chromium so far).
2. `viz.ingest add` the 2025-01-22 and 2026-01-15 `.laz` files (their headers are unverified), then compare dates with `/?pc=<id>&pc=<id>`.
3. `--encoding BROTLI` would shrink the 4.0 GB octree; untried (`verify` skips such datasets).
4. Commit `viz/`, `tests/` and the doc changes (not `data/`, not the store). Screenshots of the real pointcloud are derived from partner data: keep them out of the repo.
5. Delete the superseded `scripts/` when nobody needs them.

### 5.5 `viz/` ingestion tool and generic viewer (built 2026-11-27)
- **What.** `python -m viz.ingest {add,list,remove,status,verify,serve,info}` converts a `.laz` into a Potree 2.0 octree once and registers it in `catalog.json`
  (store `$VIZ_STORE`, default `/root/potree-store`, outside git). `viz/webapp/index.html` is the only page: it reads the catalog on every load, so a new dataset needs no HTML change.
  Contracts: `viz/README.md`. Tutorial: `README.md`. Tests: `tests/` (`pixi run test-viz`, 39 tests).
- **Design decisions (checked).**
  1. The header is *always* normalised (temporary copy, box = true extent ± ½ step) and `offset` in `metadata.json` is then corrected by ½ step. Measured on a synthetic file with a perfectly valid header:
     without normalisation the converter rounded 99,814 of 200,000 X values (99,609 of Y, 37,587 of Z) one step (0.1 mm) lower; with ½-step padding the rounding is deterministic and the offset correction gives
     `octree integer = source integer − minimum integer` exactly.
  2. Converter pinned to PotreeConverter 2.1.2 (official prebuilt, SHA-256 checked). The viewer is the Potree **1.8.0** bundled with it.
  3. Server: only `catalog.json` and `datasets/<id>/{metadata.json,hierarchy.bin,octree.bin}` are served (not `source.json`, which holds the source's absolute path); loopback only; Host-header check; no CORS unless `--cors`.
  4. Potree has no remove call: the checkbox flips `visible` (its update loops skip invisible pointclouds) and loads on first tick.
- **Results (checked, 2026-11-27).** 39 tests pass in about 22 s. Real run on `K158_2026-11-05.laz` (2 CPUs): ingest 374 s (scan 87 s, convert 276 s, peak 2.3 GB RAM), octree 4.00 GB;
  `verify` 178 s: **all 108,174,739 points present once, 15 of 15 fields identical, positions bit-exact** (octree integer = source integer − (3700, 3299, 1400)).
  Browser: headless Chromium 159 with SwiftShader (software WebGL 2), 20 of 20 checks (open by `?pc` and `?url`, unknown-id and bad-URL messages, several datasets, live catalog reload, colour attributes, pixels drawn).
- **Bugs the real run and the tests found.** (a) `verify` first reported **fail** on the real file: its grid-alignment tolerance was below float64 resolution at a northing of 5.9 million (see §5.3); fixed with a regression test.
  (b) default ids kept underscores; (c) `octree_bytes` counted the whole directory; (d) Ctrl-C was turned into an error. All fixed.
- **CRS.** The file's CRS reads "ETRS89 / UTM zone 32N", but pyproj cannot match its WKT to EPSG:25832 (`to_epsg()` is `None` even at confidence 20), so the catalog stores the name. The challenge README states EPSG:25832.
- **Environment notes.** `playwright-python` is in the pixi environment; its Chromium (revision 1255) is cached in `~/.cache/ms-playwright` and fetched with `pixi run browsers`; launch args `--use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader`.
  Ports seen: 8080 Colab, 8081 orthophoto viewer, 8090 default for `serve` (the hand-made site also used it), 8091/8092 used by the checks.

### 5.6 `laz-loader/` — load small batches from a giant `.laz` for PyTorch, PDAL and the viewer; split a `.laz` into top-first pieces (built 2026-11-27/28)

- **Library (built 2026-11-28, v0.2.0; migrated from `direct-laz`).** `LazSource(path)` loads only a small batch of a giant `.laz`: windows (half-open on the stored integers), tiles, random crops (a pure function of seed and index), consecutive blocks and bands, with a point budget; the source is only read, never converted. Random access comes from a **chunk-index sidecar** (`laz-loader/.cache/index/*.lli.npz`: per 50,000-point chunk the first point, count, X/Y/Z box in integers and a 16×16 occupancy bitmap; K158: 47–55 s once, 0.2 MB; tied to the file by size and the hash of its first and last 4 MiB). `Batch` is lossless (structured LAS records + header template; `checksum()` over every field). **PDAL:** independent oracle in the tests, second reader (`backend="pdal"`), in-memory filter presets that keep the original records (`outlier`, `voxel`, `sample`, `ground`, `hag`, `normals`; arguments validated), `CopcSource` (levels of detail) and an opt-in, RAM-guarded COPC writer (never automatic: the user wants everything kept in `.laz`). **PyTorch** (`laz_loader/torch_data.py`, only in `pixi run -e torch`; the core never imports torch): `batch_to_torch` gives a Pointcept-style dict (`coord` float32 relative to `origin`, `feat`, `grid_coord`, `label`, `offset`, float64 `origin`/`scale`), `LazTileDataset` and `LazRandomCropDataset` (map-style), `collate_batches`, `padded_collate`, `apply_predictions` (model output back into a `.laz`). **Viewer:** `ll serve --source big.laz` builds each batch in memory per request (`/api/batch`, `/api/overview.json`, `/api/source.json`); the launcher has a density map, deep links, random and tile buttons, and "save as .laz" as the only way a file appears. OpenLiDARViewer itself stays unmodified: "modify the viewer" was done in our server and launcher layer (ask if a fork is wanted). Commands: `pixi run ll info|index|batch|copc|serve …`. Docs: `laz-loader/README.md`; reports and raw numbers in `laz-loader/docs/`.
- **Pieces tool (built 2026-11-27).** A generic tool (nothing in it names a dataset), independent of `viz/`: `plan` (density pass, band edges on the stored integer coordinates, exact counts) → `crop` (one streaming laspy pass, `.part` files renamed only on success, resumable) → `verify` (10 checks per piece plus an order-independent checksum of every field of every point against the source) → `serve` (loopback-only server + launcher page). `pixi run ll plan|crop|verify|run|serve|viewer|list|status` (= `python -m laz_loader …`, works from any directory); `run --detach` makes plan→crop→verify one background job with a log that ends in DONE or FAILED. Tutorial and contracts: `laz-loader/README.md`.
- **Viewer injection (facts, checked in a browser).** OpenLiDARViewer v0.7.1 has no URL that opens a local `.laz`. Its documented embed bridge accepts `{type:"load-file", buffer, name}` from a same-origin parent, but **only when the viewer URL has `?embed=1`** (with `?embed=0` it never sends `ready`). Embed mode hides the top bar and tool dock. Cap 256 MiB per message. The viewer is built unmodified from the pinned tag (commit `1efd64f`, lockfile hash checked, Node 22.23.5 tarball hash checked; AGPL-3.0) into `laz-loader/.cache/` (git-ignored).
- **Real run on `K158_2026-11-05.laz`** (108,174,739 points). Plan 66 s → **37 pieces** of 1.33–3.0 M points (12.3–28.2 MB), top piece p01 = Y 5884564…5884250, none over the 3 M budget; re-planning gives the same plan hash. Crop p01 75 s; p02–p37 138 s in one pass (RSS 0.4–0.8 GB); pieces total 962,548,860 B (0.997 of the source). `verify` **PASS** in 209 s: 370 checks (37×10), 108,174,739 points in the pieces = in the source, every field unchanged. Independent checks: PDAL 2.10 reads p01 (same count, CRS, Y range); in the overlap with the earlier PDAL strip of `~/crop_work` both hold 2,994,012 points with identical min/max/mean of X, Y, Z, R, G, B. p01 opens in the viewer in about 12 s on the T4 (60 frame-loop ticks per second idle, about 120 orbiting, no page errors). In p01 Intensity and GpsTime are 0 for every point in the overlap region (PDAL statistics); a few stray points far from the corridor stretch the scene bounds (X 389098…390218 while 99.998 % of p01 lies in a 266 m wide window), so the viewer first shows the corridor small.
- **Tests, pieces tool (2026-11-27).** 397 pytest tests (about 25 s, synthetic files only); 13 deliberate code breaks (band edge side, inclusive bound, `--force` ignored, checksum always true, band check off, `unverified` as pass, budget off by one, `..` allowed, containment off, Host check off, any `.laz` served, CORS added, public bind) are all caught — two survived at first and got tests; headless-Chromium check 17/17 on the T4 and 16/16 in software WebGL (`tests/browser_check.py`, synthetic data, includes a control that an empty viewer scores far below a loaded piece).
- **Real-data results (K158, 2026-11-28).** The 100 m window holds 1,167,278 points (1,167,400 with the upper edges included, which is PDAL's `filters.crop` count); 1.0 s through the index against 110 s for PDAL reading the whole file. A 100 m tiling of the whole file (194 tiles, 114.6 s, 434 MB RSS) has the **same checksum as an independent sequential read** (85.9 s): 108,174,739 points, every field. Eight windows (corners, a 1 m strip, an empty one, around the highest point) have exactly the counts PDAL gets reading the whole file. COPC of the whole file is refused by the RAM guard (9.7 GB needed); COPC of piece p01 takes 8–10 s and gives record-identical windows. Torch on the T4: 1.6–1.8 random 60 m crops per second (decode-bound), 20.8 ms per step for a toy PointNet (accuracy 0.950 against a 0.938 majority baseline: a wiring check only). Viewer on the T4: a 100 m crop (1.0 M of 1.34 M points) is built in 2.8 s and open after 7.9 s, no console errors; PDAL `outlier,voxel:0.1` on 1.3 M points costs 15 s on the server. The highest point of the file (74.87 m at 389996.27, 5883988.35) has only 32 points within 30 m (median z 36 m): sparse elevated returns that `outlier` does not remove.
- **Tests (2026-11-28).** `pixi run test`: 614 laz-loader tests (+1 skipped, the torch module) and 39 viz tests, about 2.5 minutes; `pixi run -e torch test-ll`: 634 pass; headless-Chromium check 44/44 on the T4 (WebGL renderer "NVIDIA Tesla T4" through Vulkan; map, deep links, click, random crops, tiles, an empty tile skipped, refused requests keep the view, no writes). Mutation sweep of the new code: 19 deliberate breaks, 16 caught at once, 3 survived (decode-limit boundary `>=`, the server's own preset-name list, `points_in_window` of random crops) and got tests that now fail them; every file was restored and hash-checked (`laz-loader/docs/mutation_sweep_2026-11-28.txt`).
- **Bugs found 2026-11-28 (all fixed).** (a) **Fork deadlock:** a process forked (torch DataLoader workers, `multiprocessing` on Linux) after the parent decoded several chunks hangs forever in its first multi-chunk read, because lazrs's parallel decoder runs on a rayon thread pool that does not exist after `fork`; forked children now use the single-threaded `LazBackend.Lazrs` (`lasio.open_laz`), with a regression test that fails after 93 s without the fix. (b) `LazSource` could not be pickled (a lambda), which breaks `spawn` and the `forkserver` default of Python 3.14. (c) `CopcSource.window` raised IndexError on a window with no points (PDAL returns no array). (d) PDAL preset arguments were not validated (`voxel:abc` raised ValueError; `voxel:-1` and `nan` reached PDAL). (e) The first density map put each block at one point; it now spreads each block over its occupancy bitmap. (f) The launcher's probes of `/api/source.json` and the manifest logged 404 console errors on servers without them (now 200). (g) "tile ▶" skipped tile 0, and the index lists 219 candidate 100 m tiles of K158 of which 194 hold points, so the launcher steps over an empty tile.
- **Bugs the real run and the tests found (pieces tool, 2026-11-27).** (a) the launcher used `?embed=0`, so the viewer never announced itself; (b) `plan` on a missing file printed a traceback; (c) `verify` said `pass` when the planned source was missing, now `unverified` (exit code non-zero); (d) `run --detach` started the crop in the background and verified at once — it now runs the whole pipeline as one job; (e) my first "points are drawn" browser metric (pixels differing from the background) scored an empty viewer higher than a loaded piece — replaced by distinct colours in the centre plus a control.
- **GPU (T4) and headless Chromium.** The VM can have a Tesla T4 (verify with `nvidia-smi`; §4 used to say "no GPU", which was wrong for this runtime). The Colab driver ships compute libraries only, so Chromium silently fell back to SwiftShader (software WebGL; screenshots time out, the browser check took 193 s). Without touching system packages: `apt-get download libnvidia-gl-580=<driver version>-0ubuntu1 libnvidia-gpucomp-580=… libnvidia-common-580=…` (exact version of `/proc/driver/nvidia/version`; the NVIDIA apt source is already configured) and `dpkg -x` into a private folder, then start Chromium with `LD_LIBRARY_PATH`, `__EGL_VENDOR_LIBRARY_FILENAMES` and `VK_ICD_FILENAMES` pointing there and `--use-gl=angle --use-angle=vulkan --enable-features=Vulkan,DefaultANGLEVulkan,VulkanFromANGLE --disable-vulkan-surface --ignore-gpu-blocklist --no-sandbox`. The WebGL renderer string then names the Tesla T4 and the check takes 31 s. The recipe is in the compute notes of `ssh:science-colab`; the folder is wiped with the machine.
- **Pitfalls met (agent).** A remote command call is capped at 60 s: start anything longer as `( setsid nohup … > log 2>&1 < /dev/null & )` and poll. `pkill -f` / `pgrep -f` match their own command line: filter `ps -eo pid,args` output by pid. PDAL from the pixi environment needs `PROJ_DATA`/`PROJ_LIB` set to its own `share/proj` when started from another process. A test that starts a server must monkeypatch the server class where a regression would otherwise serve forever. Never fork after lazrs's parallel decoder ran unless the child reads through `lasio.open_laz`. In the `repl` kernel a literal `{{artifact:ID}}` inside code is rewritten to a file path before it runs: write `{{artifact:ID}}` or match the line by its prefix.
- **Open items.** Pieces p01–p37 of the 2026-11-05 `.laz` exist on the VM only (`laz-loader/out/`, git-ignored; wiped with the machine; rebuild with `run --pieces all --detach`, about 7 minutes). The 2025-01-22 and 2026-01-15 `.laz` are not yet split. A person has not used the launcher yet (mouse navigation, measuring, many pieces in a row). Speed of the `viz/` Potree viewer on the T4 is still untested. Commit 7e13319 ("create laz-loader") holds the pieces tool, the index, the batches and most of the PDAL layer; the torch layer, the on-demand viewer, `examples/`, `docs/`, the README rewrite and later fixes are uncommitted (the user commits). The K158 index sidecar and pieces live on the VM only. Not done: the 2025-01-22 and 2026-01-15 `.laz` are neither split nor indexed; nobody has used the on-demand launcher by hand; torch throughput with more than 2 CPUs; a fork of the viewer, if wanted.

### 5.7 `snap/` — SNAP interactive segmentation in the browser, fed by laz-loader tiles (built 2026-11-28)

- **What.** A web port of the GUI of SNAP (neu-3dvi/SNAP, MIT; commit `59fa79b`, Aerial checkpoint = Google Drive id `1VnRuXuLfxs-CTG5_bAbJ5MO7Kd-MSCAK`): right-click prompts with a live mask, Segment Everything (Aerial: 20 m prompt grid, 3 rounds, NMS 0.02), text search over the cached masks, export of one instance id per original point plus a CSV with UTM boxes. Tiles come from `LazSource`; masks are written back to every original point. It does not change `laz-loader/`, `viz/` or the root `pixi.toml`. Docs: `snap/README.md`.
- **Where it runs.** Its own pixi workspace `snap/pixi.toml` (CPU: numpy, scipy, laspy, lazrs, CPU torch, nodejs; about 1.9 GB in `snap/.pixi/`, git-ignored, wiped with the machine) holds the tests and the mock engine. The real model needs SNAP's own stack (Python 3.10, torch 2.4.1 + CUDA 12.4, spconv, CLIP; `--no-flash` on the T4): not built here. Clone SNAP to `/root/SNAP` (`git clone --depth 1 https://github.com/neu-3dvi/SNAP.git /root/SNAP`).
- **Checked (2026-11-28, on the VM, laz-loader 0.2.0, synthetic LAZ).** `pixi run test`: 20 + 29 + 10 checks pass, `pixi run test-ui`: 35 checks pass (results in `snap/docs/`). Includes identity with SNAP's `DemoDatset.process_data` on the same tile and seed, and a check that every point is mapped to the voxel of its own grid cell (a corrupted map is caught down to one point).
- **NOT checked.** The real SNAP model, CLIP and the checkpoint (never run); WebGL rendering in a browser; real K158 data (colour scale of the 16-bit RGB, speed). Text search always returns a best mask even when nothing matches; labels come from a fixed list of 22 STPLS3D/DALES names. Weight licence is not stated in the SNAP repo.
- **Pitfalls met.** A test that re-indexed a 380 k-row array inside a 66 000-iteration loop ran for minutes on the 2-CPU VM and went unnoticed on a faster machine: time new tests on the VM. Output of `pixi run` redirected to a file is block-buffered: use `PYTHONUNBUFFERED=1`. The scratch root `/root/.claude-science-scratch` does not exist on a fresh machine (`mkdir -p` before `c.upload`). SNAP's GUI loads weights with `strict=False` and drops the report; `snap/` refuses a checkpoint with more than 5 % missing keys.
- **Open items.** Bring up the real engine on the T4 and load one real K158 tile; measure the text search on the real classes; the folder is **not committed** (the user commits); `snap/.pixi` and `/root/SNAP` live on the VM only.
