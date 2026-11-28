# laz-loader — load small batches from a giant `.laz`

A library and command line that work on **any** `.laz` / `.las` (LAS 1.2–1.4, any point format, compressed or not; nothing in the code names a dataset):

1. **Take a giant file, load only a small batch**: a window, a grid tile, a random crop, the next blocks, a horizontal band. Only the 50,000-point chunks the batch touches are decoded; the source is only ever read, never converted.
2. **Hand the batch to a model**: a `Batch` becomes PyTorch tensors in the layout point-based models use (Pointcept style), with datasets and collate functions for a `DataLoader`, and model output goes back into a `.laz`.
3. **Look at the batch in the viewer without saving a file**: the local server builds the batch in memory for each request and hands it to OpenLiDARViewer.
4. **Use PDAL where it is good**: as an independent oracle in the tests, as a second reader, for in-memory filters on a batch (outliers, thinning, ground, normals), and for COPC (level-of-detail reads; writing is opt-in).

The same package also splits a `.laz` into top-first pieces (`plan`, `crop`, `verify`; second half of this file).

```python
from laz_loader import LazSource

src = LazSource("/path/to/scene.laz")                    # needs the chunk index once: `pixi run ll index /path/to/scene.laz` (or src.build_index())
b = src.window((390927.5, 5882619.5, 391027.5, 5882719.5))     # metres in the file's CRS, half-open: x0 <= x < x1, y0 <= y < y1
print(len(b), b.bounds())                                 # 1,167,278 points of K158, in about 1 s

for tile in src.tiles(100.0, max_points=200_000, pdal="outlier"):     # a grid of 100 m tiles, top row first, each thinned to a budget
    ...
crop = src.random_batch(7, size=60.0, seed=1, max_points=16_384)      # random crop number 7: a pure function of (seed, 7)

tensors = crop.to_torch(features=("rgb",), origin="xy")   # dict of tensors for a model (needs `pixi run -e torch`)
crop.save("crop.laz")                                     # the only way a batch becomes a file: you ask for it
```

## Install and run

Everything runs in the repository's **pixi** environment (`../pixi.toml`, `../pixi.lock`; pixi is the only supported way, because some dependencies exist only on conda-forge):

```bash
pixi install                      # once: laspy, lazrs, numpy, pyproj, PDAL (+ python-pdal), pytest, playwright
pixi install -e torch             # once, only if you want PyTorch: pytorch-gpu (CUDA 12.9 build), about 11 GB
pixi run ll --help                # = python -m laz_loader ... ; works from any directory of the repository
pixi run -e torch python laz-loader/examples/torch_pointnet.py --laz /path/to/scene.laz --out results.json
```

The core never imports PyTorch; `laz_loader.torch_data` does, and refuses with a clear message outside the torch environment.

## The chunk index (what makes a small batch fast)

A LAZ file is a series of independently decodable chunks (50,000 points each, or variable-size chunks in COPC). `pixi run ll index scene.laz` reads the file once and stores, per chunk, its first point, point count, X/Y/Z box in stored integers, and a **16 × 16 occupancy bitmap** (which cells of the chunk's box hold a point). It is a small sidecar (`laz-loader/.cache/index/<name>.<fingerprint>.lli.npz`, or `$LAZ_LOADER_CACHE`): 47–55 s and about 0.2 MB for the 108 M-point K158 file. Nothing is written next to the source.

* A window looks up the chunks whose box and bitmap touch it, seeks to each (about 30 ms) and decodes only those; on K158 the bitmap cuts the points decoded for random crops by 14–38 % (the smaller the crop, the more), and bitmap plus block cache cut them about 6× for 25 m tiles walked in order.
* The index is tied to the file by size and the hash of its first and last 4 MiB; a changed file makes a stale index refuse to load (`ChunkIndexError`) instead of returning wrong points. `ll index --force` rebuilds it.
* Without an index a window still works by scanning the whole file (and says so in the log).

## Batches

All coordinates are metres in the file's CRS. Windows are **half-open on the stored integers** (`x0 <= x < x1`), so neighbouring windows never share a point and a full set of tiles is an exact partition of the file.

| Call | Gives |
|---|---|
| `src.window(bounds, z=None, max_decode=None)` | the points in a box; `max_decode` refuses (`WindowTooLarge`) from the index alone, before decoding, a window whose chunks hold more points |
| `src.tiles(size, stride=None, bounds=None, min_points=1, max_points=None, subsample="random", voxel=None, seed=0, pdal=None)` | a grid of tiles, top row first, west to east; with a stride they overlap; decoded chunks are kept in a small LRU cache because neighbours share chunks |
| `src.random_batch(i, size=100, seed=0, bounds=None, max_points=None, pdal=None)` / `src.random(n)` | a square around a real point; chunk drawn in proportion to its points; **a pure function of (seed, i)**, so any order and any number of workers give the same crops |
| `src.sequential(blocks=1)` | consecutive chunks in storage order |
| `src.bands(height=…)` | horizontal bands from the top |

A **point budget** (`max_points`, `subsample="random"` or `"voxel"` with `voxel=`) is applied after any PDAL filter. `batch.info` records where the batch came from (`window_int`, `blocks_read`, `points_decoded`, `points_in_window` before filters and budget, `tile`, `index`, `pdal` …).

A **`Batch`** is lossless: the structured array of LAS point records plus a header template, so scale, offset, CRS and every field (classification, colour, GPS time, extra dimensions, …) survive. Useful members: `xyz()` (float64 absolute), `xyz_local()` (float32 relative to a centre, because float32 holds only about 0.5 m at northing 5.9 million), `field("classification")`, `take`, `Batch.concat`, `checksum()` (order-independent over every field), `sample`, `voxel_downsample`, `limit`, `pdal(...)`, `with_dimension(name, values)`, `to_torch(...)`, `to_laz_bytes()`, `to_las_bytes()`, `to_laspy()`, `save(path)`.

Command line (`pixi run ll …`):

```bash
ll info scene.laz [--pdal] [--pdal-stats]        # header facts, index state; PDAL's view of the header / per-dimension statistics (full pass)
ll index scene.laz [--force] [--no-sha]           # build the chunk index
ll batch scene.laz --window x0,y0,x1,y1 [--max-points N] [--pdal outlier] [--out batch.laz]
ll batch scene.laz --tiles 100 [--stride 50] [--limit 10] | --random 5 --size 60 --seed 1 | --sequential --blocks 2 | --height 300
```

`ll batch` prints one line per batch and writes a file only when you pass `--out` (single batch).

## PDAL

| Role | Where | Notes |
|---|---|---|
| Independent oracle | tests | PDAL's own reader and `filters.crop` must give the same points as ours on 10 synthetic variants and on the real K158 file |
| Second reader | `LazSource(path, backend="pdal")` | same windows through `readers.las` (`start`/`count` seeks to a chunk); 2.4–3.6× slower than laspy through the index on K158, identical records |
| In-memory filters | `batch.pdal("outlier")`, `pdal=` on `tiles` / `random_batch`, `ll batch --pdal`, `pdal=` in the viewer URL | presets `outlier[:k[:mult]]`, `voxel:<m>`, `sample:<m>`, `ground[:cell]`, `hag[:cell]`, `normals[:knn]`, or PDAL stage dicts in code. The surviving points keep their **original LAS records**; a stage that moves or creates points is refused; new dimensions become float32 extra-bytes dimensions; `ground` copies back `classification`. Preset arguments are validated. |
| COPC reader | `CopcSource(path).window(bounds, resolution=)` | octree levels of detail: on a 200 m window of K158 piece p01, resolution 1 m keeps 3.6 % of the points |
| COPC writer | `ll copc scene.laz --out scene.copc.laz` | **opt-in, never automatic.** PDAL holds every point in memory (about 83 bytes each), so the command refuses when the estimate does not fit (the full K158 file needs about 9.7 GB; build it from a piece or window). Keeps scale, offset and CRS (`forward="all"`). |

## PyTorch (`laz_loader.torch_data`, torch environment only)

`batch_to_torch(batch, features=("rgb",), origin="extent"|"xy"|"min"|(x, y, z), voxel_size=None, labels=None, label_map=None)` returns a dict:

| key | content |
|---|---|
| `coord` (N, 3) float32 | metres relative to `origin` (never absolute) |
| `feat` (N, F) float32 | `rgb`, `intensity` (scaled to 0..1), `xyz`, `z`, `ones`, `gps_time`, or any dimension by name (PDAL's extra dimensions too); `feat_names` lists the columns |
| `grid_coord` (N, 3) int32 | voxel index for `voxel_size` |
| `label` (N,) int64 | a LAS dimension through `label_map {source: training id}`, others `ignore_index` |
| `offset` (1,) int64 | cumulative point counts: `[N]` for one sample, `[N1, N1+N2, …]` after `collate_batches` |
| `origin`, `scale` float64 | absolute position of `coord` (0, 0, 0) and the LAS scale; `tensor_to_world(coord, origin)` gives absolute float64 coordinates back (60 m crop of K158: error 9e-7 m) |

* `LazTileDataset(src, size, ...)` and `LazRandomCropDataset(src, length, size=…, seed=…, pdal=…, labels=…)`: map-style datasets that read straight from the big file; `set_epoch(e)` gives fresh crops; any `DataLoader` order or worker count yields the same crops. Use `collate_fn=collate_batches` (Pointcept style, drops `None` for sparse tiles), `padded_collate(n)` for PointNet-style (B, P, …) tensors with a mask, `uncollate` to split back, `iter_torch(src.tiles(100.0))` to run a model over a whole file.
* `apply_predictions(batch, preds, dimension="classification", inverse_map=None)` puts model output back into a copy of the batch (refuses values that do not fit the dimension); then `save()` it or look at it in the viewer.
* Forked DataLoader workers are safe: `lasio.open_laz` makes processes forked after import use the single-threaded `lazrs` decoder (lazrs's thread pool does not survive `fork`; without this a worker hangs in its first multi-chunk read). `LazSource` also pickles, so `spawn` and `forkserver` work.
* `examples/torch_pointnet.py` measures the data path and trains a toy PointNet on PDAL ground labels (a wiring check, not a model). On K158 with the 2-CPU VM and a Tesla T4: 1.6–1.8 random 60 m crops per second (decode-bound: each crop decodes about half a million points to keep 16,384), 20.8 ms per training step at batch 8 × 8,192 points.

## Viewing batches without saving files

```bash
pixi run ll viewer setup                                   # once, needs network: pinned Node + OpenLiDARViewer build (about 1.5 min)
pixi run ll index /path/to/scene.laz                       # once
pixi run ll serve --source /path/to/scene.laz [--out run] [--port 8095] [--max-points 3000000]
# prints a link to a 100 m square in the densest part; on a remote machine forward the port: ssh -L 8095:127.0.0.1:8095 <machine>
```

The launcher shows a density map of the source (from the index); click it to load a batch, or use `size`, `max points`, a PDAL preset, `random crop`, and the tile buttons (they step over a tile the index listed but that holds no points). The address bar follows the batch, so a **deep link** reproduces it: `/?center=x,y&size=100`, `/?window=x0,y0,x1,y1`, `/?tile=3&size=100`, `/?random=2&seed=0&size=100`, with `max_points=` and `pdal=outlier,voxel:0.1`. "save this batch as .laz" builds the same batch again as a download; it is the only way a file appears. With `--out run` as well, a second tab lists the pieces of a run.

Open a source tile and select **Explore roads** for an aerial view. Segment-lidar uses the SAM 3 `road` prompt to highlight roads in teal. The dimmer previews show neighboring tiles. Select a road arrow at the tile edge to move to the connected tile, or choose **Back to 3D** to inspect the current tile as a point cloud. **Next tile along road** still picks a continuation automatically.

Road navigation requires an RGB source and a Hugging Face token approved for `facebook/sam3`. Start the server with `pixi run -e sam3 ll serve --source <file.laz>`. The first road view can take longer while SAM 3 loads. Road previews are cached in memory.

`GET /api/batch?…` (the same arguments: exactly one of `window`, `center`, `tile`, `random`; options `size`, `stride`, `seed`, `max_points`, `voxel`, `pdal`, `format=laz|las`, `download=1`) returns the batch as `.laz`/`.las` bytes with `X-LL-*` headers (points sent, points in the window, seconds, window, tile count …); `/api/source.json` and `/api/overview.json` describe the source. The same request through the library gives the same points (tested point for point). Guards: only the listed parameters, finite numbers in range, one batch at a time (429), a window is refused (413) before decoding when the index says its chunks hold more than 24 M points (`--max-decode-points`), at most 3 M points per batch (`--max-points`) and 256 MiB (the viewer's cap), PDAL presets by name only, GET only, Host check, no CORS header, loopback bind. Nothing is written: no temporary file, no cache entry (tested).

OpenLiDARViewer itself stays **unmodified** (pinned v0.7.1, AGPL-3.0); "modifying the viewer" happened in our server and launcher layer. Measured on K158 on the T4: a 100 m crop of 1.0 M points reaches the viewer in 3.4 s and is open after 7.9 s; PDAL `outlier` on 1.3 M points costs about 15 s on the server (thin the window first, or use `voxel` alone).

## Splitting a `.laz` into top-first pieces

The source is cut into **horizontal bands** (constant northing, numbered from the **top** = highest Y). Each band is written as an ordinary `.laz`,
and the local server hands a chosen band to [OpenLiDARViewer](https://github.com/Aurtechmx/openlidarviewer). This is the older half of the package; it works the same on any `.laz`.

It is the sibling of `viz/` (which converts a `.laz` into a Potree octree). Pick by what you need:

| | pieces (`plan`/`crop`) | `viz/` |
|---|---|---|
| what is stored | ordinary `.laz` pieces, same fields as the source | Potree octree (`octree.bin`, about 4× the `.laz`) |
| you see | **one piece at a time** (about 3 M points each), at full density | the whole scene, level of detail streamed |
| viewer | OpenLiDARViewer v0.7.1 (WebGPU, WebGL 2) | Potree 1.8.0 |
| the pieces are useful for other tools | yes: any tool that reads `.laz` (PDAL, CloudCompare, laspy) | no |
| cost on the real K158 `.laz` | plan 66 s + crop 138 s + verify 209 s; 963 MB of pieces | 374 s, 4.0 GB |
| proof it equals the source | `verify`: checksum of every field of every point | `viz.ingest verify` |

For looking at one place of a big file, on-demand batches (above) need no pieces at all and no extra disk; pieces are for when you want the whole file as files other tools can open.

### Quick start

```bash
pixi install                                      # ONCE, in the repository: the environment (../pixi.toml; laspy, numpy, pyproj, ...)

pixi run ll viewer setup                          # ONCE, needs network: pinned Node + viewer build (about 1.5 minutes)
pixi run ll plan  /path/to/scene.laz              # density pass, prints the pieces; writes out/scene/plan.json
pixi run ll crop  /path/to/scene.laz --pieces 1   # top piece only (about 75 s for 108 M points)
pixi run ll verify                                # pieces == source, field by field
pixi run ll serve                                 # then open http://127.0.0.1:8095/?piece=p01
```

`pixi run ll ...` is `python -m laz_loader ...` inside the project environment; it works from any directory of the repository and relative paths resolve against where you are.
`--out` is optional on `verify`, `serve`, `list` and `status` when `out/` holds exactly one run. On a remote machine keep the server on
loopback and forward the port: `ssh -L 8095:127.0.0.1:8095 <machine>`.

One command does plan, crop and verify, and `--detach` runs the **whole** pipeline as one background job:

```bash
pixi run ll run /path/to/scene.laz --pieces all --detach     # prints a job name
pixi run ll status                                           # state of every job of the run
pixi run ll status run-20261127T234220 --lines 20            # tail of one job's log
```

### The steps in detail

#### 1. `plan` — where do the cuts go?

Streams the points once and builds a histogram of the **stored integer coordinates** along the split axis, then cuts it from the top.

| option | meaning |
|---|---|
| `--max-points N` (default 3,000,000) | largest piece; 3 M is the viewer's own stated budget on a capable desktop |
| `--height M` | bands of M metres (empty stretches make no piece) |
| `--bands N` | N bands of about equal point count |
| `--axis y` (default) / `x` / `auto` | horizontal bands / vertical bands / split along the longer extent |
| `--bin-m 1` | histogram bin; band edges lie on this grid, so counts are **exact** |

It prints the table (piece, Y range, points, estimated size) and writes `plan.json`. Nothing else is written. A single bin that is denser than the
budget cannot be split; that piece is flagged `over_budget`. Planning is cheap to repeat; cropping is not, so look at the table first.

#### 2. `crop` — write the pieces

One streaming pass over the source writes every selected piece through its own writer, to `*.part` names that are renamed only when the piece is
complete. On any failure the `.part` files are removed. `--pieces 1`, `1-3`, `1,4,6-8` or `all` (numbering starts at the top).
Pieces already written for the **same plan** are skipped, so the usual way to work is: crop piece 1, look at it, then crop the rest.
`--force` rewrites; a different plan in the same run directory is refused (use another `--out`, or `--force` to discard the old pieces).
The source is checked against the plan by size and SHA-256 first, so a changed file cannot be cropped with a stale plan.

#### 3. `verify` — prove the pieces are the source

Ten checks per piece, then one comparison with the source:

| check | catches |
|---|---|
| `file_exists`, `size_matches_manifest`, `sha256_matches_manifest` | missing, truncated, corrupted files |
| `header_count_matches`, `points_read_equal_header` | a header that lies about the number of points |
| `layout_matches_source` | different version, point format, scale or offset |
| `header_box_contains_points` | a header box that excludes points (this broke the first converter we tried) |
| `all_points_in_band`, `manifest_bounds_equal_true_extent` | points in the wrong piece, wrong bounds |
| `checksum_equals_source_band` | **any** dropped, duplicated, altered or swapped point: an order-independent 64-bit checksum over every field of every point of a band equals that of the same band of the source |

Result `status`: **`pass`** (the pieces were compared with the planned source and all is well), **`fail`** (a problem, listed in words) or
**`unverified`** (piece-level checks passed but the planned source file is missing or has changed, so no comparison was possible). The exit code is 0 only for `pass`.
`complete_partition: true` means every piece exists and every source point is in exactly one of them. A partial run (only some pieces cropped) can `pass`; it is just not complete.
The result is also written to `verify.json`.

#### 4. `viewer setup` and `serve` — look at a piece

`viewer setup` downloads an official Node 22 tarball (SHA-256 checked against the pinned value), clones OpenLiDARViewer at tag **v0.7.1**
(commit and `package-lock.json` hash checked), runs `npm ci --ignore-scripts` and `npm run build`, and records everything in `.cache/viewer.json`.
Nothing is installed system-wide and the viewer's source is never modified. `--use-system-node` uses a Node >= 22.18 from `PATH` instead.

`serve` starts a loopback-only server. Open `/?piece=p01`: the **launcher** lists the pieces from the top, loads the chosen one in a fresh viewer frame, waits for the
viewer's `ready` message and hands the file over with the viewer's own documented `load-file` message (the bytes are transferred, nothing is uploaded).
Previous / next / refresh buttons, and `?piece=<id>` deep links. `refresh` picks up pieces cropped while the server runs.
The full viewer, where you drop a file yourself, is at `/viewer.html`.

What to expect of the viewer: it runs in its **embed mode** (`?embed=1`), the only mode in which it accepts a file from its parent page, which hides its top bar and tool dock
(orbit / walk / fly / pan, the navigation cube and the measurement panel remain). A piece above 256 MiB cannot be handed over (the viewer's cap); the launcher says so and
points to `/viewer.html` for drag and drop. A scene with a few far-away stray points is framed to include them, so the main content can look small at first: scroll to zoom.

### Real run: `K158_2026-11-05.laz` (108,174,739 points, 965 MB, CRS ETRS89 / UTM zone 32N)

Measured on the 2-CPU Colab VM, source and pieces on its disk:

| stage | result |
|---|---|
| `plan` | 66 s (includes hashing the 965 MB source); **37 pieces** of 1,327,971 to 2,995,946 points (the last holds the remainder), none over the 3 M budget; planning again gives the same plan hash and identical edges |
| `crop` p01 | 75 s: 2,994,060 points, 28.2 MB, Y 5884564 … 5884250 (about 314 m) |
| `crop` p02–p37 | 138 s in one pass (RSS between 0.4 and 0.8 GB); no `.part` file left |
| pieces on disk | 37 files, 962,548,860 bytes (0.997 of the source), 12.3 to 28.2 MB each |
| `verify` | **PASS** in 209 s: 370 checks (37 pieces × 10) all pass; 108,174,739 points in the pieces = 108,174,739 in the source; every source point is in exactly one piece with every field unchanged |

Independent checks of the same files: PDAL 2.10 (a different `.laz` decoder) reads p01 with the same point count, the same CRS and the same Y range; and in the region where
the earlier PDAL strip of `~/crop_work` overlaps p01 (X inside its window, Y inside p01's band) both hold **2,994,012** points with identical min, max and mean of X, Y, Z, Red, Green and Blue.
In the browser (headless Chromium on the T4 through ANGLE/Vulkan) p01 opens in about 12 s, the frame loop runs at 60 per second idle and about 120 per second while orbiting, with no page errors.

## Tests

```bash
pixi run test                    # default environment: 614 laz-loader tests (1 skipped: the torch module) + 39 viz tests, about 2.5 minutes, synthetic files only, no network
pixi run -e torch test-ll        # the same laz-loader suite with the 20 PyTorch tests (634 pass; the GPU test runs when a GPU is present)
pixi run python laz-loader/tests/browser_check.py --gl vulkan --require-gpu    # 44 checks in headless Chromium on a real GPU (about 70 s); --gl swiftshader works anywhere, slowly
```

* **index and batches** (`test_ll_source.py`, `test_ll_batches.py`): every window equals a brute-force filter on 11 synthetic variants (point formats 0–8, sorted and unsorted, tiled, COPC, without CRS or scale); index boxes equal the data; the bitmap never drops a block that holds a point; edge points belong to exactly one of two neighbours; a full tiling of a file has the same checksum as the file; random crops are pure functions of (seed, index); the decode limit is judged from the index alone and is inclusive; a forked child reads after the parent without hanging.
* **PDAL** (`test_ll_pdal.py`): the LAS ↔ PDAL dimension mapping is lossless on 10 formats; PDAL's whole-file crop equals our window; each preset keeps original records; a stage that moves points is refused; 38 preset-argument cases; the COPC copy equals the original in every window and its overview is a subset; the RAM guard; empty results.
* **PyTorch** (`test_ll_torch.py`): shapes and dtypes, round trip below 1e-3 m against absolute float32 losing centimetres, origin modes, features, voxel indices, labels, collate / uncollate, padded collate, both datasets, workers 0 vs 2 and spawned workers see the same crops once each, PDAL inside forked workers, write-back of predictions, GPU transfer.
* **server** (`test_ll_server.py`, `test_ll_ondemand.py`): routes, byte-exact pieces, `Range`, traversal probes, Host guard, no CORS, 34 refused-request cases for `/api/batch`, one batch at a time under 4 simultaneous requests, HEAD and POST never build a batch, errors leak no paths, and **nothing is written** (no `open` in a write mode, no temp-file call, identical directory listings before and after 8 requests).
* **pieces** (`test_ll_plan.py`, `test_ll_crop.py`, `test_ll_verify.py`, `test_ll_cli.py`): planner properties on 300 random histograms, every record of every piece equal to the source, six kinds of damage each caught by `verify`, the whole pipeline in a subprocess.
* **mutation checks:** 13 deliberate breaks of the pieces tool (2026-11-27, two survived and got tests) and, on 2026-11-28, 19 more in the new code (decode limit ignored / off by one, tile seed, window and budget limits, preset names, lock, byte limit, overview rounding, HEAD and Host guards, error leaks, `points_in_window`, preset validation, COPC empty window, `with_dimension`, collate offset, collated origin, absolute float32): 16 were caught at once, 3 survived (the `>=` boundary of the decode limit, the server's own preset-name list, the `points_in_window` header of random crops) and each got a test that now fails them.
* **real data** (not in the suite; `docs/`): on K158 a 100 m tiling of the whole file (194 tiles) has the same checksum as an independent sequential read of the file (108,174,739 points); eight windows have exactly the counts PDAL gets reading the whole file; see `docs/step7_results.md`. All step reports and raw results are in `docs/`.

Browser check: it opens the launcher, checks the piece list, hands pieces and batches to the viewer, requires the viewer itself to say `Opened …`, checks that points are drawn (distinct colours in the middle of the frame, against a control of an empty viewer), the map, deep links, click-to-load, random crops, tiles and the skipping of an empty tile, refused requests that keep the previous view, the pieces tab, and that no console error, page error or failed request occurs and that the server wrote nothing.
On Colab the driver has no graphics libraries, so Chromium needs NVIDIA's matching ones unpacked into a private folder for `--gl vulkan` (recipe in the compute notes of `ssh:science-colab`; nothing system-wide is installed).
`pixi run python laz-loader/tests/shoot_piece.py --base http://127.0.0.1:8095 --query "center=x,y&size=100" --out batch.png` takes a screenshot and the frame-callback rate of a running server (use `--piece p01` for a piece). The screenshot shows the data: keep it with the data, never commit it.

## Contracts

### Run directory (`--out`, default `laz-loader/out/<source stem>/`; git-ignored)

```
out/<run>/
  plan.json            written by `plan`; the contract between plan and crop
  manifest.json        written by `crop`; what exists on disk (exact counts, true bounds, sizes, hashes)
  verify.json          written by `verify`
  pieces/p01.laz ...   p01 is the TOP band (highest Y); ids grow downwards (p001 if there are 100 or more)
  logs/<job>.log       one per `crop` / `run` job; ends with an explicit DONE or FAILED: <reason> line; <job>.json holds its state
```

### Splitting rules

- Axis `y` (default) cuts horizontal bands, `x` vertical ones, `auto` takes the longer extent. Order is always **top-first**.
- Decided on the **stored integer coordinates**, never on floats. A band is half-open `[lo_int, hi_int)`, so every point is in exactly one band and a point on an edge goes to the **upper** piece.
- Band edges lie on the histogram bin grid (`--bin-m`, whole integer steps), so the counts in `plan.json` are exact.

### `plan.json`

```json
{ "version": 1, "plan_hash": "<sha256 of source identity + split rules + edges>",
  "source": {"path": "...", "name": "...", "bytes": 0, "sha256": "...", "points": 0, "las_version": "1.4", "point_format": 7,
             "scale": [0, 0, 0], "offset": [0, 0, 0], "crs": "name or EPSG:code or null",
             "extent_int": {"min": [0, 0, 0], "max": [0, 0, 0]}},
  "split": {"axis": "y", "order": "top-first", "mode": "max-points", "max_points": 3000000, "height_m": null, "bands": null, "bin_m": 1.0, "bin_int": 10000},
  "pieces": [ {"id": "p01", "rank": 1, "lo_int": 0, "hi_int": 0, "lo_m": 0.0, "hi_m": 0.0, "points": 0, "est_laz_mb": 0.0, "over_budget": false} ] }
```

### `manifest.json`

```json
{ "version": 1, "plan_hash": "...", "source": { "...as in plan..." },
  "pieces": [ {"id": "p01", "rank": 1, "file": "pieces/p01.laz", "points": 0, "bytes": 0, "sha256": "...",
               "bounds": {"min": [0, 0, 0], "max": [0, 0, 0]}, "band": {"axis": "y", "lo_int": 0, "hi_int": 0}, "created": "..."} ] }
```

`bounds` are the true extents of the points written. A later `crop --pieces 2-4` adds to `pieces`; a piece of another plan is never reused.

### Piece files

Same LAS version, point format, scale, offset, CRS records and global encoding as the source; every attribute and extra byte is copied.
The header box is the true extent of the piece's own points.

### HTTP layout (`laz_loader serve`, loopback only)

| URL | Served from |
|---|---|
| `/`, `/?piece=<id>` | the launcher page (`laz_loader/web/launcher.html`) |
| `/viewer.html` | the built viewer's `index.html` |
| `/assets/...`, workers, wasm, icons | the built viewer (`.cache/openlidarviewer/dist/`) |
| `/api/manifest.json` | the run's manifest (never cached; contains the source's path on this machine); `{"pieces": []}` when started with `--source` only |
| `/api/source.json`, `/api/overview.json`, `/api/batch?…`, `/api/road-next?…` | on-demand batches and optional road-guided tile navigation from `--source`; `source.json` answers `available: false` without a source |
| `/pieces/<id>.laz` | only files listed in the manifest; `Range` supported |

Host-header check, no CORS header, `..` segments refused, path containment (symlinks cannot lead out), no directory listings, GET and HEAD only for pieces and the viewer; the batch API is GET only (HEAD answers 405 and never builds a batch).
`--bind` other than loopback is refused unless `--allow-remote` is given.

## Handling the data

- The pieces **are** the partner's data. `out/` and `.cache/` are git-ignored; do not commit, upload or host pieces, and keep screenshots of real scenes out of the repository.
- Batches and the files you save from them are the partner's data too. The chunk index sidecar lives in `.cache/` (git-ignored), batches exist only in memory unless you pass `--out`, call `save()` or use "save this batch as .laz", and `docs/` holds only counts, timings, coordinates and checksums (no points, no screenshots).
- The server listens on 127.0.0.1 only; nothing is fetched at run time except by `viewer setup` (nodejs.org, GitHub, the npm registry).
- OpenLiDARViewer is **AGPL-3.0**. It is built unmodified for local use and none of its files is touched; the launcher is a separate page of ours.

## Facts about OpenLiDARViewer v0.7.1 that the design rests on (read from its source and README; checked in the browser)

- Opening a local file = a `drop` on `document.body` or its file picker. There is **no** URL parameter that opens a local `.laz`; `?copc=<url>` is for COPC/EPT and refuses local or private-network URLs.
- **Embed bridge** (`src/ui/embedBridge.ts`, documented as the stable cross-frame surface): started **only with `?embed=1`**. The viewer posts `{source:"openlidarviewer", type:"ready"}` to its parent; the parent may then send `{type:"load-file", buffer:<ArrayBuffer>, name:"x.laz"}`.
  Accepted only from the actual parent window and only if the parent has the viewer's own origin (or a build-time allow-list). Buffer limit **256 MiB**, name limit 255. With `?embed=0` the viewer never sends `ready` (found by testing).
- `index.html` carries a CSP meta: `script-src 'self' 'wasm-unsafe-eval'`, `connect-src 'self' https:`, `worker-src 'self' blob:`; inline scripts cannot be added, which is why the launcher is a separate same-origin file.
- LAS/LAZ is planned from its header against a point budget (about 3 M points on a capable desktop); above that it loads at reduced density. `?test=1` exists but is compiled out of release builds.
- Build: Node `^22.18.0 || >=24.11.0`; `npm run build` = `tsc --noEmit && vite build` (35 s on 2 CPUs); the only npm lifecycle script is `preview`.

## Troubleshooting

| symptom | cause / fix |
|---|---|
| `No module named laz_loader` | run it through pixi (`pixi run ll ...`), which puts the package on the import path |
| `the viewer is not built yet` | `pixi run ll viewer setup` |
| launcher says `the viewer did not announce itself` | the viewer URL lacks `?embed=1`, or the build is missing; check `viewer status` |
| `holds pieces from a different plan` | another plan lives in that `--out`; use a new `--out` or `--force` |
| `the source file differs from the one that was planned` | the `.laz` changed after `plan`; plan again |
| `verify` says `UNVERIFIED` | the source file is not where the plan says (or changed); restore it, or accept piece-level checks only |
| piece is `over_budget` | one 1 m bin holds more than the budget; lower `--bin-m` (e.g. 0.25) and plan again |
| nothing to see in the viewer | the frame is fitted to the bounds including stray points; scroll to zoom, or use the navigation cube |
