# Project Raven — K158 drone-survey quantities

Turn drone flights over the county-road relocation **K158** into quantities a site manager can bill
(hackathon challenge *Eyes in the Sky*, partner Johann Bunte). Background, dataset facts and lessons learned live in
[`AGENT.md`](AGENT.md); the design and contracts of the tools live in [`laz-loader/README.md`](laz-loader/README.md) and [`tif-loader/README.md`](tif-loader/README.md). This file is the hands-on tutorial.

> **Data terms:** the partner data is for the hackathon and non-commercial research. Do **not** commit or publish the raw files or anything
> derived from them (screenshots of the pointcloud included), and do not upload them to hosted viewers. `data/`, `laz-loader/.cache/`,
> `laz-loader/out/`, `tif-loader/out/` and `segment-lidar/trial-results/` are git-ignored; a batch lives in memory unless you ask for a file; servers bind to `127.0.0.1` and refuse anything else
> unless you pass `--allow-remote`.

## Run the TIFF annotator

The annotator runs on port 8098. It supports named bounding boxes and before-and-after survey comparison.
[Setup, K158 launch commands, and labeling instructions](dashboard/README.md#tiff-bounding-box-annotator).

## What is in this repo

| Path | What it is |
|---|---|
| `laz-loader/` | **The tools.** Load small batches from a giant `.laz`, hand them to PyTorch, PDAL and a browser viewer, or split a `.laz` into pieces. Python library `laz_loader` and the command `pixi run ll …`. Docs: `laz-loader/README.md`; reports and raw measurements: `laz-loader/docs/`; tests: `laz-loader/tests/`; PyTorch example: `laz-loader/examples/torch_pointnet.py` |
| `tif-loader/` | Read large `.tif` / GeoTIFF files as coordinate windows or pixel tiles without loading the whole raster. Python library `tif_loader` and the command `pixi run tif …`. Docs: `tif-loader/README.md`. |
| `dashboard/` | Browser map of the orthophoto with live SAM 3 road segmentation in the area you look at: `pixi run dashboard` (port 8097). Docs: [`dashboard/README.md`](dashboard/README.md) |
| `snap/` | SNAP segmentation GUI in the browser, fed by laz-loader tiles (its own pixi workspace; see `snap/README.md`) |
| `segment-lidar/` | Python package for projecting LiDAR into images and segmenting objects with SAM 3, with a local browser GUI for tile selection, prompts, mask review, and LAZ export. It has its own `pyproject.toml`, tests, and setup instructions in [`segment-lidar/README.md`](segment-lidar/README.md). |
| `utonia/`, `vlm-eval/` | Experiments on pieces: Utonia features and candidate segments; vision-model marking and road-edge tracing |
| `AGENT.md` | Context for people and AI agents: problem, dataset facts, open questions, learnings |
| `pixi.toml`, `pixi.lock` | The Python environment for everything here (conda-forge, every package pinned): `pixi install`. A second, optional environment `torch` holds PyTorch |
| `data/`, `.pixi/` | Local dataset copy and the environments `pixi install` creates (git-ignored) |
| `viz/`, `tests/`, `scripts/` | The earlier Potree viewer tool and the first hand-made scripts. Superseded by `laz-loader/` and not described here (`viz/README.md` keeps their contracts) |

---

# Tutorial: from a `.laz` to a batch, a model and a browser tab

You never convert the `.laz`. **`index`** reads it once and stores a small lookup table beside the tools (in `laz-loader/.cache/`); after that
`batch`, the Python API and `serve` decode only the chunks of the part you ask for.

```
giant .laz ──► ll index  (once: 49 s for K158's 108 M points, 0.2 MB lookup table)
   │
   ├──► ll batch / LazSource ──► Batch: a window, tiles, random crops, consecutive blocks, bands
   │                               │      (optional PDAL filters: outliers, thinning, ground, normals)
   │                               ├──► PyTorch tensors                         laz_loader.torch_data
   │                               ├──► the browser viewer, built per request   ll serve --source   (nothing is saved)
   │                               └──► a .laz file, only if you ask            --out · batch.save() · "save as .laz"
   │
   └──► ll plan / crop / verify ──► the whole file as top-first pieces (optional)
```

## 0. What you need

| Need | Detail |
|---|---|
| A Linux machine | [`pixi`](https://pixi.sh) installs Python and every package; the default environment is about 3.2 GB (40 s on the Colab VM), the optional `torch` environment about 11 GB more |
| Python packages | Pinned in `pixi.toml`: `laspy` + `lazrs-python` (read `.laz`), `numpy`, `pyproj`, `rasterio`, `huggingface_hub`, PDAL + `python-pdal`, `pytest`, `playwright-python`, `pillow`; PyTorch in `torch`, with a separate `sam3` environment adding Transformers and torchvision |
| Dataset access | Access to the gated [`ctrl-rwth/hackathon-2026`](https://huggingface.co/datasets/ctrl-rwth/hackathon-2026) repo for point clouds and design files, and the private [`svaichu/bunte-geotiff`](https://huggingface.co/datasets/svaichu/bunte-geotiff) repo for GeoTIFFs |
| For the browser viewer | Once: `pixi run ll viewer setup` (pinned Node and the OpenLiDARViewer build, needs network, about 1.5 min). For the browser checks: `pixi run browsers` (Chromium) |
| A GPU (optional) | PyTorch training and WebGL rendering; everything else runs on the CPU |

## 1. Environment and data

```bash
cd project-raven
pixi install                               # once: creates .pixi/ from pixi.toml and pixi.lock; every command below runs inside it
pixi install -e torch                      # optional, only for PyTorch (CUDA 12.9 build)
pixi install -e sam3                       # optional, PyTorch + Transformers for road following via segment-lidar
pixi run hf auth login                     # skip if a token is cached

# point clouds and design files from the gated challenge dataset
pixi run hf download ctrl-rwth/hackathon-2026 --repo-type dataset --local-dir data/hackathon-2026 \
  --include "challenges/eyes-in-the-sky/pointclouds/*.laz" \
  --include "challenges/eyes-in-the-sky/design/*.xml"

# both GeoTIFFs from the private Bunte dataset
pixi run hf download svaichu/bunte-geotiff --repo-type dataset --local-dir data/bunte-geotiff

# or just one .laz (repeat --include per pattern: huggingface_hub 2.5.0 reads extra patterns after one flag as filenames)
pixi run hf download ctrl-rwth/hackathon-2026 --repo-type dataset --local-dir data/hackathon-2026 \
  --include "challenges/eyes-in-the-sky/pointclouds/K158_2026-11-05.laz"
```

What `challenges/eyes-in-the-sky/` holds (sizes and point counts read from the files):

| File | Size | Points |
|---|---|---|
| `pointclouds/K158_2025-01-22.laz` | 1,217,071,509 B | 142,074,861 |
| `pointclouds/K158_2026-01-15.laz` | 1,101,998,383 B | 143,130,027 |
| `pointclouds/K158_2026-11-05.laz` | 965,143,013 B | 108,174,739 |
| `design/*.xml` (two LandXML designs) | 11.7 MB and 1.8 MB | |

All three `.laz` are LAS 1.4, point format 7, scale 0.0001 m, in chunks of 50,000 points. laspy reads the CRS name ("ETRS89 / UTM zone 32N") only from the
2026-11-05 file; the challenge README states EPSG:25832 for the data. In the commands below `$K` stands for
`data/hackathon-2026/challenges/eyes-in-the-sky/pointclouds/K158_2026-11-05.laz`.

## 2. Look at a file: `info`

```bash
pixi run ll info $K                        # LAS version, point format, points, size, CRS, scale and offset, chunks, state of the index
pixi run ll info $K --pdal                 # also what PDAL reads from the header
pixi run ll info $K --pdal-stats           # also PDAL statistics per dimension (one pass over the whole file: over a minute for K158)
```

## 3. Build the lookup table once: `index`

```bash
pixi run ll index $K                       # K158: 2,164 chunks in 49 s, 201 KB; asking again is instant while the file is unchanged
```

Per chunk it stores the first point, the count, the X/Y/Z box and a 16 × 16 occupancy bitmap, in `laz-loader/.cache/index/` (or `$LAZ_LOADER_CACHE`).
Nothing is written next to the `.laz`. The table is tied to the file by its size and a hash of its first and last 4 MiB: a changed file makes a stale table
refuse to load. `--force` rebuilds it.

## 4. Take a batch: `batch` and `LazSource`

```bash
pixi run ll batch $K --window 390927.5,5882619.5,391027.5,5882719.5       # a 100 m square: 1,167,278 points
pixi run ll batch $K --window 390927.5,5882619.5,391027.5,5882719.5 --out window.laz    # the same, saved because you asked
pixi run ll batch $K --tiles 100 --limit 3 --max-points 200000            # grid tiles, top row first, each thinned to a budget
pixi run ll batch $K --random 3 --size 60 --seed 1 --max-points 16384     # random crops: same seed, same crops
pixi run ll batch $K --sequential --blocks 2 --limit 3                    # consecutive chunks in storage order
pixi run ll batch $K --height 300 --limit 3                               # horizontal bands of 300 m from the top
```

It prints one line per batch (points, bounds, chunks read, points decoded) and writes a file only for `--out`. Coordinates are metres in the file's CRS; windows are
half-open (`x0 <= x < x1`), so neighbouring windows never share a point and a full set of tiles is an exact partition of the file (checked on K158: 194 tiles of 100 m reproduce all
108,174,739 points, with the same checksum over every field as an independent read of the file). The same from Python:

```python
from laz_loader import LazSource

src = LazSource("data/hackathon-2026/challenges/eyes-in-the-sky/pointclouds/K158_2026-11-05.laz")   # needs the index of step 3
b = src.window((390927.5, 5882619.5, 391027.5, 5882719.5))     # metres, half-open
print(len(b), b.bounds())                                      # 1,167,278 points
xyz = b.xyz()                                                  # float64 absolute coordinates; b.field("red"), b.field("classification"), ...

for tile in src.tiles(100.0, max_points=200_000):              # 100 m grid, top row first
    ...
crop = src.random_batch(7, size=60.0, seed=1, max_points=16_384)   # crop number 7: the same (seed, 7) always gives the same points
crop.save("crop.laz")                                          # a file appears only when you ask
```

A `Batch` keeps every LAS field (colour, classification, GPS time, extra dimensions), the scale, offset and CRS, so a saved batch is an ordinary `.laz`.

## 5. Clean a batch with PDAL

```bash
pixi run ll batch $K --random 3 --size 60 --seed 1 --max-points 16384 --pdal outlier
```

In Python: `b.pdal(["outlier", "voxel:0.1"])`. The filters run in memory and the surviving points keep their original records.

| Preset | Does |
|---|---|
| `outlier[:k[:mult]]` | statistical outlier removal |
| `voxel:<m>` | one original point per voxel |
| `sample:<m>` | Poisson-disk thinning |
| `ground[:cell]` | SMRF ground classification, written to `classification` |
| `hag[:cell]` | height above ground as an extra dimension |
| `normals[:knn]` | normals and curvature as extra dimensions |

PDAL is also an optional second reader (`LazSource(path, backend="pdal")`) and the independent check the tests compare against: on K158 eight windows have exactly the counts PDAL gets
by reading the whole file. Reading a window through the index takes about 1 s; PDAL reading the whole file and cropping takes about 110 s.

## 6. Look at a batch in the browser (nothing is saved)

```bash
pixi run ll viewer setup                   # once, needs network
pixi run ll serve --source $K              # loopback only; prints a link to a 100 m square in the densest part
```

Forward the port (VS Code → **Ports** → **Forward a Port** → `8095`) and open the printed link. Port 8080 belongs to Colab itself; use `--port` if 8095 is taken.
The launcher shows a density map of the file (click it to load a batch there), controls for size, point budget and PDAL preset, a random-crop button and tile buttons.
The address bar always holds a link that reproduces the batch:

| URL | Opens |
|---|---|
| `/?center=x,y&size=100` | a square around a point |
| `/?window=x0,y0,x1,y1` | an exact window |
| `/?tile=3&size=100` | tile 3 of a 100 m grid, counted from the top-left |
| `/?random=2&seed=0&size=100` | random crop 2 |

Add `&max_points=1000000` and `&pdal=outlier,voxel:0.1` to any of them. Each batch is built in memory when the page asks for it and handed to
[OpenLiDARViewer](https://github.com/Aurtechmx/openlidarviewer) (unmodified, pinned v0.7.1); the only way a file appears is the **save this batch as .laz** link. The server refuses
oversized requests before decoding (more than 24 M points to decode, more than 3 M points to send). On K158 on a Tesla T4 a 100 m square of 1.0 M points is in the viewer after about 8 s.

To follow a road from a loaded source tile, run the server in the optional SAM 3 environment and set a Hugging Face token with access to `facebook/sam3`:

```bash
HF_TOKEN=... pixi run -e sam3 ll serve --source "$K"
```

The **next tile along road** button uses segment-lidar's top-view projection and SAM 3 text prompt `road`, then loads the neighbouring tile with the strongest matching road at its shared edge. Press it again to continue; it keeps the previous tile so the route does not immediately step back. Piece order and random or center batches remain available as before.

## 7. Give a batch to a model (PyTorch)

```python
import torch
from laz_loader import LazSource
from laz_loader.torch_data import LazRandomCropDataset, collate_batches

src = LazSource("data/hackathon-2026/challenges/eyes-in-the-sky/pointclouds/K158_2026-11-05.laz")
ds = LazRandomCropDataset(src, 1000, size=60.0, seed=0, max_points=16_384, features=("rgb",))
loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=2, collate_fn=collate_batches)
for batch in loader:        # coord (N, 3) float32 relative to origin, feat (N, 3), offset, origin (B, 3) float64, scale ...
    ...
```

Run it with `pixi run -e torch python script.py`. A tile dataset (`LazTileDataset`), padded tensors for PointNet-style models, `tensor_to_world` (back to absolute float64 coordinates) and `apply_predictions`
(model output back into a `.laz`) are described in `laz-loader/README.md`. `laz-loader/examples/torch_pointnet.py --laz $K` measures the data path and trains a toy model on PDAL ground labels:
on K158 with the Colab VM's 2 CPUs and a T4 about 1.6 to 1.8 random 60 m crops per second (limited by decoding) and 20.8 ms per training step.

## 8. Split a `.laz` into top-first pieces (optional)

```bash
pixi run ll plan $K                        # where the cuts go; K158: 37 bands of at most 3 M points each
pixi run ll crop $K --pieces 1             # write the top piece (about 75 s for K158)
pixi run ll verify                         # pieces == source, checksum of every field of every point
pixi run ll run $K --pieces all --detach   # plan, crop and verify as one background job; follow it with `pixi run ll status`
pixi run ll serve --out laz-loader/out/k158-2026-11-05    # the pieces in the launcher: /?piece=p01
```

On K158: plan 66 s, crop 75 s for the top piece and 138 s for the other 36, verify 209 s; the pieces are ordinary `.laz` files that PDAL, CloudCompare and laspy read.
They are the partner's data: they stay in `laz-loader/out/` (git-ignored). For looking at one place of a file, step 6 needs no pieces.

## 9. COPC (opt-in, never automatic)

```bash
pixi run ll copc $K --out k158.copc.laz    # refuses when PDAL's memory estimate does not fit (the whole K158 file needs about 9.7 GB)
```

`CopcSource` reads levels of detail from a COPC file. Nothing in the tools converts your `.laz` unless you run this command.

## All commands

| Command | What it does |
|---|---|
| `ll info <file>` | header facts and the state of the index; `--pdal`, `--pdal-stats` |
| `ll index <file>` | build the lookup table (`--force`, `--no-sha`, `--cache-dir`) |
| `ll batch <file>` | `--window`, `--tiles`, `--random`, `--sequential` or `--height`; `--max-points`, `--subsample`, `--voxel`, `--min-points`, `--pdal`, `--seed`, `--limit`, `--out` |
| `ll serve` | `--source <file>`: batches built per request; `--out <run>`: the pieces of a run; both together give two tabs; `--port`, `--max-points`, `--max-decode-points`, `--build-index` |
| `ll viewer setup` | build the pinned OpenLiDARViewer once (`status`, `log` inspect it) |
| `ll copc <file>` | write a COPC copy with PDAL (`--force`, `--ignore-ram-guard`) |
| `ll plan`, `crop`, `verify`, `run` | split into pieces and prove they equal the source |
| `ll list`, `ll status` | pieces of a run and which exist; jobs of a run and their logs |

`pixi run ll <command> --help` shows every flag.

## Read a GeoTIFF by window or tile

`tif-loader` opens GeoTIFF metadata without reading the raster pixels. Request coordinate windows in the file's CRS or walk fixed-size pixel tiles; data stays in memory until you explicitly save a window or choose an output directory.

The GeoTIFFs are in the private [`svaichu/bunte-geotiff`](https://huggingface.co/datasets/svaichu/bunte-geotiff) dataset. After downloading it in step 1, use either date:

| File | Size |
|---|---:|
| `24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff` | 8,566,704,519 B |
| `24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff` | 8,202,289,374 B |

```bash
T=data/bunte-geotiff/24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff
pixi run tif info "$T"
pixi run tif window "$T" --bounds 390927.5 5882619.5 391027.5 5882719.5 --out window.tif
pixi run tif tiles "$T" --size 2048 --limit 3 --out tif-loader/out/tiles
pixi run tif serve "$T" --port 8096
```

Set `T` to the `...260115...tiff` filename to work with the 2026-01-15 GeoTIFF instead.

The `serve` command opens a local browser viewer where you can drag to zoom into raster windows. Forward port 8096 to view it remotely. In Python, use `TifSource(path).window((xmin, ymin, xmax, ymax))` or `TifSource(path).tiles(2048)`. A returned `TifBatch` holds band-first pixel data, a valid-data mask, and its updated affine transform, CRS and raster tags. See [`tif-loader/README.md`](tif-loader/README.md) for details.

---

# Other viewers

| Tool | Good for | Notes |
|---|---|---|
| **`ll serve` + OpenLiDARViewer** (this tutorial) | Looking at any place of a big `.laz` at full density from a remote VM, built on demand | No conversion; one batch of at most 3 M points at a time |
| **CloudCompare** | Change between dates (M3C2), cleaning, measuring | Desktop app; recommended by the challenge README |
| **QGIS** (3D view) | Pointcloud + orthophoto + design surface together | Everything is EPSG:25832, so layers line up |
| **FiftyOne** | Reviewing detections on orthophoto tiles; small 3D crops | v1.22.1 has **no LAS/LAZ reader**: convert crops to `.pcd` and subtract an origin first (float32 at northing ≈ 5.88 M resolves only ~0.5 m) |

# Tests

```bash
pixi run test-ll                           # 614 laz-loader tests (1 skipped: the torch module), about 2.5 min, synthetic files only, no network
pixi run -e torch test-ll                  # the same plus the 20 PyTorch tests: 634
pixi run python laz-loader/tests/browser_check.py --gl vulkan --require-gpu    # 44 checks in headless Chromium on a real GPU (--gl swiftshader works anywhere, slowly)
```

They cover: every window equal to a brute-force filter on 11 file variants, tiles that partition a file exactly, PDAL as an independent reader, tensors and datasets, every refused
request of the batch API, and that serving batches writes nothing to disk. `pixi run test` also runs the 39 older viz tests (they need network once for their converter).

# Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `No module named laz_loader` | Run it through pixi (`pixi run ll …`); it puts the package on the import path |
| `batches need an index` | `pixi run ll index $K` once (or `LazSource(...).build_index()`) |
| `the viewer is not built yet` | `pixi run ll viewer setup` |
| `the window would decode about … points (limit 24,000,000)` | Ask for a smaller window or size; the limit protects the server (`--max-decode-points`) |
| `max_points may be at most 3,000,000` | The viewer loads about 3 M points; lower `max_points` (a bigger one is for scripts: use `LazSource` directly) |
| `no points in this window` | The window is outside the corridor; click the density map instead |
| the viewer shows the scene small | A few stray points far from the corridor stretch the bounds; scroll to zoom or use the navigation cube |
| PDAL `outlier` takes many seconds | It scans the whole window: use a smaller window or `voxel` alone |
| `building a COPC … needs about … GB of RAM` | By design; build it from a piece or a window, or pass `--ignore-ram-guard` at your own risk |
| `Address already in use` | Port 8080 is Colab's; pass `--port` |
| `refusing to bind to 0.0.0.0` | By design (data terms). Forward the port instead of binding wider |
| `hf download` ignores some patterns | Repeat `--include` for each pattern |
| Everything is gone | Colab storage is wiped when the machine changes. Clone the repo again, then redo steps 1, 3 and (for the browser) `pixi run ll viewer setup`; pieces and COPC copies are rebuilt only if you need them |
