# laz-loader — split any `.laz` into top-first pieces and view them in OpenLiDARViewer

A generic pipeline stage that works on **any** `.laz` / `.las` (LAS 1.2–1.4, any point format); nothing in the code names a dataset.
The source is cut into **horizontal bands** (constant northing, numbered from the **top** = highest Y). Each band is written as an ordinary `.laz`,
and a local server hands a chosen band to [OpenLiDARViewer](https://github.com/Aurtechmx/openlidarviewer) (built unmodified from a pinned release).

It is the sibling of `viz/` (which converts a `.laz` into a Potree octree). Pick by what you need:

| | `laz-loader/` (this) | `viz/` |
|---|---|---|
| what is stored | ordinary `.laz` pieces, same fields as the source | Potree octree (`octree.bin`, about 4× the `.laz`) |
| you see | **one piece at a time** (about 3 M points each), at full density | the whole scene, level of detail streamed |
| viewer | OpenLiDARViewer v0.7.1 (WebGPU, WebGL 2) | Potree 1.8.0 |
| the pieces are useful for other tools | yes: any tool that reads `.laz` (PDAL, CloudCompare, laspy) | no |
| cost on the real K158 `.laz` | plan 66 s + crop 138 s + verify 209 s; 963 MB of pieces | 374 s, 4.0 GB |
| proof it equals the source | `verify`: checksum of every field of every point | `viz.ingest verify` |

## Quick start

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

## The steps in detail

### 1. `plan` — where do the cuts go?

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

### 2. `crop` — write the pieces

One streaming pass over the source writes every selected piece through its own writer, to `*.part` names that are renamed only when the piece is
complete. On any failure the `.part` files are removed. `--pieces 1`, `1-3`, `1,4,6-8` or `all` (numbering starts at the top).
Pieces already written for the **same plan** are skipped, so the usual way to work is: crop piece 1, look at it, then crop the rest.
`--force` rewrites; a different plan in the same run directory is refused (use another `--out`, or `--force` to discard the old pieces).
The source is checked against the plan by size and SHA-256 first, so a changed file cannot be cropped with a stale plan.

### 3. `verify` — prove the pieces are the source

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

### 4. `viewer setup` and `serve` — look at a piece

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

## Real run: `K158_2026-11-05.laz` (108,174,739 points, 965 MB, CRS ETRS89 / UTM zone 32N)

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
pixi run test-ll                                    # 397 tests, about 25 s, synthetic files only, no network
```

* planner: properties checked on 300 random histograms (budget, contiguity, minimality), ties, empty bins, all three sizing modes
* crop: every record of every piece equal to the source, points on band edges go to the upper piece, header boxes contain the points, CRS record kept, resume, `--force`, a changed source, a plan that miscounts or leaves a gap (no partial files)
* verify: each of six kinds of damage is caught by the check meant to catch it (dropped point, altered value, duplicate plus loss with the same count, point moved across an edge, missing file, flipped byte), `unverified` without a source
* server: routes, byte-exact pieces, `Range` (206/416), 22 traversal and private-path probes, symlink escape, Host guard, no CORS, only manifest-listed pieces, refusal to bind a public address
* command line: the whole pipeline in a subprocess, exit codes, `--detach` success and failure
* **mutation check:** 13 deliberate one-line breaks of the code (band edge side, inclusive bound, `--force` ignored, checksum always true, band check off, `unverified` shown as pass, budget off by one, `..` allowed, containment off, Host check off, every `.laz` served, CORS added, public bind allowed) are each caught by a failing test. Two survived at first (inclusive bound, `..` allowed); tests were added for them.

Browser check (the pixi environment has `playwright-python`, pillow and numpy; Chromium is fetched once with `pixi run browsers`; synthetic data only):

```bash
pixi run python laz-loader/tests/browser_check.py [--gl vulkan --require-gpu]     # 16 checks, 17 with --require-gpu
pixi run python laz-loader/tests/shoot_piece.py --base http://127.0.0.1:8095 --piece p01 --out p01.png   # screenshot + frame rate of a running server
```

It opens the launcher, checks the piece list, hands p01 and p02 to the viewer, requires the viewer itself to say `Opened p01.laz.`, checks that points are drawn
(distinct colours in the middle of the frame, against a control of an empty viewer), previous / next, the unknown-id message, and that there are no page errors or failed requests.
`--gl swiftshader` (default) works anywhere but takes about 190 s; `--gl vulkan` uses a real GPU and takes about 30 s. On Colab the driver has no graphics libraries, so Chromium needs
NVIDIA's matching ones unpacked into a private folder (recipe in the compute notes of `ssh:science-colab`; nothing system-wide is installed).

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
| `/api/manifest.json` | the run's manifest (never cached; contains the source's path on this machine) |
| `/pieces/<id>.laz` | only files listed in the manifest; `Range` supported |

Host-header check, no CORS header, `..` segments refused, path containment (symlinks cannot lead out), no directory listings, GET and HEAD only.
`--bind` other than loopback is refused unless `--allow-remote` is given.

## Handling the data

- The pieces **are** the partner's data. `out/` and `.cache/` are git-ignored; do not commit, upload or host pieces, and keep screenshots of real scenes out of the repository.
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
