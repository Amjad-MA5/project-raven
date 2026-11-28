# laz-loader — step 6 results: on-demand batches in the viewer (2026-11-28)

Run on the Colab VM (2 CPUs, Tesla T4) against the real K158_2026-11-05.laz (108,174,739 points) with its cached chunk index. Screenshots of the real data are project artifacts only (`k158_ondemand_a/b/c.png`); nothing was committed.

## What changed

"Modify the viewer" was done in our own layer, as the plan says: the server and the launcher page. OpenLiDARViewer itself (v0.7.1, AGPL, pinned commit) is still the unmodified build; batches reach it through its own `load-file` embed message, so no temporary file and no cache entry is written.

* `ll serve --source big.laz [--out run] [--cache-dir D] [--max-points N] [--max-decode-points N] [--build-index]` (loopback only; the old `--out`-only mode is unchanged). The server prints a link to a 100 m square in the densest part of the source.
* `GET /api/source.json`, `/api/overview.json`, `/api/batch?...` (new `laz_loader/ondemand.py`, routes in `server.py`). Selectors: `window=x0,y0,x1,y1` | `center=x,y&size=` | `tile=k&size=[&stride=]` | `random=i&size=&seed=`; options `max_points`, `voxel`, `pdal=outlier,voxel:0.1`, `format=laz|las`, `download=1`. The same arguments through the library (`window`, `tiles`, `random_batch`) give the same points (tested point for point).
* Guards: only listed parameters, finite numbers in range, exactly one selector, GET only (HEAD and other methods never build a batch), Host check, no CORS header, one batch at a time (429 otherwise), a window is refused before decoding when the index says its blocks hold more than 24 M points (413), answer capped at the viewer's 256 MiB, client sends PDAL preset names only (no stage JSON), errors are JSON without paths.
* Launcher: footprint map from the chunk index (occupancy bitmap, log colour scale, click to load), size / max points / PDAL preset controls, "load at marker", random crop, previous / next tile (counting only tiles that hold points), deep links (`/?center=..&size=..`, `window`, `tile`, `random`, with `max_points` and `pdal`), the address bar follows the batch, an explicit "save this batch as .laz" link (the only way a batch is written, and it is the browser's download). A refused request shows the server's reason and keeps the previous view. With both `--source` and `--out` there are two tabs; the piece mode is unchanged.
* `LazSource.window(max_decode=...)` and `random_batch(max_decode=...)` raise `WindowTooLarge` from the index alone; batches carry `info["points_in_window"]` (count before PDAL filters and budget).

## Tests

* `tests/test_ll_ondemand.py`: 58 tests over real sockets (a fake viewer folder stands in for the build): every batch equals the library's, 34 refused-request cases, limits, the lock (also under 4 simultaneous requests), HEAD/POST, Host guard, a no-write check (no `open` in a write mode, no tempfile function, and identical directory listings of the run, cache, repo and temp folder before and after 8 different requests), CLI end to end.
* `tests/browser_check.py`: 42 checks on the T4 through Vulkan (WebGL renderer "NVIDIA Tesla T4"), 17 old + 25 new, all passed: tabs, map drawn, deep link, drawn points (871 distinct colours), save link is an attachment, click on the map, random 0/1, tile 0/1, error paths keep the viewer, pieces tab, and the demo folder is byte-for-byte unchanged afterwards.
* Whole suite: default environment 612 laz-loader passed + 1 skipped (torch module) + 39 viz passed; torch environment 632 passed.

## Real K158 results (`ondemand_k158_api_check.txt`, `ondemand_k158_browser_log.txt`)

| Request | Result |
|---|---|
| `/api/overview.json` | 90 x 96 cells, 1,618 lit, counts sum to 108,174,739; 32 KB |
| 100 m window, half-open, all points | 1,167,278 points, 1.7 s on the server, 10.7 MB .laz (42.0 MB .las, 1.2 s); equals the library window checksum; decoded 2,000,000 points |
| same window widened by one grid step (1e-4 m) | 1,167,400 points = the count of PDAL's inclusive crop (the 122 extra points sit exactly on the upper edges) |
| default budget (1,000,000) | 1,000,000 of 1,167,278, 1.6 s |
| PDAL `outlier,voxel:0.1` on that window | 936,221 points, 15.1 s (the outlier search dominates) |
| PDAL `ground`, 200k budget | 2.4 s; classes 1: 10,768, 2: 189,232 |
| tile 0 (100 m grid) | 4 points (a corner tile); 219 tiles hold points |
| tile 100 | 414,155 points, 0.6 s |
| random 0 | 523,686 points, 1.6 s |
| 500 m and 1000 m squares | 413 in under 0.01 s: "would decode about 30,650,000 / 64,900,000 points (limit 24,000,000)" |
| server process memory after all of this | 461 MB RSS |

Browser, T4 (headless Chromium, ANGLE/Vulkan), launcher link to the viewer reporting the file opened:

| Batch | Launcher | Viewer opened | rAF callbacks/s idle / orbiting |
|---|---|---|---|
| 100 m square, 1.00 M of 1.34 M points | built 2.8 s, 3.4 s in all | after 7.9 s | 57 / 121 |
| same with PDAL `outlier,voxel:0.1` | built 16.6 s, 17.8 s in all | after 22.0 s | 61 / 120 |
| 100 m window, 1.17 M points | built 1.6 s, 2.3 s in all | after 6.3 s | 61 / 121 |

No console error, page error or failed request in any of the three runs. The rAF numbers count animation-frame callbacks while the camera is dragged; they show the page keeps a steady frame cadence, not the GPU's render time.

## Bugs found on the way (all fixed)

1. `pdal_tools.resolve` accepted bad preset arguments: `voxel:abc` raised a bare ValueError, and `voxel:0`, `voxel:-1`, `voxel:nan`, `outlier:0`, `normals:1` reached PDAL. Arguments are now validated (finite, in range, at most the preset's number of arguments), always as PdalError; 27 rejected and 11 accepted specs are tested.
2. The first density map put each block at its box centre: a file of few large blocks showed a handful of dots. It now spreads each block over the cells of its occupancy bitmap (rounded so the cells still sum exactly to the points).
3. The launcher probed `/api/source.json` and the manifest on servers that have neither; the 404s were logged as console errors. Both now answer 200 (`available: false` / no pieces); `/api/batch` and `/api/overview.json` still answer 404 without a source.
4. A very narrow source made the map canvas thousands of pixels tall; it is now fitted into a 264 px box.
5. The first press of "tile >" skipped tile 0.
6. Wrong premises of my own tests (a 3 m wide demo strip has one 120 m tile; an assertion that an overlapping read could not happen) were fixed in the tests, not the code.

## Known limits

* PDAL presets run on the whole window before the point budget, so `outlier` on a 1.3 M-point window costs 15 s; thin the window (smaller size) or use `voxel` alone for speed.
* Tiles are numbered over the grid cells whose blocks hold points; a corner tile can hold a handful of points (tile 0 of K158 has 4).
* The map has the resolution of the occupancy bitmap (1/16 of a block per side); for sources with very coarse blocks it looks striped (see the synthetic screenshot).
* The viewer accepts at most 256 MiB per `load-file` message and its own budget is about 3 M points; the server limits match.
