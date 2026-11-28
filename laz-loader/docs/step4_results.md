# laz-loader — step 4 results: the PDAL layer (2026-11-28)

Everything below was run on the Colab VM (2 CPUs, 13 GB RAM) against the real K158_2026-11-05.laz (108,174,739 points) or its pieces; nothing was converted, and the source file was only read.

## What PDAL does in laz-loader

| Role | Where | What it gives |
|---|---|---|
| Independent oracle | tests | PDAL's own `readers.las` reads all 10 synthetic variants (point formats 0, 1, 2, 3, 6, 7, 8, a Y-sorted file, a tiled file, a file without CRS) and must equal laspy field by field; `readers.las` + `filters.crop` over the whole file must equal our windows on 6 of them and on the real file |
| Second reader | `LazSource(path, backend="pdal")` | the same windows, read by PDAL `readers.las` with `start`/`count` (it seeks to a chunk in 0.1 s) |
| In-memory filters on a Batch | `batch.pdal("outlier" / "voxel:0.5" / "sample:1.0" / "ground" / "hag" / "normals:12")`, or PDAL stage dicts; also `--pdal` on `ll batch` and `pdal=` on the tile/random iterators | the surviving points keep their original LAS records (found through a row-number dimension); a stage that moves points is refused; new dimensions become float32 extra-bytes dimensions; `Classification` can be copied back |
| COPC reader | `CopcSource(path).window(bounds, resolution=)` | levels of detail from the octree |
| COPC writer (opt-in) | `ll copc --out X.copc.laz` | RAM guard (90 B/point against 85 % of free memory), `forward="all"` so scale/offset/CRS are kept, `.part` file, never the default |
| Info / statistics | `ll info --pdal [--pdal-stats]` | `pdal info` facts next to ours |

## Tests

`tests/test_ll_pdal.py`: 46 tests, 46 passed (35-73 s depending on VM load). Full `pixi run test`: 515 laz-loader tests + 39 viz tests, all passed (laz-loader 124.6 s; was 469 before this step).

## Real K158 numbers

| Check | Result |
|---|---|
| 100 m window (X 390927.5..391027.5, Y 5882619.5..5882719.5), laspy | 1,167,400 points, 1.1-1.2 s |
| same window, PDAL backend | 1,167,400 points, 2.6-4.4 s; every field of every record identical to laspy's |
| PDAL `readers.las` + `filters.crop` over the whole file (earlier measurement) | 1,167,400 points, 110 s |
| `outlier` on a real 60 m crop (100,000 points) | 99,395 kept, 605 removed, 1.1-1.3 s; kept points are a subset of the original records |
| `voxel:0.5` on the same crop | 19,342 points, 0.1 s |
| `normals:12` on the same crop | 1.1-2.0 s; unit length; mean abs(NormalZ) 0.89 |
| COPC of the whole file | refused by the RAM guard: 9.7 GB needed, 8.3 GB allowed (85 % of 9.8 GB free) |
| COPC of piece p01 (2,994,060 points) | 8.1-9.8 s, 35.2 MB (the plain piece is 28.2 MB), process peak RSS 787 MB |
| 60 m window of p01: plain .laz vs COPC | 343,059 points each, 0.77 s vs 1.45 s, identical records |
| 200 m window of p01: plain .laz vs COPC | 1,975,316 points each, 2.10 s vs 3.13 s, identical records |
| COPC overview of that 200 m window, resolution 0.25 / 0.5 / 1 / 2 / 8 m | 1,703,813 / 397,719 / 71,027 / 19,877 / 774 points (86.3 / 20.1 / 3.6 / 1.0 / 0.04 %), 2.3 / 0.5 / 0.1 / 0.04 / 0.01 s |

Reading: laspy through our index is faster than PDAL for exact windows (2.4-3.6x on the 1.17 M-point window, about 100x faster than PDAL's crop over the whole file); the COPC copy costs 25 % more disk and gives overviews that thin out steeply, which is what a viewer needs for wide extents.

## Things that went wrong and were fixed

* `CopcSource.window` raised `IndexError` for a window with no points (PDAL then returns no array at all). Found only by the real-data run (my first window fell outside the diagonal corridor); fixed in `copc.py`, `pdal_tools.read_run` and `run_stages` through one helper (`first_array`); regression tests added (COPC window outside the footprint, outside the height range, a pipeline that keeps nothing, the no-array branch forced by a monkeypatch).
* The `ground` preset test assumed every point is classified. PDAL's SMRF only classifies last and only returns, so other points keep their class; the test now asserts that behaviour (the code was right).
* The COPC RAM-guard message read "needs 9.7 GB ... only 9.8 GB is available" (it refuses at 85 %); it now states the allowed amount and the margin.
* The first real-data run used a window that was empty in both readers, so "identical" was true but meaningless; the second run centres windows on real data.

## Known limits

* `voxel` mode `center` is refused on a Batch (it creates new points); `first` keeps original records. PDAL's voxel grid anchor differs from ours, so counts differ by about 0.2 % (14,101 vs 14,069 at 2 m on a test crop).
* COPC building holds every point in memory (about 83 bytes per point measured): practical for pieces and windows, not for the whole file on this VM.
