# laz-loader — step 5 results: the PyTorch layer (2026-11-28)

Run on the Colab VM (2 CPUs, 13 GB RAM, Tesla T4, torch 2.14.1 / CUDA 12.9) against the real K158_2026-11-05.laz (108,174,739 points). Nothing is converted or written: crops are read straight from the .laz through the chunk index.

## What was added

* `laz_loader/torch_data.py` (named so, not `torch.py`, so a script run inside the package folder cannot shadow PyTorch; the rest of the package never imports torch, tested):
  * `batch_to_torch(batch, features=("rgb",), origin="extent"|"xy"|"min"|(x,y,z), voxel_size=None, labels=None, label_map=None, ignore_index=-1, dtype, device)` returns a dict in the Pointcept layout: `coord` (N,3) float32 relative to `origin`, `feat` (N,F) float32, optional `grid_coord` int32 and `label` int64, `offset`, `origin` and `scale` float64, `feat_names`, `info`. Colour and intensity are scaled to 0..1; any dimension name (including PDAL's extra dimensions such as NormalX) is a feature.
  * `tensor_to_world(coord, origin[, offset])` gives absolute float64 coordinates back (a 60 m crop of K158 piece p01 round-trips with 9e-7 m error; absolute float32 coordinates would lose up to 0.25 m at northing 5.88 million).
  * `collate_batches` (Pointcept style: rows concatenated, `offset` cumulative; `None` entries dropped), `uncollate`, `collate_padded` / `padded_collate(n)` ((B,P,...) with a mask, for PointNet-style models), `to_device`, `iter_torch(batches)`.
  * `LazTileDataset` (map-style, one item per grid tile; sparse tiles return None) and `LazRandomCropDataset` (map-style, item i = `random_batch(epoch * length + i)`, a pure function of seed and index). The plan said "iterable dataset with worker-sharded seeds"; a map-style dataset needs no worker logic because every sampler and any number of workers give the same crops, which the tests check.
  * `apply_predictions(batch, values, dimension="classification", inverse_map=None)`: model output back into a Batch (new `Batch.with_dimension`, refuses values that do not fit the dimension), ready for `batch.save(...laz)` or the viewer.
  * `Batch.to_torch(**kw)` convenience method (imports torch only when called).
* `examples/torch_pointnet.py`: throughput measurement and a tiny PointNet-style training run.

## Tests

`tests/test_ll_torch.py`: 20 tests (layout, dtypes, round trip, origin modes, features, grid coordinates, labels, empty batch, collate/uncollate, padded collate, both datasets, workers 0 vs 2 see the same crops once each, PDAL filters inside forked workers, spawned workers, write-back of predictions, GPU transfer and backward). Torch environment: `pixi run -e torch test-ll` = **536 passed** (172.7 s, the GPU test included). Default environment: `pixi run test` = 516 laz-loader passed + 1 skipped (the torch module) + 39 viz passed.

## Bugs found on the way (all fixed)

1. **Fork deadlock in .laz reading.** The first DataLoader test hung for good: workers forked after the parent had decoded several chunks stall in lazrs (its parallel decoder runs on a thread pool that does not exist in a forked child). Reproduced without torch in a fresh interpreter per case: parent parallel / child parallel = HANG (more than 12 s); parent parallel / child single-threaded = ok; single / single = ok; parent never read / child parallel = ok. Fix: `lasio.open_laz`, used by every reader; processes forked after import (registered with `os.register_at_fork`) use the single-threaded decoder, the main process keeps the parallel one. Regression test `test_a_forked_child_reads_after_the_parent_did_without_hanging`; with the fix switched off it fails after 93 s (the 90 s join timeout), with it passes in 4 s.
2. `LazSource` could not be pickled (a lambda as default log function), which breaks spawned workers and Python 3.14's `forkserver` default. Replaced with a module-level function; `test_datasets_work_in_spawned_workers` covers it.
3. `Batch.with_dimension` let laspy's `OverflowError` through for a class above 31 in point formats 0-5; now a `ValueError` that says the value does not fit.
4. The example's validation split held out whole batches (with 12 crops that left no training data); it now uses a second dataset with another seed.

## Real K158 results (`torch_k158_benchmark.json`)

| Measurement | Result |
|---|---|
| Crops 60 m, 16,384 points kept, batch 8, 0 workers | 1.6 crops/s, 25,929 kept points/s (first batch 4.4 s) |
| Same, 2 workers | 1.8 crops/s, 29,947 kept points/s (first batch 10.4 s) |
| Training, 48 crops 40 m x 8,192 points, PDAL `voxel:0.15` + `ground:1.0` labels | 37 s to prepare 64 crops; 300 steps at 20.8 ms each on the T4 (batch 8) |
| Loss, first / last 30 steps | 0.309 / 0.077 |
| Ground fraction of the labels | 0.938 (so the majority-class baseline is 0.938) |
| Accuracy on 16 held-out crops (131,072 points) | 0.950 |

Reading: the data path is decode-bound, not model-bound. Each 60 m crop decodes roughly half a million points to keep 16,384, at about one to two million decoded points per second per core. Two workers barely help on this 2-CPU VM; this is consistent with the main process already using the parallel decoder on both cores (not separately measured). Training works end to end on the T4, but 0.950 against a 0.938 baseline is only a wiring check: 300 steps, a toy model, labels from a filter, and validation crops that may overlap training crops in space. It says nothing about how well a real model would segment K158.

## Known limits

* A tile with fewer than `min_points` points returns None and must be collated with `collate_batches`, not the default collate.
* Python warns that forking a multi-threaded process may deadlock; the one known cause here (lazrs) is handled, and `multiprocessing_context="spawn"` also works.
* For many crops per second, pre-thin the source (pieces or COPC) or use smaller crops; a PDAL preset such as `ground` adds about a second per crop.
