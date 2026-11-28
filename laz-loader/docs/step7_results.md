# laz-loader — step 7 results: real-data validation on K158 (2026-11-28)

File: `K158_2026-11-05.laz`, 108,174,739 points, 965 MB, LAS 1.4 point format 7, scale 0.0001, 2,164 LAZ chunks. VM: 2 CPUs, 13 GB RAM, Tesla T4. The source was only read. Raw numbers: `val_tiling.json`, `val_pdal.json`.

## 1. Tiling the whole file reproduces it exactly

| | Points | Time | Peak RSS |
|---|---|---|---|
| `src.tiles(100.0)`: 194 non-empty tiles, half-open, with the block cache | 108,174,739 | 114.6 s (0.94 M points/s) | 434 MB |
| independent sequential read of the file (laspy `chunk_iterator`, 1 M points) | 108,174,739 | 85.9 s | 434 MB |

The order-independent checksum over every field of every point (count, sum of per-point hashes mod 2^64, xor of per-point hashes) is **identical**: count 108,174,739, sum 15814657222031352385, xor 7312596705575665765. So the tiles partition the file with no point lost, duplicated or altered. Both times include computing the hashes, so decoding alone is faster. The largest tile holds 1,290,114 points. The index lists 219 tiles as candidates; 194 hold points (the index bounds a tile, it does not prove it is non-empty), which is why the launcher steps over an empty tile instead of showing an error.

## 2. Windows equal an independent read of the whole file by PDAL

PDAL (`readers.las`, streamed in chunks of 1 M points, 105 s for the whole file) supplied X and Y; they were re-quantised to the stored integers and counted with the same half-open rule. This tests the chunk index, the occupancy bitmap and the decoding against a second implementation on the real file.

| Window | laz-loader | PDAL | Equal | laz-loader time (s) |
|---|---|---|---|---|
| 100 m window (X 390927.5..391027.5, Y 5882619.5..5882719.5, half-open) | 1,167,278 | 1,167,278 | yes | 1.018 |
| south-west corner 20 m | 0 | 0 | yes | 0.00 |
| north-east corner 20 m, upper edges excluded | 0 | 0 | yes | 0.00 |
| north-west corner 50 m (outside the corridor) | 3 | 3 | yes | 0.03 |
| 1 m wide strip, full height | 26,931 | 26,931 | yes | 0.502 |
| 10 m around the highest point | 4 | 4 | yes | 0.064 |
| 0.5 m around the highest point | 2 | 2 | yes | 0.074 |
| far outside the data | 0 | 0 | yes | 0.00 |

Reading it honestly:

* The corridor runs diagonally, so the south-west and north-east corners of the bounding box are empty; those two rows show the empty case, not an edge case. The edge rule is shown by the 100 m window: its half-open count is 1,167,278; widened by one grid step (1e-4 m) it is 1,167,400, which is what PDAL's own inclusive `filters.crop` counted over the whole file (110 s); 122 points lie exactly on the upper edges.
* The PDAL numbers here come from PDAL's reader, with our rule applied afterwards; PDAL's crop semantics were checked separately (the 1,167,400 above).
* The highest point of the file is 74.87 m at (389996.27, 5883988.35). Its 30 m neighbourhood holds only 32 points (median z 36.14 m), so it is probably a sparse elevated object (a wire or a tree top), not necessarily noise. PDAL's `outlier` preset removed 0 of the 32 and kept the highest point; on the synthetic crop with five injected far points it removed exactly those five (step 4). The preset is a statistical filter with k = 8; it does not remove sparse structures that have neighbours.

## 3. Other measurements from this and earlier steps (for the record)

| Measurement | Result |
|---|---|
| Chunk index build, full file | 47-55 s once; sidecar about 0.2 MB |
| 100 m window, 1,167,278 points: laspy through the index / PDAL reader through the index / PDAL read of the whole file and crop | 1.0 s / 2.6 s / 110 s |
| Same window through the HTTP API and into the viewer on the T4 | built in 1.6-2.8 s, in the viewer after 6.3-7.9 s; no console errors (step 6) |
| Random-crop DataLoader, 60 m crops, 16,384 points kept, batch 8 | 1.6 crops/s with 0 workers, 1.8 with 2 (decode-bound, step 5) |
| PointNet-style training on PDAL ground labels, T4, batch 8 x 8,192 points | 20.8 ms per step; a wiring check, accuracy 0.950 against a 0.938 majority baseline (step 5) |
| Server process after many batches | 461 MB RSS (step 6) |

Figure `step7_validation.png` is kept as a project artifact and is not in the repository (the density map is derived from the partner data).

*Figure: left, point density of the K158 corridor from the chunk index (log scale) with three of the eight windows marked; right, seconds to read the same 1,167,278 points three ways (log axis; one run each).*
