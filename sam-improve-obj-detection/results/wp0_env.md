# WP0 · Environment and first throughput sample

Date: 2026-11-29 UTC  
Worktree branch: `vaish/sam-improve-obj-detection`, based on `83a00b8` (`origin/vaish/road-tracking`).

## Runtime

- NVIDIA L4, 23,034 MiB; CUDA available.
- PyTorch 2.13.0; Transformers 5.24.1; rasterio 1.5.2.
- `facebook/sam3` loaded successfully from the local Hugging Face cache.
- The orthophoto metadata matches the labels: 110,984 × 113,547 pixels, EPSG:25832. The annotation file is the local ignored file with image ID `f157029a83fbd9cb182c8e49a785f24debce6c6f1de5d8e500238c432a439a4b`.

## Throughput

The level-1 1008 × 1008 chips took 2.81–3.65 seconds each for SAM 3 forward and mask post-processing. The average across the text-only and text-plus-box samples was about 3.2 seconds. Chip reads, model startup and writing are outside the timed interval.

`Coverage` found 4,028 valid level-1 cores out of 22,197 raster cores (18.15%). At the observed rate, scanning the whole image would take about 3.1–4.1 GPU-hours for forward and post-processing alone. A full scan was not started; the README plan asks for an agreed GPU-hour cap after this measurement.

## Limits

There are only three positive boxes and no exhaustive regions. The image cannot support an honest precision/recall or quantity estimate yet. The three labelled chips also do not estimate full-raster throughput variability. Full-resolution chip inference completed, but Transformers emitted a dtype/FlashAttention configuration warning; inference ran under CUDA autocast and returned masks. This should be checked before a long run.
