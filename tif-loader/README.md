# tif-loader

Read large `.tif` / GeoTIFF rasters by window without loading the complete image. `TifSource` opens metadata first, then reads only requested coordinate windows or pixel tiles. The array for a `TifBatch` is band-first (`bands, rows, columns`), and the batch carries its georeferencing, valid-pixel mask and tags.

The data is the private [`robotics-action-group/bunte-geotiff`](https://huggingface.co/datasets/robotics-action-group/bunte-geotiff) dataset. Its 2026-11-05 K158 orthophoto is an 8.2 GB BigTIFF with 110,984 × 113,547 pixels (the `…260115…` file is the 2026-01-15 one). Do not read it as a whole array; use windows or tiles. The package uses Rasterio, which is already part of the repository's pixi environment.

## CLI

```bash
pixi run hf download robotics-action-group/bunte-geotiff --repo-type dataset --local-dir data/bunte-geotiff   # once: about 17 GB
T=data/bunte-geotiff/24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff
pixi run tif info "$T"
pixi run tif window "$T" --bounds 390927.5 5882619.5 391027.5 5882719.5
pixi run tif window "$T" --bounds 390927.5 5882619.5 391027.5 5882719.5 --out window.tif
pixi run tif tiles "$T" --size 2048 --limit 3 --out tif-loader/out/tiles
pixi run tif serve "$T" --port 8096
```

`info` reads metadata only. Coordinate bounds use the raster's CRS units and are ordered `xmin ymin xmax ymax`. `window` reports the intersecting pixel window and valid-pixel count; it writes a GeoTIFF only when `--out` is supplied. `tiles` iterates in top-left row-major order. Tile size is in pixels, not map units. Output files are named by tile row and column. Existing output files are left alone unless `--overwrite` is passed.

`serve` starts a loopback-only browser viewer. It opens an overview lazily and lets you drag a rectangle to zoom into a full-resolution window; **Full raster** resets the view. Forward port 8096 from a remote machine in VS Code or over SSH.

## Python API

```python
from tif_loader import TifSource

src = TifSource("data/bunte-geotiff/24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff")
print(src.info)                           # metadata; no raster pixels loaded

batch = src.window((390927.5, 5882619.5, 391027.5, 5882719.5))
print(batch.shape, batch.transform, batch.crs)  # bands, rows, columns; window georeferencing
rgba = batch.array                         # NumPy array, band first
valid = batch.mask                         # 2-D bool mask; True where dataset mask is nonzero
rgb = batch.array[:3]                       # common RGB bands in the K158 RGBA orthophoto
batch.save("window.tif")                    # explicitly write a georeferenced crop

for tile_id, tile in src.tiles((2048, 2048), limit=3):
    print(tile_id, tile.shape, int(tile.mask.sum()))
```

Coordinate windows select all raster pixels touched by the requested map-space rectangle, then clip to the raster extent. This also handles rotated/sheared affine transforms by finding the enclosing pixel-space window. The output crop's affine transform is adjusted to its upper-left pixel. Use `pixel_window(row, col, height, width)` when working directly in pixel coordinates; its window is clipped at the right and bottom raster edges.

`TifSource.tiles(size)` takes a square pixel edge length or a `(rows, columns)` pair and yields `(tile_id, TifBatch)` from top to bottom, left to right. A limit can stop iteration early. Single reads open the file for that operation; tile iteration keeps one read handle open for the duration of the loop.

For a zoomed-out view, `window(..., out_shape=(rows, columns))` and `pixel_window(..., out_shape=...)` resample while reading (using the file's overviews), and the batch's transform describes the resampled pixels. A program that reads many small windows can pass `TifSource(path, keep_open=4)` to reuse read handles (opening the K158 file takes about 40 ms), and `close()` releases them. The [dashboard](../dashboard-asphalt/README.md) uses both.

No index or conversion is required. The source remains unchanged; only `TifBatch.save()` or CLI `--out` writes a derived file. Saving preserves the source profile where possible, updates dimensions and transform, and writes the window's valid-data mask.
