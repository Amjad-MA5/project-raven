# Run the annotation-tool server

The annotator uses the repository's default Pixi environment; SAM 3 is not required. From the repository root, install the environment once:

```bash
pixi install --locked
```

Start the server with the November 2026 TIFF as the latest survey and the January 2026 TIFF for comparison:

```bash
cd annotation-tool
pixi run python -m annotation_tool \
  ../data/bunte-geotiff/24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff \
  --before ../data/bunte-geotiff/24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff
```

Open <http://127.0.0.1:8098/>. Leave the terminal open while using the server; press Ctrl+C to stop it.

## Export labelled image crops

To turn the rotated boxes in an annotation JSON into training-friendly crops from the original large TIFF, run this from `annotation-tool/`:

```bash
pixi run python -m annotation_tool.export_crops \
  --tiff ../data/bunte-geotiff/24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff \
  --labels labels/broken-white-lines.json \
  --out ../data/broken-white-line-crops \
  --class broken-white-line
```

The script reads only the required TIFF windows. It writes one 1008 × 1008 RGB PNG centred on each matching annotation, a preview with rotated boxes drawn over the imagery, and `annotations.coco.json` with crop-relative COCO boxes and polygon segmentations. By default crops use native raster resolution (`--level 1`); increase `--level` to include more surrounding context while keeping the output image size fixed. Existing crops are preserved unless `--overwrite` is passed.
