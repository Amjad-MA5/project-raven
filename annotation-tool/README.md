# Run the annotation-tool server

The annotator uses the repository's default Pixi environment; SAM 3 is not required. From the repository root, install the environment once:

```bash
pixi install --locked
```

Start the server with the November 2026 TIFF as the latest survey and the January 2026 TIFF for comparison:

```bash
cd annotation-tool
pixi run python -m raven_dashboard.annotate \
  ../data/bunte-geotiff/24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff \
  --before ../data/bunte-geotiff/24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff
```

Open <http://127.0.0.1:8098/>. Leave the terminal open while using the server; press Ctrl+C to stop it.
