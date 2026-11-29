# Project Raven

Tools for working with large K158 GeoTIFF surveys: read raster windows and tiles, explore imagery and road proposals in a browser, and create reviewable image annotations.

## Main tools

| Tool | Use | Guide |
|---|---|---|
| `tif-loader/` | Read GeoTIFF metadata, coordinate windows, and pixel tiles without loading a full raster into memory. Includes a local browser viewer. | [tif-loader README](tif-loader/README.md) |
| `dashboard-asphalt/` | Explore the K158 orthophotos, compare survey dates, and view model-generated road proposals. | [dashboard-asphalt README](dashboard-asphalt/README.md) |
| `dashboard-detection/` | Detect objects on the road (currently arrows) with selectable models and compare survey dates. | [dashboard-detection README](dashboard-detection/README.md) |
| `annotation-tool/` | Draw, edit, and label bounding boxes on a TIFF, with optional comparison against an earlier survey. | [annotation-tool README](annotation-tool/README.md) |

## Setup and imagery

Install [Pixi](https://pixi.sh), then create the repository environment:

```bash
pixi install --locked
```

The default K158 imagery is hosted in the private Hugging Face dataset [`robotics-action-group/bunte-geotiff`](https://huggingface.co/datasets/robotics-action-group/bunte-geotiff). Sign in with an account that has access, then download the dataset (about 19 GB):

```bash
pixi run hf auth login
mkdir -p data/bunte-geotiff
pixi run hf download robotics-action-group/bunte-geotiff --repo-type dataset --local-dir data/bunte-geotiff
```

Keep the source imagery and derived data local; do not commit or publish them.

## Explore the TIFFs

Use the command line to inspect metadata, read a map-coordinate window, create pixel tiles, or open the local viewer:

```bash
T=data/bunte-geotiff/24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff
pixi run tif info "$T"
pixi run tif window "$T" --bounds 390927.5 5882619.5 391027.5 5882719.5 --out window.tif
pixi run tif tiles "$T" --size 2048 --limit 3 --out tif-loader/out/tiles
pixi run tif serve "$T" --port 8096
```

The source is read on demand. A derived raster is written only when you provide `--out`. See the [TIFF loader guide](tif-loader/README.md) for the Python API and coordinate details.

## Dashboard

For the standard setup, the helper script installs the model environment, downloads the entire dataset, and starts the dashboard:

```bash
dashboard-asphalt/scripts/dashboard.sh --download-data
```

It requires Hugging Face access to the imagery and SAM 3 model. For a previously configured machine, start the dashboard directly:

```bash
pixi run dashboard
```

Open <http://127.0.0.1:8097/>. On a remote machine, forward port `8097`. You can also choose input rasters directly:

```bash
pixi run dashboard newer.tif --before older.tif --port 8098
pixi run dashboard survey.tif --design surface.xml
```

The dashboard compares survey imagery and overlays road proposals. Proposals are model output and need human review; see the [dashboard guide](dashboard-asphalt/README.md) for controls, model options, and known limits.

## Annotation tool

The annotation tool runs without SAM 3. Start it with the newer survey and, optionally, the earlier one for comparison:

```bash
cd annotation-tool
pixi run python -m annotation_tool \
  ../data/bunte-geotiff/24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff \
  --before ../data/bunte-geotiff/24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff
```

Open <http://127.0.0.1:8098/>. Labels are saved as per-image JSON files in `annotation-tool/labels/` by default. Use `--labels-dir` to choose another location. The [annotation tool guide](annotation-tool/README.md) has the launch instructions.

## Repository layout

- `tif-loader/` — TIFF reader, CLI, and raster viewer.
- `dashboard-asphalt/` — imagery comparison and road-proposal dashboard.
- `dashboard-detection/` — object-detection dashboard, detector package and labels.
- `annotation-tool/` — browser-based box annotation and label storage.
- `dashboard-asphalt/scripts/dashboard.sh` — dashboard setup and launch helper.
- `data/` — local input imagery; ignored by Git.
