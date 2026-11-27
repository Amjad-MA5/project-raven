# viz — pointcloud ingestion + generic viewer

`viz.ingest` turns a `.laz` into a browsable Potree 2.0 octree (`metadata.json`, `hierarchy.bin`, `octree.bin`) and registers it in a catalog.
`viz/webapp/index.html` is ONE viewer page that opens **any** registered dataset (or any octree directory by URL); it contains no dataset names.

```
python -m viz.ingest add path/to/file.laz        # repair header if needed → convert → register   (slow, once per .laz)
python -m viz.ingest list
python -m viz.ingest serve                       # viewer at http://127.0.0.1:8090/
```

## Contracts (the CLI and the webapp both follow these)

### Store layout (outside git; `$VIZ_STORE`, default `/root/potree-store`)

```
$VIZ_STORE/
  catalog.json                     list of datasets (schema below)
  libs/                            Potree JS/CSS (copied once from PotreeConverter's page_template/libs, ~49 MB)
  tools/PotreeConverter-2.1.2/     pinned official Linux build, cached
  datasets/<id>/                   metadata.json, hierarchy.bin, octree.bin, source.json   (appears only after a fully successful conversion)
  jobs/<job>.log, <job>.json       one per `add`; the log ends with an explicit DONE or FAILED line
  tmp/                             work directories (repaired copy, partial output); removed on success
```

### Dataset id

`^[a-z0-9][a-z0-9._-]{0,63}$`. Default: the file name without extension, lower-cased, every other character replaced by `-`
(`K158_2026-11-05.laz` → `k158-2026-11-05`). An existing id is refused unless `--force`.

### `catalog.json`

```json
{ "version": 1, "updated": "2026-11-27T22:00:00Z",
  "datasets": [ {
    "id": "k158-2026-11-05",
    "title": "K158 2026-11-05",
    "path": "datasets/k158-2026-11-05/metadata.json",
    "points": 108174739,
    "bbox": {"min": [x, y, z], "max": [x, y, z]},
    "crs": "ETRS89 / UTM zone 32N",
    "attributes": ["position", "intensity", "…"],
    "source": {"name": "K158_2026-11-05.laz", "bytes": 965143013, "sha256": "…",
               "las_version": "1.4", "point_format": 7, "scale": [0.0001, 0.0001, 0.0001], "offset": [x, y, z]},
    "repair": {"applied": true, "pad_scale_steps": 1, "header_error_m": 7.4e-05},
    "converter": {"name": "PotreeConverter", "version": "2.1.2", "encoding": "UNCOMPRESSED"},
    "octree_bytes": 4002465343,
    "created": "2026-11-27T22:00:00Z",
    "verify": {"status": "not-run | pass | fail", "at": null, "detail": null}
  } ] }
```

`crs` is what the file's header says (an `EPSG:<code>` if pyproj can identify it, otherwise the CRS name as stored; `null` if the file has none).
`path` is relative to the store root. The webapp reads only `id`, `title`, `path`, `points`, `bbox`, `crs`, `attributes`, `verify.status`;
unknown keys are ignored, so the schema can grow.

### HTTP layout (`viz.ingest serve`)

| URL | Served from |
|---|---|
| `/` , `/index.html` | `viz/webapp/` (this repo) |
| `/libs/…` | `$VIZ_STORE/libs/` |
| `/data/catalog.json`, `/data/datasets/<id>/{metadata.json,hierarchy.bin,octree.bin}` | `$VIZ_STORE/` — **only** these; `source.json` (holds the source file's absolute path), `tools/`, `jobs/`, `tmp/` and the lock file are never served |

Range requests (206/416) are supported. The server binds to 127.0.0.1 unless `--allow-remote`, checks the `Host` header (DNS-rebinding guard) and sends **no** CORS header
unless `--cors`, so a web page from another origin cannot read the data through your forwarded port.

### Viewer URL forms

| URL | Loads |
|---|---|
| `/` | dataset panel from `catalog.json`; if the catalog has exactly one dataset it is opened |
| `/?pc=<id>` and `/?pc=<id>&pc=<id>` | those catalog datasets (several dates at once) |
| `/?url=<path>/metadata.json` (repeatable) | any Potree 2.0 octree directory, registered or not (same origin, or CORS-enabled) |

## Facts about the bundled Potree (checked in `libs/potree/potree.js` shipped with PotreeConverter 2.1.2)

- `Potree.loadPointCloud(path, name, callback)`: for the 2.0 format `path` must contain `metadata.json`; the callback gets `e.pointcloud`.
  On a failed fetch the loader only logs to the console and never calls back — so the page fetches `metadata.json` itself first, to show a real error.
- `viewer.scene.addPointCloud(pc)` exists; **there is no remove method**. The update loops skip a pointcloud whose `visible` is `false`,
  so the dataset toggle loads on first show and afterwards only flips `visible`.
- Colour attribute: `pc.material.activeAttributeName = "rgba"` (also `"intensity"`, `"classification"`, …).
- The page needs the same script/style set as the converter's `viewer_template.html` (jQuery, jQuery-UI, spectrum, d3, proj4, OpenLayers, i18next, jstree, potree, plasio laslaz).

## Header normalisation (why `add` always writes a temporary copy)

Two things go wrong with raw LAS/LAZ headers, so `add` normalises the box before converting:

1. **A header box that does not contain every point.** PotreeConverter aborts when any point lies outside it. In `K158_2026-11-05.laz` the header box is
   shifted slightly: its max sides sit below the data by 1.1 µm (X) and 24.1 µm (Y) (the min sides are correspondingly looser; Z is exact).
2. **A header minimum that sits on the source's integer grid.** The converter quantises each coordinate relative to the header minimum and rounds down.
   With the minimum exactly on the grid the division lands on a whole number ± 1e-6, so rounding goes either way point by point. **Measured** on a synthetic
   file with a perfectly valid header: 99,814 of 200,000 points came out one step (0.1 mm) lower on X, 99,609 on Y and 37,587 on Z.
   With a *half-step* offset the result is deterministic — on the real file every one of 108,174,739 points followed "round down" exactly.

So `add` (1) streams all points once to get the true integer extents, (2) writes a **temporary copy** whose header box is the true extent padded by
**half a scale step** on every side, (3) converts that copy, and (4) adds half a step back to `offset` in the output `metadata.json`.
After step 4, `offset − source_offset` is a whole number of steps and `octree integer = source integer − (min integer)`, so positions are bit-exact in integer space.
The viewer decodes each position as `int × scale + metadata.offset` (checked in `libs/potree/potree.js`), so it honours the corrected offset.
The source file is never modified; the copy is deleted after a successful conversion. `verify` checks all of this point by point.
