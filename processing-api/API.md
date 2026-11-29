# Processing API, version 1

The contract between **Raven** (the billing front end in the browser, `frontend/`) and the **processing
service** on the GPU machine (`processing-api/`). Change it on both sides together and raise the version
when an old client would break.

## Who does what

| Raven (browser) | Processing service (GPU machine) |
| --- | --- |
| Reads the contract bill (GAEB), shows the flights, starts a job | Holds the GeoTIFFs and the models |
| Sends the flights **by fingerprint** and the contract items | Finds the GeoTIFFs by fingerprint, runs the pipeline |
| Shows progress per step | Reports progress per step |
| Reads the measurement file, runs its 15 checks, builds the bill and the exports | Writes the measurement file |

No GeoTIFF travels: an 8 GB orthophoto stays on the GPU machine. Raven sends a few kilobytes of JSON
and gets back the measurement file it already reads (root `README.md`, "Input format for the
processing team").

## Connection

- The service binds to `127.0.0.1` (default port `8100`) and answers only Host headers that are loopback
  names. Forward the port to the computer running the browser (VS Code **Ports** tab, or
  `ssh -L 8100:127.0.0.1:8100 <gpu machine>`); Raven then uses `http://localhost:8100`.
- Browsers may call it from these origins (CORS): `http://localhost:5173`, `http://127.0.0.1:5173`,
  `http://localhost:4173`, `https://project-raven-v1.vercel.app`, plus any `--allow-origin`. The service
  answers Chrome's private-network preflight (`Access-Control-Allow-Private-Network: true`), so the
  hosted Raven may call a forwarded `localhost` port; the browser may ask the user to allow it.
- With `RAVEN_API_TOKEN` set, every request except the CORS preflight needs
  `Authorization: Bearer <token>`. The service refuses to answer beyond localhost (`--bind`,
  `--allow-host`) without a token.

## Fingerprints

`v1:<size in bytes>:<sha256 hex>`. A file of up to 4 MiB is hashed whole. A larger file is hashed over
these pieces, in order: its first MiB; 15 pieces of 64 KiB at offsets `floor(k × (size − 65536) / 16)` for
k = 1…15; its last MiB. About 3 MiB are read whatever the size. Both sides share test vectors
(`processing-api/tests/test_api.py`, `frontend/src/lib/processing/processing.test.ts`).

Two files that differ only between the samples would collide, so the service refuses a fingerprint that
two of its files share (`409 ambiguous_raster`).

## Endpoints

All bodies are JSON (UTF-8). Errors are `{"error": {"code", "message", "details"?}}` with an HTTP status.

### `GET /api/v1/health`

```json
{
  "service": "raven-processing", "api_version": 1, "version": "0.1.0",
  "pipeline": {"id": "k158", "name": "K158 · roadmarks detection (GPU)", "description": "…", "simulated": false,
               "stages": ["read", "detect", "measure", "match"], "problems": []},
  "stages": ["read", "align", "ground", "detect", "design", "measure", "match", "check"],
  "device": "Tesla T4", "rasters": 4, "jobs_waiting": 0, "auth_required": false
}
```

Raven refuses a service whose `service` is not `raven-processing` or whose `api_version` differs.
`pipeline.problems` lists what keeps a job from running (missing weights, say); Raven shows it.

### `GET /api/v1/rasters[?refresh=1]`

The GeoTIFFs under the data folders (road masks and caches excluded). `refresh=1` scans again.

```json
{"rasters": [{
  "fingerprint": "v1:8200000000:…", "file_name": "24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff",
  "location": "bunte-geotiff/24_0698_….tiff", "size_bytes": 8200000000, "ambiguous": false,
  "kind": "orthophoto", "width": 110984, "height": 113547, "bands": 4, "bits": 8, "sample_format": "uint",
  "compression": "LZW", "big_tiff": true, "georeferenced": true, "pixel_size_m": 0.0249, "area_km2": 7.81,
  "crs_name": "ETRS89 / UTM zone 32N", "epsg": 25832, "software": "", "date": "2026-11-05"
}], "errors": []}
```

`kind` is `elevation` (one band of heights) or `orthophoto` (colour, or one band of 8 bits), `null` when the
service cannot read headers. `location` is the place under a data folder; absolute paths are never sent.

### `POST /api/v1/jobs`

```json
{
  "flights": {
    "previous": {"date": "2026-01-15",
                 "elevation": {"fingerprint": "v1:…", "file_name": "K158_2026-01-15_DOM.tif", "size_bytes": 298000000}},
    "current":  {"date": "2026-11-05",
                 "elevation": {"fingerprint": "v1:…", "file_name": "…", "size_bytes": 412000000},
                 "orthophoto": {"fingerprint": "v1:…", "file_name": "…", "size_bytes": 8200000000}}
  },
  "contract": {
    "project": {"name": "K158 Verlegung", "number": "24-0698"},
    "items": [{"oz": "03.0020", "short_text": "Schacht DN 1000 herstellen", "unit": "Stk", "qty": 38, "atv": "DIN 18306"}]
  },
  "options": {}
}
```

- Each flight names at least one GeoTIFF; `elevation` and `orthophoto` are optional each.
- `atv` is the item's trade standard (VOB/C); measure the item by its section 5 and return it in each row.
- Answers `202` with the job's status and `Location: /api/v1/jobs/<id>`; `400 bad_request` for a malformed
  body; `422 raster_not_found` (details list each missing file) after one rescan; `409 ambiguous_raster`.

### `GET /api/v1/jobs/<id>`

```json
{
  "id": "j20261129-074706-hjqp", "state": "running", "stage": "detect", "stage_fraction": 0.42, "overall": 0.48,
  "message": "05.0010: current flight, tile 120 of 284", "queue_position": null,
  "stages": {"read": {"state": "done", "fraction": 1, "message": "3 GeoTIFFs, 12.9 gigapixels, EPSG:25832"},
             "align": {"state": "skipped", "fraction": 1, "message": "not built yet: …"}, "…": {}},
  "created_at": "2026-11-29T07:47:06+00:00", "updated_at": "…", "error": null
}
```

- `state`: `queued` (with `queue_position`), `running`, `done`, `failed` (with `error`), `cancelled`.
- `stages` holds the seven service stages `read align ground detect design measure match`, each `waiting`,
  `running`, `done`, `skipped` (with the reason as `message`) or `failed`. The eighth step, `check`, is Raven's.
- One job runs at a time (one GPU); others wait in submission order.

### `GET /api/v1/jobs/<id>/result`

The measurement file of a `done` job, exactly Raven's input format, plus an optional
`"processing": {"pipeline": "k158", "simulated": false, "skipped": ["align", …]}`. With `simulated: true`
Raven labels the bill as example data. `409 not_done` before the job is done.

### `GET /api/v1/jobs/<id>/evidence` (optional)

The detected objects behind a `done` job's counts, for Raven to list. Coordinates only, never pixels.
`409 not_done` before the job is done; `404 no_evidence` when the pipeline wrote none (the `demo` pipeline),
so a client treats 404 as "no detections to show".

```json
{
  "crs": "EPSG:25832", "axis": true, "section_length_m": 200, "axis_length_m": 3120.5,
  "items": [{
    "oz": "05.0010", "flight": "current", "date": "2026-11-05", "file_name": "K158_2026-11-05.tif",
    "source": "dashboard", "road_map": "pavement.tif", "scale": 2.0, "classes": ["Arrows"], "min_score": 0.25,
    "max_offset_m": 30,
    "boxes": [{"cls": "Arrows", "score": 0.94, "bbox": [390243.77, 5883003.27, 390249.52, 5883009.05],
               "centre": [390246.65, 5883006.16], "station": 412.3, "offset": 2.1, "counted": true}]
  }]
}
```

- One item per contract item and flight. `bbox` is `[left, bottom, right, top]` in `crs`.
- `station` and `offset` (metres along and off the road axis) are `null` without an axis. `counted` is false
  for a box farther than `max_offset_m` from the axis: it is listed but not in the bill.
- Additive in version 1: a client that does not know the endpoint is unaffected.

### `DELETE /api/v1/jobs/<id>`

Cancels a queued or running job (a running pipeline stops at its next progress report). Returns its status.

### `GET /api/v1/jobs`

Recent jobs, newest first, without their per-stage detail.
