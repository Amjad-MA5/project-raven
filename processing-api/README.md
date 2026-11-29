# processing-api

The bridge between **Raven** (the billing front end, `frontend/`) and the GPU work on the backend
machine. The service runs next to the models and the GeoTIFFs; Raven calls it over HTTP, follows the job
step by step, and receives the measurement file it already knows how to bill.

```mermaid
flowchart LR
  B["Raven in the browser<br/>contract · checks · bill · exports"] -- "job: fingerprints + contract items" --> S["raven_api on the GPU machine<br/>catalog · job queue · pipeline"]
  S -- "progress per step" --> B
  S -- "measurement file (JSON)" --> B
  S --> M["roadmarks (detection)<br/>raven_dashboard (road areas)<br/>…"]
  D[("data/ GeoTIFFs")] --> S
```

The functions stay where the GPU is; nothing moves into the browser. The browser keeps what needs no GPU:
reading the contract, the 15 checks, the bill and the GAEB/PDF exports. GeoTIFFs never travel. Raven
names them by a fingerprint (size + SHA-256 of about 3 MiB spread over the file), and the service finds
its own copy. The contract is [API.md](API.md).

- [Quick start](#quick-start)
- [Into the backend repository](#into-the-backend-repository)
- [Use it from Raven](#use-it-from-raven)
- [The K158 pipeline](#the-k158-pipeline)
- [Add a measurement](#add-a-measurement)
- [Access and safety](#access-and-safety)
- [Tests](#tests)

## Quick start

No GPU and no models needed: the `demo` pipeline walks the steps and returns Raven's example
measurements, so both ends can be connected first.

```bash
# from the repository root; Python 3.10+ with numpy (rasterio for the file facts)
PYTHONPATH=processing-api python -m raven_api --pipeline demo --data data
```

It prints the GeoTIFFs found and listens on `http://127.0.0.1:8100`. Check it:

```bash
curl -s http://127.0.0.1:8100/api/v1/health
curl -s http://127.0.0.1:8100/api/v1/rasters
```

| Option | Meaning |
| --- | --- |
| `--pipeline demo\|k158` | what a job runs (default `demo`) |
| `--config FILE` | pipeline configuration, see [config.example.json](config.example.json) |
| `--data DIR` | folder searched for GeoTIFFs, repeatable (default `data/`); `roadgraph/`, `detection/` and caches inside are skipped |
| `--jobs-dir DIR` | requests, status and results of every job (default `data/raven-api/jobs`) |
| `--port N`, `--bind ADDR` | default `8100` on `127.0.0.1` |
| `--allow-origin URL` | another web address Raven runs at |
| `--allow-host NAME` | answer this Host too (a tunnel's), needs `RAVEN_API_TOKEN` |
| `--demo-seconds S`, `--demo-result FILE` | length and result of a demo job |

Finished jobs survive a restart of the service (`--jobs-dir`); a job cut off by a restart is reported as
failed.

## Into the backend repository

The folder needs nothing from the rest of the repository except `roadmarks` for the `k158` pipeline, which
it imports only when a job runs. With the root `pixi.toml` of the backend branch, add the folder to the
path and two tasks:

```toml
[activation.env]
PYTHONPATH = "…existing entries…:$PIXI_PROJECT_ROOT/processing-api"

[feature.detect.tasks.raven-api]
cmd = "python -m raven_api"
description = "processing API for Raven (pixi run -e detect raven-api --pipeline k158 --config processing-api/config.json)"

[tasks.test-api]
cmd = "python -m pytest processing-api/tests -q -p no:cacheprovider"
description = "processing API tests (synthetic files; the k158 test needs the detect environment)"
```

Then, on the GPU machine:

```bash
pixi run -e detect raven-api --pipeline demo                                           # wiring first
pixi run -e detect raven-api --pipeline k158 --config processing-api/config.json       # the real thing
```

## Use it from Raven

1. On the GPU machine, start the service (above). It binds to localhost there.
2. Forward port `8100` to your computer: VS Code **Ports** tab, or `ssh -L 8100:127.0.0.1:8100 <machine>`.
3. Open Raven (`npm run dev` in `frontend/`, or the hosted app), go to **Import GeoTIFFs**, and under
   **Processing service** connect to `http://localhost:8100`.
4. The service's GeoTIFFs are listed: add them to the previous and the current flight with one click.
   Files you pick from your own disk are matched by fingerprint and marked **On the processing server**.
   A file the service lacks is flagged, and the analysis waits until it is copied into `data/`
   (**Look again** rescans).
5. **Start analysis** sends the job. Raven shows each step as the service reports it, skipped steps with
   their reason, and opens the bill from the service's measurements.

Without a connection Raven keeps simulating the steps over its example data, as before.

## The K158 pipeline

`--pipeline k158` runs what the backend can measure today and says so for the rest:

| Step | Today |
| --- | --- |
| read | opens every GeoTIFF of the job; refuses mixed coordinate systems |
| align, ground, design | **skipped**, reported to Raven with the reason; no volumes or layer areas yet |
| detect | `roadmarks` scans each flight's orthophoto inside its road map and counts objects per contract item |
| measure | one row per road section along the axis (`section_length_m`); previous flight's count as `qty_previous` |
| match | reports how many rows meet a contract item (Raven checks the rest) |

Configuration ([config.example.json](config.example.json)):

- `axis`: the road axis as a GeoJSON LineString in the orthophoto's CRS, drawn from station 0+000. The
  design files hold no alignment, so it has to be drawn once or taken from the planner. Without it, each
  item becomes one row for the whole site.
- `detect`: one entry per contract item to count. `oz` is the item number in the contract, `classes` the
  model classes that count for it, `weights` the YOLO weights, `roi` the road map per flight (as for
  `roadmarks detect`), and `scale`, `tile`, `overlap`, `conf` as in training. Objects farther than
  `max_offset_m` from the axis are not counted. `method` is the text that appears in the bill.

The evidence for each row (`detections_<oz>_<flight>.geojson`, `.json`, `.csv`) is written into the job's
folder, and the row's `evidence_ref` names it. Every job also writes `evidence.json`: each box with class, score,
world bounds, station, offset and whether it was counted. Raven lists it under **Detections**
(`GET /api/v1/jobs/<id>/evidence`, [API.md](API.md)).

### Boxes from the dashboard instead of a scan

The dashboard with the road-marking detector ([`dashboard/`](../dashboard/README.md), started with
`scripts/dashboard_detector.sh`) scans both surveys in the background as soon as it starts. Nearly 3,800 tiles
take about 7 minutes on one GPU. A detect entry with `"source": "dashboard"` takes its boxes from there over
loopback HTTP (`GET /api/marks/export`) instead of loading the model, so a job's detect step takes seconds once
the dashboard is done. Until then, the job waits and shows the dashboard's progress.

```bash
pixi run -e detect dashboard-detector --port 8097                                    # 1. the dashboard
pixi run -e detect raven-api --pipeline k158 --config processing-api/config.dashboard.example.json   # 2. the API
```

- The job's orthophotos must be the ones the dashboard scans, matched by file name and size; otherwise the job
  fails with `dashboard_raster_mismatch`.
- The dashboard's road map and scale (default 2) apply. `classes`, `conf` (lowest score counted) and
  `max_offset_m` are applied by the API, as for a scan.
- `dashboard.url` (default `http://127.0.0.1:8097`) and `wait_s` (default 1,800) are set in the config.
  `GET /api/v1/health` lists an unreachable dashboard as a problem.
- No weights, road maps, torch or `roadmarks` are needed by the API for these entries.
- With the dashboard's default live road map (only the road its segmentation model has found so far), each row's
  note says so and names the map. A dashboard that has no road yet fails the job with `dashboard_no_road`. Without the previous orthophoto, the previous count is not
measured, and the row is marked `check`, so Raven keeps it out of the bill until someone confirms it.

`GET /api/v1/health` lists configuration problems (missing weights, road maps or axis), and Raven shows them
on connecting.

## Add a measurement

A pipeline walks the steps and returns rows; [`contract.py`](raven_api/contract.py) writes the file. To add
volumes, say, replace the skipped `ground` and `design` steps in
[`pipelines/k158.py`](raven_api/pipelines/k158.py):

```python
with ctx.stage("design"):
    for n, section in enumerate(sections):
        ctx.progress(n / len(sections), f"section {n + 1} of {len(sections)}")   # also stops a cancelled job
        rows.append(Row(oz="01.0030", unit="m3", station_from=a, station_to=b,
                        qty_cumulative=fill_now, qty_previous=fill_before, uncertainty=sigma,
                        method="DGM-Differenz 0,5 m", atv="DIN 18300", evidence_ref=f"{ctx.job.id}/fill.tif"))
```

- `ctx.raster("current", "elevation")` gives the catalog entry (`.path`) of a flight's GeoTIFF.
- `ctx.request.items` are the contract items, each with its `atv`: measure the item by that trade
  standard's section 5 and put the standard in the row.
- `ctx.skip(stage, reason)` marks a step you do not do; Raven shows the reason.
- `ctx.workdir` is the job's folder for evidence files.
- Raise `contract.ApiError(422, "code", "message")` for a problem the user can fix; any other exception
  fails the job with its message and writes `error.log` in the job's folder.

A new pipeline is a class with `id`, `name` and `run(ctx)`, registered in
[`pipelines/__init__.py`](raven_api/pipelines/__init__.py).

## Access and safety

- Loopback only by default, with the same Host-header check as the dashboards: forward the port rather than
  opening it.
- Browsers may call it only from Raven's origins (CORS); others get no CORS headers and a `403` preflight.
- `RAVEN_API_TOKEN=…` requires `Authorization: Bearer …` on every request (Raven has a field for it). The
  service will not answer beyond localhost without one.
- The API shows file names and their place under `data/`, never absolute paths, and never serves pixels.
- Request bodies are limited to 1 MB; job ids are checked against a fixed pattern.

## Tests

```bash
PYTHONPATH=processing-api python -m pytest processing-api/tests -q          # or: pixi run test-api
```

`test_api.py` covers fingerprints (shared vectors with Raven), the request contract, jobs (run, cancel,
restart), the HTTP API (CORS, Host check, token, errors), stationing and the catalog. `test_k158.py` runs
the real `roadmarks` scan on a synthetic orthophoto with a stand-in detector and checks the counts per
section; it is skipped where `roadmarks` is not importable.
`test_dashboard_marks.py` runs the k158 pipeline against a stand-in dashboard over HTTP: counts per section,
waiting while it scans, cancel, a mismatched orthophoto, a timeout, and `/evidence`.

| File | What it does |
| --- | --- |
| `raven_api/server.py` | HTTP API |
| `raven_api/jobs.py` | queue, one job at a time, progress, cancellation, persistence |
| `raven_api/catalog.py` | GeoTIFFs under the data folders, with their facts and fingerprints |
| `raven_api/fingerprint.py` | the file identity shared with Raven |
| `raven_api/contract.py` | stages, request parsing, measurement rows and file |
| `raven_api/pipelines/` | `demo`, `k158`, `axis.py` for stationing, `dashboard_marks.py` for the dashboard's boxes |
