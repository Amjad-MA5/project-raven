# AGENT.md — Project Raven (K158 drone-survey quantities)

Context for AI agents and humans working in this repo. Facts are tagged **(README)** = from the dataset's own challenge README,
**(checked)** = verified on the Colab VM on 2026-11-27, **(unverified)** = plausible but not confirmed. Update it as you learn more.

## 1. The problem

Hackathon challenge **"Eyes in the Sky"** (partner: Johann Bunte, road and infrastructure construction). **(README)**
Site managers often judge progress and quantities "by gut feeling or slow manual evaluation". Goal: **turn drone flights over a road
site into numbers a site manager can bill.**

- **Site:** relocation of the county road **K158** (project 24-0698, VA Weser-Ems), a corridor of about 2.8 × 2.8 km (bounding box), flown at three dates. **(README)**
- **Task:** work out what was built and moved *between two flights*, and what can be billed.
- **Deliverables:** (1) quantities from the flight data (counts, lengths, volumes); (2) the change between two flights; (3) a quantity report for site management and billing. **(README)**
- **Jury looks at:** accuracy of counts/lengths/volumes, reliable comparison between flights, quantities ready for billing, value for site management. **(README)**
- **Suggested approach (README, not a decision):** detect and count elements such as drains and manholes in the orthophoto; compare point clouds between dates for volumes. Other approaches welcome.
- **Not provided:** unit prices. "Billing" here means a billing-ready *quantity report*. Reference quantities from Johann Bunte for validation are "coming" **(README)**.

## 2. The dataset

Source: Hugging Face dataset `ctrl-rwth/hackathon-2026` (path `challenges/eyes-in-the-sky/`). Local copy: `data/hackathon-2026/` (git-ignored).
All coordinates are **ETRS89 / UTM zone 32N, EPSG:25832, metres**. **(README, checked)**

| File | Date | What it is | On the VM |
|---|---|---|---|
| `pointclouds/K158_2025-01-22.laz` | 2025-01-22 | 142 M pts, ~26 pts/m², RGB, 1.2 GB | not downloaded |
| `pointclouds/K158_2026-01-15.laz` | 2026-01-15 | 143 M pts, ~27 pts/m², RGB, 1.1 GB | not downloaded |
| `pointclouds/K158_2026-11-05.laz` | 2026-11-05 | 108 M pts, ~15 pts/m², RGB, 1.0 GB, **larger area** | downloaded (965,143,013 B) |
| `orthophotos/K158_2026-11-05.tif` | 2026-11-05 | GeoTIFF, 2.5 cm/px, 110,984 × 113,547 px, 8.2 GB | downloaded, SHA-256 verified |
| `design/K158N-DGM-EP-V31.xml` | design (exported 2026-10-21) | LandXML 1.2 design surface `EP`, TIN + breaklines | downloaded |
| `design/K158N-DGM-OKD-V2.xml` | design (exported 2026-07-07) | LandXML 1.2 design surface `OKD`, TIN + breaklines | downloaded |
| `preview_2026-11-05.jpg` | 2026-11-05 | small preview of the orthophoto | downloaded |

Download only what you need (README):
```bash
hf download ctrl-rwth/hackathon-2026 --repo-type dataset --local-dir data/hackathon-2026 \
  --include "challenges/eyes-in-the-sky/pointclouds/K158_2026-*" --include "challenges/eyes-in-the-sky/design/*"
# repeat --include per pattern: with huggingface_hub 2.5.0 a second pattern after one --include is read as a filename and --include is ignored (checked)
```

### Orthophoto (checked)
- BigTIFF (header magic 43), RGBA uint8, tiled 256×256, LZW + predictor 2, **7 internal overview levels** (2…128) — read windows/overviews with rasterio or GDAL; never load it whole (12.6 gigapixels).
- Bounds: E 389,036.4–391,799.9, N 5,881,752.2–5,884,579.6. Pixel size 0.0249 m.
- **Only about 17% of the bounding box has data** (alpha > 0); the rest is transparent nodata around an elongated, curved corridor. Mask with the alpha band for any area statistic.
- It shows **only the latest state (2026-11-05)**. For change between dates use the point clouds **(README)**.

### Point clouds (checked on 2026-11-05 file only)
- LAS 1.4, point format 7 (XYZ, RGB 16-bit, GPS time, intensity, return info, classification); LAZ-compressed.
- 108,174,739 points. Header X 389,098–391,740, Y 5,881,754–5,884,564, **Z −12.9…74.9 m → contains outliers; filter before using min/max.**
- **The header bounding box is slightly too tight** (all six bounds off by 26–74 µm, scale 0.0001) — PotreeConverter aborts on it. See §5.1. The other two clouds are **(unverified)** but probably the same.
- CRS in the file is the horizontal EPSG:25832 only — **no vertical datum is declared**.
- The first 2 M points read were all classification 2 (ground); classification across the whole file is **not yet checked**.
- Memory: XYZ as float64 alone is ~2.6 GB for 108 M points; the VM has ~13 GB RAM. Stream in chunks (`laspy` chunked reads, PDAL) rather than loading everything.
- The 2026-11-05 cloud is less dense (~15 vs ~26–27 pts/m²) and covers a larger area than the other two. Comparisons must account for this (gridding resolution, common footprint).

### Design surfaces (checked)
LandXML 1.2, exported from RIB Civil CAD 27.2. Each file holds a main TIN surface plus a `…Linien…` companion surface.
- **Coordinate order inside `<P>` and `<PntList3D>` is `Northing Easting Elevation`** (LandXML convention) — *not* X Y Z. Swap before using with the point clouds.
- `EP`: 118,641 points, 39,547 faces, 1,438 breaklines; N 5,881,871.5–5,884,282.1, E 389,817.0–391,650.6, Z −3.21…11.84.
- `OKD`: 17,331 points, 5,777 faces, 126 breaklines; N 5,881,871.5–5,884,282.0, E 389,818.9–391,649.5, Z 1.05…12.11.
- The README does not define what `EP` and `OKD` mean; do not assume (which layer of the new road each surface represents is **unverified**).

## 3. Open questions / risks
1. Do the point clouds, orthophoto and design share the same vertical datum and horizontal registration? Not verified — check with stable features (existing road, buildings) before computing volumes.
2. Which surface (`EP` or `OKD`) is the right reference for which billing item?
3. Reference quantities are still to come; until then validate against the design surfaces and plausibility checks.
4. Point-cloud classification quality (ground vs. non-ground) and outlier filtering across the full files.

## 4. Working environment
- **Compute:** a Colab VM reached over SSH (`ssh:science-colab`): 2 CPUs, ~13 GB RAM, no GPU. **Storage is not persistent** — it is wiped when the machine changes, so everything must be reproducible from scripts. Use `uv` for Python environments and `gh` for GitHub.
- **Repo:** `/root/project-raven` (GitHub `Amjad-MA5/project-raven`; `data/`, `.venv/`, `__pycache__/` are git-ignored). `.venv` has rasterio 1.5.2, laspy 2.7.0 (+ lazrs), pyproj 3.8.0, numpy 2.5.5, huggingface-hub. GDAL CLI tools are in `/usr/bin`.
- **Gotchas:** port **8080 is already taken** by Colab's own app — use another port (8081 is used for the orthophoto viewer). Remote commands are capped at 60 s per call; run long jobs detached and poll.
- **Scripts:**
  - `scripts/serve_range.py` — static server with HTTP Range + CORS; usage `serve_range.py DIR PORT BIND`. **(checked)** returns 206 for slice, suffix and open-ended ranges, 200 for full files, 416 out of range. Needed for Potree data and GeoTIFF streaming; plain `python -m http.server` ignores Range (answers 200).
  - `scripts/setup_potree.sh` — fetches the prebuilt PotreeConverter 2.1.2, downloads the 2026-11-05 cloud, repairs its header box, converts it and generates the viewer page (`-p`) into `/root/potree/site`. **(checked)** end to end on 2026-11-27: 108,174,739 points, site 3.8 GB, about 7 min on 2 CPUs; the page, its 17 JS/CSS files and ranged reads of `octree.bin` all return 200/206 over HTTP. Name is hard-coded to the 2026-11-05 cloud. Step-by-step: `README.md`.
  - `scripts/repair_las_bbox.py` — writes a copy of a LAS/LAZ with a correct header bounding box (see §5.1). The source file is never modified.
  - `serve_orthophoto.sh` — rebuilds and serves a browser viewer for the orthophoto (OpenLayers + geotiff.js, pinned versions) on 127.0.0.1:8081. Currently lives in `/root/ortho_work/` on the VM and as a saved artifact; **not yet committed to the repo**.
- **Viewing:** the servers bind to localhost on the VM; forward the port to your browser (e.g. VS Code Ports tab). Ports in use: 8080 Colab (not ours), 8081 orthophoto viewer, 8090 Potree point-cloud viewer. Tutorial for the point cloud: `README.md`.
- **Voxel51 / FiftyOne:** not suited to the full 8 GB mosaic (one file = one sample; browsers can't render TIFF). Useful *after* cutting the orthophoto into ~1024 px JPEG/PNG tiles with geo-metadata, for reviewing detections of drains/manholes. Not installed or tested here.

## 5. Learnings from the point-cloud viewing session (2026-11-27)

Goal of that session: view the 2026-11-05 point cloud in a browser (Potree) from the Colab VM. Result: **(checked over HTTP)** the site
is built and served; **(unverified)** a human has not yet confirmed it renders correctly in a browser.

### 5.1 Data facts
- **(checked)** Header bounding box of `K158_2026-11-05.laz` is slightly too tight: the six bounds differ from the true extents by 26–74 µm
  (points are stored with scale 0.0001). `PotreeConverter` refuses such files ("encountered point outside bounding box"). Fix: `scripts/repair_las_bbox.py`
  streams all points, computes true extents, pads by half a scale unit and writes a **copy** (the downloaded file stays byte-identical).
  Point count after the pass matched the header: 108,174,739.
- **(checked)** Size when unpacked: LAS 1.4, point format 7, 36 B/point → 3,894,292,499 B (3.894 GB), 4.03× the 965 MB LAZ. Potree's `octree.bin` is exactly 37 B/point =
  4,002,465,343 B (uncompressed encoding; Brotli encoding not tried). Converter peak RAM ≈ 2.7 GB.
- **(checked)** `metadata.json` has an empty `projection`. The converter has a `--projection` option; its use is **(unverified)**.

### 5.2 Tooling facts
- **(checked)** **PotreeConverter 2.1.5 does not build on this VM** (Ubuntu 24.04): it needs `<print>` (C++23, g++ ≥ 14; g++-14 14.2 installs from apt), and then still fails in
  `indexer.cpp` on `__debugbreak` (MSVC-only) and on `nlohmann::json` → `std::string` ambiguous assignments. Releases 2.1.3–2.1.5 ship Windows binaries only.
  **Use the prebuilt 2.1.2 Linux zip**: `chmod +x` it (unzip drops the exec bit) and put its folder on `LD_LIBRARY_PATH` (bundled `liblaszip.so`).
  `-p NAME` generates a ready viewer page plus libs, so no separate Potree download is needed.
- **(checked)** Potree 2.0 data is read by HTTP Range requests; Python's `http.server` ignores them. Use `scripts/serve_range.py`.
- **(checked)** `hf download` on huggingface_hub 2.5.0: repeat `--include` per pattern (see §2). The dataset README's multi-pattern example does not work as written.
- **(checked)** FiftyOne 1.22.1 contains **no LAS/LAZ/COPC reader** (searched its Python source and web-app bundle). Point clouds must be `.pcd` (`.ply` only as mesh).
  Third-party listings claiming `.las/.laz` support are wrong for the viewer. If used: crop + downsample, **subtract an origin** (float32 at northing ≈ 5.88 M resolves only ≈ 0.5 m)
  and keep the offset. How it copes with a multi-million-point single cloud is **(unverified)**.
- Viewers considered: Potree (chosen; self-hosted, streams), CloudCompare (desktop; M3C2 for change between dates), QGIS 3D (layers line up in EPSG:25832), hosted COPC viewers
  (avoid — the data terms forbid passing raw files outside the team).

### 5.3 Workflow pitfalls (agent and human)
- Over SSH, `pgrep -f PATTERN` / `pkill -f PATTERN` can match **their own command line**: they report a job as RUNNING when it is not, or kill their own shell.
  Use a bracket pattern (`pgrep -f "[s]erve_range.py"`), a pidfile, or — best — explicit `DONE` / `FAILED` markers in a log (`setup_potree.sh` writes both).
- Confirm a server by **HTTP behaviour** (200 page, 206 on a ranged read), not by process presence.
- Never repair or edit downloaded originals; repair a copy.
- Long jobs: start detached (`nohup … &`), poll the log; the notes in §4 say remote calls are capped at about 60 s.
- The wipe-on-switch VM means scripts only survive if committed. At the time of writing `scripts/`, `.gitignore` and this file are **uncommitted** on branch `vaish/data`.

### 5.4 Open items
1. Open the Potree page in a browser and confirm: cloud draws, colours, measurement tool coordinates (UTM metres?), then add a screenshot to `README.md`.
2. Generalise `setup_potree.sh` to the 2025-01-22 and 2026-01-15 clouds (name is hard-coded) and check whether their headers need the same repair; then view two dates side by side.
3. Decide whether to embed a projection in the Potree metadata (`--projection`) and whether to try Brotli encoding to shrink the 3.8 GB site.
4. Commit `scripts/`, `.gitignore`, `README.md`, `AGENT.md` (not `data/`).
