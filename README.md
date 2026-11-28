# Project Raven — K158 drone-survey quantities

Turn drone flights over the county-road relocation **K158** into quantities a site manager can bill
(hackathon challenge *Eyes in the Sky*, partner Johann Bunte). Background, dataset facts and lessons learned live in
[`AGENT.md`](AGENT.md); the design contracts of the viewer tool live in [`viz/README.md`](viz/README.md). This file is the hands-on tutorial.

> **Data terms:** the partner data is for the hackathon and non-commercial research. Do **not** commit or publish the raw files or anything
> derived from them (screenshots of the pointcloud included), and do not upload them to hosted viewers. `data/` is git-ignored, the viewer
> store lives outside the repo, and the server binds to `127.0.0.1` and refuses anything else unless you pass `--allow-remote`.

## What is in this repo

| Path | What it is |
|---|---|
| `viz/ingest/` | The ingestion tool: `python -m viz.ingest add / list / remove / status / verify / serve / info` |
| `viz/webapp/index.html` | **One** viewer page that opens any registered dataset (or any octree folder by URL); it contains no dataset names |
| `viz/README.md` | Contracts: store layout, `catalog.json` schema, viewer URL forms, why the header is normalised |
| `tests/` | `pytest` suite (39 tests, ~22 s) and `browser_check.py` (headless-Chromium check, 20 checks) |
| `scripts/` | The first hand-made version (`setup_potree.sh`, `repair_las_bbox.py`, `serve_range.py`). **Superseded by `viz/`**, kept until you delete it |
| `AGENT.md` | Context for people and AI agents: problem, dataset facts, open questions, learnings |
| `pixi.toml`, `pixi.lock` | The one Python environment for everything here (conda-forge, every package pinned): `pixi install` |
| `data/`, `.pixi/` | Local dataset copy and the environment `pixi install` creates (git-ignored) |

---

# Tutorial: from a `.laz` to a browser tab

You never convert or write HTML by hand. **`add`** turns a `.laz` into a streamable octree and registers it; **`serve`** hosts one generic viewer
that lists whatever is registered.

```
.laz ──► python -m viz.ingest add ──► store/datasets/<id>/{metadata.json, hierarchy.bin, octree.bin}  + catalog.json
 (once per file, ~6 min)                                   │
                                                           ▼
        python -m viz.ingest serve ──► http://127.0.0.1:8090/   (one page, reads catalog.json every time)
```

## 0. What you need

| Need | Detail |
|---|---|
| A Linux machine | [`pixi`](https://pixi.sh) (it installs Python and every package below; no other Python setup), ~6 GB free disk for a 1 GB `.laz` (the tool checks before it starts) |
| Python packages | Pinned in `pixi.toml`: `laspy` + `lazrs-python` (read `.laz`), `numpy`, `pyproj` (CRS name), `rasterio`, `huggingface_hub`, `pytest`, `playwright-python`, `pillow` |
| Dataset access | Your Hugging Face account approved for [`ctrl-rwth/hackathon-2026`](https://huggingface.co/datasets/ctrl-rwth/hackathon-2026) (gated) |
| Nothing else | The tool downloads the pinned PotreeConverter 2.1.2 (SHA-256 checked) and the viewer libraries by itself on the first `add` |

## 1. Environment and data

```bash
cd project-raven
pixi install                               # once: creates .pixi/ from pixi.toml and pixi.lock; every command below runs inside it
pixi run hf auth login                     # skip if a token is cached

# repeat --include per pattern (huggingface_hub 2.5.0 reads extra patterns after one flag as filenames)
pixi run hf download ctrl-rwth/hackathon-2026 --repo-type dataset --local-dir data/hackathon-2026 \
  --include "challenges/eyes-in-the-sky/pointclouds/K158_2026-11-05.laz"
```

## 2. Ingest a `.laz` (once per file)

```bash
pixi run viz add data/hackathon-2026/challenges/eyes-in-the-sky/pointclouds/K158_2026-11-05.laz \
    --title "K158 2026-11-05" --verify --detach
pixi run viz status k158                    # newest job matching the id; ends with DONE or FAILED: <reason>
```

`--detach` runs it in the background (the log is `jobs/<job>.log` in the store). What happens, with the timings measured on the 2-CPU Colab VM
for the 965 MB, 108,174,739-point K158 file:

| Stage | What it does | Measured |
|---|---|---|
| inspect + SHA-256 | reads the header (LAS 1.4, point format 7, CRS name), hashes the source for the catalog | 6 s |
| fetch tools (first time only) | PotreeConverter 2.1.2 (14 MB, checksum pinned) and the viewer libraries (49 MB) | 1 s |
| scan | streams every point once to get the **true** extents | 87 s |
| normalise | writes a **temporary copy** whose header box is the true extent padded by half a step; the source is never touched | few s |
| convert | PotreeConverter builds the octree; `offset` in `metadata.json` is then corrected so positions are exact | 276 s, peak RAM 2.3 GB |
| register | the dataset directory appears only after a full success; `catalog.json` is updated atomically | — |
| `--verify` | compares every field of every point with the source | 178 s |

Output: 4.00 GB octree (`octree.bin` is 37 bytes per point, uncompressed). **Why the header is always normalised** is in `viz/README.md`: the real
file's header box is shifted by up to 24 µm, so some points lie outside it (the converter aborts on that), and even a *valid* header makes the converter round about half the points one step
(0.1 mm) down. A failed `add` leaves no dataset, no catalog entry and no temporary files.

Useful flags: `--id` (default: file name → `k158-2026-11-05`), `--force` (replace), `--encoding BROTLI` (smaller octree; `verify` skips it), `--keep-work`.

## 3. Serve and open

```bash
pixi run viz serve --port 8090               # loopback only; Ctrl-C to stop
```

Forward the port (VS Code → **Ports** → **Forward a Port** → `8090`) and open **http://localhost:8090/**.
Port 8080 belongs to Colab itself; use `--port` if 8090 is taken.

| URL | Opens |
|---|---|
| `/` | The dataset list from `catalog.json`; if there is exactly one dataset it opens automatically |
| `/?pc=<id>` and `/?pc=<id>&pc=<id>` | Those datasets (several dates in one scene) |
| `/?url=<path>/metadata.json` | Any Potree 2.0 octree folder, registered or not (opens as the registered dataset if it is one) |

Add another `.laz` while the page is open and press **reload list**: it appears without reloading the page or touching any HTML.

## 4. Using the viewer

The right-hand panel is the generic part: tick a dataset to load it (and untick to hide it), **zoom** to fly to it, choose **Colour by**
(`rgba`, `elevation`, `intensity`, `classification`, `gps-time`, ...) and set the **point budget**. The address bar always holds a shareable
`?pc=` link. The left sidebar is Potree's own (appearance, measurement, clipping). Errors are shown in plain words: an unknown id lists the
registered ones; a bad URL shows the HTTP status.

What has been checked: in headless Chromium (software WebGL) the page renders the real K158 dataset in true colour and by elevation, loads
datasets by `?pc=` and `?url=`, toggles several datasets, applies a colour attribute to all of them and picks up a dataset added later
(`tests/browser_check.py`, 20 checks). **Not yet checked:** mouse navigation, the measurement tools and the **zoom** button by a person, and speed
on a real GPU. The viewer is the Potree **1.8.0** bundled with PotreeConverter 2.1.2.

## 5. Check a dataset: `verify`

```bash
pixi run viz verify k158-2026-11-05             # ~3 min for K158; result is stored in the catalog
```

It decodes `octree.bin` and the source `.laz` and compares an order-independent checksum over every field of every point, with positions mapped onto
the octree's integer grid. On K158: **all 108,174,739 points present exactly once, all 15 fields identical, positions bit-exact.** One known gap: the
octree does not store scanner channel, scan direction flag and edge of flight line; `verify` reports their values (K158: constant 0, 1, 0 — nothing lost).
The CRS name is copied to the catalog but not into the octree. **Use the `.laz` for analysis; the octree is a viewing copy.**

## 6. Manage datasets

```bash
pixi run viz list                                # id, points, size, CRS, verify status
pixi run viz remove <id> --yes                   # deletes the octree and the entry, never the source .laz
pixi run viz info                                # store location, what is installed
```

The store is `$VIZ_STORE` (default `/root/potree-store`) — **outside the repo**, and wiped when the Colab machine changes; re-run `add`.

---

# Read the `.laz` in Python

```python
import laspy, numpy as np

p = "data/hackathon-2026/challenges/eyes-in-the-sky/pointclouds/K158_2026-11-05.laz"
with laspy.open(p) as f:
    h = f.header
    print(h.version, h.point_format.id, f"{h.point_count:,}")   # 1.4  7  108,174,739
    sc, off = np.array(h.scales), np.array(h.offsets)
    for pts in f.chunk_iterator(5_000_000):                      # never load all 108 M points at once
        x = np.asarray(pts.X) * sc[0] + off[0]                   # metres, ETRS89 / UTM 32N
        y = np.asarray(pts.Y) * sc[1] + off[1]
        z = np.asarray(pts.Z) * sc[2] + off[2]
```

Unpacked, this file would be a ~3.9 GB LAS (36 bytes per point), so stream it in chunks.

# Other viewers

| Tool | Good for | Notes |
|---|---|---|
| **`viz.ingest` + Potree** (this tutorial) | Browsing whole pointclouds from a remote VM, several dates side by side | Needs the one-off conversion |
| **CloudCompare** | Change between dates (M3C2), cleaning, measuring | Desktop app; recommended by the challenge README |
| **QGIS** (3D view) | Pointcloud + orthophoto + design surface together | Everything is EPSG:25832, so layers line up |
| **FiftyOne** | Reviewing detections on orthophoto tiles; small 3D crops | v1.22.1 has **no LAS/LAZ reader**: convert crops to `.pcd` and subtract an origin first (float32 at northing ≈ 5.88 M resolves only ~0.5 m) |

# Tests

```bash
pixi run test-viz                                         # 39 tests, ~22 s, synthetic .laz files, needs network once for the converter
pixi run test                                             # these plus the laz-loader tests (614 + 1 skipped, ~2.5 min); `pixi run -e torch test-ll` adds the 20 PyTorch tests (see laz-loader/README.md)
```

Covers: id rules, header scan and normalisation, why normalisation exists (the unnormalised converter output is measurably off), add + verify on
tight- and valid-header files, grid alignment with real-sized UTM offsets, sources never modified, duplicates and `--force`, failures leaving nothing
behind, corruption detected by `verify`, CLI `list/remove/status/--detach`, and the server (200/206/416, 20 traversal and private-file probes, Host guard, no CORS by default).
`tests/browser_check.py` is the headless-Chromium check; it needs `playwright` + Chromium in a **separate** venv (see its docstring).

# Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `error: dataset '<id>' already exists` | Use `--force` to replace it, or `--id` for a new name |
| `error: not enough free disk space` | Needs about source size + 37 bytes × points + 1 GB; free space or point `--store` / `$VIZ_STORE` elsewhere |
| `FAILED: verification failed (...)` | The dataset stays registered and is flagged **VERIFY FAILED**. Run `verify <id>` and read `detail.fields` to see which field differs |
| `FAILED: not a LAS/LAZ file` | The file is not a LAS/LAZ (or is an unsupported variant); check with `laspy` |
| Page says `Could not read ./data/catalog.json` | `serve` was started on a different `--store` than `add`, or nothing is registered yet |
| Page loads but nothing shows | Tick the dataset; read the red text under its row (HTTP status, "not a Potree 2.0 octree", ...) |
| `Address already in use` | Port 8080 is Colab's; pass `--port` |
| `refusing to bind to 0.0.0.0` | By design (data terms). Forward the port instead of binding wider |
| `status` shows `stale` | The job's process died without finishing; read its log, run `add` again with `--force` |
| `hf download` ignores some patterns | Repeat `--include` for each pattern |
| Everything is gone | Colab storage is wiped when the machine changes: redo steps 1–3 |

# The old scripts

`scripts/setup_potree.sh`, `repair_las_bbox.py` and `serve_range.py` were the first hand-made version. They produced the same viewer for one fixed file,
shifted every position by 0.05 mm (half-step padding without the offset correction) and had a hard-coded dataset name. Everything they did is now done by
`viz.ingest`; delete them once you no longer need them.
