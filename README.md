# Project Raven — K158 drone-survey quantities

Turn drone flights over the county-road relocation **K158** into quantities a site manager can bill
(hackathon challenge *Eyes in the Sky*, partner Johann Bunte). Background, dataset facts and lessons learned
live in [`AGENT.md`](AGENT.md); this README is the hands-on tutorial.

> **Data terms:** the partner data is for the hackathon and non-commercial research. Do **not** commit or publish the raw files
> (`data/` is git-ignored) and do **not** upload them to hosted viewers. Everything below runs on your own machine/VM and
> binds to `127.0.0.1`.

## Repo layout

| Path | What it is |
|---|---|
| `AGENT.md` | Context for people and AI agents: the problem, dataset facts, open questions, learnings |
| `scripts/setup_potree.sh` | One command: converter + data download + conversion → browsable site |
| `scripts/repair_las_bbox.py` | Writes a copy of a LAS/LAZ whose header bounding box really contains every point |
| `scripts/serve_range.py` | Static web server with HTTP **Range** + CORS (Potree needs Range) |
| `data/` | Local copy of the Hugging Face dataset (git-ignored) |

---

# Tutorial: view the 2026-11-05 point cloud in your browser

You will stream **108,174,739 points** (RGB, intensity, classification, GPS time) from a Colab/Linux VM into a browser
using [Potree](https://github.com/potree/potree).

```
K158_2026-11-05.laz        965 MB, gated on Hugging Face
   │  hf download
   ▼
repair_las_bbox.py         header box fix → writes a copy, original untouched
   ▼
PotreeConverter 2.1.2      octree: metadata.json + hierarchy.bin + octree.bin  (3.8 GB)
   ▼
serve_range.py             HTTP Range + CORS on 127.0.0.1:8090
   ▼  port forward
http://localhost:8090/K158_2026-11-05.html   ← your browser
```

## 0. What you need

| Need | Detail |
|---|---|
| Dataset access | Your Hugging Face account must be approved for [`ctrl-rwth/hackathon-2026`](https://huggingface.co/datasets/ctrl-rwth/hackathon-2026) (gated) |
| A Linux VM | `uv`, `gh` (authenticated, used to fetch the converter release), Python 3, `curl` |
| Disk / RAM / time | About 6 GB free disk; the converter peaked at ~2.7 GB RAM; **about 7 minutes** on 2 CPUs (repair + conversion), plus the download |

## 1. Python environment

```bash
cd project-raven
uv venv                                   # skip if .venv already exists
uv pip install --python .venv/bin/python huggingface_hub "laspy[lazrs]" rasterio numpy pyproj
.venv/bin/hf auth login                   # skip if a token is already cached
```

`laspy[lazrs]` matters: `lazrs` is the backend that decompresses `.laz`.

## 2. Build the site (download → repair → convert)

```bash
mkdir -p /root/potree
nohup bash scripts/setup_potree.sh > /root/potree/setup.log 2>&1 &
tail -f /root/potree/setup.log            # wait for a line ending in DONE  (or "FAILED at line N")
```

The script is re-runnable: each stage is skipped when its output already exists. Paths can be changed with the
`POTREE_HOME` (default `/root/potree`) and `REPO` (default `/root/project-raven`) environment variables.
When it finishes, the site is in `/root/potree/site/`:

```
K158_2026-11-05.html            the viewer page
libs/                           Potree + dependencies
pointclouds/K158_2026-11-05/    metadata.json, hierarchy.bin, octree.bin
```

## 3. Serve it

```bash
python3 scripts/serve_range.py /root/potree/site 8090 127.0.0.1 &
```

Use `serve_range.py`, not `python -m http.server`: the built-in server ignores `Range` headers (it answers `200` with the
whole file instead of `206`), and Potree reads `octree.bin` by byte range. Port **8080 is already used by Colab**, hence 8090.

Quick self-test — expect `HTTP/1.0 206 Partial Content`:

```bash
curl -s -D - -o /dev/null -r 0-1023 http://127.0.0.1:8090/pointclouds/K158_2026-11-05/octree.bin | head -3
```

## 4. Open it in your browser

1. VS Code (connected to the VM) → **Ports** tab → **Forward a Port** → `8090`.
2. Open **http://localhost:8090/K158_2026-11-05.html**.

(Without VS Code: `ssh -L 8090:127.0.0.1:8090 <your-vm>` does the same — not tried here.)

## 5. Find your way around

Standard Potree controls — *the page has been checked over HTTP but not yet visually confirmed in a browser, so menu names may differ slightly*:

| Do this | How |
|---|---|
| Orbit / pan / zoom | left-drag / right-drag / scroll wheel |
| Smoother on a laptop | sidebar **Appearance** → lower the **point budget** (2–5 M points is a good start) |
| Crisper depth | enable **Eye-Dome Lighting** |
| Colour by height, intensity, classification | **Scene** → select the point cloud → choose the attribute |
| Measure distances, heights, areas, volumes | **Tools** → measurement icons |
| Cut through the cloud | **Tools** → clipping volume / clip planes |

Tip for this project: colour by **elevation** and look for the road corridor against the surrounding terrain — it is the quickest
sanity check that the cloud is oriented and scaled as you expect.

**Coordinates:** the data is ETRS89 / UTM 32N (EPSG:25832, metres). The converter did not embed a projection string
(`projection` is empty in `metadata.json`). `PotreeConverter --projection` exists if you need CRS-aware tools; not tried yet.

---

# Read the point cloud in Python

```python
import laspy, numpy as np

p = "data/hackathon-2026/challenges/eyes-in-the-sky/pointclouds/K158_2026-11-05.laz"
with laspy.open(p) as f:
    h = f.header
    print(h.version, h.point_format.id, f"{h.point_count:,}")   # 1.4  7  108,174,739
    sc, off = np.array(h.scales), np.array(h.offsets)
    for pts in f.chunk_iterator(5_000_000):                      # never load all 108 M points at once
        x = np.asarray(pts.X) * sc[0] + off[0]                   # metres, EPSG:25832
        y = np.asarray(pts.Y) * sc[1] + off[1]
        z = np.asarray(pts.Z) * sc[2] + off[2]
        # ... grid / accumulate here
```

Uncompressed this file would be a ~3.9 GB LAS (36 bytes/point), so stream it in chunks. The same iterator drives
`repair_las_bbox.py`.

# Other viewers

| Tool | Good for | Notes |
|---|---|---|
| **Potree** (this tutorial) | Browsing a whole cloud from a remote VM | Needs the Range server and a converted octree |
| **CloudCompare** | Change between dates (M3C2), cleaning, measuring | Desktop app, runs on your machine; recommended by the challenge README |
| **QGIS** (3D view) | Cloud + orthophoto + design surface together | Everything is EPSG:25832, so layers line up |
| **FiftyOne** | Reviewing detections on orthophoto tiles; small 3D crops | FiftyOne 1.22.1 has **no LAS/LAZ reader** — convert crops to `.pcd`, and subtract an origin first (float32 at northing ≈ 5.88 M only resolves ~0.5 m) |

---

# Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ERROR ... encountered point outside bounding box` | The LAZ header box is slightly too tight (26–74 µm). `setup_potree.sh` fixes it automatically; manually: `python scripts/repair_las_bbox.py in.laz out.laz` |
| `fatal error: print: No such file or directory` / `__debugbreak` / ambiguous `operator=` while compiling | PotreeConverter 2.1.5 doesn't build on this Linux VM. Use the prebuilt **2.1.2** Linux release (what the script does) |
| `liblaszip.so: cannot open shared object file` | `export LD_LIBRARY_PATH=/root/potree/conv` (the script does this) |
| `Permission denied` running `PotreeConverter` | `unzip` drops the executable bit: `chmod +x /root/potree/conv/PotreeConverter` |
| `Address already in use` | Port 8080 belongs to Colab, 8081 to the orthophoto viewer — use 8090 or another free port |
| Page opens but the cloud never appears | The server probably lacks Range support — run the self-test in step 3 and expect `206` |
| `hf download` ignores some `--include` patterns | Repeat the flag: `--include "a/*" --include "b/*"` (with huggingface_hub 2.5.0 a second pattern after one flag is read as a filename) |
| Everything is gone | Colab storage is wiped when the machine changes — redo steps 1–3 |

# Rebuilding on a fresh VM

Repeat steps 1–3. The conversion output and data are not kept in git; only the scripts are. Keep the scripts committed.
