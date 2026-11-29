# SETUP – fresh pod to working state

For a person or an agent rebuilding the K158 workspace on a new Linux + NVIDIA pod. Read `CLAUDE.md` and
`Continue_Dev.md` afterwards. **The data is confidential**: nothing under `data/`, `outputs/` or the private backup
may be committed, uploaded or publicly hosted.

## 0. Storage first

The pod's container disk (50 GB, `/`) is wiped when the pod is reset and was already full. Attach a **network volume
of 150–200 GB** and keep everything on it:

| What | Size |
|---|---:|
| Raw delivery (3 LAZ, 2 GeoTIFF orthophotos, 2 JPEG zips, design) | ~21 GB |
| Pixi default env + `detect` env (PyTorch CUDA, Ultralytics) + package cache | ~15 GB |
| Derived grids, outputs, detector tiles and runs | ~10–20 GB |

Below, the volume is mounted at `/workspace`. Adjust `W` if yours differs.

```bash
export W=/workspace
mkdir -p $W && cd $W
export PIXI_CACHE_DIR=$W/.cache/pixi      # keep the package cache off the small container disk
export HF_HOME=$W/.cache/huggingface
```

Add those three `export` lines to `~/.bashrc` (the shell is re-created with the pod, so re-add after a reset).

## 1. Code

```bash
cd $W
git clone git@github.com:Amjad-MA5/project-raven.git && cd project-raven && git checkout danny
# TIFF box annotator (separate worktree, own Pixi env):
git clone --branch feature/tiff-box-annotation-model-boxes --single-branch \
    git@github.com:Amjad-MA5/project-raven.git $W/project-raven-annotator
```

Pixi (if missing): `curl -fsSL https://pixi.sh/install.sh | bash`, then `export PATH="$HOME/.pixi/bin:$PATH"`.

```bash
cd $W/project-raven && pixi install                  # default env: GDAL, rasterio, PDAL, geopandas, …
pixi run python -m pytest -q tests                   # synthetic tests, no data needed
cd $W/project-raven-annotator && pixi install --locked -e default
```

The GPU detector environment is optional and large (~10 GB). Install it only when needed:

```bash
cd $W/project-raven && pixi install -e detect
pixi run -e detect python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 2. Data

### 2a. Hackathon delivery (gated Hugging Face dataset)

Needs an HF account approved for `ctrl-rwth/hackathon-2026`.

```bash
cd $W/project-raven
pixi run hf auth login
export HF_HUB_DISABLE_XET=1     # Xet resume stalled; plain HTTP resumes fine
pixi run hf download ctrl-rwth/hackathon-2026 --repo-type dataset --local-dir data/raw \
  --include "challenges/eyes-in-the-sky/design/*" \
  --include "challenges/eyes-in-the-sky/pointclouds/*" \
  --include "challenges/eyes-in-the-sky/orthophotos/*" \
  --include "challenges/eyes-in-the-sky/README.md"
```

Repeat `--include` once per pattern. With `huggingface_hub` 2.5, a second pattern after one `--include` is read as a
file name.

### 2b. Bunte sciebo delivery (January 2026 orthophoto + JPEG bundles)

These three files are not on Hugging Face. The share link is private. Get it from the team and **do not commit
it**. Only the share token (the path segment after `/s/` or `/dav/files/`) is needed:

```bash
cd $W/project-raven/data/raw/challenges/eyes-in-the-sky/orthophotos
read -s SCIEBO_TOKEN    # paste the token, Enter
B="https://rwth-aachen.sciebo.de/public.php/dav/files/$SCIEBO_TOKEN/Orthofotos"
for f in 24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff \
         24_0698_VerlegungK158_260115_Bestand_JFIF_JPEG_ETRS89_UTM_zone_32N_51581_65500_.zip \
         24_0698_VerlegungK158_261105_Bestand_JFIF_JPEG_ETRS89_UTM_zone_32N_64021_65500_.zip; do
  curl -fL --retry 5 -C - -o "$f" "$B/$f"
done
unset SCIEBO_TOKEN
```

The other six sciebo files are byte-identical to the Hugging Face copies, so skip them.

### 2c. Verify

```bash
cd $W/project-raven/data/raw/challenges/eyes-in-the-sky
sha256sum -c - <<'EOF'
86ee692de6a39e51476164cbdcbbfa9272a871f2a0fb11a69096166b4660919e  orthophotos/24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff
d6eea8cef54e6b633c32273071b0825967e1a1230b3a57eb61f2b9fe6d94ce26  orthophotos/24_0698_VerlegungK158_260115_Bestand_JFIF_JPEG_ETRS89_UTM_zone_32N_51581_65500_.zip
6b214d21b1d8d38240721e5949a88c924fb5140c7ccfbb647ddf01f84602a975  orthophotos/24_0698_VerlegungK158_261105_Bestand_JFIF_JPEG_ETRS89_UTM_zone_32N_64021_65500_.zip
EOF
ls -l pointclouds   # 2025-01-22: 1,217,071,509 B · 2026-01-15: 1,101,998,383 B · 2026-11-05: 965,143,013 B
ls -l orthophotos   # K158_2026-11-05.tif: 8,202,289,374 B
```

Expected layout (paths are hard-coded in config and scripts):

```
data/raw/challenges/eyes-in-the-sky/
  design/       K158N-DGM-EP-V31.xml  K158N-DGM-OKD-V2.xml
  pointclouds/  K158_2025-01-22.laz  K158_2026-01-15.laz  K158_2026-11-05.laz
  orthophotos/  K158_2026-11-05.tif  24_0698_…_260115_…GeoTIFF….tiff  (+ 2 JPEG zips)
```

Some older code reads the January orthophoto from
`data/incoming/bunte-sciebo/Orthofotos/`. Link it rather than copying:

```bash
cd $W/project-raven && mkdir -p data/incoming/bunte-sciebo/Orthofotos
for f in data/raw/challenges/eyes-in-the-sky/orthophotos/24_0698_*; do
  ln -sf "$PWD/$f" data/incoming/bunte-sciebo/Orthofotos/; done
```

## 3. Restore the private backup (labels, results, agent history)

The archive `raven-private-backup-<date>.tar.gz` holds work that cannot be regenerated. It is kept off GitHub
because it contains labels and results derived from the confidential data. Upload it to the pod (VS Code: drag into
the Explorer) and unpack it from the volume root:

```bash
cd $W && tar -xzf raven-private-backup-*.tar.gz     # creates $W/raven-backup/
B=$W/raven-backup
cp -a $B/project-raven/. $W/project-raven/              # data/labels, outputs/experiment, outputs/object_review, …
mkdir -p $W/project-raven-annotator/dashboard/labels
cp -a $B/annotator-labels/. $W/project-raven-annotator/dashboard/labels/
```

| In the archive | Restored to | What |
|---|---|---|
| `annotator-labels/*.json` | `project-raven-annotator/dashboard/labels/` | audited boxes (Arrows, Manhole, Gully, …) on the Nov orthophoto |
| `project-raven/outputs/experiment/` | same | 2D-change experiment: point + patch labels, scores, RESULTS.md |
| `project-raven/outputs/object_review/` | same | detector candidate list, import record, label backup |
| `project-raven/data/labels/` | same | pavement review polygons, backend reference axes |
| `agent-history/claude/` | `~/.claude/projects/<dir>/` | Claude Code transcripts + memory |
| `agent-history/codex/sessions/` | `~/.codex/sessions/` | Codex transcripts |

The annotator label file name includes a hash of the TIFF's **path, size and modification time**. After moving the
data to `/workspace`, the annotator starts a new empty file. To keep the audited boxes, rename the restored file
to the name the annotator prints at start-up (`labels: …json`), then fix the `"image"` block inside it:

```bash
cd $W/project-raven-annotator && pixi run python - <<'EOF'
import json, glob, hashlib
from pathlib import Path
tif = Path('/workspace/project-raven/data/raw/challenges/eyes-in-the-sky/orthophotos/K158_2026-11-05.tif').resolve()
st = tif.stat()
iid = hashlib.sha256(json.dumps([str(tif), st.st_size, st.st_mtime_ns]).encode()).hexdigest()
old = sorted(glob.glob('dashboard/labels/K158_2026-11-05-*.json'))[0]
d = json.load(open(old)); d['image']['id'] = iid
new = Path(f'dashboard/labels/{tif.stem[:64]}-{iid[:16]}.json')
new.write_text(json.dumps(d, indent=2) + '\n'); print(old, '->', new, len(d['boxes']), 'boxes')
EOF
```

**Agent history.** Claude Code names its project folder after the working directory, e.g.
`/workspace/project-raven` becomes `~/.claude/projects/-workspace-project-raven/`. Copy the restored `*.jsonl` and
`memory/` there, then `claude --resume` lists the old sessions. For Codex, copy `sessions/` to `~/.codex/sessions/`
and resume with `codex resume <session-id>`.

## 4. Rebuild derived data

```bash
cd $W/project-raven
pixi run python -m raven ingest          # ~1 min: point clouds + LandXML -> data/derived/
pixi run python -m raven run             # ~45 s:  quantities -> outputs/run_<ts>/, outputs/latest/
pixi run python -m raven segment         # Nov pavement mask -> outputs/segmentation/latest/ (road ROI for the detector)
pixi run python -m raven validate        # optional, ~6 min
```

## 5. Daily tools

```bash
# TIFF box annotator: Nov survey with the Jan survey for comparison -> http://127.0.0.1:8098/
cd $W/project-raven-annotator
S=$W/project-raven/data/raw/challenges/eyes-in-the-sky/orthophotos
pixi run annotate "$S/K158_2026-11-05.tif" --before "$S/24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"

# Detector candidates -> review list / editable model boxes in the annotator (annotator must be running)
cd $W/project-raven
pixi run python -m scripts.object_review_list        # outputs/object_review/index.html
pixi run python -m scripts.import_model_boxes --dry-run

# 2D-change experiment labeller -> http://127.0.0.1:8010/
pixi run python -m raven.experiment.labeler --dir outputs/experiment --port 8010
```

All servers bind to `127.0.0.1`. On a remote pod, forward the port (VS Code **Ports** tab).

## 5b. Final pipeline on a new machine (pod or laptop)

Everything below except the code is private or third-party and stays out of git.

| What | Where from | Size |
|---|---|---:|
| Code | `git clone … && git checkout danny` | – |
| Point clouds, design, 2026-11-05 orthophoto | Hugging Face, §2a | ~16 GB |
| 2026-01-15 orthophoto GeoTIFF | Bunte sciebo, §2b (the pipeline needs both orthophoto dates) | ~4 GB |
| SegFly-Firefly RGB weights + DINOv3 code | `bash scripts/fetch_models.sh` → `external/` (SHA-256 checked) | 0.4 GB |
| Labels and reference results (validation scripts only) | private backup, §3 | – |

```bash
# Linux + NVIDIA (pod): one environment for everything
pixi install -e detect
bash scripts/fetch_models.sh
pixi run -e detect python -m raven all          # ingest -> fuse + markings per orthophoto date -> run -> report
#   ~30 min on an RTX 4090; outputs/latest/ (quantities, workbook, site PDF) + outputs/surface_fusion/report.html

# macOS (Apple silicon): conda env + PyTorch with MPS
conda env create -f environment.yml --solver=libmamba && conda activate raven
pip install torch torchvision
bash scripts/fetch_models.sh
python -m raven all                             # surface fusion runs on MPS (untested here) or CPU: expect hours
```

Laptop notes: 32 GB RAM recommended (the 0.25 m road-area grids add several GB to the 4–8 GB pipeline peak).
To skip the slow GPU stages, copy `outputs/surface_fusion/latest_<date>/` (material, machine, pavement and
markings rasters, confidential) from the pod through the private backup, then run `python -m raven all --reuse`.
The model folder can live elsewhere: set `surface_fusion.model_dir` in `config/raven.yaml` or `RAVEN_MODEL_DIR`
for the fetch script.

## 6. Known issues

- `chromium` for the annotator's browser test needs system libraries (`libnspr4`, …):
  `pixi run -e default playwright install-deps chromium` (needs root), or skip with `-k "not chromium"`.
- `pixi install -e detect` needs ~15 GB free during install. It failed on the full 50 GB container disk.
- Never read a full orthophoto (12.6 Gpx). Use rasterio windows or `overview_level=`. Level 0 is the 2× overview
  (5 cm for November).
