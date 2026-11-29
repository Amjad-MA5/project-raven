# Setting up "SegFly + 3D (raven engine)" in the dashboard

This guide gets the dashboard's **SegFly + 3D (raven engine)** model running on a new machine: model weights, data,
cached grids and environment. Each step can be skipped if its check passes. Step 6 checks everything at once, so you
can also start there and fix only what it reports as missing. What the model does is described in
[README.md](README.md#segfly--3d-raven-engine).

It needs **two checkouts of the same GitHub repo, side by side**. The dashboard calls the raven engine from the
second checkout, so nothing is copied between branches.

| What | Where it comes from | In git? |
|---|---|---|
| Dashboard with the SegFly + 3D entry | branch `danny-segfly3d-dashboard` | yes |
| raven engine (surface fusion, layer model) | branch `danny` | yes |
| SegFly-Firefly weights (336 MB, CC BY-NC-SA 4.0) | Hugging Face `markus-42/SegFly-Firefly`, public | no |
| DINOv3 code (no weights needed) | GitHub `facebookresearch/dinov3` | no |
| Point clouds, LandXML design, orthophotos | gated HF dataset `ctrl-rwth/hackathon-2026` | no, confidential |
| Cached 0.5 m grids (~150 MB) | built from the data by `raven ingest` | no |
| Python environment with PyTorch | raven's pixi `detect` environment | lock file only |

Hardware: Linux and an NVIDIA GPU with a CUDA 12 driver. The model also runs on the CPU, but very slowly. Loading
needs about 4 GB of RAM and 1.5 GB of GPU memory.

**The data is confidential.** Never commit, upload or publicly host anything under `data/`, the cached grids, or
screenshots of the map.

Set these once per shell. Every command below uses them:

```bash
export W=$HOME                                  # parent folder of both checkouts
export RAVEN_ROOT=$W/project-raven              # branch danny
export DASH=$W/project-raven-dashboard          # branch danny-segfly3d-dashboard
export MODELS=/root/external                    # = surface_fusion.model_dir in config/raven.yaml
export PIXI=$(command -v pixi || echo $HOME/.pixi/bin/pixi)
```

## 1. Code

```bash
cd $W
[ -d $RAVEN_ROOT ] || git clone -b danny git@github.com:Amjad-MA5/project-raven.git $RAVEN_ROOT
[ -d $DASH ] || git -C $RAVEN_ROOT worktree add $DASH origin/danny-segfly3d-dashboard   # needs the branch on GitHub
git -C $RAVEN_ROOT pull --ff-only
```

If you already have a raven checkout that is busy on another branch, use the worktree line above for `danny` as
well, so you don't switch the branch under your own work.

## 2. Environment (raven's `detect`)

The dashboard runs inside raven's `detect` environment, because it has PyTorch, Transformers and lxml. The
dashboard's own `sam3` environment can't run this model.

```bash
[ -x $PIXI ] || curl -fsSL https://pixi.sh/install.sh | bash
cd $RAVEN_ROOT && $PIXI install -e detect
$RAVEN_ROOT/.pixi/envs/detect/bin/python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

If `pixi install -e detect` hangs after "installed", stop it and check whether
`$RAVEN_ROOT/.pixi/envs/detect/bin/python` exists. If it does, the environment is usable.

## 3. Model weights (only if missing)

Only the RGB model of SegFly-Firefly is used. The DINOv3 repository provides the network code; its weights come
from the SegFly file.

```bash
mkdir -p $MODELS
[ -f $MODELS/SegFly-Firefly/Firefly_RGB/model.safetensors ] || \
  $RAVEN_ROOT/.pixi/envs/default/bin/hf download markus-42/SegFly-Firefly --local-dir $MODELS/SegFly-Firefly \
    --include "Firefly_RGB/*" --include "LICENSE" --include "README.md"
[ -d $MODELS/dinov3/dinov3 ] || { git clone https://github.com/facebookresearch/dinov3 $MODELS/dinov3 &&
  git -C $MODELS/dinov3 checkout 6876159a11b4df116f30f667f8c9888617df0751; }   # the commit raven was tested with
echo "71d74d0fb68508e515c97a09081ca6e613f9bef4dfae8fc00f0b6f3fcdf2be41  $MODELS/SegFly-Firefly/Firefly_RGB/model.safetensors" | sha256sum -c -
```

If `hf` is missing, run `cd $RAVEN_ROOT && $PIXI install` first, which creates the default environment. You can
also use `git clone https://huggingface.co/markus-42/SegFly-Firefly`, but that needs git-lfs.

If you keep the models somewhere other than `/root/external`, set `surface_fusion.model_dir` in
`$RAVEN_ROOT/config/raven.yaml` to that folder. Treat it as a local change and don't commit it.

## 4. Data (only if missing)

You need an HF account approved for `ctrl-rwth/hackathon-2026`. The full download is about 11 GB.

```bash
cd $RAVEN_ROOT
$PIXI run hf auth login
export HF_HUB_DISABLE_XET=1             # Xet resume stalls; plain HTTP resumes fine
$PIXI run hf download ctrl-rwth/hackathon-2026 --repo-type dataset --local-dir data/raw \
  --include "challenges/eyes-in-the-sky/design/*" \
  --include "challenges/eyes-in-the-sky/pointclouds/*" \
  --include "challenges/eyes-in-the-sky/orthophotos/*" \
  --include "challenges/eyes-in-the-sky/README.md"
```

Repeat `--include` once per pattern. With `huggingface_hub` 2.5, a second pattern after one `--include` is read as a
file name.

The model needs all three point clouds and both LandXML files, because `raven ingest` grids every flight. It also
needs an orthophoto of the date you want to view. The 2026-11-05 orthophoto (`K158_2026-11-05.tif`, 8.2 GB) comes
with the dataset. The 2026-01-15 GeoTIFF is only in the team's private sciebo share (see `SETUP.md` §2b in the raven
checkout). It is optional: you need it only to compare the two surveys in the dashboard or to view January. A copy
in the dashboard's `data/bunte-geotiff/` works just as well.

Expected sizes: `K158_2025-01-22.laz` 1,217,071,509 B, `K158_2026-01-15.laz` 1,101,998,383 B,
`K158_2026-11-05.laz` 965,143,013 B, `K158_2026-11-05.tif` 8,202,289,374 B.

## 5. Cached grids (only if missing)

```bash
cd $RAVEN_ROOT && $PIXI run python -m raven ingest      # about 1 min, peaks at about 8 GB RAM
```

This writes `data/derived/flights/<date>/{zmean,zmin,zmax,zstd,count,rgb}.tif` for each flight and
`data/derived/design/{subgrade,finished}.tif`. The dashboard reads only these. Add `--force` to rebuild them after
the data or the grid settings change.

## 6. Check everything

Run this from any folder. It prints `ok` or `MISSING` for each item, along with the step that fixes it, and changes
nothing:

```bash
(
chk() { if eval "$2" >/dev/null 2>&1; then printf '  ok       %s\n' "$1"; else printf '  MISSING  %s  -> %s\n' "$1" "$3"; fi; }
PY=$RAVEN_ROOT/.pixi/envs/detect/bin/python
RAW=$RAVEN_ROOT/data/raw/challenges/eyes-in-the-sky
DER=$RAVEN_ROOT/data/derived
MD=$($PY -c "import yaml; print(yaml.safe_load(open('$RAVEN_ROOT/config/raven.yaml'))['surface_fusion']['model_dir'])" 2>/dev/null)
echo "code";        chk "raven engine (branch danny)"          "[ -f $RAVEN_ROOT/raven/surface_fusion.py ] && grep -q 'def heights' $RAVEN_ROOT/raven/surface_fusion.py" "step 1"
                    chk "dashboard with SegFly + 3D"           "[ -f $DASH/dashboard/raven_dashboard/road_tracking/segfly3d.py ]" "step 1"
echo "environment"; chk "detect environment"                   "[ -x $PY ]" "step 2"
                    chk "PyTorch, Transformers, lxml, rasterio" "$PY -c 'import torch, transformers, lxml, rasterio, scipy, skimage, shapely, yaml'" "step 2"
                    chk "CUDA GPU (optional, CPU is slow)"     "$PY -c 'import torch; assert torch.cuda.is_available()'" "NVIDIA driver / CUDA 12"
echo "models in ${MD:-?}"
                    chk "SegFly-Firefly RGB weights"           "[ -s $MD/SegFly-Firefly/Firefly_RGB/model.safetensors ]" "step 3"
                    chk "DINOv3 code"                          "[ -f $MD/dinov3/dinov3/hub/backbones.py ]" "step 3"
echo "data";        for f in design/K158N-DGM-EP-V31.xml design/K158N-DGM-OKD-V2.xml \
                             pointclouds/K158_2025-01-22.laz pointclouds/K158_2026-01-15.laz pointclouds/K158_2026-11-05.laz \
                             orthophotos/K158_2026-11-05.tif; do chk "$f" "[ -s $RAW/$f ]" "step 4"; done
                    chk "2026-01-15 GeoTIFF (optional: comparison / January)" "ls $RAW/orthophotos/*260115*GeoTIFF*.tiff || ls $DASH/data/bunte-geotiff/*260115*.tiff" "SETUP.md §2b"
echo "cached grids"; for d in 2025-01-22 2026-01-15 2026-11-05; do
                    chk "flight $d" "for n in zmean zmin zmax zstd count rgb; do [ -s $DER/flights/$d/\$n.tif ] || exit 1; done" "step 5"; done
                    chk "design (EP, OKD)" "[ -s $DER/design/subgrade.tif ] && [ -s $DER/design/finished.tif ]" "step 5"
)
```

Once everything reports `ok`, this smoke test loads the model exactly as the dashboard does and segments one chip
on the planned pavement. It takes about 20 s on a GPU and writes nothing:

```bash
cd $DASH && PYTHONPATH=$DASH:$DASH/tif-loader:$DASH/dashboard:$RAVEN_ROOT $RAVEN_ROOT/.pixi/envs/detect/bin/python - <<'EOF'
import os, time, numpy as np, rasterio
from tif_loader import TifSource
from raven_dashboard.road_tracking import grid
from raven_dashboard.road_tracking.analyzer import read_chip
from raven_dashboard.road_tracking.segfly3d import SegFly3DRoad
root = os.environ["RAVEN_ROOT"]
src = TifSource(f"{root}/data/raw/challenges/eyes-in-the-sky/orthophotos/K158_2026-11-05.tif")
model = SegFly3DRoad(root, source=src)
t = time.time(); print(model.load(), f"({time.time() - t:.0f} s)")
with rasterio.open(f"{root}/data/derived/design/finished.tif") as d:        # a cell on the planned pavement
    okd = d.read(1); cells = np.argwhere(np.isfinite(okd) & (okd != d.nodata)); r, c = cells[len(cells) // 2]
    E, N = d.transform * (c + 0.5, r + 0.5)
a, _, c0, _, e, f0 = src.info["transform"][:6]
x, y = (E - c0) / a, (N - f0) / e
chip = grid.Chip(2, int(x // (grid.CORE * 2)), int(y // (grid.CORE * 2)))
rgb, valid = read_chip(src, chip)
t = time.time(); out = model.segment_window(src, chip, rgb, valid, 0.3)
print(f"chip {chip.id}: {time.time() - t:.1f} s, road pixels {(out.confidence > 0).sum()}, "
      f"build states {[int(v) for v in np.unique(out.layers['state']) if v]}")
print(model.summary(2))
EOF
```

A good result prints the model message (`SegFly + 3D (segfly) on <GPU> · heights from raven ...`), a non-zero
number of road pixels, a list of build-state codes such as `10` (asphalt finished), and the areas in m².

## 7. Run

```bash
RAVEN_ROOT=$RAVEN_ROOT $DASH/scripts/dashboard_segfly3d.sh --port 8097
```

Open <http://127.0.0.1:8097/>. On a remote machine, forward port 8097 first. **SegFly + 3D** is selected in the
Model menu. Zoom in on the new road and press **B** to colour by build state. Without a raster argument, the script
uses raven's 2026-11-05 orthophoto and compares it with the January GeoTIFF if that file exists. To view another
raster, pass it as the first argument. The flight date is read from the file name; add `--raven-date YYYY-MM-DD` if
the name doesn't contain it.

## What the error messages mean

When the model is chosen in the dashboard, problems show up in the status line and the banner:

| Message contains | Fix |
|---|---|
| `needs the raven checkout` / `raven/surface_fusion.py ... not found` | step 1, or `RAVEN_ROOT` points to the wrong folder |
| `needs raven's detect environment` | start with `scripts/dashboard_segfly3d.sh` (step 2) |
| `could not load segfly from ...` | step 3, or `surface_fusion.model_dir` points to the wrong folder |
| `no cached design grids` / `no cached flight grids for <date>` | step 5 |
| `cannot tell the flight date of ...` | add `--raven-date` |
| `the raster is in ..., raven's grid in EPSG:25832` | the raster must be in EPSG:25832 |
| `segmentation failed (...)` | see the server log in the terminal; out of GPU memory: close other GPU jobs |
