#!/usr/bin/env bash
# Set up and start the K158 detection dashboard in one go (safe to re-run: every step is skipped when already done).
#   dashboard-detection/scripts/dashboard.sh --download-data   download the entire dataset (about 19 GB), start on port 8097
#   dashboard-detection/scripts/dashboard.sh --port 8098       use existing data and start on port 8098
#   SKIP_START=1 dashboard-detection/scripts/dashboard.sh --download-data    install and fetch data without starting
# Needs: Linux, a CUDA 12+ driver, and a Hugging Face login with access to robotics-action-group/bunte-geotiff.
# Detections also need model weights in data/detection/weights/<method id>.pt (see ../README.md); without them the
# dashboard starts and says that they are missing.
set -euo pipefail

DOWNLOAD_DATA=0
DASHBOARD_ARGS=()
while (($#)); do
  case "$1" in
    --download-data) DOWNLOAD_DATA=1 ;;
    --) shift; DASHBOARD_ARGS+=("$@"); break ;;
    *) DASHBOARD_ARGS+=("$1") ;;
  esac
  shift
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

REPO="robotics-action-group/bunte-geotiff"
DATA="data/bunte-geotiff"
FILES=(
  "24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
  "24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
  "roadgraph/k158_261105/road_mask.tif"
)
BUILT_ROI="data/roadgraph/k158-261105/road_mask.tif"      # a road map built here replaces the downloaded one
WEIGHTS="data/detection/weights"                           # one <method id>.pt per method

step() { printf '\n==> %s\n' "$*"; }

# 1. pixi
export PATH="$HOME/.pixi/bin:$HOME/.local/bin:$PATH"
if ! command -v pixi >/dev/null 2>&1; then
  step "installing pixi"
  curl -fsSL https://pixi.sh/install.sh | bash
fi
echo "pixi $(pixi --version | awk '{print $2}')"

# 2. environments (default for hf, detect for the dashboard)
step "installing the detect environment (first run downloads several GB)"
pixi install -e detect

# 3. Hugging Face login
step "checking the Hugging Face login"
if ! pixi run hf auth whoami >/dev/null 2>&1; then
  echo "not logged in; paste a token with access to $REPO"
  pixi run hf auth login
fi
pixi run hf auth whoami | head -1

# 4. data (git-ignored; do not commit or publish it)
if [[ "$DOWNLOAD_DATA" == "1" ]]; then
  step "fetching the entire dataset $REPO into $DATA/ (files already up to date are skipped)"
  pixi run hf download "$REPO" --repo-type dataset --local-dir "$DATA"
elif [[ "${SKIP_START:-0}" != "1" ]]; then
  missing=0
  for file in "${FILES[@]}"; do
    if [[ ! -f "$DATA/$file" && ! ( "$file" == roadgraph/* && -f "$BUILT_ROI" ) ]]; then
      echo "missing $DATA/$file"
      missing=1
    fi
  done
  if [[ "$missing" == "1" ]]; then
    echo "Download the dataset with: dashboard-detection/scripts/dashboard.sh --download-data" >&2
    exit 1
  fi
else
  echo "data download skipped; pass --download-data to fetch the dataset"
fi
compgen -G "$WEIGHTS/*.pt" >/dev/null || echo "note: no model weights in $WEIGHTS/ (or pass --weights ID=FILE); see dashboard-detection/README.md"

# 5. start
if [[ "${SKIP_START:-0}" == "1" ]]; then
  step "setup done (SKIP_START=1); start later with: pixi run dashboard-detection"
  exit 0
fi
step "starting the dashboard (forward the port to open it remotely; Ctrl-C stops)"
exec pixi run dashboard-detection "${DASHBOARD_ARGS[@]}"
