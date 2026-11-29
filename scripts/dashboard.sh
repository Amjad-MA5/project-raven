#!/usr/bin/env bash
# Set up and start the K158 dashboard in one go (safe to re-run: every step is skipped when already done).
#   scripts/dashboard.sh --download-data download both default K158 orthophotos, then start on port 8097
#   scripts/dashboard.sh --port 8098     use existing data and start on port 8098
#   SKIP_START=1 scripts/dashboard.sh --download-data    install and fetch data without starting
# Needs: Linux, a CUDA 12+ driver, and a Hugging Face login with access to svaichu/bunte-geotiff and facebook/sam3.
# Set OPENAI_API_KEY before starting if you want to use the optional OpenAI Vision provider.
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

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

REPO="svaichu/bunte-geotiff"
DATA="data/bunte-geotiff"
FILES=(
  "24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
  "24_0698_VerlegungK158_261105_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
)

step() { printf '\n==> %s\n' "$*"; }

# 1. pixi
export PATH="$HOME/.pixi/bin:$HOME/.local/bin:$PATH"
if ! command -v pixi >/dev/null 2>&1; then
  step "installing pixi"
  curl -fsSL https://pixi.sh/install.sh | bash
fi
echo "pixi $(pixi --version | awk '{print $2}')"

# 1b. Codex CLI
if ! command -v codex >/dev/null 2>&1; then
  step "installing the Codex CLI"
  curl -fsSL https://chatgpt.com/codex/install.sh | sh
fi

# 2. environments (default for hf, sam3 for the dashboard)
step "installing the sam3 environment (first run downloads several GB)"
pixi install -e sam3

# 3. Hugging Face login
step "checking the Hugging Face login"
if ! pixi run hf auth whoami >/dev/null 2>&1; then
  echo "not logged in; paste a token with access to $REPO and facebook/sam3"
  pixi run hf auth login
fi
pixi run hf auth whoami | head -1

# 4. data (git-ignored; do not commit or publish it)
if [[ "$DOWNLOAD_DATA" == "1" ]]; then
  step "fetching the two default orthophotos into $DATA/"
  for file in "${FILES[@]}"; do
    if [[ -f "$DATA/$file" ]]; then
      echo "already present: $file"
    else
      pixi run hf download "$REPO" --repo-type dataset --local-dir "$DATA" --include "$file"
    fi
  done
elif [[ "${SKIP_START:-0}" != "1" ]]; then
  missing=0
  for file in "${FILES[@]}"; do
    if [[ ! -f "$DATA/$file" ]]; then
      echo "missing $DATA/$file"
      missing=1
    fi
  done
  if [[ "$missing" == "1" ]]; then
    echo "Download the default TIFFs with: scripts/dashboard.sh --download-data" >&2
    exit 1
  fi
else
  echo "data download skipped; pass --download-data to fetch the default TIFFs"
fi

# 5. start
if [[ "${SKIP_START:-0}" == "1" ]]; then
  step "setup done (SKIP_START=1); start later with: pixi run dashboard"
  exit 0
fi
step "starting the dashboard (forward the port to open it remotely; Ctrl-C stops)"
exec pixi run dashboard "${DASHBOARD_ARGS[@]}"
