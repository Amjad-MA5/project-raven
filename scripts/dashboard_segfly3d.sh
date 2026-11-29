#!/usr/bin/env bash
# Start the dashboard with the raven engine's "SegFly + 3D" road model listed first in the Model menu.
#   scripts/dashboard_segfly3d.sh                          the K158 2026-11-05 orthophoto vs 2026-01-15
#   scripts/dashboard_segfly3d.sh --port 8098
#   scripts/dashboard_segfly3d.sh other.tif --raven-date 2026-01-15 --port 8098
#   RAVEN_ROOT=/path/to/project-raven scripts/dashboard_segfly3d.sh
#
# SegFly + 3D runs raven's surface fusion (branch danny) on every chip: SegFly-Firefly material at ~2.5 cm/px,
# crossed with the cleaned flight height against the EP/OKD design. It needs, in the raven checkout:
#   - its pixi `detect` environment (PyTorch):           pixi install -e detect
#   - the cached grids from `pixi run python -m raven ingest` (data/derived/)
#   - the SegFly-Firefly and DINOv3 clones under surface_fusion.model_dir (config/raven.yaml)
# The dashboard itself runs in that same environment; nothing is written to disk.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAVEN="$(cd "${RAVEN_ROOT:-$ROOT/../project-raven}" 2>/dev/null && pwd)" || {
  echo "raven checkout not found: set RAVEN_ROOT=/path/to/project-raven" >&2; exit 1; }
PIXI="$(command -v pixi || echo "$HOME/.pixi/bin/pixi")"
[[ -x "$PIXI" ]] || { echo "pixi not found" >&2; exit 1; }
[[ -f "$RAVEN/raven/surface_fusion.py" ]] || { echo "$RAVEN has no raven/surface_fusion.py (branch danny?)" >&2; exit 1; }

ARGS=("$@")
has_raster=0 has_before=0 prev=""
for arg in "$@"; do              # a raster given as the first positional argument (not the value of an option)
  [[ ( "$arg" == *.tif || "$arg" == *.tiff ) && "$prev" != --* ]] && has_raster=1
  [[ "$arg" == --before* ]] && has_before=1
  prev="$arg"
done
if [[ $has_raster == 0 && ! -d "$ROOT/data/bunte-geotiff" ]]; then
  # no raster given and no dashboard copy: use the orthophotos raven already has
  ORTHO="$RAVEN/data/raw/challenges/eyes-in-the-sky/orthophotos"
  LATEST="$ORTHO/K158_2026-11-05.tif"
  EARLIER="$ORTHO/24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff"
  [[ -f "$LATEST" ]] || { echo "no orthophoto: pass one, or put the K158 TIFFs in data/bunte-geotiff/" >&2; exit 1; }
  ARGS=("$LATEST" "${ARGS[@]}")
  [[ $has_before == 0 && -f "$EARLIER" ]] && ARGS+=(--before "$EARLIER")
fi

export PYTHONPATH="$ROOT:$ROOT/tif-loader:$ROOT/dashboard:$RAVEN${PYTHONPATH:+:$PYTHONPATH}"
exec "$PIXI" run --manifest-path "$RAVEN/pixi.toml" -e detect python -m raven_dashboard --raven "$RAVEN" "${ARGS[@]}"
