#!/usr/bin/env bash
# Start the dashboard with Danny's road-marking detector running in the background on both surveys.
#   scripts/dashboard_detector.sh                    K158 2026-11-05 vs 2026-01-15, detector on both, port 8097
#   scripts/dashboard_detector.sh --port 8098
#   RAVEN_ROOT=/path/to/project-raven scripts/dashboard_detector.sh
#
# Needs, in the raven checkout (branch danny):
#   - its pixi `detect` environment (ultralytics + PyTorch):  pixi install -e detect
#   - detection/roadmarks (the detector package)
#   - the weights outputs/detection/runs/v2_n_bal/weights/best.pt   (or set MARKS_WEIGHTS)
# Road map: by default `live`, the road the dashboard's selected segmentation model (SAM 3, ...) has found so
# far; the detector scans only there and follows it as it grows. MARKS_ROI=<raster or polygons> (and
# MARKS_ROI_EARLIER) use a fixed file instead, e.g. outputs/segmentation/latest/pavement.tif as in the batch
# detections (outputs/detection/detections/dated/).
# Results stay in memory; nothing is written to disk.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAVEN="$(cd "${RAVEN_ROOT:-$ROOT/../project-raven}" 2>/dev/null && pwd)" || {
  echo "raven checkout not found: set RAVEN_ROOT=/path/to/project-raven" >&2; exit 1; }
PIXI="$(command -v pixi || echo "$HOME/.pixi/bin/pixi")"
[[ -x "$PIXI" ]] || { echo "pixi not found" >&2; exit 1; }
[[ -f "$RAVEN/detection/roadmarks/__init__.py" ]] || { echo "$RAVEN has no detection/roadmarks (branch danny?)" >&2; exit 1; }

ORTHO="$RAVEN/data/raw/challenges/eyes-in-the-sky/orthophotos"
LATEST="${MARKS_LATEST:-$ORTHO/K158_2026-11-05.tif}"
EARLIER="${MARKS_EARLIER:-$ORTHO/24_0698_VerlegungK158_260115_Bestand_GeoTIFF_ETRS89_UTM_zone_32N.tiff}"
WEIGHTS="${MARKS_WEIGHTS:-$RAVEN/outputs/detection/runs/v2_n_bal/weights/best.pt}"
ROI_LATEST="${MARKS_ROI:-live}"                  # live: the dashboard's own road segmentation
ROI_EARLIER="${MARKS_ROI_EARLIER:-}"             # empty: the same road map

for f in "$LATEST" "$WEIGHTS"; do
  [[ -f "$f" ]] || { echo "missing: $f" >&2; exit 1; }
done
[[ "$ROI_LATEST" == live || -f "$ROI_LATEST" ]] || { echo "missing: $ROI_LATEST" >&2; exit 1; }
ARGS=("$LATEST" --marks-weights "$WEIGHTS" --marks-roi "$ROI_LATEST" --roadmarks "$RAVEN/detection")
if [[ -f "$EARLIER" ]]; then
  ARGS+=(--before "$EARLIER")
  if [[ -n "$ROI_EARLIER" ]]; then ARGS+=(--marks-roi-earlier "$ROI_EARLIER"); fi
fi

export PYTHONPATH="$ROOT:$ROOT/tif-loader:$ROOT/dashboard${PYTHONPATH:+:$PYTHONPATH}"
exec "$PIXI" run --manifest-path "$RAVEN/pixi.toml" -e detect python -m raven_dashboard "${ARGS[@]}" "$@"
