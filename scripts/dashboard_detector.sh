#!/usr/bin/env bash
# Start the dashboard with the road-marking detector running in the background on both surveys.
#   scripts/dashboard_detector.sh                    K158 2026-11-05 vs 2026-01-15, detector on both, port 8097
#   scripts/dashboard_detector.sh --port 8098        (or: pixi run -e detect dashboard-detector --port 8098)
#
# Code and environment come from this repository (dashboard/, tif-loader/, detection/roadmarks, pixi `detect`).
# Two kinds of files are never committed and must be put in place:
#   - the orthophotos under data/ (data/bunte-geotiff/ or data/raw/challenges/eyes-in-the-sky/orthophotos/),
#     or MARKS_LATEST / MARKS_EARLIER
#   - the detector weights data/detection/weights/arrows-v2.pt (YOLO11n arrows, 5 cm), or MARKS_WEIGHTS
# PYTHON=/path/to/python runs an existing environment that has the detect packages instead of pixi's.
#
# Road map: by default `live`, the road the dashboard's selected segmentation model (SAM 3, ...) has found so far;
# the detector scans only there and follows it as it grows. SAM 3 needs Hugging Face access to facebook/sam3
# (pixi run hf auth login). MARKS_ROI=<raster or polygons> (and MARKS_ROI_EARLIER) use a fixed file instead.
# Results stay in memory; nothing is written to disk.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ -f "$ROOT/detection/roadmarks/__init__.py" ]] || { echo "no detection/roadmarks in $ROOT" >&2; exit 1; }

first() { for f in "$@"; do [[ -f "$f" ]] && { echo "$f"; return; }; done; echo "${1:-}"; }
A="$ROOT/data/bunte-geotiff"
B="$ROOT/data/raw/challenges/eyes-in-the-sky/orthophotos"
LATEST="${MARKS_LATEST:-$(first "$A"/*261105*GeoTIFF*.tif* "$B"/K158_2026-11-05.tif "$B"/*261105*GeoTIFF*.tif*)}"
EARLIER="${MARKS_EARLIER:-$(first "$A"/*260115*GeoTIFF*.tif* "$B"/*260115*GeoTIFF*.tif* "$B"/K158_2026-01-15.tif)}"
WEIGHTS="${MARKS_WEIGHTS:-$ROOT/data/detection/weights/arrows-v2.pt}"
ROI_LATEST="${MARKS_ROI:-live}"                  # live: the dashboard's own road segmentation
ROI_EARLIER="${MARKS_ROI_EARLIER:-}"             # empty: the same road map

[[ -f "$LATEST" ]] || { echo "latest orthophoto not found under data/ (set MARKS_LATEST)" >&2; exit 1; }
[[ -f "$WEIGHTS" ]] || { echo "detector weights not found: $WEIGHTS (set MARKS_WEIGHTS)" >&2; exit 1; }
[[ "$ROI_LATEST" == live || -f "$ROI_LATEST" ]] || { echo "missing: $ROI_LATEST" >&2; exit 1; }

ARGS=("$LATEST" --marks-weights "$WEIGHTS" --marks-roi "$ROI_LATEST" --roadmarks "$ROOT/detection")
if [[ -f "$EARLIER" ]]; then
  ARGS+=(--before "$EARLIER")
  if [[ -n "$ROI_EARLIER" ]]; then ARGS+=(--marks-roi-earlier "$ROI_EARLIER"); fi
fi

export PYTHONPATH="$ROOT/dashboard:$ROOT/tif-loader:$ROOT/detection:$ROOT/processing-api${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${PYTHON:-}" ]]; then                    # an existing environment
  exec "$PYTHON" -m raven_dashboard "${ARGS[@]}" "$@"
fi
if [[ -n "${PIXI_ENVIRONMENT_NAME:-}" ]]; then     # already inside pixi (pixi run -e detect dashboard-detector)
  exec python -m raven_dashboard "${ARGS[@]}" "$@"
fi
PIXI="$(command -v pixi || echo "$HOME/.pixi/bin/pixi")"
[[ -x "$PIXI" ]] || { echo "pixi not found (or set PYTHON=/path/to/python)" >&2; exit 1; }
exec "$PIXI" run --manifest-path "$ROOT/pixi.toml" -e detect python -m raven_dashboard "${ARGS[@]}" "$@"
