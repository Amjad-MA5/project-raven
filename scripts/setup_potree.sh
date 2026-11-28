#!/usr/bin/env bash
# Potree setup for the K158 2026-11-05 point cloud. Re-runnable; each stage is skipped if its output exists.
#   1. prebuilt PotreeConverter 2.1.2 (official Linux release; 2.1.5 does not compile on Linux/g++14)
#   2. download K158_2026-11-05.laz (965 MB) from the gated HF dataset (needs a cached HF token)
#   3. convert to Potree 2.0 octree + generate a ready-to-use viewer page
# Output site root: $POTREE_HOME/site   (serve with scripts/serve_range.py)
set -euo pipefail
H=${POTREE_HOME:-/root/potree}; REPO=${REPO:-/root/project-raven}; NAME=K158_2026-11-05
mkdir -p "$H"; cd "$H"
log(){ echo "[$(date +%T)] $*"; }
trap 'echo "[$(date +%T)] FAILED at line $LINENO"' ERR

[ -d conv ] && chmod +x conv/PotreeConverter
if [ ! -x conv/PotreeConverter ]; then
  log "fetching PotreeConverter 2.1.2 (linux x64)"
  rm -rf conv conv_unzip && mkdir conv_unzip
  gh release download 2.1.2 -R potree/PotreeConverter -p PotreeConverter_2.1.2_x64_linux.zip -D conv_unzip --clobber
  unzip -q -o conv_unzip/PotreeConverter_2.1.2_x64_linux.zip -d conv_unzip
  mv conv_unzip/PotreeConverter_2.1.2_x64_linux conv && rm -rf conv_unzip
  chmod +x conv/PotreeConverter   # unzip drops the exec bit
fi
export LD_LIBRARY_PATH="$H/conv:${LD_LIBRARY_PATH:-}"      # bundled liblaszip.so
log "converter ok: $(conv/PotreeConverter --help 2>&1 | sed -n 2p)"

LAZ="$REPO/data/hackathon-2026/challenges/eyes-in-the-sky/pointclouds/$NAME.laz"
if [ ! -f "$LAZ" ]; then
  log "downloading $NAME.laz (965 MB)"
  pixi run --manifest-path "$REPO/pixi.toml" hf download ctrl-rwth/hackathon-2026 --repo-type dataset --local-dir "$REPO/data/hackathon-2026" \
     --include "challenges/eyes-in-the-sky/pointclouds/$NAME.laz" > "$H/hf_download.log" 2>&1
fi
log "laz: $(stat -c %s "$LAZ") bytes"

FIXED="$H/work/$NAME.bbfix.laz"   # header bbox in the source is slightly too small -> PotreeConverter aborts
if [ ! -f "$FIXED" ]; then
  log "repairing LAZ header bbox (copy; original untouched)"
  mkdir -p "$H/work"
  pixi run --manifest-path "$REPO/pixi.toml" python "$REPO/scripts/repair_las_bbox.py" "$LAZ" "$FIXED.tmp" > "$H/repair.log" 2>&1 && mv "$FIXED.tmp" "$FIXED"
fi
if [ ! -f "$H/site/pointclouds/$NAME/metadata.json" ]; then
  log "converting (2 CPUs; this is the slow step)"
  rm -rf "$H/site"
  conv/PotreeConverter "$FIXED" -o "$H/site" -p "$NAME" --title "K158 2026-11-05" > "$H/convert.log" 2>&1
fi
log "site: $(du -sh "$H/site" | cut -f1) | $(ls "$H/site" | tr '\n' ' ')"
log "octree files: $(ls -la "$H/site/pointclouds/$NAME" | awk 'NR>1{printf "%s(%s) ", $9, $5}')"
log "DONE"
