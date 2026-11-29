#!/usr/bin/env bash
# Download the model code and weights the final pipeline needs into external/ (git-ignored, ~0.4 GB).
#   bash scripts/fetch_models.sh            # SegFly-Firefly RGB + DINOv3 code (required for `raven fuse` / `raven all`)
#   bash scripts/fetch_models.sh --segformer   # also SegFormer (Semantic Drone Dataset), only for the bake-off script
# Licences: SegFly-Firefly CC BY-NC-SA 4.0 (non-commercial); DINOv3 code under Meta's licence; SegFormer weights unstated.
# Weights are pinned by SHA-256; the download stops if a file does not match.
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=${RAVEN_MODEL_DIR:-external}
mkdir -p "$DEST"
cd "$DEST"

fetch() {  # url, file, sha256
  if [ -f "$2" ] && echo "$3  $2" | sha256sum -c --status 2>/dev/null; then echo "ok    $2"; return; fi
  echo "fetch $2"
  curl -fL --retry 3 -o "$2.part" "$1"
  echo "$3  $2.part" | sha256sum -c --status || { echo "SHA-256 mismatch for $2" >&2; rm -f "$2.part"; exit 1; }
  mv "$2.part" "$2"
}
clone() {  # url, dir   (code only; LFS objects are fetched with curl)
  [ -d "$2/.git" ] && { echo "ok    $2"; return; }
  GIT_LFS_SKIP_SMUDGE=1 git clone -q --depth 1 "$1" "$2"
}

clone https://huggingface.co/markus-42/SegFly-Firefly SegFly-Firefly
fetch https://huggingface.co/markus-42/SegFly-Firefly/resolve/main/Firefly_RGB/model.safetensors \
      SegFly-Firefly/Firefly_RGB/model.safetensors 71d74d0fb68508e515c97a09081ca6e613f9bef4dfae8fc00f0b6f3fcdf2be41
clone https://github.com/facebookresearch/dinov3 dinov3

if [ "${1:-}" = "--segformer" ]; then
  clone https://huggingface.co/deep-learning-analytics/segformer_semantic_segmentation segformer-sdd
  fetch https://huggingface.co/deep-learning-analytics/segformer_semantic_segmentation/resolve/main/pytorch_model.bin \
        segformer-sdd/pytorch_model.bin 359c9f2a41a10d40086e22de6a387a3e2698d7e1eb58a77863bb6fcd19f38e08
fi
echo "models ready in $(pwd)"
