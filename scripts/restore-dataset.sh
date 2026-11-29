#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
dataset_dir=data/bunte-geotiff
downloaded_cache="$dataset_dir/detection/openai-cache"
detector_cache=data/detection/openai-cache

if ! command -v pixi >/dev/null 2>&1; then
    printf '%s\n' 'Install Pixi before running this script.' >&2
    exit 1
fi

pixi run hf download robotics-action-group/bunte-geotiff \
    --repo-type dataset --local-dir "$dataset_dir"

shopt -s nullglob
entries=("$downloaded_cache"/[0-9a-f][0-9a-f]/*.json)
if (( ${#entries[@]} == 0 )); then
    printf 'No OpenAI cache entries found under %s. Check that detection/openai-cache/ has been uploaded to the dataset.\n' "$downloaded_cache" >&2
    exit 1
fi

for entry in "${entries[@]}"; do
    shard_dir=${entry%/*}
    target_dir="$detector_cache/${shard_dir##*/}"
    mkdir -p -- "$target_dir"
    if [[ ! -e "$target_dir/${entry##*/}" ]]; then
        mv -- "$entry" "$target_dir/"
    fi
done

printf 'OpenAI detection cache is ready at %s.\n' "$detector_cache"
