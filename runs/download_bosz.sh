#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
data_root="${STELLAR_DATA_DIR:-${repo_root}/data}"
raw_dir="${data_root}/bosz/raw"
scripts_dir="${raw_dir}/scripts"

mkdir -p "$raw_dir"
BOSZ_DOWNLOAD_SCRIPTS_DIR="$scripts_dir" bash "$repo_root/scripts/get_scripts_bosz.sh"
cd "$repo_root"
uv run scripts/download_all_bosz.py \
    --scripts-dir "$scripts_dir" \
    --output-dir "$raw_dir" \
    "$@"
