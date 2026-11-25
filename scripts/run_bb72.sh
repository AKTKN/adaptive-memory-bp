#!/usr/bin/env bash
set -euo pipefail
if (( $# < 1 || $# > 3 )); then
  echo "Usage: $0 CONFIG.yaml [OUTPUT_DIR] [all|generate|train|validate|test|supplement|report]" >&2
  exit 2
fi
config_path=$(realpath "$1")
run_path=$(realpath -m "${2:-runs/bb72}")
stage=${3:-all}
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE
exec "${BB_PYTHON:-python}" -m membp.bb_study --config "$config_path" --out "$run_path" --stage "$stage"
