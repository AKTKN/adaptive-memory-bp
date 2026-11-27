#!/usr/bin/env bash
#PBS -N bb72-memory
#PBS -q workq
#PBS -l nodes=1:ppn=96
#PBS -j oe
set -euo pipefail
cd "${PBS_O_WORKDIR:?Submit with qsub from the repository root}"
: "${BB_OUT:?Set BB_OUT to a persistent experiment or scratch directory}"
exec ./scripts/run_bb72.sh "${BB_CONFIG:-configs/bb72.yaml}" "$BB_OUT" "${BB_STAGE:-all}"
