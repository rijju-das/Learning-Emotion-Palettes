#!/usr/bin/env bash
# Run INSIDE an allocated GPU node with the project's working Python environment.
# No scheduler partition or conda environment is assumed.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
exec python -u -m emotion_pipeline.run_revision_evaluation "$@"
