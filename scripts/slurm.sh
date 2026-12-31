#!/usr/bin/env bash
#SBATCH --job-name=waves
#SBATCH --array=0-14
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# Supply input, output and grouping options to sbatch. The Python environment
# must be active on the compute node. Array indices are zero-based.
if [[ -n "${SIF:-}" ]]; then
  apptainer exec --nv "$SIF" python -m iwaves run --device cuda --job "$SLURM_ARRAY_TASK_ID" "$@"
else
  python -m iwaves run --device cuda --job "$SLURM_ARRAY_TASK_ID" "$@"
fi
