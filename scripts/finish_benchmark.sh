#!/usr/bin/env bash
#SBATCH --job-name=waves-finish
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
# Launch from the repository root. This is one sequential job, never an array.
set -euo pipefail
umask 077
usage() {
    echo "Usage: bash scripts/finish_benchmark.sh [--sif IMAGE] DATA ORIGINAL_RUN [--all-50] [--dry-run] [--groups CSV]"
    echo "  --all-50  Keep the completed original study and 50-pass job 0. Finish the 50-pass study and compare both."
}
if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    echo "Submit this launcher once without --array." >&2
    exit 2
fi
if [[ ! -f scripts/finish_benchmark.py ]]; then
    echo "Start in the Interpretable_waveforms repository root." >&2
    exit 2
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1

image=
if [[ ${1:-} == --sif ]]; then
    image="${2:?missing SIF image}"
    shift 2
fi
if [[ $# -lt 2 ]]; then usage >&2; exit 2; fi
data=$(cd "$1" && pwd -P)
out=$(cd "$2" && pwd -P)
shift 2
cmd=(python -u -m scripts.finish_benchmark --data "$data" --out "$out" "$@")
if [[ -z $image ]]; then
    # The interactive TUEV terminal already has the container's interpreter.
    exec "${cmd[@]}"
fi
if command -v singularity >/dev/null; then
    runtime=singularity
elif command -v apptainer >/dev/null; then
    runtime=apptainer
else
    echo "Load Singularity or Apptainer on the allocated node." >&2
    exit 2
fi
# The long run is a sibling of the existing run. Mount their parent once.
parent=$(dirname "$out")
bind=(--bind "$parent")
for path in "$(pwd -P)" "$data"; do
    if [[ $path != "$parent" && $path != "$parent/"* ]]; then
        bind+=(--bind "$path")
    fi
done
exec "$runtime" exec --nv "${bind[@]}" "$image" "${cmd[@]}"
