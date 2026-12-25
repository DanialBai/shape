#!/bin/bash
#SBATCH --job-name=p4s
#SBATCH --partition=cpu
#SBATCH --constraint=zen2|zen3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Submit in the supplement namespace: sbatch [--array=...] <this file> <code directory> <national namespace> <stage>
set -euo pipefail
umask 007
cd "${SLURM_SUBMIT_DIR:?submit in the supplement namespace}"
code=${1:?provide the code directory}
national=${2:?provide the national namespace}
stage=${3:?provide the stage}
export PYTHONPATH="$code/src" MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
task=()
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then task=(--task "$SLURM_ARRAY_TASK_ID"); fi
srun --cpu-bind=cores "${CES_PYTHON:-python}" \
    "$code/scripts/paper4_national_supplement.py" --national "$national" --root "$PWD" "$stage" "${task[@]}"
