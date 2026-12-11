#!/bin/bash
#SBATCH --job-name=p4x-fit
#SBATCH --account=kcl
#SBATCH --partition=cpu,interruptible_cpu
#SBATCH --constraint=zen2|zen3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-31%12
#SBATCH --output=logs/fit-%A_%a.out
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?submit in project workspace}"
code=${1:?provide immutable code directory}
export PYTHONPATH="$code/src" MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
srun --cpu-bind=cores "${CES_PYTHON:-python}" \
    "$code/scripts/fit_paper4_external.py" --root "$PWD" fit "$SLURM_ARRAY_TASK_ID"
