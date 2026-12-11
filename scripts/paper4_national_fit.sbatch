#!/bin/bash
#SBATCH --job-name=p4n-fit
#SBATCH --account=kcl
#SBATCH --partition=cpu
#SBATCH --constraint=zen2|zen3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/fit-%A_%a.out
set -euo pipefail
umask 007
cd "${SLURM_SUBMIT_DIR:?submit in the study namespace}"
code=${1:?provide the code directory}
export PYTHONPATH="$code/src" MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
srun --cpu-bind=cores "${CES_PYTHON:-python}" \
    "$code/scripts/paper4_national.py" --root "$PWD" fit --task "$SLURM_ARRAY_TASK_ID"
