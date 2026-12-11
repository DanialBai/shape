#!/bin/bash
#SBATCH --job-name=p4n-shared
#SBATCH --account=kcl
#SBATCH --partition=cpu
#SBATCH --constraint=zen2|zen3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=48:00:00
#SBATCH --output=logs/shared-%j.out
set -euo pipefail
umask 007
cd "${SLURM_SUBMIT_DIR:?submit in the study namespace}"
code=${1:?provide the code directory}
family=${2:?provide the model family}
export PYTHONPATH="$code/src" MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
srun --cpu-bind=cores "${CES_PYTHON:-python}" \
    "$code/scripts/paper4_national.py" --root "$PWD" shared --family "$family"
