#!/bin/bash
#SBATCH --job-name=p4n-pairs
#SBATCH --account=kcl
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/pairs-%A_%a.out
set -euo pipefail
umask 007
cd "${SLURM_SUBMIT_DIR:?submit in the study namespace}"
code=${1:?provide the code directory}
export PYTHONPATH="$code/src" MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
srun "${CES_PYTHON:-python}" "$code/scripts/paper4_national.py" --root "$PWD" \
    pairs --task "$SLURM_ARRAY_TASK_ID"
