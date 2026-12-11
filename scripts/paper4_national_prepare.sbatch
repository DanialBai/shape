#!/bin/bash
#SBATCH --job-name=p4n-prep
#SBATCH --account=kcl
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/prepare-%A_%a.out
set -euo pipefail
umask 007
cd "${SLURM_SUBMIT_DIR:?submit in the study namespace}"
code=${1:?provide the code directory}
export PYTHONPATH="$code/src" MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
srun "${CES_PYTHON:-python}" "$code/scripts/paper4_national.py" --root "$PWD" \
    prepare --task "$SLURM_ARRAY_TASK_ID"
