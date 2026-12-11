#!/bin/bash
#SBATCH --job-name=p4x-assemble
#SBATCH --account=kcl
#SBATCH --partition=cpu,interruptible_cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/assemble-%j.out
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?submit in project workspace}"
code=${1:?provide immutable code directory}
export PYTHONPATH="$code/src" MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
srun "${CES_PYTHON:-python}" \
    "$code/scripts/fit_paper4_external.py" --root "$PWD" assemble
