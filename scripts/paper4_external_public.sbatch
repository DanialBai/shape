#!/bin/bash
#SBATCH --job-name=p4x-public
#SBATCH --account=kcl
#SBATCH --partition=cpu,interruptible_cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=logs/public-%j.out
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?submit from the two-city workspace}"
export PYTHONPATH="$PWD/code/src"
"${CES_PYTHON:-python}" \
    code/scripts/run_paper4_external_preflight.py \
    --output exports/public_feasibility.json public --inputs public-inputs
sha256sum exports/public_feasibility.json
