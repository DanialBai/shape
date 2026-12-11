"""Fit and assemble the registered two-authority models on CREATE."""

import argparse
from pathlib import Path

from property_energy.external_validation.fitting import TASKS, assemble, run_task


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--root", type=Path, required=True)
    stages = args.add_subparsers(dest="stage", required=True)
    job = stages.add_parser("fit")
    job.add_argument("task", type=int, choices=range(len(TASKS)))
    stages.add_parser("assemble")
    p = args.parse_args()
    if p.stage == "fit":
        run_task(p.root, p.task)
    else:
        assemble(p.root)
