"""Freeze CREATE forecasts and evaluate the selected future certificate rows on the laptop."""

import argparse
from pathlib import Path

from property_energy.external_validation.evaluation import evaluate, freeze


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "evaluate"])
    parser.add_argument("--root", type=Path, default=Path("outputs/paper4_external_20261119"))
    parser.add_argument("--leeds", type=Path)
    parser.add_argument("--brighton", type=Path)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.root, Path(__file__).resolve().parents[1])
    else:
        if args.leeds is None or args.brighton is None:
            parser.error("Both local raw CSV paths are required for the registered read")
        evaluate(args.root, {"E08000035": args.leeds, "E06000043": args.brighton})
