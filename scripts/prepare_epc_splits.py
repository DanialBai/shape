from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from property_energy.data_prep import SplitRules, prepare_epc_splits


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select latest Westminster EPCs, clean invalid records, and create "
            "building-grouped 70/15/15 model splits."
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "E09000033_Westminster"
            / "certificates.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            PROJECT_ROOT
            / "outputs"
            / "prepared_data"
            / "building_grouped_v1"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    result = prepare_epc_splits(
        args.source,
        args.output_dir,
        split_rules=SplitRules(seed=args.seed),
    )
    print(
        json.dumps(
            {
                "output_dir": str(result.output_dir.resolve()),
                "source_sha256": result.source_sha256,
                "stage_counts": result.stage_counts,
                "validation": result.validation,
            },
            indent=2,
            sort_keys=True,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
