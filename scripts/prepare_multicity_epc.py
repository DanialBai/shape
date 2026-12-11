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

from property_energy.data_prep.cities import CITY_SPECS, select_city_specs
from property_energy.data_prep.config import SplitRules
from property_energy.data_prep.multicity import prepare_multicity_epc


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare city-isolated EPC cohorts for six-city evaluation."
        )
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            PROJECT_ROOT
            / "outputs"
            / "prepared_data"
            / "multicity_building_grouped_v1"
        ),
    )
    parser.add_argument(
        "--cities",
        nargs="+",
        default=[city.slug for city in CITY_SPECS],
        choices=[city.slug for city in CITY_SPECS],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cities = select_city_specs(args.cities)
    result = prepare_multicity_epc(
        data_root=args.data_root,
        output_root=args.output_dir,
        city_specs=cities,
        split_rules=SplitRules(seed=args.seed),
        resume=args.resume,
        enforce_expected_profile=True,
    )
    print(
        json.dumps(
            {
                "output_root": str(result.output_root.resolve()),
                "cities": result.summary["city_slug"].tolist(),
                "aggregate_stage_counts": {
                    column: int(result.summary[column].sum())
                    for column in (
                        "raw_certificates",
                        "out_of_scope_certificates",
                        "in_scope_certificates",
                        "selected_latest",
                        "removed_invalid_latest",
                        "eligible_latest",
                    )
                },
                "cross_city_overlaps": result.source_overlaps,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
