from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from property_energy.modeling.data_roles import prepare_model_protocol
from property_energy.modeling.protocol import (
    CANONICAL_DATA_DIR,
    FOUNDATION_OUTPUT_ROOT,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze the six-model train/validation protocol."
    )
    parser.add_argument("--data-dir", type=Path, default=CANONICAL_DATA_DIR)
    parser.add_argument("--output-root", type=Path, default=FOUNDATION_OUTPUT_ROOT)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    result = prepare_model_protocol(
        data_dir=args.data_dir,
        output_root=args.output_root,
    )
    print(result.protocol_hash)


if __name__ == "__main__":
    main()
