"""Prepare the locally approved two-authority model tables."""

import argparse
from pathlib import Path

from property_energy.external_validation.prepare import SOURCE_SHA, prepare


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("city", choices=sorted(SOURCE_SHA))
    args.add_argument("source", type=Path)
    args.add_argument("inventory", type=Path)
    args.add_argument("output", type=Path)
    p = args.parse_args()
    prepare(p.source, p.city, p.output, p.inventory)
