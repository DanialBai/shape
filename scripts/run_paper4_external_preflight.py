"""Paper 4 two-authority public inventory and pre-rating certificate-pair counts."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from property_energy.external_validation.public import CITIES, public_feasibility


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    public = modes.add_parser("public")
    public.add_argument("--inputs", type=Path, required=True)
    pairs = modes.add_parser("pairs")
    pairs.add_argument("--city", choices=sorted(CITIES), required=True)
    pairs.add_argument("--certificates", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "public":
        result = public_feasibility(args.inputs)
    else:
        from property_energy.external_validation.pairs import pair_counts, read_metadata

        frame, audit = read_metadata(args.certificates, args.city)
        result = {"scope": audit, "pairs": pair_counts(frame, args.city)}
    payload = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as temp:
        temp.write(payload.encode("utf-8"))
        temporary = Path(temp.name)
    try:
        try:
            os.link(temporary, args.output)
        except FileExistsError:
            if args.output.read_bytes() != temporary.read_bytes():
                raise ValueError("A different report already exists; choose a new version")
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
