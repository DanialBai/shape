"""Cluster stages of the supplementary national analyses of Paper 4 (registration of 2026-12-23).

Tables that use no rating of the test window, the timing probe, the fits of §5 and the export of their
forecasts. The stages read the national namespace and write to the supplement namespace only. Ratings lodged
from 1 October 2023 stay sealed on the cluster."""

import argparse
import json
from pathlib import Path

from property_energy.national_validation import supplement


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--national", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("tables", "probe", "export"):
        stages.add_parser(name)
    for name in ("pooled-without", "donors", "pool", "regional"):
        stages.add_parser(name).add_argument("--task", type=int, required=True)
    args = parser.parse_args()
    national, root = args.national.resolve(), args.root.resolve()
    if national == root or national in root.parents:
        raise SystemExit("The supplement writes to its own namespace")

    if args.stage == "tables":
        manifest = supplement.build_tables(national, root)
        print({key: manifest[key] for key in ("authorities", "donors", "pools")}, manifest["frames"])
        return
    if args.stage == "export":
        manifest = supplement.export(national, root)
        print(json.dumps(manifest, indent=2))
        return
    frames = supplement.checked_frames(national, root)
    if args.stage == "probe":
        for line in supplement.probe(national, root, frames)["timings"]:
            print(line)
    elif args.stage == "pooled-without":
        for family in supplement.FAMILIES:
            receipt = supplement.run_pooled_without(root, family, args.task, frames)
            print({key: receipt[key] for key in ("arm", "fold", "family", "fit_rows", "predict_rows", "seconds")})
    elif args.stage == "donors":
        for receipt in supplement.run_donor_batch(national, root, args.task, frames):
            print({key: receipt[key] for key in ("donor", "family", "fit_rows", "own_max_abs_difference", "seconds")})
    elif args.stage == "pool":
        size, replicate = supplement.POOLS[args.task]
        for family in supplement.FAMILIES:
            receipt = supplement.run_pool(root, family, size, replicate, frames)
            print({key: receipt[key] for key in ("arm", "size", "replicate", "family", "fit_rows", "seconds")})
    else:
        regions = sorted(supplement.read_table(root, "authorities.csv")["region"].unique())
        for family in supplement.FAMILIES:
            receipt = supplement.run_regional(root, family, regions[args.task], frames)
            print({key: receipt[key] for key in ("arm", "region", "family", "fit_rows", "predict_rows", "seconds")})


if __name__ == "__main__":
    main()
