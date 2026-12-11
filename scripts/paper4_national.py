"""Cluster stages of the Paper 4 national study.

Before any rating is read: split and sealing, verification, authority catalogue, pair inventories
and their aggregate. After the author's go decision: preparation with earlier ratings, local and
shared fits, and the export of forecasts. Ratings lodged from 1 October 2023 stay sealed here."""

import argparse
import json
import traceback
from pathlib import Path

import pandas as pd

from property_energy.external_validation.prepare import digest, write_json, write_once


def after_go(args, root: Path) -> None:
    """Stages that follow the author's go decision: preparation with earlier ratings, fits and export."""
    fit_tasks = root / "fits" / "tasks.json"
    if args.stage == "prepare":
        from property_energy.national_validation.prepare import prepare_authority

        task = json.loads((root / "preflight" / "tasks.json").read_text(encoding="utf-8"))["tasks"][args.task]
        summary = prepare_authority(root, task["authority"], task["codes"])
        print(task["authority"], "pool", summary["pool"], "test", summary["test"], "local", summary["local_model"],
              "types", summary["modelled_types"])
    elif args.stage == "prepared":
        expected = json.loads((root / "preflight" / "tasks.json").read_text(encoding="utf-8"))["tasks"]
        summaries = [json.loads(path.read_text(encoding="utf-8"))
                     for path in sorted((root / "preparation").glob("[EW]*.json"))]
        missing = sorted({task["authority"] for task in expected} - {s["authority"] for s in summaries})
        if missing:
            raise ValueError("Preparation incomplete: " + ", ".join(missing[:10]))
        local = sorted((s for s in summaries if s["local_model"]), key=lambda s: (-s["pool"]["dwellings"], s["authority"]))
        write_json(fit_tasks, {"tasks": [s["authority"] for s in local]})
        write_json(root / "preparation" / "summary.json", {s["authority"]: s for s in summaries})
        print("authorities", len(summaries), "local models", len(local),
              "with modelled types", sum(bool(s["modelled_types"]) for s in local),
              "pool", sum(s["pool"]["dwellings"] for s in summaries),
              "test", sum(s["test"]["dwellings"] for s in summaries))
    elif args.stage == "fit":
        from property_energy.national_validation.fitting import fit_authority

        authority = json.loads(fit_tasks.read_text(encoding="utf-8"))["tasks"][args.task]
        fit_authority(root, authority)
        print(authority, "fitted and assembled")
    elif args.stage == "shared":
        from property_energy.national_validation.fitting import run_shared

        receipt = run_shared(root, args.family)
        print({key: receipt[key] for key in ("family", "fit_rows", "tune_rows", "predict_rows", "seconds")})
    else:
        from property_energy.national_validation.fitting import export

        print(export(root))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("split", "verify-split"):
        stage = stages.add_parser(name)
        stage.add_argument("--archive", type=Path, required=True)
        if name == "split":
            stage.add_argument("--key", type=Path, required=True)
            stage.add_argument("--index", type=int, required=True)
    stage = stages.add_parser("catalogue")
    stage.add_argument("--merges", type=Path)
    stages.add_parser("pairs").add_argument("--task", type=int, required=True)
    stages.add_parser("aggregate")
    stages.add_parser("prepare").add_argument("--task", type=int, required=True)
    stages.add_parser("prepared")
    stages.add_parser("fit").add_argument("--task", type=int, required=True)
    stages.add_parser("shared").add_argument("--family", required=True)
    stages.add_parser("export")
    args = parser.parse_args()
    root = args.root

    if args.stage in ("prepare", "prepared", "fit", "shared", "export"):
        after_go(args, root)
        return

    if args.stage in ("split", "verify-split"):
        from property_energy.national_validation.split import (
            certificate_members, gpg_seal, split_member, verify_split,
        )
        members = certificate_members(args.archive)
        if args.stage == "split":
            receipt = split_member(args.archive, members[args.index], root, gpg_seal(args.key))
            print({key: receipt[key] for key in ("member", "rows", "earlier_rows", "later_rows", "undated_rows",
                                                 "unassigned_rows")}, "authorities", len(receipt["authority_rows"]))
        else:
            summary = verify_split(root, members)
            write_json(root / "receipts" / "split_summary.json", summary)
            print({key: value for key, value in summary.items() if key != "authority_rows"})
        return

    from property_energy.national_validation.pairs import (
        catalogue, inventory_row, load_results, run_authority,
    )
    tasks_path = root / "preflight" / "tasks.json"
    if args.stage == "catalogue":
        receipts = [json.loads(path.read_text(encoding="utf-8"))
                    for path in sorted((root / "receipts").glob("split_[0-9]*.json"))]
        merges = json.loads(args.merges.read_text(encoding="utf-8")) if args.merges else {}
        tasks = catalogue(receipts, merges)
        write_json(tasks_path, {"merges": merges, "tasks": tasks})
        print("authorities", len(tasks), "records", sum(task["records"] for task in tasks))
    elif args.stage == "pairs":
        task = json.loads(tasks_path.read_text(encoding="utf-8"))["tasks"][args.task]
        try:
            result = run_authority(root, task["authority"], task["codes"])
        except Exception as error:
            failed = root / "preflight" / "failed" / f"{task['authority']}.json"
            failed.parent.mkdir(parents=True, exist_ok=True)
            failed.write_text(json.dumps({"authority": task["authority"], "error": type(error).__name__,
                                          "message": str(error), "trace": traceback.format_exc()}, indent=2),
                              encoding="utf-8")
            raise
        periods = result["pairs"]["periods"]
        print(task["authority"], "pool", periods["development"]["pool"], "test", periods["confirmation"]["test"])
    else:
        tasks = json.loads(tasks_path.read_text(encoding="utf-8"))["tasks"]
        results = load_results(root / "preflight" / "authorities")
        done = {result["authority"] for result in results}
        table = pd.DataFrame([inventory_row(result) for result in results]).sort_values("authority")
        folder = root / "preflight"
        write_once(folder / "authority_inventory.csv", table.to_csv(index=False, lineterminator="\n").encode())
        write_json(folder / "authority_reports.json", {result["authority"]: result for result in results})
        write_json(folder / "aggregate.json", {
            "authorities_expected": len(tasks), "authorities_done": len(results),
            "missing": sorted(task["authority"] for task in tasks if task["authority"] not in done),
            "inventory_sha256": digest(folder / "authority_inventory.csv"),
            "reports_sha256": digest(folder / "authority_reports.json")})
        print("authorities", len(results), "of", len(tasks))


if __name__ == "__main__":
    main()
