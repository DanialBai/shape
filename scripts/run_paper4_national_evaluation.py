"""Laptop stages of the Paper 4 national study: freeze, one-time unsealing and evaluation.

Each stage appends its event to the study ledger. The unsealing decrypts the sealed later ratings
with the private key held on this laptop and keeps only the registered follow-up certificates."""

import argparse
from pathlib import Path

from property_energy.external_validation.prepare import digest
from property_energy.national_validation import evaluation, ledger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("freeze")
    stages.add_parser("unseal").add_argument("--key-home", type=Path, required=True)
    stages.add_parser("evaluate")
    args = parser.parse_args()
    root, book = args.root, args.root / "ledger.json"
    kinds = [event["kind"] for event in ledger.read(book)]
    if args.stage == "freeze":
        frozen = evaluation.freeze(root, args.repo)
        if "freeze" not in kinds:
            ledger.append(book, "freeze", {"freeze_sha256": digest(root / "freeze.json"),
                                           "frozen_at_utc": frozen["frozen_at_utc"], "exports": frozen["exports"],
                                           "sealed": frozen["sealed"], "test_dwellings": frozen["test_dwellings"],
                                           "later_ratings_read": 0})
        print("frozen", frozen["frozen_at_utc"], "test dwellings", frozen["test_dwellings"])
    elif args.stage == "unseal":
        if "freeze" not in kinds:
            raise SystemExit("The freeze precedes the unsealing")
        if "unsealing_started" not in kinds:
            ledger.append(book, "unsealing_started", {"freeze_sha256": digest(root / "freeze.json")})
        outcomes = evaluation.unseal(root, evaluation.gpg_decrypt(args.key_home))
        receipt = evaluation.read_json(root / "test_access.json")
        if "unsealing_completed" not in kinds:
            ledger.append(book, "unsealing_completed", {
                "rows_requested": receipt["rows_requested"], "accepted": receipt["accepted"],
                "exclusions": receipt["exclusions"], "cache_sha256": receipt["cache_sha256"],
                "freeze_sha256": receipt["freeze_sha256"], "sealed_files_read": receipt["sealed_files_read"]})
        print("requested", len(outcomes), "accepted", int(outcomes["eligible"].sum()))
    else:
        if "unsealing_completed" not in kinds:
            raise SystemExit("The unsealing precedes the evaluation")
        summary = evaluation.evaluate(root)
        if "evaluation" not in kinds:
            ledger.append(book, "evaluation", {
                "files": summary["files"], "summary_sha256": digest(root / "results" / "summary.json"),
                "verdicts": {name: row["met"] for name, row in summary["hypotheses"].items()},
                "eligible_test_dwellings": summary["eligible_test_dwellings"]})
        for name, row in summary["hypotheses"].items():
            print(name, "met" if row["met"] else "not met", row["found_difference"],
                  f"({row['found_lo']:.0f} to {row['found_hi']:.0f})", "nominations", row["nominations"])


if __name__ == "__main__":
    main()
