"""Summarise the label-free national preflight on the laptop from the aggregates synced from CREATE.

It reads counts only: the split summary, the authority inventory and the per-authority reports.
It writes the national summary, the Leeds and Brighton and Hove reproduction check and the
analysis-set sizes of registration §6."""

import argparse
import json
from pathlib import Path

import pandas as pd

from property_energy.external_validation.prepare import digest, write_json
from property_energy.national_validation.pairs import SIZE_CLASSES, reproduction


TWO_CITY = {"E08000035": "leeds_preflight.json", "E06000043": "brighton_preflight.json"}


def block(rows: pd.DataFrame) -> dict:
    return {"authorities": int(len(rows)), "pool_dwellings": int(rows.pool_dwellings.sum()),
            "test_dwellings": int(rows.test_dwellings.sum()), "test_buildings": int(rows.test_buildings.sum()),
            "nominations_at_10_percent": int((rows.test_dwellings // 10).sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--two-city", type=Path, required=True)
    args = parser.parse_args()
    folder = args.folder
    aggregate = json.loads((folder / "aggregate.json").read_text(encoding="utf-8"))
    if digest(folder / "authority_inventory.csv") != aggregate["inventory_sha256"] or \
            digest(folder / "authority_reports.json") != aggregate["reports_sha256"]:
        raise ValueError("Synced preflight files differ from the cluster aggregate")
    split = json.loads((folder / "split_summary.json").read_text(encoding="utf-8"))
    table = pd.read_csv(folder / "authority_inventory.csv", keep_default_na=False)
    reports = json.loads((folder / "authority_reports.json").read_text(encoding="utf-8"))
    primary = table.loc[~table.previously_read]
    typed = primary.eligible_types.str.split("+").map(lambda parts: len([p for p in parts if p]))
    labels = [label for _, label in SIZE_CLASSES]
    checks = {code: reproduction(reports[code]["pairs"],
                                 json.loads((args.two_city / name).read_text(encoding="utf-8"))["pairs"])
              for code, name in TWO_CITY.items() if code in reports}
    tenure = [c for c in table if c.startswith("test_") and c.split("_", 1)[1] in
              ("owner_occupied", "private_rented", "social_rented", "unknown")]
    forms = ["test_house", "test_flat", "test_bungalow", "test_maisonette", "test_other"]
    summary = {
        "archive": {key: split[key] for key in ("members", "rows", "earlier_rows", "later_rows", "undated_rows",
                                                "unassigned_rows", "authority_codes", "files_verified")},
        "authorities": {"expected": aggregate["authorities_expected"], "done": aggregate["authorities_done"],
                        "missing": aggregate["missing"]},
        "all": block(table), "previously_read": block(table.loc[table.previously_read]), "primary": block(primary),
        "primary_by_size_class": {label: block(primary.loc[primary.size_class.eq(label)]) for label in labels},
        "primary_local_model": block(primary.loc[primary.local_model]),
        "primary_by_eligible_types": {str(n): block(primary.loc[typed.eq(n)]) for n in (0, 1, 2)},
        "analysis_sets": {
            "N1_local_against_register": block(primary.loc[primary.local_model]),
            "N2_type_weights": block(primary.loc[primary.local_model & typed.ge(1)]),
            "N3_shared_against_local": block(primary.loc[primary.local_model & primary.size_class.eq(labels[1])]),
            "shared_only_no_local_model": block(primary.loc[~primary.local_model])},
        "primary_test_by_type": {c.split("_", 1)[1]: int(primary[c].sum()) for c in forms},
        "primary_test_by_tenure": {c.split("_", 1)[1]: int(primary[c].sum()) for c in tenure},
        "authorities_under_200_test_dwellings": int(primary.test_dwellings.lt(200).sum()),
        "large_groups": {"groups": int(table.groups_over_500.sum()),
                         "authorities": int(table.groups_over_500.gt(0).sum()),
                         "pairs_excluded": int(table.pairs_in_groups_over_500.sum())},
        "reproduction": checks,
        "ratings_read": 0,
    }
    write_json(folder / "summary.json", summary)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
