"""Build the review places that change between strategies of the national test.

Computed after the unsealing (docs/superpowers/specs/2026-12-10-paper4-review-list-turnover.md). The
script checks the freeze, reproduces every authority's stored test homes and nominations, and only
then writes the table, the table fragment and a manifest. It does not read the later ratings. With
--publish it copies the fragment and two Supplementary Data files to the Writing repository.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from property_energy.external_validation.prepare import digest
from property_energy.national_validation import list_turnover
from property_energy.national_validation.evaluation import PRIMARY, read_json

ROOT = Path(__file__).resolve().parents[1]
NATIONAL = ROOT / "outputs" / "paper4_national_20261121"
OUTPUT = ROOT / "outputs" / "paper4_list_turnover_20261210"
WRITING = ROOT.parent / "Writing" / "paper4"
SPECIFICATION = ROOT / "docs" / "superpowers" / "specs" / "2026-12-10-paper4-review-list-turnover.md"
PUBLISHED = {"national_turnover.tex": "si_tables/national_turnover.tex",
             "turnover.csv": "supplementary_data/national_list_turnover.csv",
             "authority_turnover.csv": "supplementary_data/national_authority_list_turnover.csv"}


def build(national: Path, output: Path, draws: int | None) -> dict:
    frozen = read_json(national / "freeze.json")
    draws = frozen["resamples"] if draws is None else draws
    sets = {name: frozen["analysis_sets"][name] for name in ("N1", "N2", "N3")}
    members = sorted(set().union(*sets.values()))
    if set(members) != set(sets["N1"]):
        raise ValueError("N2 and N3 must lie inside N1")
    results = list_turnover.evaluate_members(list_turnover.load_rows(national), members, draws)
    checks = list_turnover.reproduce(results, national)
    table = list_turnover.turnover_table(results, sets)
    authorities = pd.read_csv(national / "exports" / "authorities.csv", keep_default_na=False)
    per_authority = list_turnover.authority_table(results, dict(zip(authorities["authority"], authorities["label"])))
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "turnover.csv", index=False, lineterminator="\n")
    per_authority.to_csv(output / "authority_turnover.csv", index=False, lineterminator="\n")
    (output / "national_turnover.tex").write_bytes(list_turnover.table_tex(table).encode("utf-8"))
    manifest = {
        "label": "computed after the unsealing; descriptive, no registered criterion; later ratings not read",
        "specification": {"file": SPECIFICATION.name, "sha256": digest(SPECIFICATION)},
        "setting": {"family": PRIMARY["family"], "capacities_percent": sorted(table["capacity_percent"].unique().tolist()),
                    "analysis_sets": {name: len(value) for name, value in sets.items()}, "resamples": draws},
        "inputs": {"freeze.json": digest(national / "freeze.json"),
                   "exports/forecasts.parquet": digest(national / "exports" / "forecasts.parquet"),
                   "exports/test_map.parquet": digest(national / "exports" / "test_map.parquet"),
                   "results/screening_by_authority.csv": digest(national / "results" / "screening_by_authority.csv")},
        "cache_columns_read": [*list_turnover.KEYS, "eligible"],
        "checks": checks,
        "outputs": {name: digest(output / name) for name in PUBLISHED},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def publish(output: Path, writing: Path) -> dict:
    copied = {}
    for name, target in PUBLISHED.items():
        destination = writing / target
        payload = (output / name).read_bytes()
        if destination.exists() and destination.read_bytes() != payload:
            raise SystemExit(f"{destination} exists with other content")
        destination.write_bytes(payload)
        copied[target] = digest(destination)
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--national", type=Path, default=NATIONAL)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--draws", type=int, default=None)
    parser.add_argument("--publish", action="store_true")
    arguments = parser.parse_args()
    if (arguments.output / "manifest.json").exists():
        manifest = read_json(arguments.output / "manifest.json")
    else:
        manifest = build(arguments.national, arguments.output, arguments.draws)
    if arguments.publish:
        manifest["published"] = publish(arguments.output, WRITING)
        (arguments.output / "publication.json").write_text(json.dumps(manifest["published"], indent=2) + "\n",
                                                           encoding="utf-8")
    print(json.dumps({"checks": manifest["checks"], "outputs": manifest["outputs"]}, indent=2))
    print(pd.read_csv(arguments.output / "turnover.csv").to_string(index=False))


if __name__ == "__main__":
    main()
