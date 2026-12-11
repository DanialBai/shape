"""Build the national screening results by rural urban class of the authority.

Computed after the unsealing (docs/superpowers/specs/2026-12-07-paper4-national-urban-rural.md). The
script checks the freeze, reproduces the stored national contrasts and every authority's stored counts,
and only then writes the class table, the table fragment and a manifest. With --publish it copies the
fragment and two Supplementary Data files to the Writing repository.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from property_energy.external_validation.prepare import digest
from property_energy.national_validation import urban_rural
from property_energy.national_validation.evaluation import PRIMARY, read_json

ROOT = Path(__file__).resolve().parents[1]
NATIONAL = ROOT / "outputs" / "paper4_national_20261121"
OUTPUT = ROOT / "outputs" / "paper4_national_urban_rural_20261207"
WRITING = ROOT.parent / "Writing" / "paper4"
LOOKUP = "external/rural_urban_classification.json"
SPECIFICATION = ROOT / "docs" / "superpowers" / "specs" / "2026-12-07-paper4-national-urban-rural.md"
PUBLISHED = {"national_urban_rural.tex": "si_tables/national_urban_rural.tex",
             "urban_rural.csv": "supplementary_data/national_urban_rural.csv",
             "authority_classes.csv": "supplementary_data/national_authority_rural_urban.csv"}


def build(national: Path, output: Path, lookup: Path, draws: int | None) -> dict:
    frozen = read_json(national / "freeze.json")
    draws = frozen["resamples"] if draws is None else draws
    authorities = pd.read_csv(national / "exports" / "authorities.csv", keep_default_na=False)
    assigned = urban_rural.classes(urban_rural.lookup_frame(lookup), authorities)
    members = frozen["analysis_sets"][urban_rural.ANALYSIS_SET]
    results = urban_rural.evaluate_members(urban_rural.load_rows(national), members, draws)
    table = urban_rural.class_table(results, assigned)
    checks = urban_rural.reproduce(table, results, national, intervals=draws == frozen["resamples"])
    output.mkdir(parents=True, exist_ok=True)
    assigned.to_csv(output / "authority_classes.csv", index=False, lineterminator="\n")
    table.to_csv(output / "urban_rural.csv", index=False, lineterminator="\n")
    (output / "national_urban_rural.tex").write_bytes(urban_rural.table_tex(table).encode("utf-8"))
    manifest = {
        "label": "computed after the unsealing; descriptive, no registered criterion",
        "specification": {"file": SPECIFICATION.name, "sha256": digest(SPECIFICATION)},
        "setting": {**PRIMARY, "analysis_set": urban_rural.ANALYSIS_SET, "authorities": len(members),
                    "resamples": draws},
        "inputs": {"freeze.json": digest(national / "freeze.json"),
                   "results/contrasts.csv": digest(national / "results" / "contrasts.csv"),
                   "results/screening_by_authority.csv": digest(national / "results" / "screening_by_authority.csv"),
                   "classification": digest(lookup)},
        "recoded_districts": urban_rural.RECODED,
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
    parser.add_argument("--lookup", type=Path, default=None)
    parser.add_argument("--draws", type=int, default=None)
    parser.add_argument("--publish", action="store_true")
    arguments = parser.parse_args()
    lookup = arguments.lookup or OUTPUT / LOOKUP
    if (arguments.output / "manifest.json").exists():
        manifest = read_json(arguments.output / "manifest.json")
    else:
        manifest = build(arguments.national, arguments.output, lookup, arguments.draws)
    if arguments.publish:
        manifest["published"] = publish(arguments.output, WRITING)
        (arguments.output / "publication.json").write_text(json.dumps(manifest["published"], indent=2) + "\n",
                                                           encoding="utf-8")
    print(json.dumps({"checks": manifest["checks"], "outputs": manifest["outputs"]}, indent=2))
    print(pd.read_csv(arguments.output / "urban_rural.csv").to_string(index=False))


if __name__ == "__main__":
    main()
