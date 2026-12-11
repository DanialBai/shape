"""Fetch the local authority boundaries drawn in Paper 4's national maps (one-off).

Queries one ONS Open Geography Portal ArcGIS layer in British National Grid metres: the
ultra-generalised local authority districts of December 2025 in England and Wales. The response is
stored unchanged with a provenance record, and its 318 codes must equal the codes of the national
study's authority table. The file is drawn only. It is joined by authority code to authority-level
aggregates for display; it is never joined to dwellings, used as a model input or used to filter
or weight any record.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "outputs" / "figures" / "paper4_national_previews_20261123" / "external"
AUTHORITIES = ROOT / "outputs" / "paper4_national_20261121" / "exports" / "authorities.csv"
SERVICE = "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services"
FILE = "local_authority_districts.geojson"
LAYER = {
    "dataset": "Local Authority Districts (December 2025) Boundaries UK BUC (Office for National Statistics, "
               "Open Geography Portal)",
    "layer": f"{SERVICE}/Local_Authority_Districts_DEC_2025_Boundaries_UK_BUC/FeatureServer/0",
    "where": "LAD25CD LIKE 'E%' OR LAD25CD LIKE 'W%'",
    "fields": "LAD25CD,LAD25NM",
    "code_field": "LAD25CD",
}
ATTRIBUTION = ("Source: Office for National Statistics licensed under the Open Government Licence v3.0. "
               "Contains OS data (c) Crown copyright and database right 2025.")


def study_codes(path: Path = AUTHORITIES) -> list[str]:
    with path.open(encoding="utf-8", newline="") as handle:
        return sorted(row["authority"] for row in csv.DictReader(handle))


def fetch(destination: Path = DESTINATION, expected: list[str] | None = None) -> dict:
    expected = study_codes() if expected is None else sorted(expected)
    query = {"where": LAYER["where"], "outFields": LAYER["fields"], "outSR": "27700", "returnGeometry": "true",
             "f": "geojson"}
    url = f"{LAYER['layer']}/query?{urllib.parse.urlencode(query)}"
    with urllib.request.urlopen(url, timeout=300) as response:
        payload = response.read()
    collection = json.loads(payload)
    codes = sorted(feature["properties"][LAYER["code_field"]] for feature in collection["features"])
    if codes != expected:
        missing, extra = sorted(set(expected) - set(codes)), sorted(set(codes) - set(expected))
        raise ValueError(f"{FILE}: codes differ from the study's authorities (missing {missing}, extra {extra})")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / FILE).write_bytes(payload)
    record = {
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "licence": "Open Government Licence v3.0",
        "attribution": ATTRIBUTION,
        "use": "Drawn only and joined by authority code to authority-level aggregates for display; never joined to "
               "dwellings, used as a model input or used to filter or weight records",
        "files": [{
            "file": FILE,
            "dataset": LAYER["dataset"],
            "layer_url": LAYER["layer"],
            "query": query,
            "request_url": url,
            "feature_count": len(codes),
            "codes_equal_study_authorities": True,
            "sha256": hashlib.sha256(payload).hexdigest(),
        }],
    }
    (destination / "boundaries_provenance.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    arguments = parser.parse_args()
    if (arguments.destination / FILE).exists():
        raise SystemExit(f"{arguments.destination / FILE} exists; the boundaries are fetched once")
    record = fetch(arguments.destination)
    print(json.dumps({item["file"]: {"features": item["feature_count"], "sha256": item["sha256"]}
                      for item in record["files"]}, indent=2))


if __name__ == "__main__":
    main()
