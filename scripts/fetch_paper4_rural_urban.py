"""Fetch the rural urban classification of local authority districts used by Paper 4 (one-off).

Queries one ONS Open Geography Portal table: the Rural Urban Classification (2021) of Local Authority
Districts (2024) in England and Wales. The response is stored unchanged with a provenance record. The
table is joined by authority code to authority-level results only; it is never joined to dwellings and
is no model input, filter or weight (specification of 2026-12-07).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "outputs" / "paper4_national_urban_rural_20261207" / "external"
SERVICE = "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services"
FILE = "rural_urban_classification.json"
TABLE = {
    "dataset": "Rural Urban Classification (2021) of Local Authority Districts (2024) in EW (Office for National "
               "Statistics, Open Geography Portal)",
    "layer": f"{SERVICE}/LAD24_RUC21_EW_LU/FeatureServer/0",
    "fields": "LAD24CD,LAD24NM,RUC21CD,RUC21NM,Urban_rural_flag",
    "rows": 318,
}
ATTRIBUTION = "Source: Office for National Statistics licensed under the Open Government Licence v3.0."


def fetch(destination: Path = DESTINATION) -> dict:
    query = {"where": "1=1", "outFields": TABLE["fields"], "orderByFields": "LAD24CD", "returnGeometry": "false",
             "f": "json"}
    url = f"{TABLE['layer']}/query?{urllib.parse.urlencode(query)}"
    with urllib.request.urlopen(url, timeout=300) as response:
        payload = response.read()
    rows = [feature["attributes"] for feature in json.loads(payload)["features"]]
    codes = [row["LAD24CD"] for row in rows]
    if len(rows) != TABLE["rows"] or len(set(codes)) != len(codes):
        raise ValueError(f"{FILE}: expected {TABLE['rows']} distinct districts, found {len(set(codes))}")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / FILE).write_bytes(payload)
    record = {
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "licence": "Open Government Licence v3.0",
        "attribution": ATTRIBUTION,
        "use": "Joined by authority code to authority-level results; never joined to dwellings, used as a model "
               "input or used to filter or weight records",
        "files": [{"file": FILE, "dataset": TABLE["dataset"], "layer_url": TABLE["layer"], "query": query,
                   "request_url": url, "rows": len(rows), "sha256": hashlib.sha256(payload).hexdigest()}],
    }
    (destination / "provenance.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    arguments = parser.parse_args()
    if (arguments.destination / FILE).exists():
        raise SystemExit(f"{arguments.destination / FILE} exists; the table is fetched once")
    record = fetch(arguments.destination)
    print(json.dumps({item["file"]: {"rows": item["rows"], "sha256": item["sha256"]} for item in record["files"]},
                     indent=2))


if __name__ == "__main__":
    main()
