"""Read the two published aggregate tables used to plan external validation."""

from __future__ import annotations

import csv
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


CITIES = {"E08000035": "Leeds", "E06000043": "Brighton and Hove"}
SOURCES = {
    "ts044.csv": (
        "https://download.ons.gov.uk/downloads/datasets/TS044/editions/2021/versions/4.csv",
        "8400a6cbe3f6fbb40440a60e4662ccda48a37d93fec2278d58779648c38158b9",
    ),
    "eb4.ods": (
        "https://assets.publishing.service.gov.uk/media/6ae0b8927b7111c482d80a37/EB4-_Existing_Domestic_Properties.ods",
        "3452a985c15109df4693d267ba0679b8a71af0529d68475bab3d1d7072bd9acb",
    ),
}
_TABLE = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"


def census_counts(path: Path) -> dict[str, dict]:
    categories = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            code = row["Lower tier local authorities Code"]
            if code not in CITIES:
                continue
            category = int(row["Accommodation type (8 categories) Code"])
            if category in categories[code]:
                raise ValueError("Duplicate census category")
            categories[code][category] = int(row["Observation"])
    result = {}
    for city in CITIES:
        counts = categories[city]
        if set(counts) != set(range(1, 9)):
            raise ValueError(f"Incomplete census table for {city}")
        result[city] = {
            "households": sum(counts.values()),
            "in_flats_maisonettes_apartments": sum(counts[key] for key in (4, 5, 6, 7)),
            "in_converted_or_shared_house_flats": counts[5],
        }
    return result


def _cells(row: ET.Element, limit: int = 13) -> list[str]:
    values = []
    for cell in row:
        if cell.tag not in {_TABLE + "table-cell", _TABLE + "covered-table-cell"}:
            continue
        repeat = int(cell.get(_TABLE + "number-columns-repeated", "1"))
        values.extend(["".join(cell.itertext()).strip()] * min(repeat, limit - len(values)))
        if len(values) == limit:
            break
    return values


def quarterly_lodgements(path: Path) -> dict[str, dict[str, int]]:
    with ZipFile(path) as archive:
        doc = ET.fromstring(archive.read("content.xml"))
    sheet = next(table for table in doc.iter(_TABLE + "table")
                 if table.get(_TABLE + "name") == "EB4_by_LA")
    result = {city: {} for city in CITIES}
    header = None
    for row in sheet.iter(_TABLE + "table-row"):
        cells = _cells(row)
        if "Local Authority Code" in cells:
            header = {label: i for i, label in enumerate(cells)}
            continue
        if header is None or len(cells) <= header["Total Number Lodgements"]:
            continue
        city = cells[header["Local Authority Code"]]
        if city not in CITIES:
            continue
        quarter = cells[header["Quarter"]]
        if not quarter or "/" not in quarter:
            continue
        total = int(cells[header["Total Number Lodgements"]].replace(",", ""))
        if quarter in result[city]:
            raise ValueError(f"Duplicate EB4 row for {city} {quarter}")
        result[city][quarter] = total
    return result


def public_feasibility(folder: Path) -> dict:
    for name, (_, expected) in SOURCES.items():
        if sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Public source version mismatch: {name}")
    census = census_counts(folder / "ts044.csv")
    quarters = quarterly_lodgements(folder / "eb4.ods")
    cities = {}
    for code, name in CITIES.items():
        windows = {}
        for years in (1, 2, 3):
            quarter_numbers = range(2026 * 4 + 2 - 4 * years + 1, 2026 * 4 + 3)
            keys = [f"{q // 4}/{q % 4 + 1}" for q in quarter_numbers]
            windows[f"{keys[0]}--{keys[-1]}"] = sum(quarters[code][q] for q in keys)
        cities[code] = {"name": name, "census_2021": census[code],
                        "existing_domestic_epc_lodgements": windows}
    return {"sources": {name: {"url": url, "sha256": digest}
                        for name, (url, digest) in SOURCES.items()},
            "cities": cities, "unit_epc": "lodgements, including repeat certificates"}
