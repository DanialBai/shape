from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

import pandas as pd


_UNIT_WORDS = re.compile(r"\b(?:APARTMENT|APT|UNIT)\b")
_NON_ALNUM = re.compile(r"[^A-Z0-9]+")
_SPACE = re.compile(r"\s+")
_ADDRESS_ABBREVIATIONS = (
    (re.compile(r"\bST\b"), "STREET"),
    (re.compile(r"\bRD\b"), "ROAD"),
    (re.compile(r"\bAVE\b"), "AVENUE"),
    (re.compile(r"\bCT\b"), "COURT"),
)
_NUMBER_UNIT = re.compile(
    r"\b(?:FLAT|ROOM|MAISONETTE|STUDIO)\s+"
    r"([A-Z]\s+\d+(?:\s+\d+)*|\d+[A-Z]?)\b"
)
_LETTER_UNIT = re.compile(r"\b(?:FLAT|ROOM|MAISONETTE|STUDIO)\s+([A-Z])\b")
_FLOOR_UNIT = re.compile(
    r"\b(BASEMENT|LOWER GROUND|GROUND FLOOR|FIRST FLOOR|SECOND FLOOR|THIRD FLOOR)\b"
)


@dataclass(frozen=True)
class LatestSelection:
    latest: pd.DataFrame
    superseded: pd.DataFrame


def _clean_scalar(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def normalize_address(value: object) -> str:
    text = unicodedata.normalize("NFKC", _clean_scalar(value)).upper()
    text = _UNIT_WORDS.sub("FLAT", text)
    text = _NON_ALNUM.sub(" ", text)
    text = _SPACE.sub(" ", text).strip()
    for pattern, replacement in _ADDRESS_ABBREVIATIONS:
        text = pattern.sub(replacement, text)
    return text


def normalize_postcode(value: object) -> str:
    return normalize_address(value).replace(" ", "")


def normalize_uprn(value: object) -> str:
    text = _clean_scalar(value)
    if text.lower() in {"", "nan", "none", "<na>"}:
        return ""
    if re.fullmatch(r"\d+\.0", text):
        text = text[:-2]
    return text


def _normalize_unit_token(token: str) -> str:
    parts: list[str] = []
    for part in token.split():
        if part.isdigit():
            parts.append(str(int(part)))
        else:
            parts.append(part)
    return " ".join(parts)


def extract_unit_token(address1: object, full_address: object) -> str:
    for candidate in (normalize_address(address1), normalize_address(full_address)):
        number_match = _NUMBER_UNIT.search(candidate)
        if number_match:
            return _normalize_unit_token(number_match.group(1))
        letter_match = _LETTER_UNIT.search(candidate)
        if letter_match:
            return letter_match.group(1)
        floor_match = _FLOOR_UNIT.search(candidate)
        if floor_match:
            return floor_match.group(1)
    return ""


def build_dwelling_identity(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "source_row_number",
        "certificate_number",
        "address1",
        "address2",
        "address3",
        "address",
        "postcode",
        "uprn",
        "inspection_date",
        "lodgement_datetime",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("Missing identity columns: " + ", ".join(missing))

    result = frame.copy()
    result["uprn_normalized"] = result["uprn"].map(normalize_uprn)
    result["postcode_normalized"] = result["postcode"].map(normalize_postcode)
    result["address_normalized"] = result["address"].map(normalize_address)
    result["address1_normalized"] = result["address1"].map(normalize_address)
    result["address2_normalized"] = result["address2"].map(normalize_address)
    result["address3_normalized"] = result["address3"].map(normalize_address)
    result["unit_token"] = [
        extract_unit_token(address1, address)
        for address1, address in zip(result["address1"], result["address"])
    ]

    nonempty_uprn = result["uprn_normalized"].ne("")
    profile_source = result.loc[nonempty_uprn]
    profiles = profile_source.groupby("uprn_normalized", sort=False).agg(
        unit_count=("unit_token", lambda values: len({value for value in values if value})),
        address_count=("address_normalized", "nunique"),
    )
    shared_uprns = set(
        profiles.index[(profiles["unit_count"] > 1) | (profiles["address_count"] > 1)]
    )

    dwelling_keys: list[str] = []
    ambiguous: list[bool] = []
    for row in result.itertuples(index=False):
        uprn = row.uprn_normalized
        postcode = row.postcode_normalized
        address = row.address_normalized
        unit = row.unit_token
        if uprn and uprn not in shared_uprns:
            dwelling_keys.append(f"UPRN:{uprn}")
            ambiguous.append(False)
        elif uprn and unit:
            dwelling_keys.append(f"UPRN:{uprn}|UNIT:{unit}")
            ambiguous.append(False)
        elif uprn and address:
            dwelling_keys.append(f"UPRN:{uprn}|ADDRESS:{address}")
            ambiguous.append(True)
        elif postcode and address:
            dwelling_keys.append(f"ADDRESS:{postcode}|{address}")
            ambiguous.append(False)
        else:
            dwelling_keys.append(f"ROW:{row.source_row_number}")
            ambiguous.append(True)

    result["dwelling_key"] = dwelling_keys
    result["ambiguous_dwelling_key"] = ambiguous
    return result


def select_latest_certificates(frame: pd.DataFrame) -> LatestSelection:
    if "dwelling_key" not in frame.columns:
        raise ValueError("dwelling_key must be built before latest selection")

    ordered = frame.copy()
    ordered["_inspection_dt"] = pd.to_datetime(
        ordered["inspection_date"], errors="coerce"
    ).fillna(pd.Timestamp.min)
    ordered["_lodgement_dt"] = pd.to_datetime(
        ordered["lodgement_datetime"], errors="coerce"
    ).fillna(pd.Timestamp.min)
    ordered["_certificate_sort"] = ordered["certificate_number"].fillna("").astype(str)
    ordered = ordered.sort_values(
        ["dwelling_key", "_inspection_dt", "_lodgement_dt", "_certificate_sort"],
        kind="mergesort",
    )

    latest_indices = ordered.groupby("dwelling_key", sort=False).tail(1).index
    latest = ordered.loc[latest_indices].copy()
    latest_map = latest.set_index("dwelling_key")["certificate_number"].to_dict()
    superseded = ordered.loc[~ordered.index.isin(latest_indices)].copy()
    superseded["superseded_by"] = superseded["dwelling_key"].map(latest_map)

    helper_columns = ["_inspection_dt", "_lodgement_dt", "_certificate_sort"]
    latest = latest.drop(columns=helper_columns).sort_values(
        "source_row_number", kind="mergesort"
    )
    superseded = superseded.drop(columns=helper_columns).sort_values(
        "source_row_number", kind="mergesort"
    )
    return LatestSelection(
        latest=latest.reset_index(drop=True),
        superseded=superseded.reset_index(drop=True),
    )
