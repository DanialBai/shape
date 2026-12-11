"""Count cross-certificate matches without reading any EPC rating, cost or grade."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from property_energy.config import MODEL_FEATURES
from property_energy.data_prep.buildings import _UnionFind, _component_key, build_building_groups
from property_energy.data_prep.config import IDENTITY_SOURCE_COLUMNS, RAW_TO_MODEL
from property_energy.data_prep.identity import build_dwelling_identity, select_latest_certificates
from property_energy.external_validation.public import CITIES


# All dates are exclusive upper bounds. The earlier certificate must already have been lodged.
PERIODS = {
    "development": ("2020-10-01", "2023-10-01"),
    "confirmation": ("2023-10-01", "2026-10-01"),
}
RAW_FIELDS = tuple(key for key, model in RAW_TO_MODEL.items() if model in MODEL_FEATURES)
METADATA = (*IDENTITY_SOURCE_COLUMNS, "local_authority", "report_type", *RAW_FIELDS)
HOUSING_TYPES = {"house": "House", "flat": "Flat", "maisonette": "Maisonette", "bungalow": "Bungalow"}


def _column(name: str) -> str:
    return name.strip().lower().replace("-", "_")


@contextmanager
def _members(path: Path):
    if path.suffix.lower() == ".csv":
        with path.open("rb") as stream:
            yield [stream]
    elif path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            names = [name for name in archive.namelist()
                     if name.lower().endswith(".csv") and "recommendation" not in name.lower()
                     and not name.startswith("__MACOSX/")]
            def streams():
                for name in names:
                    with archive.open(name) as stream:
                        yield stream
            yield streams()
    else:
        raise ValueError("Use a domestic certificate CSV or its original ZIP")


def read_metadata(paths: Iterable[Path], city: str) -> tuple[pd.DataFrame, dict]:
    if city not in CITIES:
        raise ValueError("Authority outside the two-city study")
    pieces = []
    audited = {"certificate_files": 0, "records_scanned": 0, "outside_authority": 0}
    for path in paths:
        with _members(path) as members:
            for stream in members:
                header = list(pd.read_csv(stream, nrows=0, encoding="utf-8-sig").columns)
                names = {name: _column(name) for name in header}
                if "property_type" not in names.values():
                    continue
                if "certificate_number" not in names.values() and "lmk_key" in names.values():
                    names = {k: ("certificate_number" if v == "lmk_key" else v) for k, v in names.items()}
                if "lodgement_datetime" not in names.values() and "lodgement_date" in names.values():
                    names = {k: ("lodgement_datetime" if v == "lodgement_date" else v) for k, v in names.items()}
                missing = set(METADATA) - set(names.values())
                if missing:
                    raise ValueError("Certificate header lacks: " + ", ".join(sorted(missing)))
                selected = [k for k, v in names.items() if v in METADATA]
                if len(selected) != len(METADATA):
                    raise ValueError("Ambiguous certificate column names")
                stream.seek(0)
                audited["certificate_files"] += 1
                for frame in pd.read_csv(stream, usecols=selected, dtype="string", chunksize=40000,
                                         encoding="utf-8-sig"):
                    frame = frame.rename(columns=names)
                    keep = frame["local_authority"].str.strip().eq(city).fillna(False)
                    audited["records_scanned"] += len(frame)
                    audited["outside_authority"] += int((~keep).sum())
                    if keep.any():
                        pieces.append(frame.loc[keep, list(METADATA)])
    if not pieces:
        raise ValueError(f"No domestic certificate metadata for {city}")
    data = pd.concat(pieces, ignore_index=True)
    if data["certificate_number"].isna().any() or data["certificate_number"].str.strip().eq("").any():
        raise ValueError("Missing certificate identifier")
    before = len(data)
    data = data.drop_duplicates().reset_index(drop=True)
    if data["certificate_number"].duplicated().any():
        raise ValueError("Conflicting metadata copies of one certificate")
    audited["duplicate_copies"] = before - len(data)
    return data, audited


def _role(city: str, group: str) -> str:
    digest = sha256(f"paper4-external|42|{city}|{group}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    return "train" if bucket < 70 else "validation" if bucket < 85 else "test"


def _snapshot(identified: pd.DataFrame, end: str) -> pd.DataFrame:
    available = identified.loc[identified["lodgement_datetime"] < pd.Timestamp(end)]
    return select_latest_certificates(available).latest.set_index("dwelling_key", drop=False)


def pair_inventory(metadata: pd.DataFrame, city: str) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Build local linkage and its non-identifying public inventory from the same snapshots."""
    if city not in CITIES or not metadata["local_authority"].str.strip().eq(city).all():
        raise ValueError("Unexpected authority in metadata")
    meta = metadata.loc[:, list(METADATA)].copy()
    for col in ("inspection_date", "lodgement_datetime"):
        meta[col] = pd.to_datetime(meta[col], format="mixed", errors="coerce", utc=True).dt.tz_localize(None)
    valid_date = meta["inspection_date"].notna() & meta["lodgement_datetime"].notna()
    valid_date &= meta["inspection_date"].dt.normalize() <= meta["lodgement_datetime"].dt.normalize()
    through_study = meta["lodgement_datetime"] < pd.Timestamp(PERIODS["confirmation"][1])
    eligible = meta.loc[valid_date & through_study].reset_index(drop=True)
    eligible.insert(0, "source_row_number", range(len(eligible)))
    if eligible.empty:
        raise ValueError("No certificates with usable dates through the study end")
    identified = build_dwelling_identity(eligible)
    cuts = sorted({date for period in PERIODS.values() for date in period})
    snapshots = {cut: _snapshot(identified, cut) for cut in cuts}
    # Group all three address snapshots. A link in any snapshot keeps both dwellings on the same side.
    all_keys = snapshots[cuts[-1]].index.tolist()
    linked = _UnionFind(all_keys)
    for snap in snapshots.values():
        if snap.empty:
            continue
        buildings = build_building_groups(snap.reset_index(drop=True))
        for _, members in buildings.groupby("building_group_key", sort=False)["dwelling_key"]:
            keys = members.tolist()
            for key in keys[1:]:
                linked.union(keys[0], key)
    components = defaultdict(list)
    for key in all_keys:
        components[linked.find(key)].append(key)
    by_dwelling = {}
    for component in components.values():
        group = _component_key(component)
        by_dwelling.update(dict.fromkeys(component, group))
    group_ids = pd.Series(by_dwelling, dtype="object")
    sizes = group_ids.value_counts()
    roles = group_ids.map({g: _role(city, g) for g in sizes.index})
    report = {"authority": city, "invalid_date_rows": int((~valid_date).sum()),
              "after_study_end": int((valid_date & ~through_study).sum()),
              "groups_over_500_requiring_review": int((sizes > 500).sum()), "periods": {}}
    links = {}
    for period, (start, end) in PERIODS.items():
        old, new = snapshots[start], snapshots[end]
        old = old.loc[old.index.intersection(new.index)]
        new = new.loc[old.index]
        reassessed = new["inspection_date"].ge(pd.Timestamp(start))
        reassessed &= new["certificate_number"].ne(old["certificate_number"])
        existing = pd.to_numeric(new["report_type"], errors="coerce").eq(2).fillna(False)
        # Pair only when address and postcode corroborate identity across the two records.
        evidence = old["address_normalized"].ne("") & old["postcode_normalized"].ne("")
        evidence &= old["address_normalized"].eq(new["address_normalized"])
        evidence &= old["postcode_normalized"].eq(new["postcode_normalized"])
        paired = old.loc[reassessed & existing & evidence].copy()
        paired["form"] = paired["property_type"].str.strip().str.lower().map(HOUSING_TYPES).fillna("Other")
        paired["group"] = group_ids.reindex(paired.index)
        paired["role"] = roles.reindex(paired.index)
        links[period] = paired[["certificate_number", "group", "role", "form"]].rename(
            columns={"certificate_number": "historical_id"}).assign(
                followup_id=new.loc[paired.index, "certificate_number"],
                followup_lodged=new.loc[paired.index, "lodgement_datetime"])
        by_type = []
        for (role, form), part in paired.groupby(["role", "form"], sort=True):
            by_type.append({"role": role, "housing_type": form, "dwellings": len(part),
                            "buildings": int(part["group"].nunique())})
        missing = {field: int((paired[field].isna() | paired[field].str.strip().eq("")).sum())
                   for field in RAW_FIELDS}
        report["periods"][period] = {
            "historical_dwellings": len(old), "reassessed": int(reassessed.sum()),
            "latest_followup_rdsap": int((reassessed & existing).sum()),
            "pairs_before_quality_checks": len(paired), "paired_buildings": int(paired["group"].nunique()),
            "historical_missing_fields": missing,
            "role_and_type": by_type,
        }
    return report, links


def pair_counts(metadata: pd.DataFrame, city: str) -> dict:
    return pair_inventory(metadata, city)[0]
