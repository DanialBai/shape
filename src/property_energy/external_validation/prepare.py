"""Local preparation. Only the explicit model-table and partition allowlists go to CREATE."""

from __future__ import annotations

import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from property_energy.config import MODEL_FEATURES
from property_energy.data_prep.cleaning import apply_cleaning_rules
from property_energy.data_prep.config import COST_FIELDS, RAW_TO_MODEL, CleaningRules
from property_energy.data_prep.reporting import make_model_frame
from property_energy.external_validation.pairs import RAW_FIELDS, pair_inventory, read_metadata
from property_energy.modeling.paper4_design import fold_of, tuning_flag


SOURCE_SHA = {
    "E08000035": "ba43d62f88e3358e6b82edfd1a07b80f0a72e5b413d57c8d6e6e434c6511ff9b",
    "E06000043": "ca97817458b58276832ac6f421ac69c99f643bd6e98d1c6420fc0d1fd5be0d79",
}
ID = "certificate_number"
SAP = "current_energy_efficiency"
EI = "environment_impact_current"
QUALITY_FIELDS = (SAP, EI, *COST_FIELDS, "total_floor_area", "number_habitable_rooms",
                  "number_heated_rooms", "photo_supply")


def digest(path: Path) -> str:
    value = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def write_once(path: Path, payload: bytes) -> None:
    """Publish a complete file atomically, including when an interrupted run is retried."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(payload)
        temp = Path(handle.name)
    try:
        try:
            os.link(temp, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"Refusing to replace a different file at {path.name}")
    finally:
        temp.unlink(missing_ok=True)


def write_json(path: Path, value: dict) -> None:
    write_once(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def write_table(path: Path, frame: pd.DataFrame) -> None:
    write_once(path, frame.to_parquet(index=False, engine="pyarrow", compression="zstd"))


def select_quality(path: Path, ids: set[str], *, start: str | None, end: str) -> pd.DataFrame:
    """Request rating and cost columns only for selected logical records within the permitted dates."""
    index = pd.read_csv(path, usecols=[ID, "lodgement_datetime"], dtype="string", encoding="utf-8-sig")
    selected = index[ID].isin(ids)
    positions = set(index.index[selected] + 1)
    if len(positions) != len(ids) or set(index.loc[selected, ID]) != ids:
        raise ValueError("Selected certificate identity is missing or duplicated")
    dates = pd.to_datetime(index.loc[selected, "lodgement_datetime"], format="mixed", utc=True)
    if dates.isna().any() or dates.ge(pd.Timestamp(end, tz="UTC")).any():
        raise ValueError("Selected record outside the permitted upper date")
    if start is not None and dates.lt(pd.Timestamp(start, tz="UTC")).any():
        raise ValueError("Selected record outside the permitted lower date")
    wanted = [ID, *QUALITY_FIELDS]
    data = pd.read_csv(path, usecols=wanted, skiprows=lambda n: n != 0 and n not in positions,
                       dtype="string", encoding="utf-8-sig")
    if data[ID].tolist() != index.loc[selected, ID].tolist():
        raise ValueError("CSV record offsets changed across the two projections")
    data["source_row_number"] = index.index[selected].to_numpy()
    data["dwelling_key"] = data[ID]  # Cleaning uses this column only as an audit identifier.
    return data


def prepare(source: Path, city: str, root: Path, expected_inventory: Path) -> dict:
    if digest(source) != SOURCE_SHA[city]:
        raise ValueError("Raw CSV checksum differs from the registered download")
    raw, scope = read_metadata([source], city)
    counts, links = pair_inventory(raw, city)
    if {"scope": scope, "pairs": counts} != json.loads(expected_inventory.read_text(encoding="utf-8")):
        raise ValueError("Blind pair inventory could not be reproduced")
    if counts["groups_over_500_requiring_review"]:
        raise ValueError("Unresolved large building group")
    dev = links["development"].loc[links["development"]["role"].isin(["train", "validation"])]
    test = links["confirmation"].loc[links["confirmation"]["role"].eq("test")]
    if set(dev["group"]) & set(test["group"]) or set(dev.index) & set(test.index):
        raise ValueError("A dwelling or building crosses the development and test boundary")
    links = pd.concat([dev, test]).copy()
    links["order"] = [sha256(f"paper4-external|42|{city}|row|{key}".encode()).digest() for key in links.index]
    links = links.sort_values("order").drop(columns="order").reset_index(drop=True)
    links["row_id"] = range(1, len(links) + 1)
    raw = raw.set_index(ID)
    test_ids = set(test["followup_id"])
    history_ids = set(links["historical_id"])
    earlier_targets = set(dev["followup_id"])
    if test_ids & (history_ids | earlier_targets):
        raise ValueError("Blind test follow-up overlaps an authorised rating read")
    private = root / "private" / city
    send = root / "transfer" / city
    private.mkdir(parents=True, exist_ok=True)
    # The protected role register, including future IDs, is frozen before the first rating projection.
    write_table(private / "roles.parquet", links)
    historical = select_quality(source, history_ids, start=None, end="2023-10-01")
    development = select_quality(source, earlier_targets, start="2020-10-01", end="2023-10-01")
    historical = historical.join(raw[[c for c in RAW_FIELDS if c not in QUALITY_FIELDS]], on=ID)
    old_qa = apply_cleaning_rules(historical, CleaningRules())
    dev_qa = apply_cleaning_rules(development, CleaningRules())
    old = old_qa.eligible.set_index(ID)
    labels = dev_qa.eligible.set_index(ID)[SAP]
    clean = links.loc[links["historical_id"].isin(old.index) &
                      (links["role"].eq("test") | links["followup_id"].isin(labels.index))].copy()
    clean = clean.sort_values("row_id").set_index("row_id", drop=False)
    features = make_model_frame(old.loc[clean["historical_id"]])
    features.index = clean.index
    if (features["PROPERTY_TYPE"].str.lower().isin(["house", "flat", "maisonette", "bungalow"]) &
            features["PROPERTY_TYPE"].str.lower().ne(clean["form"].str.lower())).any():
        raise ValueError("Historical housing type mapping changed")
    clean["carry_sap"] = features["SAP"]
    clean["regime"] = clean["followup_lodged"].ge(pd.Timestamp("2025-06-15")).map(
        {True: "from_2025_06_15", False: "before_2025_06_15"})
    write_table(private / "eligible.parquet", clean[["row_id", "historical_id", "followup_id", "group",
                                                     "role", "form", "carry_sap", "regime"]])
    train = clean.loc[clean["role"].ne("test")]
    held = clean.loc[clean["role"].eq("test")]
    send.mkdir(parents=True, exist_ok=True)
    for name, part in (("development", train), ("confirmation", held)):
        batch = features.loc[part.index, list(MODEL_FEATURES)].copy()
        batch.insert(0, "row_id", part["row_id"])
        if name == "development":
            batch["later_sap"] = part["followup_id"].map(labels).to_numpy(dtype=float)
        write_table(send / f"{name}.parquet", batch)
    folds = train["group"].map({g: fold_of(city, g) for g in train["group"].unique()})
    tune = train["group"].map({g: tuning_flag(city, g) for g in train["group"].unique()})
    partitions = {}
    for fold in range(3):
        partitions[str(fold)] = {"fit": train.index[(folds != fold) & ~tune].tolist(),
                                 "tune": train.index[(folds != fold) & tune].tolist(),
                                 "predict": train.index[folds == fold].tolist()}
    partitions["final"] = {"fit": train.index[train["role"] == "train"].tolist(),
                           "tune": train.index[train["role"] == "validation"].tolist(),
                           "predict": held.index.tolist()}
    counts_by_type = train.groupby("form").agg(rows=("row_id", "size"), groups=("group", "nunique"))
    segments = sorted(counts_by_type.index[(counts_by_type["rows"] >= 2000) & (counts_by_type["groups"] >= 300)])
    write_json(send / "partitions.json", {"authority": city, "segments": segments, "stages": partitions})
    files = {name: digest(send / name) for name in ["development.parquet", "confirmation.parquet", "partitions.json"]}
    write_json(send / "manifest.json", {"city": city, "files": files})
    summary = {"city": city, "raw_sha256": SOURCE_SHA[city], "scope": scope, "modelled_types": segments,
               "frozen_roles_sha256": digest(private / "roles.parquet"),
               "eligible_map_sha256": digest(private / "eligible.parquet"), "transfer_checksums": files,
               "historical_ratings_read": len(historical), "development_ratings_read": len(development),
               "future_ratings_read": 0, "historical_exclusions": len(old_qa.removed),
               "development_followup_exclusions": len(dev_qa.removed),
               "historical_missing_photo_set_zero": int(old_qa.eligible["photo_supply_missing"].sum()),
               "role_counts": {name: {"dwellings": len(rows), "buildings": int(rows["group"].nunique())}
                               for name, rows in clean.groupby("role")},
               "eligible_by_role_type": [{"role": r, "type": t, "dwellings": len(b),
                                           "buildings": int(b["group"].nunique())}
                                          for (r, t), b in clean.groupby(["role", "form"])]}
    write_json(root / f"{city}_preparation.json", summary)
    return summary
