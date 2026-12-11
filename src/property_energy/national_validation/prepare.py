"""Preparation of one authority on CREATE (registration of 2026-11-21, §7 step 5).

The steps follow the two-authority preparation of 19 November 2026. Ratings come from the
`earlier/` tables of the split, which hold certificates lodged before 1 October 2023 only, so a
test follow-up rating cannot be reached from here. Summaries hold counts and hashes, no rating.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from property_energy.config import MODEL_FEATURES
from property_energy.data_prep.cleaning import apply_cleaning_rules
from property_energy.data_prep.config import CleaningRules
from property_energy.data_prep.reporting import make_model_frame
from property_energy.external_validation.pairs import RAW_FIELDS
from property_energy.external_validation.prepare import ID, QUALITY_FIELDS, SAP, digest, write_json, write_table
from property_energy.modeling.paper4_design import fold_of, tuning_flag
from property_energy.national_validation.pairs import (
    LOCAL_MODEL, TYPE_MODEL, pair_inventory, read_partitions, size_class,
)
from property_energy.national_validation.split import SEAL_FROM


DEVELOPMENT_FROM = "2020-10-01"
REGIME_FROM = "2025-06-15"
MODELLED_TYPES = ("house", "flat", "maisonette", "bungalow")


def read_ratings(folder: Path, codes: list[str], ids: set[str], *, start: str | None, end: str = SEAL_FROM):
    """Rating and quality fields of the named certificates, all lodged before the sealing date."""
    if pd.Timestamp(end) > pd.Timestamp(SEAL_FROM):
        raise ValueError("Ratings lodged from the sealing date are not readable here")
    strings = {pa.string(): pd.StringDtype(), pa.large_string(): pd.StringDtype()}
    parts = []
    for path in sorted(p for code in codes for p in folder.glob(f"*/{code}.parquet")):
        table = pq.read_table(path).to_pandas(types_mapper=strings.get)
        parts.append(table.loc[table[ID].isin(ids)])
    data = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[ID, "lodgement_datetime"])
    if len(data) != len(ids) or set(data[ID]) != ids:
        raise ValueError("Selected certificate identity is missing or duplicated")
    dates = pd.to_datetime(data["lodgement_datetime"], format="mixed", utc=True)
    if dates.isna().any() or dates.ge(pd.Timestamp(end, tz="UTC")).any():
        raise ValueError("Selected record outside the permitted upper date")
    if start is not None and dates.lt(pd.Timestamp(start, tz="UTC")).any():
        raise ValueError("Selected record outside the permitted lower date")
    data = data.sort_values(ID).reset_index(drop=True).loc[:, [ID, *QUALITY_FIELDS]]
    data["source_row_number"] = range(len(data))
    data["dwelling_key"] = data[ID]  # Cleaning uses this column only as an audit identifier.
    return data


def prepare_authority(root: Path, authority: str, codes: list[str]) -> dict:
    summary_path = root / "preparation" / f"{authority}.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))
    frame, _ = read_partitions(root / "metadata", codes, authority)
    report, links = pair_inventory(frame, authority)
    recorded = json.loads((root / "preflight" / "authorities" / f"{authority}.json").read_text(encoding="utf-8"))
    table = pd.concat([part.rename_axis("dwelling_key").reset_index().assign(period=period)
                       for period, part in links.items()], ignore_index=True)
    check = root / "work" / f"linkage_{authority}.parquet"
    check.unlink(missing_ok=True)
    write_table(check, table)
    same = digest(check) == recorded["linkage_sha256"] == digest(root / "linkage" / f"{authority}.parquet")
    check.unlink()
    if report != recorded["pairs"] or not same:
        raise ValueError("Blind pair inventory could not be reproduced")

    dev = links["development"].loc[links["development"]["role"].isin(["train", "validation"])]
    test = links["confirmation"].loc[links["confirmation"]["role"].eq("test")]
    if set(dev["group"]) & set(test["group"]) or set(dev.index) & set(test.index):
        raise ValueError("A dwelling or building crosses the development and test boundary")
    links = pd.concat([dev, test]).copy()
    links["order"] = [sha256(f"paper4-external|42|{authority}|row|{key}".encode()).digest() for key in links.index]
    links = links.sort_values("order").drop(columns="order").reset_index(drop=True)
    links["row_id"] = range(1, len(links) + 1)
    raw = frame.set_index(ID)
    test_ids = set(test["followup_id"])
    history_ids = set(links["historical_id"])
    earlier_targets = set(dev["followup_id"])
    if test_ids & (history_ids | earlier_targets):
        raise ValueError("Blind test follow-up overlaps an authorised rating read")
    private = root / "private" / authority
    send = root / "inputs" / authority
    # The role register, including future certificate numbers, is frozen before the first rating read.
    write_table(private / "roles.parquet", links)
    historical = read_ratings(root / "earlier", codes, history_ids, start=None)
    development = read_ratings(root / "earlier", codes, earlier_targets, start=DEVELOPMENT_FROM)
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
    if (features["PROPERTY_TYPE"].str.lower().isin(MODELLED_TYPES) &
            features["PROPERTY_TYPE"].str.lower().ne(clean["form"].str.lower())).any():
        raise ValueError("Historical housing type mapping changed")
    clean["carry_sap"] = features["SAP"]
    clean["regime"] = clean["followup_lodged"].ge(pd.Timestamp(REGIME_FROM)).map(
        {True: "from_2025_06_15", False: "before_2025_06_15"})
    write_table(private / "eligible.parquet", clean[["row_id", "historical_id", "followup_id", "group", "role",
                                                     "form", "tenure_class", "carry_sap", "regime"]])
    train = clean.loc[clean["role"].ne("test")]
    held = clean.loc[clean["role"].eq("test")]
    for name, part in (("development", train), ("confirmation", held)):
        batch = features.loc[part.index, list(MODEL_FEATURES)].copy()
        batch.insert(0, "row_id", part["row_id"])
        if name == "development":
            batch["later_sap"] = part["followup_id"].map(labels).to_numpy(dtype=float)
        write_table(send / f"{name}.parquet", batch)
    pool = {"dwellings": len(train), "buildings": int(train["group"].nunique())}
    local = pool["dwellings"] >= LOCAL_MODEL["dwellings"] and pool["buildings"] >= LOCAL_MODEL["buildings"]
    folds = train["group"].map({g: fold_of(authority, g) for g in train["group"].unique()})
    tune = train["group"].map({g: tuning_flag(authority, g) for g in train["group"].unique()}).astype(bool)
    partitions = {}
    for fold in range(3):
        partitions[str(fold)] = {"fit": train.index[(folds != fold) & ~tune].tolist(),
                                 "tune": train.index[(folds != fold) & tune].tolist(),
                                 "predict": train.index[folds == fold].tolist()}
    partitions["final"] = {"fit": train.index[train["role"] == "train"].tolist(),
                           "tune": train.index[train["role"] == "validation"].tolist(),
                           "predict": held.index.tolist()}
    by_type = train.groupby("form").agg(rows=("row_id", "size"), groups=("group", "nunique"))
    segments = sorted(by_type.index[(by_type["rows"] >= TYPE_MODEL["dwellings"]) &
                                    (by_type["groups"] >= TYPE_MODEL["buildings"])]) if local else []
    segments = [segment for segment in segments if segment in ("House", "Flat")]
    write_json(send / "partitions.json", {"authority": authority, "local_model": bool(local),
                                          "segments": segments, "stages": partitions})
    files = {name: digest(send / name) for name in ["development.parquet", "confirmation.parquet", "partitions.json"]}
    write_json(send / "manifest.json", {"city": authority, "files": files})
    summary = {"authority": authority, "local_model": bool(local), "modelled_types": segments,
               "size_class": size_class(pool["dwellings"]), "pool": pool,
               "fit_rows": len(partitions["final"]["fit"]), "tune_rows": len(partitions["final"]["tune"]),
               "test": {"dwellings": len(held), "buildings": int(held["group"].nunique())},
               "frozen_roles_sha256": digest(private / "roles.parquet"),
               "eligible_map_sha256": digest(private / "eligible.parquet"), "input_checksums": files,
               "historical_ratings_read": len(historical), "development_ratings_read": len(development),
               "future_ratings_read": 0, "historical_exclusions": len(old_qa.removed),
               "development_followup_exclusions": len(dev_qa.removed),
               "historical_missing_photo_set_zero": int(old_qa.eligible["photo_supply_missing"].sum()),
               "pool_by_type": {form: {"dwellings": int(row.rows), "buildings": int(row.groups)}
                                for form, row in by_type.iterrows()},
               "test_by_type": held["form"].value_counts().sort_index().to_dict(),
               "test_by_tenure": held["tenure_class"].value_counts().sort_index().to_dict()}
    write_json(summary_path, summary)
    return summary
