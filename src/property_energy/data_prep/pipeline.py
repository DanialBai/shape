from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from property_energy.data_prep.buildings import build_building_groups
from property_energy.data_prep.cities import CitySpec
from property_energy.data_prep.cleaning import apply_cleaning_rules
from property_energy.data_prep.config import (
    MULTICITY_RULE_VERSION,
    REQUIRED_RAW_COLUMNS,
    CleaningRules,
    SplitRules,
)
from property_energy.data_prep.identity import (
    build_dwelling_identity,
    select_latest_certificates,
)
from property_energy.data_prep.reporting import (
    CITY_ARTIFACT_NAMES,
    make_model_frame,
    sha256_file,
    validate_prepared_data,
    verify_checksum_manifest,
    write_prepared_artifacts,
)
from property_energy.data_prep.reviews import (
    REVIEW_COLUMNS,
    build_large_building_review,
)
from property_energy.data_prep.scope import filter_city_scope
from property_energy.data_prep.splitting import assign_building_groups


@dataclass(frozen=True)
class PreparationResult:
    output_dir: Path
    stage_counts: dict[str, int]
    validation: dict[str, Any]
    source_sha256: str
    artifact_hashes: dict[str, str]


def validate_source_schema(source_path: Path) -> tuple[str, ...]:
    header = tuple(pd.read_csv(source_path, nrows=0).columns)
    missing = sorted(set(REQUIRED_RAW_COLUMNS) - set(header))
    if missing:
        raise ValueError("Missing raw source columns: " + ", ".join(missing))
    return header


def _read_raw_certificates(source_path: Path) -> pd.DataFrame:
    validate_source_schema(source_path)
    frame = pd.read_csv(
        source_path,
        usecols=list(REQUIRED_RAW_COLUMNS),
        low_memory=False,
        dtype={
            "certificate_number": "string",
            "uprn": "string",
            "postcode": "string",
            "local_authority": "string",
        },
    )
    frame.insert(0, "source_row_number", range(len(frame)))
    return frame


def _audit_subset(frame: pd.DataFrame, extra: list[str] | None = None) -> pd.DataFrame:
    columns = [
        "source_row_number",
        "certificate_number",
        "uprn_normalized",
        "postcode_normalized",
        "address_normalized",
        "unit_token",
        "dwelling_key",
        "inspection_date",
        "lodgement_datetime",
        "ambiguous_dwelling_key",
    ]
    for column in extra or []:
        if column not in columns:
            columns.append(column)
    available = [column for column in columns if column in frame.columns]
    return frame.loc[:, available].copy()


def prepare_epc_splits(
    source_path: Path,
    output_dir: Path,
    *,
    cleaning_rules: CleaningRules | None = None,
    split_rules: SplitRules | None = None,
    city_spec: CitySpec | None = None,
) -> PreparationResult:
    cleaning_rules = cleaning_rules or CleaningRules()
    split_rules = split_rules or SplitRules()
    source_path = Path(source_path)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists; choose a new version: {output_dir}"
        )
    source_hash_before = sha256_file(source_path)
    raw = _read_raw_certificates(source_path)

    if city_spec is None:
        in_scope = raw
        out_of_scope = raw.iloc[0:0].copy()
    else:
        scope = filter_city_scope(raw, city_spec)
        in_scope = scope.in_scope
        out_of_scope = scope.out_of_scope

    identified = build_dwelling_identity(in_scope)
    selection = select_latest_certificates(identified)
    cleaning = apply_cleaning_rules(selection.latest, cleaning_rules)

    if cleaning.eligible.empty:
        assigned = cleaning.eligible.copy()
        assigned["building_core_key"] = pd.Series(dtype="string")
        assigned["building_group_key"] = pd.Series(dtype="string")
        assigned["low_confidence_building_group"] = pd.Series(dtype=bool)
        assigned["building_group_review_required"] = pd.Series(dtype=bool)
        assigned["split"] = pd.Series(dtype="string")
        large_building_review = pd.DataFrame(columns=REVIEW_COLUMNS)
        split_objective = 0.0
    else:
        assigned = build_building_groups(cleaning.eligible)
        if city_spec is None:
            large_building_review = pd.DataFrame(columns=REVIEW_COLUMNS)
        else:
            large_building_review = build_large_building_review(
                assigned,
                city_spec,
            )
        split_assignment = assign_building_groups(assigned, split_rules)
        assigned["split"] = assigned["building_group_key"].map(
            split_assignment.mapping
        )
        if assigned["split"].isna().any():
            raise ValueError("At least one building group was not assigned")
        split_objective = split_assignment.objective

    if assigned.empty:
        validation = {
            "total_rows": 0,
            "split_counts": {name: 0 for name in split_rules.split_names},
            "actual_ratios": {name: 0.0 for name in split_rules.split_names},
            "ratio_errors": {
                name: ratio
                for name, ratio in zip(split_rules.split_names, split_rules.ratios)
            },
            "target_means": {},
            "dwelling_overlaps": {
                "train__val": 0,
                "train__test": 0,
                "val__test": 0,
            },
            "building_overlaps": {
                "train__val": 0,
                "train__test": 0,
                "val__test": 0,
            },
        }
    else:
        validation = validate_prepared_data(assigned, split_rules)

    model_splits = {
        split: make_model_frame(assigned.loc[assigned["split"].eq(split)])
        for split in split_rules.split_names
    }
    split_manifest = _audit_subset(
        assigned,
        extra=[
            "building_core_key",
            "building_group_key",
            "split",
            "low_confidence_building_group",
            "building_group_review_required",
        ],
    )
    cleaning_audit = _audit_subset(selection.latest).merge(
        cleaning.audit,
        on=["source_row_number", "certificate_number", "dwelling_key"],
        how="left",
        validate="one_to_one",
    )
    removed_records = _audit_subset(
        cleaning.removed,
        extra=[
            "reason_codes",
            "current_energy_efficiency",
            "environment_impact_current",
            "total_floor_area",
            "number_habitable_rooms",
            "number_heated_rooms",
            "photo_supply",
            "heating_cost_current",
            "heating_cost_potential",
            "hot_water_cost_current",
            "hot_water_cost_potential",
            "lighting_cost_current",
            "lighting_cost_potential",
        ],
    )
    superseded = _audit_subset(
        selection.superseded,
        extra=["superseded_by"],
    )
    ambiguous_buildings = _audit_subset(
        assigned.loc[
            assigned.get("ambiguous_dwelling_key", False)
            | assigned.get("low_confidence_building_group", False)
            | assigned.get("building_group_review_required", False)
        ],
        extra=[
            "building_core_key",
            "building_group_key",
            "low_confidence_building_group",
            "building_group_review_required",
        ],
    )
    ambiguous_dwellings = _audit_subset(
        selection.latest.loc[selection.latest["ambiguous_dwelling_key"]],
    )
    ambiguous_records = pd.concat(
        [ambiguous_dwellings, ambiguous_buildings],
        ignore_index=True,
        sort=False,
    ).drop_duplicates(
        subset=["source_row_number", "certificate_number"],
        keep="last",
    )

    stage_counts = {
        "raw_certificates": len(raw),
        "out_of_scope_certificates": len(out_of_scope),
        "in_scope_certificates": len(in_scope),
        "dwelling_entities": int(identified["dwelling_key"].nunique()),
        "selected_latest": len(selection.latest),
        "superseded_certificates": len(selection.superseded),
        "removed_invalid_latest": len(cleaning.removed),
        "eligible_latest": len(cleaning.eligible),
        "large_building_review_rows": len(large_building_review),
        "building_groups": int(
            assigned["building_group_key"].nunique() if not assigned.empty else 0
        ),
        **{
            f"{split}_rows": int(assigned["split"].eq(split).sum())
            for split in split_rules.split_names
        },
    }
    artifact_hashes = write_prepared_artifacts(
        output_dir=output_dir,
        assigned=assigned,
        model_splits=model_splits,
        split_manifest=split_manifest,
        cleaning_audit=cleaning_audit,
        removed_records=removed_records,
        out_of_scope_records=out_of_scope,
        superseded_certificates=superseded,
        ambiguous_records=ambiguous_records,
        large_building_review=large_building_review,
        cleaning_rules=cleaning_rules,
        split_rules=split_rules,
        source_path=source_path,
        source_sha256=source_hash_before,
        stage_counts=stage_counts,
        split_objective=split_objective,
        city_spec=city_spec,
        rule_version=(
            MULTICITY_RULE_VERSION
            if city_spec is not None
            else "building_grouped_v1"
        ),
    )
    actual_names = {
        path.name for path in output_dir.iterdir() if path.is_file()
    }
    if actual_names != set(CITY_ARTIFACT_NAMES):
        raise ValueError(f"Unexpected city artifact set: {sorted(actual_names)}")
    verify_checksum_manifest(output_dir)
    source_hash_after = sha256_file(source_path)
    if source_hash_after != source_hash_before:
        raise RuntimeError("Source certificates.csv changed during preparation")
    return PreparationResult(
        output_dir=output_dir,
        stage_counts=stage_counts,
        validation=validation,
        source_sha256=source_hash_before,
        artifact_hashes=artifact_hashes,
    )
