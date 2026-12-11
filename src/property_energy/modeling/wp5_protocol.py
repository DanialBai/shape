"""Outcome-blind WP5 city registries and nested few-shot allocation.

This module deliberately has no workbook reader.  Its inputs are preparation
manifests and explicit expected row counts, so it can be used and verified
before any final or external target outcome is opened.
"""

from __future__ import annotations

from hashlib import sha256
from typing import Iterable, Mapping

import pandas as pd

from property_energy.data_prep.cities import CITY_BY_SLUG, CITY_SPECS, CitySpec


WP5_CITY_SLUGS: tuple[str, ...] = tuple(city.slug for city in CITY_SPECS)
WP5_EXTERNAL_CITY_SLUGS: tuple[str, ...] = tuple(
    city.slug for city in CITY_SPECS if city.role == "external"
)
WP5_REGIMES: tuple[str, ...] = (
    "within_city",
    "zero_shot",
    "few_shot_500",
    "few_shot_2000",
    "few_shot_5000",
)
WP5_FEWSHOT_BUDGETS: tuple[int, ...] = (500, 2_000, 5_000)

EXTERNAL_RESIDUAL_ROLE = "external_residual_bank"
EXTERNAL_PER_MODEL_CALIBRATION_ROLE = "external_per_model_calibration"
EXTERNAL_POST_SELECTION_CALIBRATION_ROLE = (
    "external_post_selection_calibration"
)
EXTERNAL_GATE_CALIBRATION_ROLE = "external_gate_calibration"

WP5_FEWSHOT_ROLES: tuple[str, ...] = (
    EXTERNAL_RESIDUAL_ROLE,
    EXTERNAL_PER_MODEL_CALIBRATION_ROLE,
    EXTERNAL_POST_SELECTION_CALIBRATION_ROLE,
    EXTERNAL_GATE_CALIBRATION_ROLE,
)
WP5_ROLE_SHARES: Mapping[str, float] = {
    EXTERNAL_RESIDUAL_ROLE: 0.50,
    EXTERNAL_PER_MODEL_CALIBRATION_ROLE: 0.20,
    EXTERNAL_POST_SELECTION_CALIBRATION_ROLE: 0.15,
    EXTERNAL_GATE_CALIBRATION_ROLE: 0.15,
}
WP5_ROLE_SOURCE_SPLITS: Mapping[str, str] = {
    EXTERNAL_RESIDUAL_ROLE: "train",
    EXTERNAL_PER_MODEL_CALIBRATION_ROLE: "val",
    EXTERNAL_POST_SELECTION_CALIBRATION_ROLE: "val",
    EXTERNAL_GATE_CALIBRATION_ROLE: "val",
}

WP5_REGISTRY_COLUMNS: tuple[str, ...] = (
    "split_row_id",
    "city_code",
    "city_slug",
    "split",
    "workbook_row",
    "certificate_number",
    "dwelling_key",
    "building_group_key",
)
WP5_FEWSHOT_MANIFEST_COLUMNS: tuple[str, ...] = (
    "city_code",
    "city_slug",
    "budget",
    "role",
    "source_split",
    "split_row_id",
    "dwelling_key",
    "building_group_key",
    "workbook_row",
    "target_rows",
    "actual_rows",
    "signed_deviation",
    "role_group_count",
)
WP5_FINAL_EXPLANATION_SAMPLE_COLUMNS: tuple[str, ...] = (
    "city_code",
    "city_slug",
    "split_row_id",
    "workbook_row",
    "building_group_key",
    "PROPERTY_TYPE",
    "CONSTRUCTION_AGE_BAND",
    "MAIN_FUEL",
    "decision_state",
    "canonical_regime",
)
WP5_EXPLANATION_REGIME_STATE_COLUMNS: tuple[str, ...] = (
    "split_row_id",
    "city_slug",
    "regime",
    "target",
    "selected",
    "selected_model",
    "selector_referral_reason",
    "support_state",
    "operational_accept",
    "operational_mode",
    "selected_prediction",
    "width_95",
)

_MANIFEST_REQUIRED_COLUMNS = frozenset(
    {
        "certificate_number",
        "dwelling_key",
        "building_group_key",
        "split",
    }
)
_PROHIBITED_OUTCOME_COLUMNS = frozenset(
    {
        "SAP",
        "EI",
        "y",
        "y_true",
        "target",
        "target_band",
        "sap_band",
        "ei_band",
        "residual",
        "absolute_error",
        "serious_failure",
        "grade_mismatch",
    }
)


def _split_row_id(city_code: str, certificate_number: str) -> str:
    return sha256(f"{city_code}|{certificate_number}".encode("utf-8")).hexdigest()


def _validate_city(city: CitySpec) -> None:
    registered = CITY_BY_SLUG.get(city.slug)
    if registered != city:
        raise ValueError(f"WP5 city is not registered: {city.slug}")


def assert_outcome_blind_columns(
    columns: Iterable[object],
    *,
    label: str = "WP5 outcome-blind artifact",
) -> None:
    normalized = {str(value) for value in columns}
    prohibited = sorted(normalized & _PROHIBITED_OUTCOME_COLUMNS)
    if prohibited:
        raise ValueError(f"{label} contains prohibited outcome columns: {prohibited}")


def build_city_registry(
    source_manifest: pd.DataFrame,
    *,
    city: CitySpec,
    split: str,
    expected_rows: int,
) -> pd.DataFrame:
    """Build one exact label-free split registry in workbook order."""
    _validate_city(city)
    if split not in {"train", "val", "test"}:
        raise ValueError(f"unsupported WP5 split {split!r}")
    if isinstance(expected_rows, bool) or not isinstance(expected_rows, int):
        raise ValueError("expected_rows must be an integer")
    if expected_rows < 1:
        raise ValueError("expected_rows must be positive")
    assert_outcome_blind_columns(source_manifest.columns, label="source manifest")
    missing = sorted(_MANIFEST_REQUIRED_COLUMNS - set(source_manifest.columns))
    if missing:
        raise ValueError("source manifest is missing columns: " + ", ".join(missing))
    audit = source_manifest.loc[
        source_manifest["split"].astype(str).eq(split)
    ].reset_index(drop=True)
    if len(audit) != expected_rows:
        raise ValueError(
            f"{city.slug}/{split} row count mismatch: "
            f"manifest={len(audit)} expected={expected_rows}"
        )
    result = pd.DataFrame(
        {
            "split_row_id": [
                _split_row_id(city.code, str(value))
                for value in audit["certificate_number"]
            ],
            "city_code": city.code,
            "city_slug": city.slug,
            "split": split,
            "workbook_row": range(expected_rows),
            "certificate_number": audit["certificate_number"].astype(str),
            "dwelling_key": audit["dwelling_key"].astype(str),
            "building_group_key": audit["building_group_key"].astype(str),
        }
    ).loc[:, list(WP5_REGISTRY_COLUMNS)]
    for column in (
        "split_row_id",
        "certificate_number",
        "dwelling_key",
        "building_group_key",
    ):
        if result[column].eq("").any() or result[column].isna().any():
            raise ValueError(f"WP5 registry {column} values must be non-empty")
    if result["split_row_id"].duplicated().any():
        raise ValueError("WP5 registry contains duplicate split_row_id values")
    if result["certificate_number"].duplicated().any():
        raise ValueError("WP5 registry contains duplicate certificate numbers")
    if result["dwelling_key"].duplicated().any():
        raise ValueError("WP5 registry requires one row per dwelling")
    return result


def verify_city_registry(
    registry: pd.DataFrame,
    source_manifest: pd.DataFrame,
    *,
    city: CitySpec,
    split: str,
    expected_rows: int,
) -> None:
    if tuple(registry.columns) != WP5_REGISTRY_COLUMNS:
        raise ValueError("WP5 city registry schema is invalid")
    rebuilt = build_city_registry(
        source_manifest,
        city=city,
        split=split,
        expected_rows=expected_rows,
    )
    pd.testing.assert_frame_equal(
        registry.reset_index(drop=True),
        rebuilt,
        check_dtype=False,
        check_like=False,
    )


def _validation_role(city_code: str, building_group_key: str) -> str:
    digest = sha256(
        (
            f"42|wp5|{city_code}|validation_role|{building_group_key}"
        ).encode("utf-8")
    ).hexdigest()
    bucket = int(digest, 16) % 10
    if bucket < 4:
        return EXTERNAL_PER_MODEL_CALIBRATION_ROLE
    if bucket < 7:
        return EXTERNAL_POST_SELECTION_CALIBRATION_ROLE
    return EXTERNAL_GATE_CALIBRATION_ROLE


def _group_table(
    registry: pd.DataFrame,
    *,
    city_code: str,
    role: str,
) -> pd.DataFrame:
    groups = (
        registry.groupby("building_group_key", sort=False)
        .size()
        .rename("rows")
        .reset_index()
    )
    groups["tie_hash"] = groups["building_group_key"].map(
        lambda value: sha256(
            f"42|wp5|{city_code}|{role}|{value}".encode("utf-8")
        ).hexdigest()
    )
    return groups.sort_values(
        ["tie_hash", "building_group_key"], kind="stable"
    ).reset_index(drop=True)


def _nested_group_sets(
    groups: pd.DataFrame,
    targets: Mapping[int, int],
) -> dict[int, set[str]]:
    selected: set[str] = set()
    selected_rows = 0
    result: dict[int, set[str]] = {}
    for budget in WP5_FEWSHOT_BUDGETS:
        target = int(targets[budget])
        for row in groups.itertuples(index=False):
            key = str(row.building_group_key)
            if key in selected:
                continue
            before = abs(selected_rows - target)
            after = abs(selected_rows + int(row.rows) - target)
            if after <= before:
                selected.add(key)
                selected_rows += int(row.rows)
        if not selected:
            raise ValueError(f"few-shot role has no selected groups at budget {budget}")
        if result and not set(next(reversed(result.values()))) < selected:
            raise ValueError("few-shot group budgets must be strict nested subsets")
        result[budget] = set(selected)
    return result


def _validate_registry_for_fewshot(
    registry: pd.DataFrame,
    *,
    city: CitySpec,
    split: str,
) -> pd.DataFrame:
    if tuple(registry.columns) != WP5_REGISTRY_COLUMNS:
        raise ValueError("few-shot registry schema is invalid")
    frame = registry.copy()
    if frame.empty:
        raise ValueError("few-shot registry is empty")
    if set(frame["city_code"].astype(str)) != {city.code} or set(
        frame["city_slug"].astype(str)
    ) != {city.slug}:
        raise ValueError("few-shot registry city identity is invalid")
    if set(frame["split"].astype(str)) != {split}:
        raise ValueError("few-shot registry source split is invalid")
    if frame["split_row_id"].duplicated().any() or frame[
        "dwelling_key"
    ].duplicated().any():
        raise ValueError("few-shot registry rows must be unique dwellings")
    if frame.groupby("building_group_key")["split"].nunique().gt(1).any():
        raise ValueError("few-shot building group crosses source splits")
    return frame


def _construct_fewshot_manifest(
    train_registry: pd.DataFrame,
    validation_registry: pd.DataFrame,
    *,
    city: CitySpec,
) -> pd.DataFrame:
    _validate_city(city)
    if city.role != "external":
        raise ValueError("few-shot manifests are defined only for external cities")
    train = _validate_registry_for_fewshot(
        train_registry, city=city, split="train"
    )
    validation = _validate_registry_for_fewshot(
        validation_registry, city=city, split="val"
    )
    if set(train["split_row_id"].astype(str)) & set(
        validation["split_row_id"].astype(str)
    ):
        raise ValueError("few-shot train and validation registries overlap")
    if set(train["building_group_key"].astype(str)) & set(
        validation["building_group_key"].astype(str)
    ):
        raise ValueError("few-shot train and validation building groups overlap")

    validation = validation.copy()
    role_by_group = {
        key: _validation_role(city.code, key)
        for key in validation["building_group_key"].astype(str).unique()
    }
    validation["_role"] = validation["building_group_key"].astype(str).map(
        role_by_group
    )

    role_frames = {
        EXTERNAL_RESIDUAL_ROLE: train,
        **{
            role: validation.loc[validation["_role"].eq(role)].drop(
                columns="_role"
            )
            for role in WP5_FEWSHOT_ROLES[1:]
        },
    }
    rows: list[pd.DataFrame] = []
    for role in WP5_FEWSHOT_ROLES:
        source = role_frames[role]
        if source.empty:
            raise ValueError(f"few-shot role partition is empty: {role}")
        targets = {
            budget: int(round(WP5_ROLE_SHARES[role] * budget))
            for budget in WP5_FEWSHOT_BUDGETS
        }
        group_table = _group_table(source, city_code=city.code, role=role)
        selections = _nested_group_sets(group_table, targets)
        for budget in WP5_FEWSHOT_BUDGETS:
            selected_groups = selections[budget]
            selected = source.loc[
                source["building_group_key"].astype(str).isin(selected_groups)
            ].sort_values("workbook_row", kind="stable")
            actual_rows = len(selected)
            target_rows = targets[budget]
            frame = selected.loc[
                :,
                [
                    "split_row_id",
                    "dwelling_key",
                    "building_group_key",
                    "workbook_row",
                ],
            ].copy()
            frame.insert(0, "source_split", WP5_ROLE_SOURCE_SPLITS[role])
            frame.insert(0, "role", role)
            frame.insert(0, "budget", budget)
            frame.insert(0, "city_slug", city.slug)
            frame.insert(0, "city_code", city.code)
            frame["target_rows"] = target_rows
            frame["actual_rows"] = actual_rows
            frame["signed_deviation"] = actual_rows - target_rows
            frame["role_group_count"] = len(selected_groups)
            rows.append(frame.loc[:, list(WP5_FEWSHOT_MANIFEST_COLUMNS)])
    return pd.concat(rows, ignore_index=True)


def build_fewshot_manifest(
    train_registry: pd.DataFrame,
    validation_registry: pd.DataFrame,
    *,
    city: CitySpec,
) -> pd.DataFrame:
    """Build all nested adaptation roles for one registered external city."""
    manifest = _construct_fewshot_manifest(
        train_registry,
        validation_registry,
        city=city,
    )
    verify_fewshot_manifest(
        manifest,
        train_registry=train_registry,
        validation_registry=validation_registry,
        city=city,
        reconstruct=False,
    )
    return manifest


def verify_fewshot_manifest(
    manifest: pd.DataFrame,
    *,
    train_registry: pd.DataFrame,
    validation_registry: pd.DataFrame,
    city: CitySpec,
    reconstruct: bool = True,
) -> None:
    if tuple(manifest.columns) != WP5_FEWSHOT_MANIFEST_COLUMNS:
        raise ValueError("few-shot manifest schema is invalid")
    assert_outcome_blind_columns(manifest.columns, label="few-shot manifest")
    if manifest.empty or set(manifest["city_code"].astype(str)) != {city.code}:
        raise ValueError("few-shot manifest city identity is invalid")
    if set(manifest["city_slug"].astype(str)) != {city.slug}:
        raise ValueError("few-shot manifest city slug is invalid")
    expected_pairs = {
        (budget, role)
        for budget in WP5_FEWSHOT_BUDGETS
        for role in WP5_FEWSHOT_ROLES
    }
    actual_pairs = set(
        zip(manifest["budget"].astype(int), manifest["role"].astype(str))
    )
    if actual_pairs != expected_pairs:
        raise ValueError("few-shot manifest budget-role registry is incomplete")
    if manifest.duplicated(["budget", "role", "split_row_id"]).any():
        raise ValueError("few-shot manifest contains duplicate role rows")
    for budget in WP5_FEWSHOT_BUDGETS:
        budget_rows = manifest.loc[manifest["budget"].astype(int).eq(budget)]
        group_roles = budget_rows.groupby("building_group_key")["role"].nunique()
        if group_roles.gt(1).any():
            raise ValueError("few-shot building group crosses adaptation roles")
    for role in WP5_FEWSHOT_ROLES:
        prior_ids: set[str] | None = None
        for budget in WP5_FEWSHOT_BUDGETS:
            rows = manifest.loc[
                manifest["budget"].astype(int).eq(budget)
                & manifest["role"].astype(str).eq(role)
            ]
            ids = set(rows["split_row_id"].astype(str))
            groups = set(rows["building_group_key"].astype(str))
            if prior_ids is not None and not prior_ids < ids:
                raise ValueError("few-shot row budgets are not strict nested subsets")
            prior_ids = ids
            actual = len(rows)
            if set(rows["actual_rows"].astype(int)) != {actual}:
                raise ValueError("few-shot actual row count is invalid")
            if set(rows["role_group_count"].astype(int)) != {len(groups)}:
                raise ValueError("few-shot group count is invalid")
            target = int(round(WP5_ROLE_SHARES[role] * budget))
            if set(rows["target_rows"].astype(int)) != {target} or set(
                rows["signed_deviation"].astype(int)
            ) != {actual - target}:
                raise ValueError("few-shot target or deviation is invalid")
            if set(rows["source_split"].astype(str)) != {
                WP5_ROLE_SOURCE_SPLITS[role]
            }:
                raise ValueError("few-shot source-split role is invalid")
    if reconstruct:
        rebuilt = _construct_fewshot_manifest(
            train_registry,
            validation_registry,
            city=city,
        )
        pd.testing.assert_frame_equal(
            manifest.reset_index(drop=True),
            rebuilt,
            check_dtype=False,
            check_like=False,
        )
