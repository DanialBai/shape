"""Pure property-level decision-gate primitives.

This module contains no filesystem or workbook access. Outcome-bearing frames
are accepted only by the explicitly named evaluation functions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
import json
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.stats import beta

from property_energy.data_prep.splitting import score_band
from property_energy.modeling.protocol import (
    FOUNDATION_MODELS,
    GATE_BOOTSTRAP_REPLICATES,
    GATE_CALIBRATION_ROLE,
    GATE_CERTIFICATION_FAILED_STATUS,
    GATE_CONFIDENCE_LEVEL,
    GATE_DEVELOPMENT_NO_CANDIDATE_STATUS,
    GATE_MAX_SERIOUS_ERROR_RATE,
    GATE_MIN_ACCEPTED_GROUPS,
    GATE_MIN_ACCEPTED_ROWS,
    GATE_NUMERIC_REFERRAL_REASONS,
    GATE_OPERATIONAL_REFERRAL_REASON,
    GATE_RISK_CERTIFICATION_ROLE,
    GATE_ROLES,
    GATE_SERIOUS_ERROR_THRESHOLD,
    GATE_SPLIT_RATIO_TOLERANCE,
    GATE_STRUCTURAL_REFERRAL_REASONS,
    GATE_THRESHOLD_DEVELOPMENT_ROLE,
    GATE_THRESHOLD_QUANTILES,
    INTERVAL_ALPHAS,
)
from property_energy.modeling.sample_selection import (
    POST_SELECTION_INTERVAL_COLUMNS,
    SCORED_CANDIDATE_COLUMNS,
    STRATEGY_OUTPUT_COLUMNS,
)


GATE_SPLIT_COLUMNS: tuple[str, ...] = (
    "split_row_id",
    "dwelling_key",
    "building_group_key",
    "workbook_row",
    "gate_role",
)

TARGET_GATE_SUMMARY_COLUMNS: tuple[str, ...] = (
    "split_row_id",
    "allocation",
    "target",
    "selected",
    "selected_model",
    "prediction",
    "lower_90",
    "upper_90",
    "lower_95",
    "upper_95",
    "width_95",
    "eligible_model_count",
    "disagreement",
    "d_k",
    "d_max",
    "n_eff",
    "local_residual_iqr",
    "local_absolute_residual_mean",
    "reliability",
    "shrunk_risk",
    "score",
    "candidate_output_failure",
    "valid_gate_diagnostic",
    "selector_referral_reason",
)

GATE_DIAGNOSTIC_COLUMNS: tuple[str, ...] = (
    "sap_width_95",
    "ei_width_95",
    "sap_disagreement",
    "ei_disagreement",
)

PROPERTY_GATE_INPUT_COLUMNS: tuple[str, ...] = (
    "split_row_id",
    "allocation",
    "gate_role",
    "dwelling_key",
    "building_group_key",
    "workbook_row",
    "sap_selected",
    "sap_selected_model",
    "sap_prediction",
    "sap_lower_90",
    "sap_upper_90",
    "sap_lower_95",
    "sap_upper_95",
    "sap_width_95",
    "sap_eligible_model_count",
    "sap_disagreement",
    "sap_d_k",
    "sap_d_max",
    "sap_n_eff",
    "sap_local_residual_iqr",
    "sap_local_absolute_residual_mean",
    "sap_reliability",
    "sap_shrunk_risk",
    "sap_score",
    "sap_candidate_output_failure",
    "sap_valid_gate_diagnostic",
    "sap_selector_referral_reason",
    "ei_selected",
    "ei_selected_model",
    "ei_prediction",
    "ei_lower_90",
    "ei_upper_90",
    "ei_lower_95",
    "ei_upper_95",
    "ei_width_95",
    "ei_eligible_model_count",
    "ei_disagreement",
    "ei_d_k",
    "ei_d_max",
    "ei_n_eff",
    "ei_local_residual_iqr",
    "ei_local_absolute_residual_mean",
    "ei_reliability",
    "ei_shrunk_risk",
    "ei_score",
    "ei_candidate_output_failure",
    "ei_valid_gate_diagnostic",
    "ei_selector_referral_reason",
    "input_validation_failure",
    "structurally_eligible",
    "structural_referral_reasons",
)

THRESHOLD_REGISTRY_COLUMNS: tuple[str, ...] = (
    "candidate_id",
    "sap_width_quantile",
    "ei_width_quantile",
    "sap_disagreement_quantile",
    "ei_disagreement_quantile",
    "sap_width_threshold",
    "ei_width_threshold",
    "sap_disagreement_threshold",
    "ei_disagreement_threshold",
)

PROPOSED_DECISION_COLUMNS: tuple[str, ...] = (
    "split_row_id",
    "gate_role",
    "candidate_id",
    "proposed_accept",
    "proposed_referral_reasons",
)

PROPERTY_DECISION_COLUMNS: tuple[str, ...] = (
    "split_row_id",
    "allocation",
    "gate_role",
    "sap_selected_model",
    "sap_prediction",
    "sap_lower_90",
    "sap_upper_90",
    "sap_lower_95",
    "sap_upper_95",
    "sap_width_95",
    "sap_eligible_model_count",
    "sap_disagreement",
    "sap_d_k",
    "sap_d_max",
    "sap_n_eff",
    "sap_local_residual_iqr",
    "sap_local_absolute_residual_mean",
    "sap_reliability",
    "sap_shrunk_risk",
    "sap_score",
    "ei_selected_model",
    "ei_prediction",
    "ei_lower_90",
    "ei_upper_90",
    "ei_lower_95",
    "ei_upper_95",
    "ei_width_95",
    "ei_eligible_model_count",
    "ei_disagreement",
    "ei_d_k",
    "ei_d_max",
    "ei_n_eff",
    "ei_local_residual_iqr",
    "ei_local_absolute_residual_mean",
    "ei_reliability",
    "ei_shrunk_risk",
    "ei_score",
    "structurally_eligible",
    "candidate_id",
    "sap_width_threshold",
    "ei_width_threshold",
    "sap_disagreement_threshold",
    "ei_disagreement_threshold",
    "sap_width_margin",
    "ei_width_margin",
    "sap_disagreement_margin",
    "ei_disagreement_margin",
    "proposed_accept",
    "operational_accept",
    "operational_mode",
    "referral_reasons",
)

PROPERTY_GATE_METRIC_COLUMNS: tuple[str, ...] = (
    "role",
    "metric",
    "numeric_value",
    "text_value",
    "status",
)

DEVELOPMENT_METRIC_COLUMNS: tuple[str, ...] = (
    *THRESHOLD_REGISTRY_COLUMNS,
    "role",
    "total_rows",
    "total_building_groups",
    "structurally_eligible_rows",
    "structurally_eligible_building_groups",
    "accepted_rows",
    "accepted_building_groups",
    "acceptance_rate",
    "serious_sap_failures",
    "serious_ei_failures",
    "serious_failure_overlap",
    "joint_serious_failures",
    "serious_error_rate",
    "clopper_pearson_upper",
    "group_bootstrap_upper",
    "conservative_upper",
    "risk_qualifying",
    "sap_mae",
    "ei_mae",
    "mean_sap_width_95",
    "median_sap_width_95",
    "mean_ei_width_95",
    "median_ei_width_95",
    "mean_sap_disagreement",
    "median_sap_disagreement",
    "mean_ei_disagreement",
    "median_ei_disagreement",
    "mean_joint_width_95",
    "mean_joint_disagreement",
)


@dataclass(frozen=True)
class GateRiskSummary:
    role: str
    total_rows: int
    total_building_groups: int
    structurally_eligible_rows: int
    structurally_eligible_building_groups: int
    accepted_rows: int
    accepted_building_groups: int
    acceptance_rate: float
    serious_sap_failures: int
    serious_ei_failures: int
    serious_failure_overlap: int
    joint_serious_failures: int
    serious_error_rate: float
    clopper_pearson_upper: float
    group_bootstrap_upper: float
    conservative_upper: float
    risk_qualifying: bool
    sap_mae: float
    ei_mae: float
    mean_sap_width_95: float
    median_sap_width_95: float
    mean_ei_width_95: float
    median_ei_width_95: float
    mean_sap_disagreement: float
    median_sap_disagreement: float
    mean_ei_disagreement: float
    median_ei_disagreement: float
    mean_joint_width_95: float
    mean_joint_disagreement: float


@dataclass(frozen=True)
class GateProposal:
    status: str
    candidate_id: str
    thresholds: dict[str, float]
    quantiles: dict[str, float]


@dataclass(frozen=True)
class GateCertification:
    status: str
    operational_mode: str
    proposal: GateProposal
    risk: GateRiskSummary | None


def _boolean_array(values: pd.Series, *, label: str) -> np.ndarray:
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.to_numpy(dtype=bool)
    normalized = values.astype(str).str.casefold()
    if set(normalized) - {"true", "false"}:
        raise ValueError(f"{label} must contain only booleans")
    return normalized.eq("true").to_numpy(dtype=bool)


def normalize_referral_reason_text(value: object) -> str:
    """Restore the semantic empty string after a CSV missing-value round trip."""
    if value is None or bool(pd.isna(value)):
        return ""
    text = str(value)
    return "|".join(
        reason
        for reason in text.split("|")
        if reason and reason.casefold() != "nan"
    )


def _gate_rows(rows: pd.DataFrame) -> pd.DataFrame:
    required = {
        "split_row_id",
        "dwelling_key",
        "building_group_key",
        "workbook_row",
    }
    if set(rows.columns) != required:
        raise ValueError(
            "gate split rows must contain only the label-free registry columns"
        )
    frame = rows.loc[
        :,
        ["split_row_id", "dwelling_key", "building_group_key", "workbook_row"],
    ].copy()
    for column in ("split_row_id", "dwelling_key", "building_group_key"):
        frame[column] = frame[column].astype(str)
        if frame[column].eq("").any():
            raise ValueError(f"gate split {column} values must be non-empty")
    if frame.empty or frame["split_row_id"].duplicated().any():
        raise ValueError("gate split rows must be non-empty and row-unique")
    if frame["dwelling_key"].duplicated().any():
        raise ValueError("gate split requires one row per dwelling")
    workbook_rows = frame["workbook_row"].astype(int)
    if workbook_rows.duplicated().any():
        raise ValueError("gate split workbook rows must be unique")
    frame["workbook_row"] = workbook_rows
    return frame


def build_gate_split_manifest(
    rows: pd.DataFrame,
    *,
    seed: int = 42,
) -> pd.DataFrame:
    """Split reserved gate rows by complete buildings without using labels."""
    if seed != 42:
        raise ValueError("property decision-gate split seed is locked to 42")
    frame = _gate_rows(rows)
    groups = (
        frame.groupby("building_group_key", sort=False)
        .size()
        .rename("rows")
        .reset_index()
    )
    groups["tie_hash"] = groups["building_group_key"].map(
        lambda value: sha256(
            f"{seed}|property_decision_gate|{value}".encode("utf-8")
        ).hexdigest()
    )
    groups = groups.sort_values(
        ["rows", "tie_hash", "building_group_key"],
        ascending=[False, True, True],
        kind="stable",
    )
    loads = {role: 0 for role in GATE_ROLES}
    mapping: dict[str, str] = {}
    for row in groups.itertuples(index=False):
        role = min(GATE_ROLES, key=lambda value: (loads[value], GATE_ROLES.index(value)))
        mapping[str(row.building_group_key)] = role
        loads[role] += int(row.rows)
    if any(value == 0 for value in loads.values()):
        raise ValueError("gate split produced an empty role")
    frame["gate_role"] = frame["building_group_key"].map(mapping)
    frame = frame.sort_values("workbook_row", kind="stable").reset_index(drop=True)
    return frame.loc[:, list(GATE_SPLIT_COLUMNS)]


def verify_gate_split_manifest(
    manifest: pd.DataFrame,
    expected_rows: pd.DataFrame,
    *,
    seed: int = 42,
    ratio_tolerance: float = GATE_SPLIT_RATIO_TOLERANCE,
) -> None:
    if tuple(manifest.columns) != GATE_SPLIT_COLUMNS:
        raise ValueError("gate split manifest schema is invalid")
    expected = _gate_rows(expected_rows).sort_values(
        "workbook_row", kind="stable"
    ).reset_index(drop=True)
    actual = manifest.copy().sort_values("workbook_row", kind="stable").reset_index(
        drop=True
    )
    if len(actual) != len(expected):
        raise ValueError("gate split manifest row count is invalid")
    for column in (
        "split_row_id",
        "dwelling_key",
        "building_group_key",
        "workbook_row",
    ):
        left = actual[column].astype(str) if column != "workbook_row" else actual[column].astype(int)
        right = expected[column].astype(str) if column != "workbook_row" else expected[column].astype(int)
        if tuple(left) != tuple(right):
            raise ValueError(f"gate split manifest {column} values are misaligned")
    if set(actual["gate_role"].astype(str)) != set(GATE_ROLES):
        raise ValueError("gate split manifest must contain both registered roles")
    if actual.groupby("building_group_key")["gate_role"].nunique().gt(1).any():
        raise ValueError("gate split building groups overlap roles")
    if actual.groupby("dwelling_key")["gate_role"].nunique().gt(1).any():
        raise ValueError("gate split dwellings overlap roles")
    shares = actual["gate_role"].value_counts() / len(actual)
    if any(abs(float(shares.get(role, 0.0)) - 0.5) > ratio_tolerance for role in GATE_ROLES):
        raise ValueError("gate split row ratio exceeds the registered tolerance")
    rebuilt = build_gate_split_manifest(expected, seed=seed)
    if not rebuilt.equals(actual.loc[:, list(GATE_SPLIT_COLUMNS)]):
        raise ValueError("gate split manifest is not exactly reconstructable")


def apply_frozen_post_selection_corrections(
    strategy_outputs: pd.DataFrame,
    corrections: Mapping[int, float],
) -> pd.DataFrame:
    """Apply already-fitted post-selection corrections without any labels."""
    if tuple(strategy_outputs.columns) != STRATEGY_OUTPUT_COLUMNS:
        raise ValueError("gate strategy outputs have an invalid schema")
    if set(strategy_outputs["strategy"].astype(str)) != {"auditable_selector"}:
        raise ValueError("the gate accepts only the auditable selector")
    expected = {int(round(100 * (1.0 - alpha))) for alpha in INTERVAL_ALPHAS}
    if set(corrections) != expected or any(
        not np.isfinite(float(value)) or float(value) < 0
        for value in corrections.values()
    ):
        raise ValueError("gate post-selection corrections are invalid")
    selected = _boolean_array(strategy_outputs["selected"], label="selected")
    rows: list[pd.DataFrame] = []
    for alpha in INTERVAL_ALPHAS:
        coverage = int(round(100 * (1.0 - alpha)))
        correction = float(corrections[coverage])
        pre_lower = strategy_outputs[f"pre_lower_{coverage}"].to_numpy(dtype=float)
        pre_upper = strategy_outputs[f"pre_upper_{coverage}"].to_numpy(dtype=float)
        lower = np.full(len(strategy_outputs), np.nan, dtype=float)
        upper = np.full(len(strategy_outputs), np.nan, dtype=float)
        valid = (
            selected
            & np.isfinite(pre_lower)
            & np.isfinite(pre_upper)
            & (pre_lower <= pre_upper)
        )
        if not np.array_equal(valid, selected):
            raise ValueError("selected gate intervals must be finite and ordered")
        lower[selected] = np.clip(pre_lower[selected] - correction, 1.0, 100.0)
        upper[selected] = np.clip(pre_upper[selected] + correction, 1.0, 100.0)
        rows.append(
            pd.DataFrame(
                {
                    "split_row_id": strategy_outputs["split_row_id"].astype(str),
                    "allocation": strategy_outputs["allocation"].astype(str),
                    "target": strategy_outputs["target"].astype(str),
                    "strategy": "auditable_selector",
                    "selected": selected,
                    "selected_model": strategy_outputs["selected_model"].astype(str),
                    "selected_models": strategy_outputs["selected_models"].astype(str),
                    "prediction": strategy_outputs["prediction"].to_numpy(dtype=float),
                    "nominal_coverage": coverage,
                    "alpha": alpha,
                    "pre_lower": pre_lower,
                    "pre_upper": pre_upper,
                    "post_selection_correction": correction,
                    "lower": lower,
                    "upper": upper,
                    "referral_reason": strategy_outputs["referral_reason"].astype(str),
                }
            )
        )
    return pd.concat(rows, ignore_index=True).loc[
        :, list(POST_SELECTION_INTERVAL_COLUMNS)
    ]


def build_target_gate_summary(
    selected_intervals: pd.DataFrame,
    candidate_audit: pd.DataFrame,
    *,
    target: str,
) -> pd.DataFrame:
    """Create one label-free target summary per gate property."""
    if tuple(selected_intervals.columns) != POST_SELECTION_INTERVAL_COLUMNS:
        raise ValueError("gate selected-interval schema is invalid")
    if tuple(candidate_audit.columns) != SCORED_CANDIDATE_COLUMNS:
        raise ValueError("gate candidate-audit schema is invalid")
    if set(selected_intervals["target"].astype(str)) != {target} or set(
        candidate_audit["target"].astype(str)
    ) != {target}:
        raise ValueError("gate target artifacts contain the wrong target")
    if set(selected_intervals["strategy"].astype(str)) != {"auditable_selector"}:
        raise ValueError("gate selected intervals contain another strategy")
    level_90 = selected_intervals.loc[
        selected_intervals["nominal_coverage"].astype(int).eq(90)
    ].reset_index(drop=True)
    level_95 = selected_intervals.loc[
        selected_intervals["nominal_coverage"].astype(int).eq(95)
    ].reset_index(drop=True)
    if (
        level_90.empty
        or len(level_90) != len(level_95)
        or tuple(level_90["split_row_id"].astype(str))
        != tuple(level_95["split_row_id"].astype(str))
    ):
        raise ValueError("gate interval levels are incomplete or misaligned")
    if candidate_audit.duplicated(["split_row_id", "model", "target"]).any():
        raise ValueError("gate candidate audit is not candidate-unique")
    candidate_model_sets = candidate_audit.groupby("split_row_id", sort=False)[
        "model"
    ].agg(lambda values: set(values.astype(str)))
    if not candidate_model_sets.map(lambda values: values == set(FOUNDATION_MODELS)).all():
        raise ValueError("gate candidate audit must preserve all six model rows")
    candidate_ids = set(candidate_audit["split_row_id"].astype(str))
    if candidate_ids != set(level_95["split_row_id"].astype(str)):
        raise ValueError("gate candidate and selected rows are misaligned")
    eligible_values = _boolean_array(candidate_audit["eligible"], label="eligible")
    audit = candidate_audit.copy()
    audit["_eligible"] = eligible_values
    registered_out_of_range = _boolean_array(
        audit["prediction_out_of_range"], label="prediction_out_of_range"
    )
    candidate_numeric = audit.loc[
        :,
        [
            "raw_prediction",
            "prediction",
            "lower_90",
            "upper_90",
            "lower_95",
            "upper_95",
        ],
    ].to_numpy(dtype=float)
    finite_candidate = np.isfinite(candidate_numeric).all(axis=1)
    raw_prediction = candidate_numeric[:, 0]
    operational_prediction = candidate_numeric[:, 1]
    direct_out_of_range = (
        (raw_prediction < 1.0)
        | (raw_prediction > 100.0)
        | (operational_prediction < 1.0)
        | (operational_prediction > 100.0)
    )
    interval_failure = (
        (candidate_numeric[:, 2] > candidate_numeric[:, 3])
        | (candidate_numeric[:, 4] > candidate_numeric[:, 5])
        | (candidate_numeric[:, 2:6] < 1.0).any(axis=1)
        | (candidate_numeric[:, 2:6] > 100.0).any(axis=1)
    )
    failure_reason_tokens = {
        "prediction_out_of_range",
        "non_finite",
        "unordered_interval",
        "interval_out_of_bounds",
    }
    reason_failure = audit["eligibility_reason"].fillna("").astype(str).map(
        lambda value: bool(failure_reason_tokens & set(value.split("|")))
    ).to_numpy(dtype=bool)
    audit["_candidate_failure"] = (
        registered_out_of_range
        | direct_out_of_range
        | ~finite_candidate
        | interval_failure
        | reason_failure
    )
    selected_values = _boolean_array(level_95["selected"], label="selected")
    rows: list[dict[str, object]] = []
    grouped = {
        str(row_id): group
        for row_id, group in audit.groupby("split_row_id", sort=False)
    }
    for index, row in level_95.iterrows():
        row_id = str(row["split_row_id"])
        candidates = grouped[row_id]
        eligible = candidates.loc[candidates["_eligible"]]
        eligible_count = int(len(eligible))
        disagreement = (
            float(
                eligible["prediction"].to_numpy(dtype=float).max()
                - eligible["prediction"].to_numpy(dtype=float).min()
            )
            if eligible_count >= 2
            else np.nan
        )
        selected = bool(selected_values[index])
        lower_90 = float(level_90.iloc[index]["lower"])
        upper_90 = float(level_90.iloc[index]["upper"])
        lower_95 = float(row["lower"])
        upper_95 = float(row["upper"])
        prediction = float(row["prediction"])
        selected_model = str(row["selected_model"])
        if selected:
            selected_candidate = candidates.loc[
                candidates["model"].astype(str).eq(selected_model)
            ]
            if len(selected_candidate) != 1:
                raise ValueError("selected gate model is not candidate-unique")
            selected_candidate = selected_candidate.iloc[0]
            support_values = np.asarray(
                [
                    selected_candidate["d_k"],
                    selected_candidate["d_max"],
                    selected_candidate["n_eff"],
                    selected_candidate["local_residual_iqr"],
                    selected_candidate["local_absolute_residual_mean"],
                    selected_candidate["reliability"],
                    selected_candidate["shrunk_risk"],
                    selected_candidate["score"],
                ],
                dtype=float,
            )
        else:
            support_values = np.full(8, np.nan, dtype=float)
        interval_values = np.asarray(
            [prediction, lower_90, upper_90, lower_95, upper_95], dtype=float
        )
        valid_gate_diagnostic = bool(
            selected
            and np.isfinite(interval_values).all()
            and 1.0 <= prediction <= 100.0
            and 1.0 <= lower_90 <= upper_90 <= 100.0
            and 1.0 <= lower_95 <= upper_95 <= 100.0
            and eligible_count >= 2
            and np.isfinite(disagreement)
            and disagreement >= 0.0
            and np.isfinite(support_values).all()
            and support_values[0] >= 0.0
            and support_values[1] > 0.0
            and support_values[2] > 0.0
            and support_values[3] >= 0.0
            and support_values[4] >= 0.0
            and 0.0 <= support_values[5] <= 1.0
            and support_values[6] >= 0.0
        )
        rows.append(
            {
                "split_row_id": row_id,
                "allocation": str(row["allocation"]),
                "target": target,
                "selected": selected,
                "selected_model": selected_model,
                "prediction": prediction,
                "lower_90": lower_90,
                "upper_90": upper_90,
                "lower_95": lower_95,
                "upper_95": upper_95,
                "width_95": upper_95 - lower_95,
                "eligible_model_count": eligible_count,
                "disagreement": disagreement,
                "d_k": support_values[0],
                "d_max": support_values[1],
                "n_eff": support_values[2],
                "local_residual_iqr": support_values[3],
                "local_absolute_residual_mean": support_values[4],
                "reliability": support_values[5],
                "shrunk_risk": support_values[6],
                "score": support_values[7],
                "candidate_output_failure": bool(
                    candidates["_candidate_failure"].any()
                ),
                "valid_gate_diagnostic": valid_gate_diagnostic,
                "selector_referral_reason": str(row["referral_reason"]),
            }
        )
    return pd.DataFrame(rows).loc[:, list(TARGET_GATE_SUMMARY_COLUMNS)]


def _target_columns(summary: pd.DataFrame, prefix: str) -> pd.DataFrame:
    expected_target = prefix.upper()
    if tuple(summary.columns) != TARGET_GATE_SUMMARY_COLUMNS or set(
        summary["target"].astype(str)
    ) != {expected_target}:
        raise ValueError(f"{prefix} gate summary is invalid")
    renamed = summary.drop(columns="target").rename(
        columns={
            column: f"{prefix}_{column}"
            for column in summary.columns
            if column not in {"split_row_id", "allocation", "target"}
        }
    )
    return renamed


def build_property_gate_inputs(
    split_manifest: pd.DataFrame,
    sap_summary: pd.DataFrame,
    ei_summary: pd.DataFrame,
    *,
    input_validation_failure: pd.Series | None = None,
) -> pd.DataFrame:
    if tuple(split_manifest.columns) != GATE_SPLIT_COLUMNS:
        raise ValueError("gate property input received an invalid split manifest")
    sap = _target_columns(sap_summary, "sap")
    ei = _target_columns(ei_summary, "ei")
    merged = split_manifest.merge(sap, on="split_row_id", how="left", validate="one_to_one")
    merged = merged.merge(
        ei,
        on="split_row_id",
        how="left",
        validate="one_to_one",
        suffixes=("_sap", "_ei"),
    )
    if (
        len(merged) != len(split_manifest)
        or merged[["allocation_sap", "allocation_ei"]].isna().any().any()
    ):
        raise ValueError("gate target summaries are not property-complete")
    if not (
        merged["allocation_sap"].astype(str).eq(GATE_CALIBRATION_ROLE).all()
        and merged["allocation_ei"].astype(str).eq(GATE_CALIBRATION_ROLE).all()
    ):
        raise ValueError("gate target summaries contain a forbidden allocation")
    merged["allocation"] = GATE_CALIBRATION_ROLE
    if input_validation_failure is None:
        input_failures = pd.Series(False, index=merged["split_row_id"].astype(str))
    else:
        input_failures = input_validation_failure.copy()
        input_failures.index = input_failures.index.astype(str)
        if set(input_failures.index) != set(merged["split_row_id"].astype(str)):
            raise ValueError("gate input-validation flags are misaligned")
    reasons: list[str] = []
    structurally_eligible: list[bool] = []
    for row in merged.itertuples(index=False):
        row_id = str(row.split_row_id)
        row_reasons: list[str] = []
        if bool(input_failures.loc[row_id]):
            row_reasons.append("input_validation_failure")
        if not bool(row.sap_selected):
            row_reasons.append("sap_selector_referral")
        if not bool(row.ei_selected):
            row_reasons.append("ei_selector_referral")
        if int(row.sap_eligible_model_count) < 2:
            row_reasons.append("sap_fewer_than_two_eligible_models")
        if int(row.ei_eligible_model_count) < 2:
            row_reasons.append("ei_fewer_than_two_eligible_models")
        if bool(row.sap_candidate_output_failure):
            row_reasons.append("sap_candidate_output_failure")
        if bool(row.ei_candidate_output_failure):
            row_reasons.append("ei_candidate_output_failure")
        if not bool(row.sap_valid_gate_diagnostic):
            row_reasons.append("sap_invalid_gate_diagnostic")
        if not bool(row.ei_valid_gate_diagnostic):
            row_reasons.append("ei_invalid_gate_diagnostic")
        ordered = [
            reason for reason in GATE_STRUCTURAL_REFERRAL_REASONS if reason in row_reasons
        ]
        reasons.append("|".join(ordered))
        structurally_eligible.append(not ordered)
    merged["input_validation_failure"] = [
        bool(input_failures.loc[str(value)]) for value in merged["split_row_id"]
    ]
    merged["structurally_eligible"] = structurally_eligible
    merged["structural_referral_reasons"] = reasons
    return merged.loc[:, list(PROPERTY_GATE_INPUT_COLUMNS)]


def _candidate_id(values: Mapping[str, float]) -> str:
    encoded = json.dumps(
        {key: float(values[key]) for key in sorted(values)},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def build_threshold_registry(
    property_inputs: pd.DataFrame,
    *,
    quantiles: tuple[float, ...] = GATE_THRESHOLD_QUANTILES,
) -> pd.DataFrame:
    if tuple(property_inputs.columns) != PROPERTY_GATE_INPUT_COLUMNS:
        raise ValueError("property gate input schema is invalid")
    if tuple(quantiles) != GATE_THRESHOLD_QUANTILES:
        raise ValueError("gate threshold quantiles are not registered")
    development = property_inputs.loc[
        property_inputs["gate_role"].astype(str).eq(
            GATE_THRESHOLD_DEVELOPMENT_ROLE
        )
        & _boolean_array(
            property_inputs["structurally_eligible"],
            label="structurally_eligible",
        )
    ].copy()
    if development.empty:
        return pd.DataFrame(columns=list(THRESHOLD_REGISTRY_COLUMNS))
    values = development.loc[:, list(GATE_DIAGNOSTIC_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("gate threshold diagnostics must be finite and non-negative")
    thresholds = {
        column: {
            quantile: float(
                np.quantile(
                    development[column].to_numpy(dtype=float),
                    quantile,
                    method="higher",
                )
            )
            for quantile in quantiles
        }
        for column in GATE_DIAGNOSTIC_COLUMNS
    }
    rows: list[dict[str, object]] = []
    seen: set[tuple[float, float, float, float]] = set()
    for sap_width_q, ei_width_q, sap_disagreement_q, ei_disagreement_q in product(
        quantiles, repeat=4
    ):
        numeric = (
            thresholds["sap_width_95"][sap_width_q],
            thresholds["ei_width_95"][ei_width_q],
            thresholds["sap_disagreement"][sap_disagreement_q],
            thresholds["ei_disagreement"][ei_disagreement_q],
        )
        if numeric in seen:
            continue
        seen.add(numeric)
        threshold_values = {
            "sap_width_threshold": numeric[0],
            "ei_width_threshold": numeric[1],
            "sap_disagreement_threshold": numeric[2],
            "ei_disagreement_threshold": numeric[3],
        }
        rows.append(
            {
                "candidate_id": _candidate_id(threshold_values),
                "sap_width_quantile": float(sap_width_q),
                "ei_width_quantile": float(ei_width_q),
                "sap_disagreement_quantile": float(sap_disagreement_q),
                "ei_disagreement_quantile": float(ei_disagreement_q),
                **threshold_values,
            }
        )
    return pd.DataFrame(rows).loc[:, list(THRESHOLD_REGISTRY_COLUMNS)]


def apply_gate_thresholds(
    property_inputs: pd.DataFrame,
    candidate: Mapping[str, object],
    *,
    role: str,
) -> pd.DataFrame:
    if tuple(property_inputs.columns) != PROPERTY_GATE_INPUT_COLUMNS:
        raise ValueError("property gate input schema is invalid")
    if role not in GATE_ROLES:
        raise ValueError("gate threshold role is not registered")
    required = set(THRESHOLD_REGISTRY_COLUMNS)
    if not required.issubset(candidate):
        raise ValueError("gate candidate is missing threshold fields")
    rows = property_inputs.loc[
        property_inputs["gate_role"].astype(str).eq(role)
    ].copy()
    if rows.empty:
        raise ValueError(f"gate role {role!r} is empty")
    structural = _boolean_array(
        rows["structurally_eligible"], label="structurally_eligible"
    )
    comparisons = {
        "sap_width_above_threshold": rows["sap_width_95"].to_numpy(dtype=float)
        > float(candidate["sap_width_threshold"]),
        "ei_width_above_threshold": rows["ei_width_95"].to_numpy(dtype=float)
        > float(candidate["ei_width_threshold"]),
        "sap_disagreement_above_threshold": rows[
            "sap_disagreement"
        ].to_numpy(dtype=float)
        > float(candidate["sap_disagreement_threshold"]),
        "ei_disagreement_above_threshold": rows[
            "ei_disagreement"
        ].to_numpy(dtype=float)
        > float(candidate["ei_disagreement_threshold"]),
    }
    numeric_pass = ~np.logical_or.reduce(list(comparisons.values()))
    proposed = structural & numeric_pass
    referral_reasons: list[str] = []
    for position, row in enumerate(rows.itertuples(index=False)):
        reasons = normalize_referral_reason_text(
            row.structural_referral_reasons
        ).split("|")
        reasons = [value for value in reasons if value]
        reasons.extend(
            reason
            for reason in GATE_NUMERIC_REFERRAL_REASONS
            if bool(comparisons[reason][position])
        )
        referral_reasons.append("|".join(reasons))
    return pd.DataFrame(
        {
            "split_row_id": rows["split_row_id"].astype(str),
            "gate_role": role,
            "candidate_id": str(candidate["candidate_id"]),
            "proposed_accept": proposed,
            "proposed_referral_reasons": referral_reasons,
        }
    ).loc[:, list(PROPOSED_DECISION_COLUMNS)]


def serious_failure_components(
    property_rows: pd.DataFrame,
    labels: pd.DataFrame,
) -> pd.DataFrame:
    required_rows = {"split_row_id", "sap_prediction", "ei_prediction"}
    required_labels = {"split_row_id", "SAP", "EI"}
    if not required_rows.issubset(property_rows.columns) or not required_labels.issubset(
        labels.columns
    ):
        raise ValueError("serious-failure inputs are missing required columns")
    if property_rows["split_row_id"].astype(str).duplicated().any() or labels[
        "split_row_id"
    ].astype(str).duplicated().any():
        raise ValueError("serious-failure inputs must be row-unique")
    merged = property_rows.loc[
        :, ["split_row_id", "sap_prediction", "ei_prediction"]
    ].merge(
        labels.loc[:, ["split_row_id", "SAP", "EI"]],
        on="split_row_id",
        how="left",
        validate="one_to_one",
    )
    numeric = merged.loc[
        :, ["sap_prediction", "ei_prediction", "SAP", "EI"]
    ].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("serious-failure inputs must be finite")
    sap_error = np.abs(
        merged["sap_prediction"].to_numpy(dtype=float)
        - merged["SAP"].to_numpy(dtype=float)
    )
    ei_error = np.abs(
        merged["ei_prediction"].to_numpy(dtype=float)
        - merged["EI"].to_numpy(dtype=float)
    )
    serious_sap = sap_error > GATE_SERIOUS_ERROR_THRESHOLD
    serious_ei = ei_error > GATE_SERIOUS_ERROR_THRESHOLD
    return pd.DataFrame(
        {
            "split_row_id": merged["split_row_id"].astype(str),
            "sap_absolute_error": sap_error,
            "ei_absolute_error": ei_error,
            "serious_sap": serious_sap,
            "serious_ei": serious_ei,
            "joint_serious_failure": serious_sap | serious_ei,
            "sap_grade_mismatch": score_band(
                merged["sap_prediction"]
            ).astype(str).to_numpy()
            != score_band(merged["SAP"]).astype(str).to_numpy(),
            "ei_grade_mismatch": score_band(
                merged["ei_prediction"]
            ).astype(str).to_numpy()
            != score_band(merged["EI"]).astype(str).to_numpy(),
        }
    )


def clopper_pearson_upper(
    failures: int,
    total: int,
    *,
    confidence: float = GATE_CONFIDENCE_LEVEL,
) -> float:
    if not isinstance(failures, (int, np.integer)) or not isinstance(
        total, (int, np.integer)
    ):
        raise ValueError("Clopper-Pearson counts must be integers")
    failures = int(failures)
    total = int(total)
    if total <= 0 or failures < 0 or failures > total:
        raise ValueError("Clopper-Pearson counts are invalid")
    if not 0.0 < confidence < 1.0:
        raise ValueError("Clopper-Pearson confidence must lie in (0, 1)")
    if failures == total:
        return 1.0
    return float(beta.ppf(confidence, failures + 1, total - failures))


def grouped_bootstrap_upper(
    serious_failure: np.ndarray,
    building_groups: np.ndarray,
    *,
    replicates: int = GATE_BOOTSTRAP_REPLICATES,
    confidence: float = GATE_CONFIDENCE_LEVEL,
    seed: int = 42,
) -> float:
    failures = np.asarray(serious_failure, dtype=bool)
    groups = np.asarray(building_groups).astype(str)
    if (
        len(failures) == 0
        or len(failures) != len(groups)
        or (groups == "").any()
        or replicates != GATE_BOOTSTRAP_REPLICATES
        or seed != 42
        or not 0.0 < confidence < 1.0
    ):
        raise ValueError("grouped bootstrap inputs are invalid")
    group_keys = sorted(set(groups))
    row_counts = np.asarray([(groups == key).sum() for key in group_keys], dtype=int)
    failure_counts = np.asarray(
        [failures[groups == key].sum() for key in group_keys], dtype=int
    )
    rng = np.random.default_rng(seed)
    draws = rng.integers(
        0,
        len(group_keys),
        size=(replicates, len(group_keys)),
        endpoint=False,
    )
    denominators = row_counts[draws].sum(axis=1)
    numerators = failure_counts[draws].sum(axis=1)
    rates = numerators / denominators
    return float(np.quantile(rates, confidence, method="higher"))


def summarize_gate_risk(
    property_inputs: pd.DataFrame,
    decisions: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    role: str,
) -> GateRiskSummary:
    if role not in GATE_ROLES:
        raise ValueError("gate risk role is not registered")
    rows = property_inputs.loc[
        property_inputs["gate_role"].astype(str).eq(role)
    ].copy()
    if not {"split_row_id", "SAP", "EI"}.issubset(labels.columns):
        raise ValueError("gate risk labels are missing required columns")
    if labels["split_row_id"].astype(str).duplicated().any() or set(
        labels["split_row_id"].astype(str)
    ) != set(rows["split_row_id"].astype(str)):
        raise ValueError("gate risk labels do not match the requested role")
    if set(rows["split_row_id"].astype(str)) != set(
        decisions["split_row_id"].astype(str)
    ):
        raise ValueError("gate decisions and property inputs are misaligned")
    decision_map = decisions.set_index("split_row_id")["proposed_accept"]
    decision_map.index = decision_map.index.astype(str)
    accepted_mask = rows["split_row_id"].astype(str).map(decision_map).astype(bool)
    accepted = rows.loc[accepted_mask].copy()
    structural = _boolean_array(
        rows["structurally_eligible"], label="structurally_eligible"
    )
    total_rows = len(rows)
    accepted_rows = len(accepted)
    total_groups = int(rows["building_group_key"].astype(str).nunique())
    structural_groups = int(
        rows.loc[structural, "building_group_key"].astype(str).nunique()
    )
    accepted_groups = int(accepted["building_group_key"].astype(str).nunique())
    if accepted_rows == 0:
        return GateRiskSummary(
            role=role,
            total_rows=total_rows,
            total_building_groups=total_groups,
            structurally_eligible_rows=int(structural.sum()),
            structurally_eligible_building_groups=structural_groups,
            accepted_rows=0,
            accepted_building_groups=0,
            acceptance_rate=0.0,
            serious_sap_failures=0,
            serious_ei_failures=0,
            serious_failure_overlap=0,
            joint_serious_failures=0,
            serious_error_rate=np.nan,
            clopper_pearson_upper=np.nan,
            group_bootstrap_upper=np.nan,
            conservative_upper=np.nan,
            risk_qualifying=False,
            sap_mae=np.nan,
            ei_mae=np.nan,
            mean_sap_width_95=np.nan,
            median_sap_width_95=np.nan,
            mean_ei_width_95=np.nan,
            median_ei_width_95=np.nan,
            mean_sap_disagreement=np.nan,
            median_sap_disagreement=np.nan,
            mean_ei_disagreement=np.nan,
            median_ei_disagreement=np.nan,
            mean_joint_width_95=np.nan,
            mean_joint_disagreement=np.nan,
        )
    outcomes = serious_failure_components(accepted, labels)
    serious_sap = outcomes["serious_sap"].to_numpy(dtype=bool)
    serious_ei = outcomes["serious_ei"].to_numpy(dtype=bool)
    joint = outcomes["joint_serious_failure"].to_numpy(dtype=bool)
    failures = int(joint.sum())
    exact_upper = clopper_pearson_upper(failures, accepted_rows)
    grouped_upper = grouped_bootstrap_upper(
        joint,
        accepted["building_group_key"].astype(str).to_numpy(),
    )
    conservative = max(exact_upper, grouped_upper)
    qualifying = bool(
        accepted_rows >= GATE_MIN_ACCEPTED_ROWS
        and accepted_groups >= GATE_MIN_ACCEPTED_GROUPS
        and conservative <= GATE_MAX_SERIOUS_ERROR_RATE
    )
    return GateRiskSummary(
        role=role,
        total_rows=total_rows,
        total_building_groups=total_groups,
        structurally_eligible_rows=int(structural.sum()),
        structurally_eligible_building_groups=structural_groups,
        accepted_rows=accepted_rows,
        accepted_building_groups=accepted_groups,
        acceptance_rate=float(accepted_rows / total_rows),
        serious_sap_failures=int(serious_sap.sum()),
        serious_ei_failures=int(serious_ei.sum()),
        serious_failure_overlap=int((serious_sap & serious_ei).sum()),
        joint_serious_failures=failures,
        serious_error_rate=float(failures / accepted_rows),
        clopper_pearson_upper=exact_upper,
        group_bootstrap_upper=grouped_upper,
        conservative_upper=conservative,
        risk_qualifying=qualifying,
        sap_mae=float(outcomes["sap_absolute_error"].mean()),
        ei_mae=float(outcomes["ei_absolute_error"].mean()),
        mean_sap_width_95=float(accepted["sap_width_95"].mean()),
        median_sap_width_95=float(accepted["sap_width_95"].median()),
        mean_ei_width_95=float(accepted["ei_width_95"].mean()),
        median_ei_width_95=float(accepted["ei_width_95"].median()),
        mean_sap_disagreement=float(accepted["sap_disagreement"].mean()),
        median_sap_disagreement=float(accepted["sap_disagreement"].median()),
        mean_ei_disagreement=float(accepted["ei_disagreement"].mean()),
        median_ei_disagreement=float(accepted["ei_disagreement"].median()),
        mean_joint_width_95=float(
            ((accepted["sap_width_95"] + accepted["ei_width_95"]) / 2.0).mean()
        ),
        mean_joint_disagreement=float(
            (
                (accepted["sap_disagreement"] + accepted["ei_disagreement"])
                / 2.0
            ).mean()
        ),
    )


def evaluate_development_candidates(
    property_inputs: pd.DataFrame,
    threshold_registry: pd.DataFrame,
    labels: pd.DataFrame,
) -> pd.DataFrame:
    if tuple(threshold_registry.columns) != THRESHOLD_REGISTRY_COLUMNS:
        raise ValueError("gate threshold registry schema is invalid")
    rows: list[dict[str, object]] = []
    for candidate in threshold_registry.to_dict(orient="records"):
        decisions = apply_gate_thresholds(
            property_inputs,
            candidate,
            role=GATE_THRESHOLD_DEVELOPMENT_ROLE,
        )
        summary = summarize_gate_risk(
            property_inputs,
            decisions,
            labels,
            role=GATE_THRESHOLD_DEVELOPMENT_ROLE,
        )
        rows.append({**candidate, **asdict(summary)})
    return pd.DataFrame(rows, columns=list(DEVELOPMENT_METRIC_COLUMNS))


def select_development_proposal(
    metrics: pd.DataFrame,
) -> GateProposal:
    if tuple(metrics.columns) != DEVELOPMENT_METRIC_COLUMNS:
        raise ValueError("gate development metrics schema is invalid")
    qualifying = metrics.loc[
        _boolean_array(metrics["risk_qualifying"], label="risk_qualifying")
    ].copy()
    if qualifying.empty:
        return GateProposal(
            status=GATE_DEVELOPMENT_NO_CANDIDATE_STATUS,
            candidate_id="",
            thresholds={},
            quantiles={},
        )
    winner = qualifying.sort_values(
        [
            "accepted_rows",
            "serious_error_rate",
            "mean_joint_width_95",
            "mean_joint_disagreement",
            "sap_width_quantile",
            "ei_width_quantile",
            "sap_disagreement_quantile",
            "ei_disagreement_quantile",
        ],
        ascending=[False, True, True, True, True, True, True, True],
        kind="stable",
    ).iloc[0]
    return GateProposal(
        status="proposal_frozen",
        candidate_id=str(winner["candidate_id"]),
        thresholds={
            key: float(winner[key])
            for key in (
                "sap_width_threshold",
                "ei_width_threshold",
                "sap_disagreement_threshold",
                "ei_disagreement_threshold",
            )
        },
        quantiles={
            key: float(winner[key])
            for key in (
                "sap_width_quantile",
                "ei_width_quantile",
                "sap_disagreement_quantile",
                "ei_disagreement_quantile",
            )
        },
    )


def proposal_as_candidate(proposal: GateProposal) -> dict[str, object]:
    if proposal.status != "proposal_frozen" or not proposal.candidate_id:
        raise ValueError("gate proposal is not frozen")
    return {
        "candidate_id": proposal.candidate_id,
        **proposal.quantiles,
        **proposal.thresholds,
    }


def certify_proposal(
    property_inputs: pd.DataFrame,
    proposal: GateProposal,
    labels: pd.DataFrame | None,
) -> GateCertification:
    if proposal.status == GATE_DEVELOPMENT_NO_CANDIDATE_STATUS:
        if labels is not None:
            raise ValueError("certification labels must remain unopened without a proposal")
        return GateCertification(
            status=GATE_DEVELOPMENT_NO_CANDIDATE_STATUS,
            operational_mode="refer_all",
            proposal=proposal,
            risk=None,
        )
    candidate = proposal_as_candidate(proposal)
    if labels is None:
        raise ValueError("a frozen proposal requires certification labels")
    decisions = apply_gate_thresholds(
        property_inputs,
        candidate,
        role=GATE_RISK_CERTIFICATION_ROLE,
    )
    risk = summarize_gate_risk(
        property_inputs,
        decisions,
        labels,
        role=GATE_RISK_CERTIFICATION_ROLE,
    )
    if risk.risk_qualifying:
        return GateCertification(
            status="independent_certification_passed",
            operational_mode="certified",
            proposal=proposal,
            risk=risk,
        )
    return GateCertification(
        status=GATE_CERTIFICATION_FAILED_STATUS,
        operational_mode="refer_all",
        proposal=proposal,
        risk=risk,
    )


def build_property_decisions(
    property_inputs: pd.DataFrame,
    proposal: GateProposal,
    *,
    operational_mode: str,
) -> pd.DataFrame:
    if operational_mode not in {"certified", "refer_all"}:
        raise ValueError("gate operational mode is invalid")
    if proposal.status == GATE_DEVELOPMENT_NO_CANDIDATE_STATUS:
        proposed = pd.DataFrame(
            {
                "split_row_id": property_inputs["split_row_id"].astype(str),
                "candidate_id": "",
                "proposed_accept": False,
                "proposed_referral_reasons": property_inputs[
                    "structural_referral_reasons"
                ].map(normalize_referral_reason_text),
            }
        )
    else:
        candidate = proposal_as_candidate(proposal)
        proposed = pd.concat(
            [
                apply_gate_thresholds(property_inputs, candidate, role=role)
                for role in GATE_ROLES
            ],
            ignore_index=True,
        ).drop(columns="gate_role")
    merged = property_inputs.merge(
        proposed,
        on="split_row_id",
        how="left",
        validate="one_to_one",
    )
    proposed_accept = _boolean_array(
        merged["proposed_accept"], label="proposed_accept"
    )
    threshold_columns = (
        "sap_width_threshold",
        "ei_width_threshold",
        "sap_disagreement_threshold",
        "ei_disagreement_threshold",
    )
    if proposal.status == GATE_DEVELOPMENT_NO_CANDIDATE_STATUS:
        for column in threshold_columns:
            merged[column] = np.nan
    else:
        for column in threshold_columns:
            merged[column] = float(proposal.thresholds[column])
    merged["sap_width_margin"] = (
        merged["sap_width_threshold"] - merged["sap_width_95"]
    )
    merged["ei_width_margin"] = (
        merged["ei_width_threshold"] - merged["ei_width_95"]
    )
    merged["sap_disagreement_margin"] = (
        merged["sap_disagreement_threshold"] - merged["sap_disagreement"]
    )
    merged["ei_disagreement_margin"] = (
        merged["ei_disagreement_threshold"] - merged["ei_disagreement"]
    )
    operational_accept = (
        proposed_accept.copy()
        if operational_mode == "certified"
        else np.zeros(len(merged), dtype=bool)
    )
    final_reasons: list[str] = []
    for value in merged["proposed_referral_reasons"]:
        reasons = [
            reason
            for reason in normalize_referral_reason_text(value).split("|")
            if reason
        ]
        if operational_mode == "refer_all":
            reasons.append(GATE_OPERATIONAL_REFERRAL_REASON)
        final_reasons.append("|".join(dict.fromkeys(reasons)))
    merged["operational_accept"] = operational_accept
    merged["operational_mode"] = operational_mode
    merged["referral_reasons"] = final_reasons
    return merged.loc[:, list(PROPERTY_DECISION_COLUMNS)]
