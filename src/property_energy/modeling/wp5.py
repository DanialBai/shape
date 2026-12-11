"""Pure final-evaluation inference and calibration primitives for WP5.

Filesystem access and authorization live in :mod:`wp5_runner`.  Functions in
this module receive explicit arrays or frames and never discover outcome data
on their own.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from property_energy.config import TARGETS
from property_energy.modeling.contracts import PredictionBatch
from property_energy.modeling.local_uncertainty import (
    ExactKNNIndex,
    LocalDiagnostics,
    NeighborBatch,
    SupportThresholds,
    apply_conformal_correction,
    conformal_scores,
    finite_sample_conformal_quantile,
    global_signed_residual_base_interval,
    row_neighbor_weights,
    row_weighted_quantiles,
    support_reasons,
)
from property_energy.modeling.protocol import (
    FOUNDATION_MODELS,
    GATE_DEVELOPMENT_NO_CANDIDATE_STATUS,
    GATE_MIN_ACCEPTED_GROUPS,
    GATE_MIN_ACCEPTED_ROWS,
    GATE_NUMERIC_REFERRAL_REASONS,
    GATE_OPERATIONAL_REFERRAL_REASON,
    GATE_RISK_CERTIFICATION_ROLE,
    GATE_ROLES,
    GATE_STRUCTURAL_REFERRAL_REASONS,
    GATE_THRESHOLD_DEVELOPMENT_ROLE,
    INTERVAL_ALPHAS,
    WP2_MIN_CALIBRATION_ROWS,
)
from property_energy.modeling.sample_selection import (
    POST_SELECTION_INTERVAL_COLUMNS,
    POST_SELECTION_SCORE_COLUMNS,
    RISK_FEATURE_COLUMNS,
    SCORED_CANDIDATE_COLUMNS,
    STRATEGY_OUTPUT_COLUMNS,
    fixed_model_output,
    meta_selector_output,
    score_risk_candidates,
    select_scored_candidates,
    soft_ensemble_output,
)
from property_energy.modeling.decision_gate import (
    GATE_SPLIT_COLUMNS,
    PROPERTY_GATE_INPUT_COLUMNS,
    GateCertification,
    GateProposal,
    build_gate_split_manifest,
    build_property_gate_inputs,
    build_threshold_registry,
    build_target_gate_summary,
    certify_proposal,
    clopper_pearson_upper,
    evaluate_development_candidates,
    normalize_referral_reason_text,
    select_development_proposal,
)


WP5_REFERENCE_RESIDUAL_COLUMNS: tuple[str, ...] = (
    "split_row_id",
    "building_group_key",
    "source_city",
    "signed_residual",
    "absolute_raw_residual",
    "absolute_operational_residual",
    "reference_source",
)

WP5_BASE_INTERVAL_COLUMNS: tuple[str, ...] = (
    "split_row_id",
    "allocation",
    "model",
    "target",
    "nominal_coverage",
    "alpha",
    "raw_prediction",
    "prediction",
    "prediction_out_of_range",
    "supported",
    "support_reason",
    "interval_source",
    "neighbor_source_city_composition",
    "base_lower",
    "base_upper",
    "d_k",
    "mean_neighbor_distance",
    "n_eff",
    "local_residual_median",
    "local_residual_iqr",
    "d_max",
    "local_absolute_residual_mean",
)

WP5_MODEL_INTERVAL_COLUMNS: tuple[str, ...] = (
    *WP5_BASE_INTERVAL_COLUMNS,
    "conformal_correction",
    "lower",
    "upper",
)

WP5_PER_MODEL_SCORE_COLUMNS: tuple[str, ...] = (
    "split_row_id",
    "allocation",
    "model",
    "target",
    "nominal_coverage",
    "alpha",
    "score",
)


@dataclass(frozen=True)
class BaseIntervalInference:
    intervals: pd.DataFrame
    neighbor_indices: np.ndarray
    neighbor_distances: np.ndarray


@dataclass(frozen=True)
class PerModelCalibration:
    corrections: dict[int, float]
    scores: pd.DataFrame


@dataclass(frozen=True)
class SelectorInference:
    strategy_outputs: pd.DataFrame
    primary_candidate_audit: pd.DataFrame
    strategy_candidate_audits: dict[str, pd.DataFrame]


@dataclass(frozen=True)
class PostSelectionCalibration:
    corrections: dict[str, dict[int, float] | None]
    selected_rows: dict[str, int]
    scores: pd.DataFrame


@dataclass(frozen=True)
class GateFeasibility:
    feasible: bool
    status: str
    minimum_zero_failure_rows: int
    role_rows: dict[str, int]
    role_groups: dict[str, int]


WP5_DEPLOYABLE_STRATEGIES: tuple[str, ...] = (
    "auditable_selector",
    "lambda_zero_selector",
    "global_best",
    "meta_selector",
    "soft_ensemble",
)
WP5_FIXED_MODEL_STRATEGIES: tuple[str, ...] = tuple(
    f"fixed_model_{model}" for model in FOUNDATION_MODELS
)
WP5_SELECTION_STRATEGIES: tuple[str, ...] = (
    *WP5_DEPLOYABLE_STRATEGIES,
    *WP5_FIXED_MODEL_STRATEGIES,
)

WP5_PROPERTY_DECISION_COLUMNS: tuple[str, ...] = (
    "split_row_id",
    "allocation",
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


def _boolean_array(values: pd.Series, *, label: str) -> np.ndarray:
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.to_numpy(dtype=bool)
    normalized = values.astype(str).str.casefold()
    if set(normalized) - {"true", "false"}:
        raise ValueError(f"{label} must contain only booleans")
    return normalized.eq("true").to_numpy(dtype=bool)


def _validate_identity(model_name: str, target: str) -> None:
    if model_name not in FOUNDATION_MODELS:
        raise ValueError(f"unsupported WP5 model {model_name!r}")
    if target not in TARGETS:
        raise ValueError(f"unsupported WP5 target {target!r}")


def normalize_reference_residuals(residual_bank: pd.DataFrame) -> pd.DataFrame:
    required = {
        "split_row_id",
        "building_group_key",
        "source_city",
        "signed_residual",
        "absolute_raw_residual",
        "absolute_operational_residual",
    }
    missing = sorted(required - set(residual_bank.columns))
    if missing:
        raise ValueError("residual reference is missing columns: " + ", ".join(missing))
    result = residual_bank.loc[
        :,
        [
            "split_row_id",
            "building_group_key",
            "source_city",
            "signed_residual",
            "absolute_raw_residual",
            "absolute_operational_residual",
        ],
    ].copy()
    result["reference_source"] = "westminster_oof"
    result = result.loc[:, list(WP5_REFERENCE_RESIDUAL_COLUMNS)]
    _validate_reference_residuals(result)
    return result


def _validate_reference_residuals(residuals: pd.DataFrame) -> None:
    if tuple(residuals.columns) != WP5_REFERENCE_RESIDUAL_COLUMNS:
        raise ValueError("WP5 residual-reference schema is invalid")
    if residuals.empty or residuals["split_row_id"].astype(str).duplicated().any():
        raise ValueError("WP5 residual references must be non-empty and row-unique")
    if residuals["building_group_key"].fillna("").astype(str).eq("").any():
        raise ValueError("WP5 residual references require building groups")
    numeric = residuals.loc[
        :,
        [
            "signed_residual",
            "absolute_raw_residual",
            "absolute_operational_residual",
        ],
    ].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric[:, 1:] < 0).any():
        raise ValueError("WP5 residual references contain invalid residuals")


def build_external_residual_addition(
    prediction: PredictionBatch,
    outcomes: pd.DataFrame,
    registry: pd.DataFrame,
    *,
    city_code: str,
) -> pd.DataFrame:
    """Create out-of-city residual rows for frozen source point models."""
    required_outcomes = {"split_row_id", "SAP", "EI"}
    required_registry = {
        "split_row_id",
        "building_group_key",
        "workbook_row",
    }
    if not required_outcomes.issubset(outcomes.columns):
        raise ValueError("external residual outcomes are missing SAP or EI")
    if not required_registry.issubset(registry.columns):
        raise ValueError("external residual registry is incomplete")
    if outcomes["split_row_id"].astype(str).duplicated().any() or registry[
        "split_row_id"
    ].astype(str).duplicated().any():
        raise ValueError("external residual rows must be unique")
    ids = tuple(str(value) for value in prediction.row_ids)
    if ids != tuple(registry["split_row_id"].astype(str)):
        raise ValueError("external residual predictions are registry-misaligned")
    indexed = outcomes.copy()
    indexed["split_row_id"] = indexed["split_row_id"].astype(str)
    indexed = indexed.set_index("split_row_id")
    if set(indexed.index) != set(ids):
        raise ValueError("external residual outcomes are registry-misaligned")
    # PredictionBatch does not carry target identity; the caller supplies one
    # outcome column by retaining exactly one finite target alongside IDs.
    finite_targets = [
        target
        for target in TARGETS
        if target in indexed
        and np.isfinite(indexed[target].to_numpy(dtype=float)).all()
        and not indexed[target].isna().any()
    ]
    marker = outcomes.attrs.get("authorized_target")
    if marker not in TARGETS or marker not in finite_targets:
        raise ValueError("external residual outcomes lack an authorized target marker")
    truth = indexed.loc[list(ids), marker].to_numpy(dtype=float)
    raw_error = truth - np.asarray(prediction.raw, dtype=float)
    operational_error = truth - np.asarray(prediction.operational, dtype=float)
    result = pd.DataFrame(
        {
            "split_row_id": ids,
            "building_group_key": registry["building_group_key"].astype(str),
            "source_city": str(city_code),
            "signed_residual": operational_error,
            "absolute_raw_residual": np.abs(raw_error),
            "absolute_operational_residual": np.abs(operational_error),
            "reference_source": "external_frozen_model",
        }
    ).loc[:, list(WP5_REFERENCE_RESIDUAL_COLUMNS)]
    _validate_reference_residuals(result)
    return result


def augment_residual_reference(
    westminster_representations: np.ndarray,
    westminster_residuals: pd.DataFrame,
    external_representations: np.ndarray,
    external_residuals: pd.DataFrame,
) -> tuple[np.ndarray, pd.DataFrame]:
    base = np.asarray(westminster_representations)
    added = np.asarray(external_representations)
    if base.ndim != 2 or added.ndim != 2 or base.shape[1] != added.shape[1]:
        raise ValueError("augmented representation matrices are incompatible")
    normalized = normalize_reference_residuals(westminster_residuals)
    _validate_reference_residuals(external_residuals)
    if len(base) != len(normalized) or len(added) != len(external_residuals):
        raise ValueError("augmented representations and residuals are misaligned")
    if set(normalized["split_row_id"].astype(str)) & set(
        external_residuals["split_row_id"].astype(str)
    ):
        raise ValueError("augmented residual reference identifiers overlap")
    if not np.isfinite(base).all() or not np.isfinite(added).all():
        raise ValueError("augmented representations contain non-finite values")
    return (
        np.concatenate([base, added], axis=0),
        pd.concat([normalized, external_residuals], ignore_index=True).loc[
            :, list(WP5_REFERENCE_RESIDUAL_COLUMNS)
        ],
    )


def _source_compositions(
    source_cities: np.ndarray,
    neighbor_indices: np.ndarray,
) -> list[str]:
    values = np.asarray(source_cities).astype(str)
    rows: list[str] = []
    for indices in neighbor_indices:
        names, counts = np.unique(values[indices], return_counts=True)
        total = int(counts.sum())
        rows.append(
            ";".join(
                f"{name}:{count / total:.6f}"
                for name, count in zip(names.tolist(), counts.tolist())
            )
        )
    return rows


def query_exact_neighbors(
    model_name: str,
    query_representations: np.ndarray,
    reference_representations: np.ndarray,
    *,
    k: int,
    reference_batch_size: int = 2_048,
    query_batch_size: int = 64,
    tree_workers: int = 1,
) -> NeighborBatch:
    """Run one exact registered distance search without any outcome access."""
    query = np.asarray(query_representations)
    reference = np.asarray(reference_representations)
    if query.ndim != 2 or reference.ndim != 2 or query.shape[1] != reference.shape[1]:
        raise ValueError("WP5 query and reference representations are incompatible")
    if len(query) < 1 or len(reference) < 1 or not np.isfinite(query).all() or not np.isfinite(reference).all():
        raise ValueError("WP5 neighbor representations must be non-empty and finite")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= len(reference):
        raise ValueError("WP5 neighbor K is invalid")
    index = ExactKNNIndex(
        model_name,
        reference,
        reference_batch_size=reference_batch_size,
        query_batch_size=query_batch_size,
        tree_workers=tree_workers,
    )
    try:
        return index.query(query, k=k)
    finally:
        del index


def merge_neighbor_batches(
    primary: NeighborBatch,
    secondary: NeighborBatch,
    *,
    secondary_index_offset: int,
    k: int,
) -> NeighborBatch:
    """Merge exact top-K results for two concatenated reference banks.

    Stable ties use the canonical index of ``[primary, secondary]``.  Keeping
    K candidates from each component is sufficient to recover the exact K
    candidates of their union.
    """
    if (
        primary.indices.ndim != 2
        or secondary.indices.ndim != 2
        or primary.indices.shape != primary.distances.shape
        or secondary.indices.shape != secondary.distances.shape
        or len(primary.indices) != len(secondary.indices)
        or isinstance(secondary_index_offset, bool)
        or not isinstance(secondary_index_offset, int)
        or secondary_index_offset < 1
        or isinstance(k, bool)
        or not isinstance(k, int)
        or k < 1
        or primary.indices.shape[1] + secondary.indices.shape[1] < k
    ):
        raise ValueError("WP5 neighbor batches cannot be merged")
    if (
        (primary.indices < 0).any()
        or (secondary.indices < 0).any()
        or not np.isfinite(primary.distances).all()
        or not np.isfinite(secondary.distances).all()
        or (primary.distances < 0).any()
        or (secondary.distances < 0).any()
    ):
        raise ValueError("WP5 neighbor batches contain invalid values")
    combined_indices = np.concatenate(
        (
            primary.indices.astype(np.int64, copy=False),
            secondary.indices.astype(np.int64, copy=False)
            + secondary_index_offset,
        ),
        axis=1,
    )
    combined_distances = np.concatenate(
        (primary.distances.astype(float), secondary.distances.astype(float)),
        axis=1,
    )
    result_indices = np.empty((len(combined_indices), k), dtype=np.int64)
    result_distances = np.empty((len(combined_indices), k), dtype=float)
    for row in range(len(combined_indices)):
        order = np.lexsort((combined_indices[row], combined_distances[row]))[:k]
        result_indices[row] = combined_indices[row, order]
        result_distances[row] = combined_distances[row, order]
    return NeighborBatch(result_indices, result_distances)


def infer_model_target_base(
    prediction: PredictionBatch,
    query_representations: np.ndarray,
    reference_representations: np.ndarray | None,
    reference_residuals: pd.DataFrame,
    *,
    allocation: str,
    model_name: str,
    target: str,
    k: int,
    weighting: str,
    thresholds: SupportThresholds,
    reference_batch_size: int = 2_048,
    query_batch_size: int = 64,
    tree_workers: int = 1,
    neighbors: NeighborBatch | None = None,
) -> BaseIntervalInference:
    """Apply frozen KNN/support rules and return uncorrected base intervals."""
    _validate_identity(model_name, target)
    _validate_reference_residuals(reference_residuals)
    query = np.asarray(query_representations)
    reference = (
        None
        if reference_representations is None
        else np.asarray(reference_representations)
    )
    if len(prediction.row_ids) != len(query):
        raise ValueError("WP5 prediction and query representations are misaligned")
    if reference is not None and len(reference) != len(reference_residuals):
        raise ValueError("WP5 reference representations and residuals are misaligned")
    if (
        isinstance(k, bool)
        or not isinstance(k, int)
        or k < 1
        or k > len(reference_residuals)
    ):
        raise ValueError("WP5 K is invalid for the residual reference")
    if neighbors is None:
        if reference is None:
            raise ValueError("WP5 reference representations are required for search")
        neighbors = query_exact_neighbors(
            model_name,
            query,
            reference,
            k=k,
            reference_batch_size=reference_batch_size,
            query_batch_size=query_batch_size,
            tree_workers=tree_workers,
        )
    elif (
        neighbors.indices.shape != (len(query), k)
        or neighbors.distances.shape != (len(query), k)
        or (neighbors.indices < 0).any()
        or (neighbors.indices >= len(reference_residuals)).any()
        or not np.isfinite(neighbors.distances).all()
        or (neighbors.distances < 0).any()
    ):
        raise ValueError("WP5 precomputed neighbors are invalid")
    weights = row_neighbor_weights(neighbors.distances, weighting)
    signed = reference_residuals["signed_residual"].to_numpy(dtype=float)
    absolute = reference_residuals[
        "absolute_operational_residual"
    ].to_numpy(dtype=float)
    selected_signed = signed[neighbors.indices]
    probabilities = tuple(
        sorted(
            {
                0.25,
                0.50,
                0.75,
                *(alpha / 2.0 for alpha in INTERVAL_ALPHAS),
                *(1.0 - alpha / 2.0 for alpha in INTERVAL_ALPHAS),
            }
        )
    )
    quantiles = row_weighted_quantiles(
        selected_signed,
        probabilities,
        weights=weights,
    )
    quantile_by_probability = {
        probability: quantiles[:, position]
        for position, probability in enumerate(probabilities)
    }
    d_k = neighbors.distances[:, -1].astype(float)
    mean_distance = neighbors.distances.mean(axis=1)
    n_eff = np.square(weights.sum(axis=1)) / np.square(weights).sum(axis=1)
    median = quantile_by_probability[0.50]
    residual_iqr = quantile_by_probability[0.75] - quantile_by_probability[0.25]
    local_absolute_mean = (
        weights * absolute[neighbors.indices]
    ).sum(axis=1) / weights.sum(axis=1)
    diagnostics = [
        LocalDiagnostics(
            d_k=float(d_k[row]),
            mean_distance=float(mean_distance[row]),
            n_eff=float(n_eff[row]),
            residual_median=float(median[row]),
            residual_iqr=float(residual_iqr[row]),
        )
        for row in range(len(query))
    ]
    reasons = [support_reasons(item, thresholds) for item in diagnostics]
    supported = np.asarray([not item for item in reasons], dtype=bool)
    reason_text = ["supported" if not item else "|".join(item) for item in reasons]
    point = np.asarray(prediction.operational, dtype=float)
    compositions = _source_compositions(
        reference_residuals["source_city"].astype(str).to_numpy(),
        neighbors.indices,
    )
    common = {
        "split_row_id": tuple(str(value) for value in prediction.row_ids),
        "allocation": str(allocation),
        "model": model_name,
        "target": target,
        "raw_prediction": np.asarray(prediction.raw, dtype=float),
        "prediction": point,
        "prediction_out_of_range": np.asarray(prediction.out_of_range, dtype=bool),
        "supported": supported,
        "support_reason": reason_text,
        "interval_source": np.where(supported, "local", "global_fallback"),
        "neighbor_source_city_composition": compositions,
        "d_k": d_k,
        "mean_neighbor_distance": mean_distance,
        "n_eff": n_eff,
        "local_residual_median": median,
        "local_residual_iqr": residual_iqr,
        "d_max": float(thresholds.d_k_max),
        "local_absolute_residual_mean": local_absolute_mean,
    }
    level_frames: list[pd.DataFrame] = []
    for alpha in INTERVAL_ALPHAS:
        coverage = int(round(100 * (1.0 - alpha)))
        global_lower, global_upper = global_signed_residual_base_interval(
            0.0,
            signed,
            alpha=alpha,
        )
        lower = np.where(
            supported,
            point + quantile_by_probability[alpha / 2.0],
            point + global_lower,
        )
        upper = np.where(
            supported,
            point + quantile_by_probability[1.0 - alpha / 2.0],
            point + global_upper,
        )
        level_frames.append(
            pd.DataFrame(
                {
                    **common,
                    "nominal_coverage": coverage,
                    "alpha": alpha,
                    "base_lower": lower,
                    "base_upper": upper,
                }
            ).loc[:, list(WP5_BASE_INTERVAL_COLUMNS)]
        )
    intervals = pd.concat(level_frames, ignore_index=True)
    if {"SAP", "EI", "y_true", "residual"} & set(intervals.columns):
        raise AssertionError("outcomes leaked into WP5 model intervals")
    return BaseIntervalInference(
        intervals=intervals,
        neighbor_indices=neighbors.indices,
        neighbor_distances=neighbors.distances,
    )


def fit_per_model_calibration(
    base_intervals: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    minimum_rows: int = WP2_MIN_CALIBRATION_ROWS,
) -> PerModelCalibration:
    if tuple(base_intervals.columns) != WP5_BASE_INTERVAL_COLUMNS:
        raise ValueError("WP5 base-interval schema is invalid")
    if not {"split_row_id", "target_value"}.issubset(outcomes.columns):
        raise ValueError("WP5 calibration outcomes are incomplete")
    if outcomes["split_row_id"].astype(str).duplicated().any():
        raise ValueError("WP5 calibration outcomes must be row-unique")
    expected_ids = set(base_intervals["split_row_id"].astype(str))
    if expected_ids != set(outcomes["split_row_id"].astype(str)):
        raise ValueError("WP5 calibration outcomes are misaligned")
    indexed = outcomes.copy()
    indexed["split_row_id"] = indexed["split_row_id"].astype(str)
    indexed = indexed.set_index("split_row_id")
    truth = indexed["target_value"]
    if not np.isfinite(truth.to_numpy(dtype=float)).all():
        raise ValueError("WP5 calibration outcomes must be finite")
    corrections: dict[int, float] = {}
    score_frames: list[pd.DataFrame] = []
    for coverage, rows in base_intervals.groupby("nominal_coverage", sort=True):
        level = rows.reset_index(drop=True)
        values = truth.loc[level["split_row_id"].astype(str)].to_numpy(dtype=float)
        scores = conformal_scores(
            values,
            level["base_lower"].to_numpy(dtype=float),
            level["base_upper"].to_numpy(dtype=float),
        )
        alpha_values = set(level["alpha"].astype(float))
        if len(alpha_values) != 1:
            raise ValueError("WP5 calibration interval level has mixed alpha")
        alpha = float(next(iter(alpha_values)))
        correction = finite_sample_conformal_quantile(
            scores,
            alpha=alpha,
            minimum_rows=minimum_rows,
        )
        corrections[int(coverage)] = correction
        score_frames.append(
            pd.DataFrame(
                {
                    "split_row_id": level["split_row_id"].astype(str),
                    "allocation": level["allocation"].astype(str),
                    "model": level["model"].astype(str),
                    "target": level["target"].astype(str),
                    "nominal_coverage": int(coverage),
                    "alpha": alpha,
                    "score": scores,
                }
            )
        )
    if set(corrections) != {90, 95}:
        raise ValueError("WP5 calibration requires 90% and 95% intervals")
    return PerModelCalibration(
        corrections=corrections,
        scores=pd.concat(score_frames, ignore_index=True).loc[
            :, list(WP5_PER_MODEL_SCORE_COLUMNS)
        ],
    )


def apply_per_model_calibration(
    base_intervals: pd.DataFrame,
    corrections: Mapping[int, float],
) -> pd.DataFrame:
    if tuple(base_intervals.columns) != WP5_BASE_INTERVAL_COLUMNS:
        raise ValueError("WP5 base-interval schema is invalid")
    if set(int(key) for key in corrections) != {90, 95}:
        raise ValueError("WP5 per-model corrections must contain 90 and 95")
    rows: list[pd.DataFrame] = []
    for coverage, level in base_intervals.groupby("nominal_coverage", sort=False):
        correction = float(corrections[int(coverage)])
        lower, upper = apply_conformal_correction(
            level["base_lower"].to_numpy(dtype=float),
            level["base_upper"].to_numpy(dtype=float),
            correction,
        )
        result = level.copy()
        result["conformal_correction"] = correction
        result["lower"] = lower
        result["upper"] = upper
        rows.append(result.loc[:, list(WP5_MODEL_INTERVAL_COLUMNS)])
    output = pd.concat(rows, ignore_index=True)
    if {"SAP", "EI", "target_value", "y_true"} & set(output.columns):
        raise AssertionError("outcomes leaked into calibrated WP5 intervals")
    return output


def intervals_to_risk_features(intervals: pd.DataFrame) -> pd.DataFrame:
    if tuple(intervals.columns) != WP5_MODEL_INTERVAL_COLUMNS:
        raise ValueError("WP5 model-interval schema is invalid")
    level_90 = intervals.loc[
        intervals["nominal_coverage"].astype(int).eq(90)
    ].reset_index(drop=True)
    level_95 = intervals.loc[
        intervals["nominal_coverage"].astype(int).eq(95)
    ].reset_index(drop=True)
    if (
        level_90.empty
        or len(level_90) != len(level_95)
        or tuple(level_90["split_row_id"].astype(str))
        != tuple(level_95["split_row_id"].astype(str))
    ):
        raise ValueError("WP5 interval levels are incomplete or misaligned")
    stable_columns = (
        "allocation",
        "model",
        "target",
        "raw_prediction",
        "prediction",
        "prediction_out_of_range",
        "supported",
        "support_reason",
        "interval_source",
        "d_k",
        "mean_neighbor_distance",
        "n_eff",
        "local_residual_iqr",
        "d_max",
        "local_absolute_residual_mean",
    )
    for column in stable_columns:
        left = level_90[column].astype(str).to_numpy()
        right = level_95[column].astype(str).to_numpy()
        if not np.array_equal(left, right):
            raise ValueError(f"WP5 interval levels disagree for {column}")
    result = pd.DataFrame(
        {
            "split_row_id": level_95["split_row_id"].astype(str),
            "allocation": level_95["allocation"].astype(str),
            "model": level_95["model"].astype(str),
            "target": level_95["target"].astype(str),
            "raw_prediction": level_95["raw_prediction"].to_numpy(dtype=float),
            "prediction": level_95["prediction"].to_numpy(dtype=float),
            "prediction_out_of_range": _boolean_array(
                level_95["prediction_out_of_range"],
                label="prediction_out_of_range",
            ),
            "supported": _boolean_array(level_95["supported"], label="supported"),
            "support_reason": level_95["support_reason"].astype(str),
            "interval_source": level_95["interval_source"].astype(str),
            "lower_90": level_90["lower"].to_numpy(dtype=float),
            "upper_90": level_90["upper"].to_numpy(dtype=float),
            "lower_95": level_95["lower"].to_numpy(dtype=float),
            "upper_95": level_95["upper"].to_numpy(dtype=float),
            "d_k": level_95["d_k"].to_numpy(dtype=float),
            "mean_neighbor_distance": level_95[
                "mean_neighbor_distance"
            ].to_numpy(dtype=float),
            "n_eff": level_95["n_eff"].to_numpy(dtype=float),
            "local_residual_iqr": level_95[
                "local_residual_iqr"
            ].to_numpy(dtype=float),
            "d_max": level_95["d_max"].to_numpy(dtype=float),
            "local_absolute_residual_mean": level_95[
                "local_absolute_residual_mean"
            ].to_numpy(dtype=float),
        }
    ).loc[:, list(RISK_FEATURE_COLUMNS)]
    return result


def run_frozen_selector_strategies(
    risk_features: pd.DataFrame,
    selector_configuration: Mapping[str, Any],
    meta_models: Mapping[str, Any],
) -> SelectorInference:
    """Replay five deployable selectors and six fixed-model comparisons."""
    required = {"primary", "lambda_zero", "global_errors", "global_best"}
    if not required.issubset(selector_configuration):
        raise ValueError("WP5 selector configuration is incomplete")
    global_errors = {
        str(key): float(value)
        for key, value in dict(selector_configuration["global_errors"]).items()
    }
    if set(global_errors) != set(FOUNDATION_MODELS):
        raise ValueError("WP5 selector global errors are incomplete")
    primary_configuration = dict(selector_configuration["primary"])
    lambda_configuration = dict(selector_configuration["lambda_zero"])
    primary_scored = score_risk_candidates(
        risk_features,
        global_errors,
        kappa=float(primary_configuration["kappa"]),
        lambda_value=float(primary_configuration["lambda"]),
    )
    primary, primary_audit = select_scored_candidates(
        primary_scored,
        strategy="auditable_selector",
    )
    lambda_scored = score_risk_candidates(
        risk_features,
        global_errors,
        kappa=float(lambda_configuration["kappa"]),
        lambda_value=float(lambda_configuration["lambda"]),
    )
    lambda_output, lambda_audit = select_scored_candidates(
        lambda_scored,
        strategy="lambda_zero_selector",
    )
    global_best = str(selector_configuration["global_best"])
    if global_best not in FOUNDATION_MODELS:
        raise ValueError("WP5 global-best selector model is invalid")
    global_output = fixed_model_output(
        primary_scored,
        model_name=global_best,
        strategy="global_best",
    )
    meta_output, meta_audit = meta_selector_output(primary_scored, meta_models)
    soft_output = soft_ensemble_output(primary_scored)
    fixed_outputs = [
        fixed_model_output(
            primary_scored,
            model_name=model,
            strategy=f"fixed_model_{model}",
        )
        for model in FOUNDATION_MODELS
    ]
    outputs = pd.concat(
        [
            primary,
            lambda_output,
            global_output,
            meta_output,
            soft_output,
            *fixed_outputs,
        ],
        ignore_index=True,
    ).loc[:, list(STRATEGY_OUTPUT_COLUMNS)]
    if set(outputs["strategy"].astype(str)) != set(WP5_SELECTION_STRATEGIES):
        raise ValueError("WP5 selector comparison strategy set is incomplete")
    expected_rows = risk_features["split_row_id"].astype(str).nunique()
    counts = outputs.groupby("strategy")["split_row_id"].nunique()
    if not counts.eq(expected_rows).all():
        raise ValueError("WP5 selector outputs are not property-complete")
    return SelectorInference(
        strategy_outputs=outputs,
        primary_candidate_audit=primary_audit,
        strategy_candidate_audits={
            "auditable_selector": primary_audit,
            "lambda_zero_selector": lambda_audit,
            "meta_selector": meta_audit,
        },
    )


def apply_post_selection_corrections(
    strategy_outputs: pd.DataFrame,
    corrections: Mapping[str, Mapping[int | str, float] | None],
) -> pd.DataFrame:
    """Apply already-fitted corrections to every frozen deployable strategy."""
    if tuple(strategy_outputs.columns) != STRATEGY_OUTPUT_COLUMNS:
        raise ValueError("WP5 strategy-output schema is invalid")
    strategies = set(strategy_outputs["strategy"].astype(str))
    if strategies != set(corrections):
        raise ValueError("WP5 post-selection corrections do not match strategies")
    rows: list[pd.DataFrame] = []
    for strategy, output in strategy_outputs.groupby("strategy", sort=False):
        supplied = corrections[str(strategy)]
        levels: dict[int, float] | None
        if supplied is None:
            levels = None
        else:
            raw = dict(supplied)
            levels = {int(level): float(value) for level, value in raw.items()}
            if set(levels) != {90, 95} or any(
                not np.isfinite(value) or value < 0 for value in levels.values()
            ):
                raise ValueError(f"WP5 corrections are invalid for {strategy}")
        selected = _boolean_array(output["selected"], label="selected")
        if levels is None:
            selected = np.zeros(len(output), dtype=bool)
        for coverage, alpha in ((90, 0.10), (95, 0.05)):
            pre_lower = output[f"pre_lower_{coverage}"].to_numpy(dtype=float)
            pre_upper = output[f"pre_upper_{coverage}"].to_numpy(dtype=float)
            lower = np.full(len(output), np.nan, dtype=float)
            upper = np.full(len(output), np.nan, dtype=float)
            if selected.any() and levels is not None:
                corrected_lower, corrected_upper = apply_conformal_correction(
                    pre_lower[selected],
                    pre_upper[selected],
                    levels[coverage],
                )
                lower[selected] = corrected_lower
                upper[selected] = corrected_upper
            rows.append(
                pd.DataFrame(
                    {
                        "split_row_id": output["split_row_id"].astype(str),
                        "allocation": output["allocation"].astype(str),
                        "target": output["target"].astype(str),
                        "strategy": str(strategy),
                        "selected": selected,
                        "selected_model": output["selected_model"].astype(str),
                        "selected_models": output["selected_models"].astype(str),
                        "prediction": output["prediction"].to_numpy(dtype=float),
                        "nominal_coverage": coverage,
                        "alpha": alpha,
                        "pre_lower": pre_lower,
                        "pre_upper": pre_upper,
                        "post_selection_correction": (
                            levels[coverage] if levels is not None else np.nan
                        ),
                        "lower": lower,
                        "upper": upper,
                        "referral_reason": (
                            output["referral_reason"].astype(str)
                            if levels is not None
                            else "insufficient_post_selection_calibration"
                        ),
                    }
                )
            )
    result = pd.concat(rows, ignore_index=True).loc[
        :, list(POST_SELECTION_INTERVAL_COLUMNS)
    ]
    return result


def fit_post_selection_corrections(
    strategy_outputs: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    calibration_allocation: str,
    minimum_rows: int = 20,
) -> PostSelectionCalibration:
    """Fit role-isolated strategy corrections without cross-strategy rescue."""
    if tuple(strategy_outputs.columns) != STRATEGY_OUTPUT_COLUMNS:
        raise ValueError("WP5 strategy-output schema is invalid")
    if not {"split_row_id", "target_value"}.issubset(outcomes.columns):
        raise ValueError("WP5 post-selection outcomes are incomplete")
    if outcomes["split_row_id"].astype(str).duplicated().any():
        raise ValueError("WP5 post-selection outcomes must be row-unique")
    calibration = strategy_outputs.loc[
        strategy_outputs["allocation"].astype(str).eq(calibration_allocation)
    ]
    if set(calibration["split_row_id"].astype(str)) != set(
        outcomes["split_row_id"].astype(str)
    ):
        raise ValueError("WP5 post-selection outcomes are misaligned")
    indexed = outcomes.copy()
    indexed["split_row_id"] = indexed["split_row_id"].astype(str)
    indexed = indexed.set_index("split_row_id")["target_value"]
    corrections: dict[str, dict[int, float] | None] = {}
    selected_rows: dict[str, int] = {}
    score_frames: list[pd.DataFrame] = []
    for strategy in WP5_SELECTION_STRATEGIES:
        rows = calibration.loc[
            calibration["strategy"].astype(str).eq(strategy)
        ].reset_index(drop=True)
        selected = _boolean_array(rows["selected"], label="selected")
        selected_rows[strategy] = int(selected.sum())
        if strategy in WP5_FIXED_MODEL_STRATEGIES:
            # The fixed-model comparator already carries the independently
            # calibrated per-model interval.  There is no selection event and
            # therefore no post-selection correction to fit.
            corrections[strategy] = {90: 0.0, 95: 0.0}
            continue
        if selected.sum() < minimum_rows:
            corrections[strategy] = None
            continue
        selected_frame = rows.loc[selected].reset_index(drop=True)
        truth = indexed.loc[
            selected_frame["split_row_id"].astype(str)
        ].to_numpy(dtype=float)
        levels: dict[int, float] = {}
        for coverage, alpha in ((90, 0.10), (95, 0.05)):
            scores = conformal_scores(
                truth,
                selected_frame[f"pre_lower_{coverage}"].to_numpy(dtype=float),
                selected_frame[f"pre_upper_{coverage}"].to_numpy(dtype=float),
            )
            levels[coverage] = finite_sample_conformal_quantile(
                scores,
                alpha=alpha,
                minimum_rows=minimum_rows,
            )
            score_frames.append(
                pd.DataFrame(
                    {
                        "split_row_id": selected_frame["split_row_id"].astype(str),
                        "allocation": calibration_allocation,
                        "target": selected_frame["target"].astype(str),
                        "strategy": strategy,
                        "nominal_coverage": coverage,
                        "alpha": alpha,
                        "score": scores,
                    }
                )
            )
        corrections[strategy] = levels
    scores = (
        pd.concat(score_frames, ignore_index=True).loc[
            :, list(POST_SELECTION_SCORE_COLUMNS)
        ]
        if score_frames
        else pd.DataFrame(columns=list(POST_SELECTION_SCORE_COLUMNS))
    )
    return PostSelectionCalibration(corrections, selected_rows, scores)


def build_final_property_inputs(
    registry: pd.DataFrame,
    sap_selected_intervals: pd.DataFrame,
    sap_candidate_audit: pd.DataFrame,
    ei_selected_intervals: pd.DataFrame,
    ei_candidate_audit: pd.DataFrame,
    *,
    allocation: str,
    gate_roles: pd.Series | None = None,
) -> pd.DataFrame:
    """Build label-free joint gate inputs for calibration or final evaluation."""
    required_registry = {
        "split_row_id",
        "dwelling_key",
        "building_group_key",
        "workbook_row",
    }
    if not required_registry.issubset(registry.columns):
        raise ValueError("WP5 gate registry is incomplete")
    if registry["split_row_id"].astype(str).duplicated().any():
        raise ValueError("WP5 gate registry must be row-unique")
    if gate_roles is None:
        roles = pd.Series(
            GATE_THRESHOLD_DEVELOPMENT_ROLE,
            index=registry.index,
            dtype=object,
        )
    else:
        roles = gate_roles.reset_index(drop=True).astype(str)
        if len(roles) != len(registry) or set(roles) - set(GATE_ROLES):
            raise ValueError("WP5 gate roles are invalid")
    split = registry.loc[
        :,
        ["split_row_id", "dwelling_key", "building_group_key", "workbook_row"],
    ].copy()
    split["gate_role"] = roles.to_numpy()
    split = split.loc[:, list(GATE_SPLIT_COLUMNS)]

    def target_summary(
        selected: pd.DataFrame,
        audit: pd.DataFrame,
        target: str,
    ) -> pd.DataFrame:
        if tuple(selected.columns) != POST_SELECTION_INTERVAL_COLUMNS:
            raise ValueError("WP5 selected-interval schema is invalid")
        if tuple(audit.columns) != SCORED_CANDIDATE_COLUMNS:
            raise ValueError("WP5 selector-audit schema is invalid")
        primary = selected.loc[
            selected["strategy"].astype(str).eq("auditable_selector")
        ].copy()
        primary["allocation"] = "gate_calibration"
        prepared_audit = audit.copy()
        prepared_audit["allocation"] = "gate_calibration"
        return build_target_gate_summary(primary, prepared_audit, target=target)

    sap_summary = target_summary(
        sap_selected_intervals,
        sap_candidate_audit,
        "SAP",
    )
    ei_summary = target_summary(
        ei_selected_intervals,
        ei_candidate_audit,
        "EI",
    )
    properties = build_property_gate_inputs(split, sap_summary, ei_summary)
    properties["allocation"] = str(allocation)
    return properties.loc[:, list(PROPERTY_GATE_INPUT_COLUMNS)]


def minimum_zero_failure_gate_rows() -> int:
    rows = max(1, GATE_MIN_ACCEPTED_ROWS)
    while clopper_pearson_upper(0, rows) > 0.05:
        rows += 1
    return rows


def assess_gate_feasibility(split_manifest: pd.DataFrame) -> GateFeasibility:
    if tuple(split_manifest.columns) != GATE_SPLIT_COLUMNS:
        raise ValueError("WP5 gate-feasibility split schema is invalid")
    if set(split_manifest["gate_role"].astype(str)) != set(GATE_ROLES):
        raise ValueError("WP5 gate-feasibility split must contain both roles")
    minimum_rows = minimum_zero_failure_gate_rows()
    role_rows = {
        role: int(split_manifest["gate_role"].astype(str).eq(role).sum())
        for role in GATE_ROLES
    }
    role_groups = {
        role: int(
            split_manifest.loc[
                split_manifest["gate_role"].astype(str).eq(role),
                "building_group_key",
            ]
            .astype(str)
            .nunique()
        )
        for role in GATE_ROLES
    }
    feasible = all(
        role_rows[role] >= minimum_rows
        and role_groups[role] >= GATE_MIN_ACCEPTED_GROUPS
        for role in GATE_ROLES
    )
    return GateFeasibility(
        feasible=feasible,
        status=(
            "outcome_access_required"
            if feasible
            else "insufficient_evidence_refer_all_without_outcomes"
        ),
        minimum_zero_failure_rows=minimum_rows,
        role_rows=role_rows,
        role_groups=role_groups,
    )


def calibrate_external_gate(
    property_inputs: pd.DataFrame,
    labels: pd.DataFrame | None,
) -> tuple[GateFeasibility, GateCertification, pd.DataFrame]:
    """Develop/certify one city-budget gate or refer all without outcomes."""
    if tuple(property_inputs.columns) != PROPERTY_GATE_INPUT_COLUMNS:
        raise ValueError("WP5 property-gate input schema is invalid")
    split = property_inputs.loc[
        :,
        [
            "split_row_id",
            "dwelling_key",
            "building_group_key",
            "workbook_row",
            "gate_role",
        ],
    ].copy()
    split = split.loc[:, list(GATE_SPLIT_COLUMNS)]
    feasibility = assess_gate_feasibility(split)
    if not feasibility.feasible:
        if labels is not None:
            raise ValueError("infeasible external gate labels must remain unopened")
        proposal = GateProposal(
            status=GATE_DEVELOPMENT_NO_CANDIDATE_STATUS,
            candidate_id="",
            thresholds={},
            quantiles={},
        )
        certification = certify_proposal(property_inputs, proposal, None)
        return feasibility, certification, pd.DataFrame()
    if labels is None:
        raise ValueError("feasible external gate requires authorized labels")
    required_labels = {"split_row_id", "SAP", "EI"}
    if not required_labels.issubset(labels.columns):
        raise ValueError("external gate labels are incomplete")
    development_ids = set(
        property_inputs.loc[
            property_inputs["gate_role"].astype(str).eq(
                GATE_THRESHOLD_DEVELOPMENT_ROLE
            ),
            "split_row_id",
        ].astype(str)
    )
    certification_ids = set(
        property_inputs.loc[
            property_inputs["gate_role"].astype(str).eq(
                GATE_RISK_CERTIFICATION_ROLE
            ),
            "split_row_id",
        ].astype(str)
    )
    indexed = labels.copy()
    indexed["split_row_id"] = indexed["split_row_id"].astype(str)
    if indexed["split_row_id"].duplicated().any() or set(indexed["split_row_id"]) != (
        development_ids | certification_ids
    ):
        raise ValueError("external gate labels are misaligned")
    thresholds = build_threshold_registry(property_inputs)
    development_labels = indexed.loc[
        indexed["split_row_id"].isin(development_ids)
    ]
    metrics = evaluate_development_candidates(
        property_inputs,
        thresholds,
        development_labels,
    )
    proposal = select_development_proposal(metrics)
    certification_labels = None
    if proposal.status != GATE_DEVELOPMENT_NO_CANDIDATE_STATUS:
        certification_labels = indexed.loc[
            indexed["split_row_id"].isin(certification_ids)
        ]
    certification = certify_proposal(
        property_inputs,
        proposal,
        certification_labels,
    )
    return feasibility, certification, metrics


def apply_gate_to_evaluation(
    property_inputs: pd.DataFrame,
    proposal: GateProposal,
    *,
    operational_mode: str,
) -> pd.DataFrame:
    """Apply one already frozen gate state to arbitrary final-evaluation rows."""
    if tuple(property_inputs.columns) != PROPERTY_GATE_INPUT_COLUMNS:
        raise ValueError("WP5 property-gate input schema is invalid")
    if operational_mode not in {"certified", "refer_all"}:
        raise ValueError("WP5 gate operational mode is invalid")
    frame = property_inputs.copy()
    structural = _boolean_array(
        frame["structurally_eligible"], label="structurally_eligible"
    )
    threshold_columns = (
        "sap_width_threshold",
        "ei_width_threshold",
        "sap_disagreement_threshold",
        "ei_disagreement_threshold",
    )
    if proposal.status == GATE_DEVELOPMENT_NO_CANDIDATE_STATUS:
        proposed = np.zeros(len(frame), dtype=bool)
        candidate_id = ""
        for column in threshold_columns:
            frame[column] = np.nan
        proposed_reasons = frame["structural_referral_reasons"].map(
            normalize_referral_reason_text
        ).tolist()
    else:
        required_thresholds = set(threshold_columns)
        if not required_thresholds.issubset(proposal.thresholds):
            raise ValueError("WP5 gate proposal thresholds are incomplete")
        for column in threshold_columns:
            frame[column] = float(proposal.thresholds[column])
        comparisons = {
            "sap_width_above_threshold": frame["sap_width_95"].to_numpy(dtype=float)
            > frame["sap_width_threshold"].to_numpy(dtype=float),
            "ei_width_above_threshold": frame["ei_width_95"].to_numpy(dtype=float)
            > frame["ei_width_threshold"].to_numpy(dtype=float),
            "sap_disagreement_above_threshold": frame[
                "sap_disagreement"
            ].to_numpy(dtype=float)
            > frame["sap_disagreement_threshold"].to_numpy(dtype=float),
            "ei_disagreement_above_threshold": frame[
                "ei_disagreement"
            ].to_numpy(dtype=float)
            > frame["ei_disagreement_threshold"].to_numpy(dtype=float),
        }
        proposed = structural & ~np.logical_or.reduce(list(comparisons.values()))
        candidate_id = proposal.candidate_id
        proposed_reasons = []
        for position, value in enumerate(frame["structural_referral_reasons"]):
            reasons = [
                reason
                for reason in normalize_referral_reason_text(value).split("|")
                if reason
            ]
            reasons.extend(
                reason
                for reason in GATE_NUMERIC_REFERRAL_REASONS
                if bool(comparisons[reason][position])
            )
            proposed_reasons.append("|".join(reasons))
    frame["candidate_id"] = candidate_id
    frame["sap_width_margin"] = (
        frame["sap_width_threshold"] - frame["sap_width_95"]
    )
    frame["ei_width_margin"] = (
        frame["ei_width_threshold"] - frame["ei_width_95"]
    )
    frame["sap_disagreement_margin"] = (
        frame["sap_disagreement_threshold"] - frame["sap_disagreement"]
    )
    frame["ei_disagreement_margin"] = (
        frame["ei_disagreement_threshold"] - frame["ei_disagreement"]
    )
    frame["proposed_accept"] = proposed
    frame["operational_accept"] = (
        proposed if operational_mode == "certified" else np.zeros(len(frame), dtype=bool)
    )
    frame["operational_mode"] = operational_mode
    final_reasons: list[str] = []
    for value in proposed_reasons:
        reasons = [reason for reason in value.split("|") if reason]
        if operational_mode == "refer_all":
            reasons.append(GATE_OPERATIONAL_REFERRAL_REASON)
        final_reasons.append("|".join(dict.fromkeys(reasons)))
    frame["referral_reasons"] = final_reasons
    return frame.loc[:, list(WP5_PROPERTY_DECISION_COLUMNS)]
