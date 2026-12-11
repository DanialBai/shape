"""Pure sample-specific selection and post-selection calibration primitives."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from property_energy.metrics import regression_metrics
from property_energy.modeling.local_uncertainty import (
    conformal_scores,
    finite_sample_conformal_quantile,
)
from property_energy.modeling.protocol import (
    FOUNDATION_MODELS,
    INTERVAL_ALPHAS,
    POST_SELECTION_CALIBRATION_ROLE,
    SELECTOR_FOLDS,
    SELECTOR_KAPPA_CANDIDATES,
    SELECTOR_LAMBDA_CANDIDATES,
    WP3_MIN_CALIBRATION_ROWS,
    WP3_MIN_FOLD_SELECTABLE_ROWS,
)


RISK_FEATURE_COLUMNS: tuple[str, ...] = (
    "split_row_id",
    "allocation",
    "model",
    "target",
    "raw_prediction",
    "prediction",
    "prediction_out_of_range",
    "supported",
    "support_reason",
    "interval_source",
    "lower_90",
    "upper_90",
    "lower_95",
    "upper_95",
    "d_k",
    "mean_neighbor_distance",
    "n_eff",
    "local_residual_iqr",
    "d_max",
    "local_absolute_residual_mean",
)

SCORED_CANDIDATE_COLUMNS: tuple[str, ...] = (
    *RISK_FEATURE_COLUMNS,
    "width_90",
    "width_95",
    "global_mae",
    "eligible",
    "eligibility_reason",
    "reliability",
    "shrunk_risk",
    "width_penalty",
    "score",
    "selection_reason",
)

STRATEGY_OUTPUT_COLUMNS: tuple[str, ...] = (
    "split_row_id",
    "allocation",
    "target",
    "strategy",
    "selected",
    "selected_model",
    "selected_models",
    "prediction",
    "pre_lower_90",
    "pre_upper_90",
    "pre_lower_95",
    "pre_upper_95",
    "selected_score",
    "selected_global_mae",
    "selected_local_error",
    "selected_reliability",
    "selected_shrunk_risk",
    "selected_width_penalty",
    "referral_reason",
)

POST_SELECTION_SCORE_COLUMNS: tuple[str, ...] = (
    "split_row_id",
    "allocation",
    "target",
    "strategy",
    "nominal_coverage",
    "alpha",
    "score",
)

POST_SELECTION_INTERVAL_COLUMNS: tuple[str, ...] = (
    "split_row_id",
    "allocation",
    "target",
    "strategy",
    "selected",
    "selected_model",
    "selected_models",
    "prediction",
    "nominal_coverage",
    "alpha",
    "pre_lower",
    "pre_upper",
    "post_selection_correction",
    "lower",
    "upper",
    "referral_reason",
)

META_FEATURE_COLUMNS: tuple[str, ...] = (
    "global_mae",
    "local_absolute_residual_mean",
    "width_95",
    "d_k",
    "mean_neighbor_distance",
    "n_eff",
    "local_residual_iqr",
    "prediction_rank",
    "cross_model_disagreement",
)

META_ESTIMATOR_CONFIGURATION: dict[str, object] = {
    "max_iter": 200,
    "learning_rate": 0.05,
    "max_depth": 3,
    "loss": "absolute_error",
    "random_state": 42,
}


@dataclass(frozen=True)
class SelectorParameterSelection:
    kappa: float
    lambda_value: float
    candidates: pd.DataFrame
    oof_outputs: pd.DataFrame
    oof_candidate_audit: pd.DataFrame


@dataclass(frozen=True)
class PostSelectionCalibration:
    scores: pd.DataFrame
    quantiles: dict[str, dict[int, float]]
    intervals: pd.DataFrame


def _model_order(values: pd.Series) -> pd.Series:
    order = {model: index for index, model in enumerate(FOUNDATION_MODELS)}
    result = values.astype(str).map(order)
    if result.isna().any():
        unknown = sorted(set(values.astype(str)) - set(order))
        raise ValueError("unregistered model values: " + ", ".join(unknown))
    return result.astype(int)


def _boolean_array(values: pd.Series, *, label: str) -> np.ndarray:
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.to_numpy(dtype=bool)
    normalized = values.astype(str).str.casefold()
    if set(normalized) - {"true", "false"}:
        raise ValueError(f"{label} must contain only booleans")
    return normalized.eq("true").to_numpy(dtype=bool)


def build_selector_fold_manifest(
    rows: pd.DataFrame,
    *,
    seed: int = 42,
    folds: tuple[str, ...] = SELECTOR_FOLDS,
) -> pd.DataFrame:
    """Assign complete groups to deterministic, label-free balanced folds."""
    required = {"split_row_id", "building_group_key", "workbook_row"}
    if not required.issubset(rows.columns):
        raise ValueError("selector-fold rows are missing registry columns")
    if seed != 42:
        raise ValueError("selector-fold seed is locked to 42")
    if len(folds) != 5 or len(set(folds)) != len(folds):
        raise ValueError("selector development requires five unique folds")
    frame = rows.loc[:, ["split_row_id", "building_group_key", "workbook_row"]].copy()
    frame["split_row_id"] = frame["split_row_id"].astype(str)
    frame["building_group_key"] = frame["building_group_key"].astype(str)
    if frame.empty or frame["split_row_id"].duplicated().any():
        raise ValueError("selector-fold rows must be non-empty and row-unique")
    if frame["building_group_key"].eq("").any():
        raise ValueError("selector-fold building groups must be non-empty")
    groups = (
        frame.groupby("building_group_key", sort=False)
        .size()
        .rename("rows")
        .reset_index()
    )
    groups["tie_hash"] = groups["building_group_key"].map(
        lambda value: sha256(f"{seed}|{value}".encode("utf-8")).hexdigest()
    )
    groups = groups.sort_values(
        ["rows", "tie_hash", "building_group_key"],
        ascending=[False, True, True],
        kind="stable",
    )
    loads = {fold: 0 for fold in folds}
    mapping: dict[str, str] = {}
    for row in groups.itertuples(index=False):
        chosen = min(folds, key=lambda fold: (loads[fold], folds.index(fold)))
        mapping[str(row.building_group_key)] = chosen
        loads[chosen] += int(row.rows)
    if any(load == 0 for load in loads.values()):
        raise ValueError("selector-fold assignment produced an empty fold")
    frame["fold"] = frame["building_group_key"].map(mapping)
    frame = frame.sort_values("workbook_row", kind="stable").reset_index(drop=True)
    if frame.groupby("building_group_key")["fold"].nunique().gt(1).any():
        raise AssertionError("selector building group spans multiple folds")
    return frame.loc[
        :, ["split_row_id", "building_group_key", "workbook_row", "fold"]
    ]


def validate_risk_features(
    features: pd.DataFrame,
    *,
    require_all_models: bool = True,
) -> pd.DataFrame:
    if tuple(features.columns) != RISK_FEATURE_COLUMNS:
        raise ValueError("risk-feature schema is invalid")
    frame = features.copy()
    if frame.empty or frame.duplicated(["split_row_id", "model", "target"]).any():
        raise ValueError("risk features must be non-empty and candidate-unique")
    if frame["split_row_id"].isna().any() or frame["allocation"].isna().any():
        raise ValueError("risk features contain missing row identity")
    _model_order(frame["model"])
    if frame["target"].nunique() != 1 or frame["allocation"].isna().any():
        raise ValueError("risk features must contain one target")
    counts = frame.groupby("split_row_id")["model"].nunique()
    expected = len(FOUNDATION_MODELS) if require_all_models else int(counts.max())
    if not counts.eq(expected).all():
        raise ValueError("risk features do not contain a complete model set per row")
    repeated = frame.groupby("split_row_id")[["allocation", "target"]].nunique()
    if repeated.gt(1).any().any():
        raise ValueError("risk-feature row roles or targets disagree across models")
    return frame


def global_mae_by_model(
    features: pd.DataFrame,
    labels: pd.Series,
) -> dict[str, float]:
    frame = validate_risk_features(features, require_all_models=False)
    target_values = labels.copy()
    target_values.index = target_values.index.astype(str)
    if target_values.index.duplicated().any() or not np.isfinite(
        target_values.to_numpy(dtype=float)
    ).all():
        raise ValueError("global-MAE labels must be finite and row-unique")
    row_ids = set(frame["split_row_id"].astype(str))
    if row_ids != set(target_values.index):
        raise ValueError("global-MAE labels and risk rows are misaligned")
    result: dict[str, float] = {}
    for model_name, model_rows in frame.groupby("model", sort=False):
        truth = target_values.loc[model_rows["split_row_id"].astype(str)].to_numpy(
            dtype=float
        )
        prediction = model_rows["prediction"].to_numpy(dtype=float)
        if not np.isfinite(prediction).all():
            raise ValueError("global-MAE predictions must be finite")
        result[str(model_name)] = float(np.mean(np.abs(truth - prediction)))
    return result


def _eligibility_reasons(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    supported = _boolean_array(frame["supported"], label="supported")
    out_of_range = _boolean_array(
        frame["prediction_out_of_range"], label="prediction_out_of_range"
    )
    numeric = (
        "raw_prediction",
        "prediction",
        "lower_90",
        "upper_90",
        "lower_95",
        "upper_95",
        "d_k",
        "mean_neighbor_distance",
        "n_eff",
        "local_residual_iqr",
        "d_max",
        "local_absolute_residual_mean",
    )
    finite = np.isfinite(frame.loc[:, numeric].to_numpy(dtype=float)).all(axis=1)
    ordered = (
        frame["lower_90"].to_numpy(dtype=float)
        <= frame["upper_90"].to_numpy(dtype=float)
    ) & (
        frame["lower_95"].to_numpy(dtype=float)
        <= frame["upper_95"].to_numpy(dtype=float)
    )
    bounded = frame.loc[
        :, ["lower_90", "upper_90", "lower_95", "upper_95"]
    ].apply(lambda column: column.between(1.0, 100.0)).all(axis=1).to_numpy()
    local = frame["interval_source"].astype(str).eq("local").to_numpy()
    positive_support = (
        (frame["d_max"].to_numpy(dtype=float) > 0)
        & (frame["d_k"].to_numpy(dtype=float) >= 0)
        & (frame["n_eff"].to_numpy(dtype=float) > 0)
        & (frame["local_residual_iqr"].to_numpy(dtype=float) >= 0)
        & (frame["local_absolute_residual_mean"].to_numpy(dtype=float) >= 0)
    )
    eligible = (
        supported
        & ~out_of_range
        & finite
        & ordered
        & bounded
        & local
        & positive_support
    )
    reasons: list[str] = []
    for index in range(len(frame)):
        row_reasons: list[str] = []
        if not supported[index]:
            row_reasons.append(
                "unsupported:" + str(frame.iloc[index]["support_reason"])
            )
        if not local[index]:
            row_reasons.append("global_fallback")
        if out_of_range[index]:
            row_reasons.append("prediction_out_of_range")
        if not finite[index]:
            row_reasons.append("non_finite")
        if not ordered[index]:
            row_reasons.append("unordered_interval")
        if not bounded[index]:
            row_reasons.append("interval_out_of_bounds")
        if finite[index] and not positive_support[index]:
            row_reasons.append("invalid_support_diagnostics")
        reasons.append("eligible" if not row_reasons else "|".join(row_reasons))
    return eligible, reasons


def score_risk_candidates(
    features: pd.DataFrame,
    global_errors: Mapping[str, float],
    *,
    kappa: float,
    lambda_value: float,
) -> pd.DataFrame:
    frame = validate_risk_features(features, require_all_models=False).copy()
    if kappa not in SELECTOR_KAPPA_CANDIDATES:
        raise ValueError("kappa is not registered")
    if lambda_value not in (*SELECTOR_LAMBDA_CANDIDATES, 0.0):
        raise ValueError("lambda is not registered")
    if set(frame["model"].astype(str)) != set(global_errors):
        raise ValueError("global errors do not match the candidate model set")
    if not all(np.isfinite(value) and value >= 0 for value in global_errors.values()):
        raise ValueError("global errors must be finite and non-negative")
    frame["width_90"] = frame["upper_90"] - frame["lower_90"]
    frame["width_95"] = frame["upper_95"] - frame["lower_95"]
    frame["global_mae"] = frame["model"].map(global_errors)
    eligible, eligibility_reason = _eligibility_reasons(frame)
    frame["eligible"] = eligible
    frame["eligibility_reason"] = eligibility_reason
    with np.errstate(divide="ignore", invalid="ignore"):
        reliability = (
            frame["n_eff"].to_numpy(dtype=float)
            / (frame["n_eff"].to_numpy(dtype=float) + float(kappa))
            * np.maximum(
                0.0,
                1.0
                - frame["d_k"].to_numpy(dtype=float)
                / frame["d_max"].to_numpy(dtype=float),
            )
        )
    frame["reliability"] = reliability
    frame["shrunk_risk"] = (
        (1.0 - reliability) * frame["global_mae"].to_numpy(dtype=float)
        + reliability
        * frame["local_absolute_residual_mean"].to_numpy(dtype=float)
    )
    frame["width_penalty"] = float(lambda_value) * frame["width_95"] / 2.0
    frame["score"] = frame["shrunk_risk"] + frame["width_penalty"]
    invalid_score = ~np.isfinite(frame["score"].to_numpy(dtype=float)) | (
        frame["score"].to_numpy(dtype=float) < 0
    )
    if (invalid_score & eligible).any():
        raise ValueError("eligible selector scores must be finite and non-negative")
    frame["selection_reason"] = "not_evaluated"
    return frame.loc[:, list(SCORED_CANDIDATE_COLUMNS)]


def _empty_strategy_row(group: pd.DataFrame, *, strategy: str) -> dict[str, object]:
    first = group.iloc[0]
    return {
        "split_row_id": str(first["split_row_id"]),
        "allocation": str(first["allocation"]),
        "target": str(first["target"]),
        "strategy": strategy,
        "selected": False,
        "selected_model": "",
        "selected_models": "",
        "prediction": np.nan,
        "pre_lower_90": np.nan,
        "pre_upper_90": np.nan,
        "pre_lower_95": np.nan,
        "pre_upper_95": np.nan,
        "selected_score": np.nan,
        "selected_global_mae": np.nan,
        "selected_local_error": np.nan,
        "selected_reliability": np.nan,
        "selected_shrunk_risk": np.nan,
        "selected_width_penalty": np.nan,
        "referral_reason": "no_eligible_model",
    }


def _strategy_row_from_candidate(
    winner: pd.Series,
    *,
    strategy: str,
) -> dict[str, object]:
    return {
        "split_row_id": str(winner["split_row_id"]),
        "allocation": str(winner["allocation"]),
        "target": str(winner["target"]),
        "strategy": strategy,
        "selected": True,
        "selected_model": str(winner["model"]),
        "selected_models": str(winner["model"]),
        "prediction": float(winner["prediction"]),
        "pre_lower_90": float(winner["lower_90"]),
        "pre_upper_90": float(winner["upper_90"]),
        "pre_lower_95": float(winner["lower_95"]),
        "pre_upper_95": float(winner["upper_95"]),
        "selected_score": float(winner["score"]),
        "selected_global_mae": float(winner["global_mae"]),
        "selected_local_error": float(winner["local_absolute_residual_mean"]),
        "selected_reliability": float(winner["reliability"]),
        "selected_shrunk_risk": float(winner["shrunk_risk"]),
        "selected_width_penalty": float(winner["width_penalty"]),
        "referral_reason": "selected",
    }


def select_scored_candidates(
    scored: pd.DataFrame,
    *,
    strategy: str = "auditable_selector",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if tuple(scored.columns) != SCORED_CANDIDATE_COLUMNS:
        raise ValueError("scored-candidate schema is invalid")
    audit = scored.copy()
    audit["model_order"] = _model_order(audit["model"])
    outputs: list[dict[str, object]] = []
    for _, group in audit.groupby("split_row_id", sort=False):
        eligible = group.loc[_boolean_array(group["eligible"], label="eligible")]
        if eligible.empty:
            audit.loc[group.index, "selection_reason"] = group[
                "eligibility_reason"
            ].to_numpy()
            outputs.append(_empty_strategy_row(group, strategy=strategy))
            continue
        ranked = eligible.sort_values(
            ["score", "width_95", "global_mae", "model_order"],
            kind="stable",
        )
        winner = ranked.iloc[0]
        outputs.append(_strategy_row_from_candidate(winner, strategy=strategy))
        for index, row in group.iterrows():
            if not bool(row["eligible"]):
                reason = str(row["eligibility_reason"])
            elif index == winner.name:
                reason = "selected"
            elif float(row["score"]) != float(winner["score"]):
                reason = "higher_score"
            elif float(row["width_95"]) != float(winner["width_95"]):
                reason = "wider_95_interval"
            elif float(row["global_mae"]) != float(winner["global_mae"]):
                reason = "higher_global_mae"
            else:
                reason = "later_fixed_order"
            audit.loc[index, "selection_reason"] = reason
    return (
        pd.DataFrame(outputs).loc[:, list(STRATEGY_OUTPUT_COLUMNS)],
        audit.drop(columns="model_order").loc[:, list(SCORED_CANDIDATE_COLUMNS)],
    )


def fixed_model_output(
    scored: pd.DataFrame,
    *,
    model_name: str,
    strategy: str,
) -> pd.DataFrame:
    if model_name not in FOUNDATION_MODELS:
        raise ValueError("fixed model is not registered")
    selected_rows = scored.loc[scored["model"].astype(str).eq(model_name)].copy()
    if selected_rows["split_row_id"].duplicated().any() or selected_rows.empty:
        raise ValueError("fixed-model candidates are incomplete")
    outputs: list[dict[str, object]] = []
    for _, row in selected_rows.iterrows():
        if bool(row["eligible"]):
            outputs.append(_strategy_row_from_candidate(row, strategy=strategy))
        else:
            empty = _empty_strategy_row(row.to_frame().T, strategy=strategy)
            empty["referral_reason"] = str(row["eligibility_reason"])
            outputs.append(empty)
    return pd.DataFrame(outputs).loc[:, list(STRATEGY_OUTPUT_COLUMNS)]


def soft_ensemble_output(
    scored: pd.DataFrame,
    *,
    strategy: str = "soft_ensemble",
) -> pd.DataFrame:
    outputs: list[dict[str, object]] = []
    ordered = scored.assign(model_order=_model_order(scored["model"]))
    for _, group in ordered.groupby("split_row_id", sort=False):
        eligible = group.loc[_boolean_array(group["eligible"], label="eligible")]
        if eligible.empty:
            outputs.append(_empty_strategy_row(group, strategy=strategy))
            continue
        scores = eligible["score"].to_numpy(dtype=float)
        if not np.isfinite(scores).all() or (scores < 0).any():
            raise ValueError("soft-ensemble scores must be finite and non-negative")
        raw_weights = 1.0 / (scores + 1e-6)
        weights = raw_weights / raw_weights.sum()
        weight_by_index = pd.Series(weights, index=eligible.index)
        eligible = eligible.sort_values("model_order", kind="stable")
        weights = weight_by_index.loc[eligible.index].to_numpy(dtype=float)
        weights /= weights.sum()

        def weighted(column: str) -> float:
            return float(np.dot(weights, eligible[column].to_numpy(dtype=float)))

        members = "|".join(
            f"{model}:{weight:.12g}"
            for model, weight in zip(eligible["model"].astype(str), weights)
        )
        first = eligible.iloc[0]
        outputs.append(
            {
                "split_row_id": str(first["split_row_id"]),
                "allocation": str(first["allocation"]),
                "target": str(first["target"]),
                "strategy": strategy,
                "selected": True,
                "selected_model": "soft_ensemble",
                "selected_models": members,
                "prediction": weighted("prediction"),
                "pre_lower_90": weighted("lower_90"),
                "pre_upper_90": weighted("upper_90"),
                "pre_lower_95": weighted("lower_95"),
                "pre_upper_95": weighted("upper_95"),
                "selected_score": weighted("score"),
                "selected_global_mae": weighted("global_mae"),
                "selected_local_error": weighted("local_absolute_residual_mean"),
                "selected_reliability": weighted("reliability"),
                "selected_shrunk_risk": weighted("shrunk_risk"),
                "selected_width_penalty": weighted("width_penalty"),
                "referral_reason": "selected",
            }
        )
    return pd.DataFrame(outputs).loc[:, list(STRATEGY_OUTPUT_COLUMNS)]


def _label_values(outputs: pd.DataFrame, labels: pd.Series) -> np.ndarray:
    indexed = labels.copy()
    indexed.index = indexed.index.astype(str)
    ids = outputs["split_row_id"].astype(str)
    if ids.duplicated().any() or set(ids) != set(indexed.index):
        raise ValueError("strategy outputs and labels are misaligned")
    return indexed.loc[ids].to_numpy(dtype=float)


def strategy_metrics(
    outputs: pd.DataFrame,
    labels: pd.Series,
    *,
    minimum_selected_rows: int = 1,
) -> dict[str, object]:
    if tuple(outputs.columns) != STRATEGY_OUTPUT_COLUMNS:
        raise ValueError("strategy-output schema is invalid")
    selected = _boolean_array(outputs["selected"], label="selected")
    selected_count = int(selected.sum())
    if selected_count < minimum_selected_rows:
        raise ValueError(
            f"strategy requires at least {minimum_selected_rows} selected rows"
        )
    truth_all = _label_values(outputs, labels)
    truth = truth_all[selected]
    prediction = outputs.loc[selected, "prediction"].to_numpy(dtype=float)
    if not np.isfinite(prediction).all():
        raise ValueError("selected predictions must be finite")
    absolute_error = np.abs(truth - prediction)
    metrics: dict[str, object] = regression_metrics(truth, prediction)
    metrics.update(
        {
            "selected_rows": selected_count,
            "referral_rows": int((~selected).sum()),
            "selection_rate": float(selected.mean()),
            "mean_decision_loss": float(
                np.mean(absolute_error + 5.0 * (absolute_error > 5.0))
            ),
            "serious_error_rate": float(np.mean(absolute_error > 5.0)),
            "mean_width_90": float(
                np.mean(
                    outputs.loc[selected, "pre_upper_90"].to_numpy(dtype=float)
                    - outputs.loc[selected, "pre_lower_90"].to_numpy(dtype=float)
                )
            ),
            "mean_width_95": float(
                np.mean(
                    outputs.loc[selected, "pre_upper_95"].to_numpy(dtype=float)
                    - outputs.loc[selected, "pre_lower_95"].to_numpy(dtype=float)
                )
            ),
            "coverage_90": float(
                np.mean(
                    (truth >= outputs.loc[selected, "pre_lower_90"].to_numpy(dtype=float))
                    & (truth <= outputs.loc[selected, "pre_upper_90"].to_numpy(dtype=float))
                )
            ),
            "coverage_95": float(
                np.mean(
                    (truth >= outputs.loc[selected, "pre_lower_95"].to_numpy(dtype=float))
                    & (truth <= outputs.loc[selected, "pre_upper_95"].to_numpy(dtype=float))
                )
            ),
            "selection_frequencies": json.dumps(
                outputs.loc[selected, "selected_model"]
                .astype(str)
                .value_counts(sort=False)
                .sort_index()
                .to_dict(),
                sort_keys=True,
                separators=(",", ":"),
            ),
        }
    )
    return metrics


def _fold_outputs_for_parameters(
    features: pd.DataFrame,
    labels: pd.Series,
    fold_manifest: pd.DataFrame,
    *,
    kappa: float,
    lambda_value: float,
    strategy: str,
    minimum_fold_rows: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    outputs: list[pd.DataFrame] = []
    audits: list[pd.DataFrame] = []
    fold_map = fold_manifest.set_index("split_row_id")["fold"]
    for fold in SELECTOR_FOLDS:
        holdout_ids = set(fold_map.index[fold_map.eq(fold)].astype(str))
        train = features.loc[~features["split_row_id"].astype(str).isin(holdout_ids)]
        holdout = features.loc[features["split_row_id"].astype(str).isin(holdout_ids)]
        train_labels = labels.loc[labels.index.astype(str).isin(set(train["split_row_id"].astype(str)))]
        global_errors = global_mae_by_model(train, train_labels)
        scored = score_risk_candidates(
            holdout,
            global_errors,
            kappa=kappa,
            lambda_value=lambda_value,
        )
        selected, audit = select_scored_candidates(scored, strategy=strategy)
        if int(_boolean_array(selected["selected"], label="selected").sum()) < minimum_fold_rows:
            raise ValueError(
                f"{strategy} {fold} has fewer than {minimum_fold_rows} selectable rows"
            )
        selected.insert(4, "cv_fold", fold)
        audit.insert(len(RISK_FEATURE_COLUMNS), "cv_fold", fold)
        outputs.append(selected)
        audits.append(audit)
    output = pd.concat(outputs, ignore_index=True).sort_values(
        "split_row_id", kind="stable"
    )
    audit = pd.concat(audits, ignore_index=True).sort_values(
        ["split_row_id", "model"], kind="stable"
    )
    return output, audit


def evaluate_selector_parameter_grid(
    features: pd.DataFrame,
    labels: pd.Series,
    fold_manifest: pd.DataFrame,
    *,
    lambda_candidates: Iterable[float] = SELECTOR_LAMBDA_CANDIDATES,
    strategy: str = "auditable_selector",
    minimum_fold_rows: int = WP3_MIN_FOLD_SELECTABLE_ROWS,
) -> SelectorParameterSelection:
    risk = validate_risk_features(features)
    label_series = labels.copy()
    label_series.index = label_series.index.astype(str)
    if set(risk["split_row_id"].astype(str)) != set(label_series.index):
        raise ValueError("selector labels and risk features are misaligned")
    if set(fold_manifest["split_row_id"].astype(str)) != set(label_series.index):
        raise ValueError("selector folds and labels are misaligned")
    candidates: list[dict[str, object]] = []
    cached: dict[tuple[float, float], tuple[pd.DataFrame, pd.DataFrame]] = {}
    for kappa in SELECTOR_KAPPA_CANDIDATES:
        for lambda_value in tuple(lambda_candidates):
            outputs, audit = _fold_outputs_for_parameters(
                risk,
                label_series,
                fold_manifest,
                kappa=float(kappa),
                lambda_value=float(lambda_value),
                strategy=strategy,
                minimum_fold_rows=minimum_fold_rows,
            )
            base_outputs = outputs.drop(columns="cv_fold").loc[
                :, list(STRATEGY_OUTPUT_COLUMNS)
            ]
            metric = strategy_metrics(
                base_outputs,
                label_series,
                minimum_selected_rows=minimum_fold_rows * len(SELECTOR_FOLDS),
            )
            candidates.append(
                {
                    "target": str(risk["target"].iloc[0]),
                    "strategy": strategy,
                    "kappa": float(kappa),
                    "lambda": float(lambda_value),
                    **metric,
                }
            )
            cached[(float(kappa), float(lambda_value))] = (outputs, audit)
    candidate_frame = pd.DataFrame(candidates)
    ranked = candidate_frame.sort_values(
        ["mean_decision_loss", "MAE", "mean_width_95", "kappa", "lambda"],
        kind="stable",
    )
    winner = ranked.iloc[0]
    key = (float(winner["kappa"]), float(winner["lambda"]))
    outputs, audit = cached[key]
    return SelectorParameterSelection(
        kappa=key[0],
        lambda_value=key[1],
        candidates=candidate_frame,
        oof_outputs=outputs,
        oof_candidate_audit=audit,
    )


def add_meta_features(scored: pd.DataFrame) -> pd.DataFrame:
    frame = scored.copy()
    frame["model_order"] = _model_order(frame["model"])
    frame["prediction_rank"] = np.nan
    frame["cross_model_disagreement"] = np.nan
    for _, group in frame.groupby("split_row_id", sort=False):
        ranked = group.sort_values(
            ["prediction", "model_order"], kind="stable"
        )
        frame.loc[ranked.index, "prediction_rank"] = np.arange(1, len(ranked) + 1)
        eligible = group.loc[_boolean_array(group["eligible"], label="eligible")]
        disagreement = (
            0.0
            if len(eligible) < 2
            else float(eligible["prediction"].max() - eligible["prediction"].min())
        )
        frame.loc[group.index, "cross_model_disagreement"] = disagreement
    values = frame.loc[:, list(META_FEATURE_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("meta-selector features must be finite")
    return frame.drop(columns="model_order")


def fit_meta_models(
    scored: pd.DataFrame,
    labels: pd.Series,
) -> dict[str, HistGradientBoostingRegressor]:
    frame = add_meta_features(scored)
    indexed = labels.copy()
    indexed.index = indexed.index.astype(str)
    if set(frame["split_row_id"].astype(str)) != set(indexed.index):
        raise ValueError("meta-selector labels and features are misaligned")
    models: dict[str, HistGradientBoostingRegressor] = {}
    for model_name in FOUNDATION_MODELS:
        rows = frame.loc[frame["model"].astype(str).eq(model_name)]
        if rows.empty:
            raise ValueError(f"meta-selector rows are missing for {model_name}")
        truth = indexed.loc[rows["split_row_id"].astype(str)].to_numpy(dtype=float)
        response = np.abs(truth - rows["prediction"].to_numpy(dtype=float))
        estimator = HistGradientBoostingRegressor(**META_ESTIMATOR_CONFIGURATION)
        estimator.fit(rows.loc[:, list(META_FEATURE_COLUMNS)], response)
        models[model_name] = estimator
    return models


def meta_selector_output(
    scored: pd.DataFrame,
    models: Mapping[str, HistGradientBoostingRegressor],
    *,
    strategy: str = "meta_selector",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if set(models) != set(FOUNDATION_MODELS):
        raise ValueError("meta-selector model set is incomplete")
    frame = add_meta_features(scored)
    predicted = np.empty(len(frame), dtype=float)
    for model_name, estimator in models.items():
        mask = frame["model"].astype(str).eq(model_name).to_numpy()
        predicted[mask] = estimator.predict(
            frame.loc[mask, list(META_FEATURE_COLUMNS)]
        )
    if not np.isfinite(predicted).all():
        raise ValueError("meta-selector predicted errors must be finite")
    audit = scored.copy()
    audit["score"] = np.maximum(predicted, 0.0)
    audit["shrunk_risk"] = audit["score"]
    audit["width_penalty"] = 0.0
    outputs, selected_audit = select_scored_candidates(audit, strategy=strategy)
    meta_audit = frame.copy()
    meta_audit["predicted_absolute_error"] = np.maximum(predicted, 0.0)
    meta_audit["selection_reason"] = selected_audit["selection_reason"].to_numpy()
    return outputs, meta_audit


def crossfit_meta_selector(
    features: pd.DataFrame,
    labels: pd.Series,
    fold_manifest: pd.DataFrame,
    *,
    kappa: float,
    lambda_value: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    risk = validate_risk_features(features)
    indexed = labels.copy()
    indexed.index = indexed.index.astype(str)
    fold_map = fold_manifest.set_index("split_row_id")["fold"]
    outputs: list[pd.DataFrame] = []
    audits: list[pd.DataFrame] = []
    for fold in SELECTOR_FOLDS:
        holdout_ids = set(fold_map.index[fold_map.eq(fold)].astype(str))
        train = risk.loc[~risk["split_row_id"].astype(str).isin(holdout_ids)]
        holdout = risk.loc[risk["split_row_id"].astype(str).isin(holdout_ids)]
        train_labels = indexed.loc[
            indexed.index.isin(set(train["split_row_id"].astype(str)))
        ]
        global_errors = global_mae_by_model(train, train_labels)
        train_scored = score_risk_candidates(
            train,
            global_errors,
            kappa=kappa,
            lambda_value=lambda_value,
        )
        holdout_scored = score_risk_candidates(
            holdout,
            global_errors,
            kappa=kappa,
            lambda_value=lambda_value,
        )
        models = fit_meta_models(train_scored, train_labels)
        selected, audit = meta_selector_output(holdout_scored, models)
        selected.insert(4, "cv_fold", fold)
        audit.insert(len(RISK_FEATURE_COLUMNS), "cv_fold", fold)
        outputs.append(selected)
        audits.append(audit)
    return pd.concat(outputs, ignore_index=True), pd.concat(audits, ignore_index=True)


def oracle_selector_output(
    scored: pd.DataFrame,
    labels: pd.Series,
    *,
    strategy: str = "oracle_selector",
) -> pd.DataFrame:
    indexed = labels.copy()
    indexed.index = indexed.index.astype(str)
    audit = scored.copy()
    truth = indexed.loc[audit["split_row_id"].astype(str)].to_numpy(dtype=float)
    audit["score"] = np.abs(truth - audit["prediction"].to_numpy(dtype=float))
    audit["shrunk_risk"] = audit["score"]
    audit["width_penalty"] = 0.0
    output, _ = select_scored_candidates(audit, strategy=strategy)
    return output


def fit_post_selection_calibrators(
    strategy_outputs: pd.DataFrame,
    calibration_labels: pd.Series,
    *,
    minimum_rows: int = WP3_MIN_CALIBRATION_ROWS,
) -> PostSelectionCalibration:
    if tuple(strategy_outputs.columns) != STRATEGY_OUTPUT_COLUMNS:
        raise ValueError("post-selection inputs have an invalid schema")
    indexed = calibration_labels.copy()
    indexed.index = indexed.index.astype(str)
    calibration = strategy_outputs.loc[
        strategy_outputs["allocation"].astype(str).eq(
            POST_SELECTION_CALIBRATION_ROLE
        )
    ]
    if set(calibration["split_row_id"].astype(str)) != set(indexed.index):
        raise ValueError("post-selection calibration labels are misaligned")
    scores: list[pd.DataFrame] = []
    quantiles: dict[str, dict[int, float]] = {}
    interval_rows: list[pd.DataFrame] = []
    for strategy, all_strategy_rows in strategy_outputs.groupby("strategy", sort=False):
        calibration_rows = calibration.loc[
            calibration["strategy"].astype(str).eq(str(strategy))
        ]
        selected_calibration = _boolean_array(
            calibration_rows["selected"], label="selected"
        )
        selected_ids = calibration_rows.loc[
            selected_calibration, "split_row_id"
        ].astype(str)
        if len(selected_ids) < minimum_rows:
            raise ValueError(
                f"{strategy} post-selection calibration requires at least "
                f"{minimum_rows} eligible rows"
            )
        truth = indexed.loc[selected_ids].to_numpy(dtype=float)
        quantiles[str(strategy)] = {}
        for alpha in INTERVAL_ALPHAS:
            coverage = int(round(100 * (1.0 - alpha)))
            lower_column = f"pre_lower_{coverage}"
            upper_column = f"pre_upper_{coverage}"
            level_scores = conformal_scores(
                truth,
                calibration_rows.loc[selected_calibration, lower_column].to_numpy(
                    dtype=float
                ),
                calibration_rows.loc[selected_calibration, upper_column].to_numpy(
                    dtype=float
                ),
            )
            correction = finite_sample_conformal_quantile(
                level_scores,
                alpha=alpha,
                minimum_rows=minimum_rows,
            )
            quantiles[str(strategy)][coverage] = correction
            scores.append(
                pd.DataFrame(
                    {
                        "split_row_id": selected_ids.to_numpy(),
                        "allocation": POST_SELECTION_CALIBRATION_ROLE,
                        "target": str(all_strategy_rows["target"].iloc[0]),
                        "strategy": str(strategy),
                        "nominal_coverage": coverage,
                        "alpha": alpha,
                        "score": level_scores,
                    }
                )
            )
            selected_all = _boolean_array(
                all_strategy_rows["selected"], label="selected"
            )
            pre_lower = all_strategy_rows[lower_column].to_numpy(dtype=float)
            pre_upper = all_strategy_rows[upper_column].to_numpy(dtype=float)
            lower = np.full(len(all_strategy_rows), np.nan, dtype=float)
            upper = np.full(len(all_strategy_rows), np.nan, dtype=float)
            lower[selected_all] = np.clip(
                pre_lower[selected_all] - correction, 1.0, 100.0
            )
            upper[selected_all] = np.clip(
                pre_upper[selected_all] + correction, 1.0, 100.0
            )
            interval_rows.append(
                pd.DataFrame(
                    {
                        "split_row_id": all_strategy_rows["split_row_id"].astype(str),
                        "allocation": all_strategy_rows["allocation"].astype(str),
                        "target": all_strategy_rows["target"].astype(str),
                        "strategy": str(strategy),
                        "selected": selected_all,
                        "selected_model": all_strategy_rows["selected_model"].astype(str),
                        "selected_models": all_strategy_rows["selected_models"].astype(str),
                        "prediction": all_strategy_rows["prediction"].to_numpy(dtype=float),
                        "nominal_coverage": coverage,
                        "alpha": alpha,
                        "pre_lower": pre_lower,
                        "pre_upper": pre_upper,
                        "post_selection_correction": correction,
                        "lower": lower,
                        "upper": upper,
                        "referral_reason": all_strategy_rows["referral_reason"].astype(str),
                    }
                )
            )
    return PostSelectionCalibration(
        scores=pd.concat(scores, ignore_index=True).loc[
            :, list(POST_SELECTION_SCORE_COLUMNS)
        ],
        quantiles=quantiles,
        intervals=pd.concat(interval_rows, ignore_index=True).loc[
            :, list(POST_SELECTION_INTERVAL_COLUMNS)
        ],
    )
