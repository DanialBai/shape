"""Registered aggregate performance metrics and grouped bootstrap for WP5."""

from __future__ import annotations

import json
from typing import Callable, Mapping

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from property_energy.data_prep.splitting import score_band
from property_energy.metrics import regression_metrics
from property_energy.modeling.local_uncertainty import interval_score
from property_energy.modeling.decision_gate import (
    clopper_pearson_upper,
    grouped_bootstrap_upper,
)
from property_energy.modeling.protocol import GATE_SERIOUS_ERROR_THRESHOLD
from property_energy.modeling.sample_selection import POST_SELECTION_INTERVAL_COLUMNS
from property_energy.modeling.wp5 import (
    WP5_MODEL_INTERVAL_COLUMNS,
    WP5_PROPERTY_DECISION_COLUMNS,
)


POINT_METRIC_COLUMNS: tuple[str, ...] = (
    "city_slug",
    "regime",
    "model",
    "target",
    "rows",
    "building_groups",
    "MAE",
    "RMSE",
    "R2",
)
INTERVAL_METRIC_COLUMNS: tuple[str, ...] = (
    "city_slug",
    "regime",
    "model",
    "target",
    "nominal_coverage",
    "rows",
    "building_groups",
    "coverage",
    "coverage_gap",
    "mean_width",
    "median_width",
    "interval_score",
    "lower_tail_failure",
    "upper_tail_failure",
    "global_fallback_rate",
    "unsupported_rate",
)
SELECTION_METRIC_COLUMNS: tuple[str, ...] = (
    "city_slug",
    "regime",
    "target",
    "strategy",
    "rows",
    "building_groups",
    "selected_rows",
    "selected_building_groups",
    "referral_rows",
    "selection_rate",
    "referral_rate",
    "MAE",
    "RMSE",
    "R2",
    "serious_error_rate",
    "global_best_improvement",
    "oracle_mae",
    "oracle_regret",
    "coverage_90",
    "coverage_95",
    "mean_width_90",
    "mean_width_95",
    "selection_frequencies",
    "undefined_reason",
)
DECISION_METRIC_COLUMNS: tuple[str, ...] = (
    "city_slug",
    "regime",
    "rows",
    "building_groups",
    "proposed_accept_rows",
    "proposed_acceptance_rate",
    "operational_accept_rows",
    "operational_accept_building_groups",
    "operational_acceptance_rate",
    "referral_rows",
    "referral_rate",
    "joint_serious_failures",
    "serious_error_rate",
    "conservative_serious_error_upper",
    "sap_mae",
    "ei_mae",
    "failure_capture_rate",
    "risk_coverage_auc",
    "sap_grade_mismatch_rate",
    "ei_grade_mismatch_rate",
    "operational_mode",
    "undefined_reason",
)
BOOTSTRAP_INTERVAL_COLUMNS: tuple[str, ...] = (
    "city_slug",
    "regime",
    "domain",
    "model_or_strategy",
    "target",
    "nominal_coverage",
    "metric",
    "estimate",
    "lower_95",
    "upper_95",
    "finite_replicates",
    "replicates",
    "seed",
)
SUBGROUP_METRIC_COLUMNS: tuple[str, ...] = (
    "city_slug",
    "regime",
    "target",
    "strategy",
    "subgroup_axis",
    "subgroup_level",
    "rows",
    "building_groups",
    "selected_rows",
    "selected_building_groups",
    "inference_eligible",
    "MAE",
    "serious_error_rate",
    "coverage_90",
    "coverage_95",
    "mean_width_95",
    "undefined_reason",
)
INTERVAL_ASSOCIATION_COLUMNS: tuple[str, ...] = (
    "city_slug",
    "regime",
    "model",
    "target",
    "diagnostic",
    "rows",
    "spearman_rho",
    "p_value",
    "undefined_reason",
)
RISK_COVERAGE_COLUMNS: tuple[str, ...] = (
    "city_slug",
    "regime",
    "coverage_target",
    "selected_rows",
    "achieved_coverage",
    "joint_serious_error_rate",
    "sap_mae",
    "ei_mae",
    "curve_type",
    "undefined_reason",
)
REFERRAL_REASON_COLUMNS: tuple[str, ...] = (
    "city_slug",
    "regime",
    "reason",
    "rows",
    "rate",
)


def _boolean_array(values: pd.Series, *, label: str) -> np.ndarray:
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.to_numpy(dtype=bool)
    normalized = values.astype(str).str.casefold()
    if set(normalized) - {"true", "false"}:
        raise ValueError(f"{label} must contain only booleans")
    return normalized.eq("true").to_numpy(dtype=bool)


def _aligned_outcomes(
    row_ids: pd.Series,
    outcomes: pd.DataFrame,
    *,
    target: str,
) -> np.ndarray:
    if not {"split_row_id", target}.issubset(outcomes.columns):
        raise ValueError(f"WP5 outcomes are missing target {target}")
    if row_ids.astype(str).duplicated().any() or outcomes[
        "split_row_id"
    ].astype(str).duplicated().any():
        raise ValueError("WP5 metric inputs must be row-unique")
    indexed = outcomes.copy()
    indexed["split_row_id"] = indexed["split_row_id"].astype(str)
    indexed = indexed.set_index("split_row_id")
    identifiers = row_ids.astype(str)
    if set(identifiers) != set(indexed.index):
        raise ValueError("WP5 metric outcomes are misaligned")
    values = indexed.loc[identifiers, target].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("WP5 metric outcomes must be finite")
    return values


def _aligned_groups(row_ids: pd.Series, registry: pd.DataFrame) -> np.ndarray:
    required = {"split_row_id", "building_group_key"}
    if not required.issubset(registry.columns):
        raise ValueError("WP5 metric registry is incomplete")
    if registry["split_row_id"].astype(str).duplicated().any():
        raise ValueError("WP5 metric registry must be row-unique")
    indexed = registry.copy()
    indexed["split_row_id"] = indexed["split_row_id"].astype(str)
    indexed = indexed.set_index("split_row_id")
    identifiers = row_ids.astype(str)
    if set(identifiers) != set(indexed.index):
        raise ValueError("WP5 metric registry is misaligned")
    values = indexed.loc[identifiers, "building_group_key"].astype(str).to_numpy()
    if (values == "").any():
        raise ValueError("WP5 metric building groups must be non-empty")
    return values


def point_metrics(
    predictions: pd.DataFrame,
    outcomes: pd.DataFrame,
    registry: pd.DataFrame,
    *,
    city_slug: str,
    regime: str,
    model: str,
    target: str,
) -> pd.DataFrame:
    required = {"split_row_id", "prediction"}
    if not required.issubset(predictions.columns):
        raise ValueError("WP5 point predictions are incomplete")
    truth = _aligned_outcomes(predictions["split_row_id"], outcomes, target=target)
    groups = _aligned_groups(predictions["split_row_id"], registry)
    prediction = predictions["prediction"].to_numpy(dtype=float)
    if not np.isfinite(prediction).all():
        raise ValueError("WP5 point predictions must be finite")
    values = regression_metrics(truth, prediction)
    row = {
        "city_slug": city_slug,
        "regime": regime,
        "model": model,
        "target": target,
        "rows": len(predictions),
        "building_groups": len(set(groups)),
        **values,
    }
    return pd.DataFrame([row]).loc[:, list(POINT_METRIC_COLUMNS)]


def model_interval_metrics(
    intervals: pd.DataFrame,
    outcomes: pd.DataFrame,
    registry: pd.DataFrame,
    *,
    city_slug: str,
    regime: str,
) -> pd.DataFrame:
    if tuple(intervals.columns) != WP5_MODEL_INTERVAL_COLUMNS:
        raise ValueError("WP5 model-interval metric schema is invalid")
    if intervals[["model", "target"]].drop_duplicates().shape[0] != 1:
        raise ValueError("WP5 interval metrics require one model-target pair")
    model = str(intervals["model"].iloc[0])
    target = str(intervals["target"].iloc[0])
    rows: list[dict[str, object]] = []
    for coverage, level in intervals.groupby("nominal_coverage", sort=True):
        level = level.reset_index(drop=True)
        truth = _aligned_outcomes(level["split_row_id"], outcomes, target=target)
        groups = _aligned_groups(level["split_row_id"], registry)
        lower = level["lower"].to_numpy(dtype=float)
        upper = level["upper"].to_numpy(dtype=float)
        alpha_values = set(level["alpha"].astype(float))
        if len(alpha_values) != 1:
            raise ValueError("WP5 interval level contains mixed alpha")
        alpha = float(next(iter(alpha_values)))
        covered = (truth >= lower) & (truth <= upper)
        width = upper - lower
        supported = _boolean_array(level["supported"], label="supported")
        fallback = level["interval_source"].astype(str).eq("global_fallback")
        rows.append(
            {
                "city_slug": city_slug,
                "regime": regime,
                "model": model,
                "target": target,
                "nominal_coverage": int(coverage),
                "rows": len(level),
                "building_groups": len(set(groups)),
                "coverage": float(covered.mean()),
                "coverage_gap": float(covered.mean() - (1.0 - alpha)),
                "mean_width": float(width.mean()),
                "median_width": float(np.median(width)),
                "interval_score": float(
                    interval_score(truth, lower, upper, alpha=alpha).mean()
                ),
                "lower_tail_failure": float((truth < lower).mean()),
                "upper_tail_failure": float((truth > upper).mean()),
                "global_fallback_rate": float(fallback.mean()),
                "unsupported_rate": float((~supported).mean()),
            }
        )
    return pd.DataFrame(rows).loc[:, list(INTERVAL_METRIC_COLUMNS)]


def selected_interval_metrics(
    selected_intervals: pd.DataFrame,
    outcomes: pd.DataFrame,
    registry: pd.DataFrame,
    *,
    city_slug: str,
    regime: str,
    target: str,
    model_intervals: pd.DataFrame | None = None,
    global_best_model: str | None = None,
) -> pd.DataFrame:
    if tuple(selected_intervals.columns) != POST_SELECTION_INTERVAL_COLUMNS:
        raise ValueError("WP5 selected-interval metric schema is invalid")
    rows: list[dict[str, object]] = []
    for strategy, strategy_rows in selected_intervals.groupby("strategy", sort=False):
        level_90 = strategy_rows.loc[
            strategy_rows["nominal_coverage"].astype(int).eq(90)
        ].reset_index(drop=True)
        level_95 = strategy_rows.loc[
            strategy_rows["nominal_coverage"].astype(int).eq(95)
        ].reset_index(drop=True)
        if (
            level_90.empty
            or len(level_90) != len(level_95)
            or tuple(level_90["split_row_id"].astype(str))
            != tuple(level_95["split_row_id"].astype(str))
        ):
            raise ValueError("WP5 selected interval levels are misaligned")
        truth = _aligned_outcomes(level_95["split_row_id"], outcomes, target=target)
        groups = _aligned_groups(level_95["split_row_id"], registry)
        selected = _boolean_array(level_95["selected"], label="selected")
        selected_count = int(selected.sum())
        if selected_count:
            prediction = level_95.loc[selected, "prediction"].to_numpy(dtype=float)
            selected_truth = truth[selected]
            metrics = regression_metrics(selected_truth, prediction)
            absolute = np.abs(selected_truth - prediction)
            coverage_90 = float(
                (
                    (selected_truth >= level_90.loc[selected, "lower"].to_numpy(dtype=float))
                    & (selected_truth <= level_90.loc[selected, "upper"].to_numpy(dtype=float))
                ).mean()
            )
            coverage_95 = float(
                (
                    (selected_truth >= level_95.loc[selected, "lower"].to_numpy(dtype=float))
                    & (selected_truth <= level_95.loc[selected, "upper"].to_numpy(dtype=float))
                ).mean()
            )
            mean_width_90 = float(
                (
                    level_90.loc[selected, "upper"].to_numpy(dtype=float)
                    - level_90.loc[selected, "lower"].to_numpy(dtype=float)
                ).mean()
            )
            mean_width_95 = float(
                (
                    level_95.loc[selected, "upper"].to_numpy(dtype=float)
                    - level_95.loc[selected, "lower"].to_numpy(dtype=float)
                ).mean()
            )
            frequencies = json.dumps(
                level_95.loc[selected, "selected_model"]
                .astype(str)
                .value_counts(sort=False)
                .sort_index()
                .to_dict(),
                sort_keys=True,
                separators=(",", ":"),
            )
            undefined = ""
            serious = float((absolute > GATE_SERIOUS_ERROR_THRESHOLD).mean())
            selected_groups = len(set(groups[selected]))
            global_improvement = oracle_mae = oracle_regret = np.nan
            if model_intervals is not None:
                if global_best_model is None:
                    raise ValueError("WP5 selection comparison requires global-best model")
                comparison = model_intervals.loc[
                    model_intervals["nominal_coverage"].astype(int).eq(95)
                ].copy()
                required = {"split_row_id", "model", "prediction"}
                if not required.issubset(comparison.columns):
                    raise ValueError("WP5 selection comparison intervals are incomplete")
                pivot = comparison.pivot(
                    index="split_row_id", columns="model", values="prediction"
                )
                if global_best_model not in pivot or set(pivot.columns) == set():
                    raise ValueError("WP5 global-best comparison model is unavailable")
                selected_ids = level_95.loc[selected, "split_row_id"].astype(str)
                if not set(selected_ids).issubset(pivot.index.astype(str)):
                    raise ValueError("WP5 selection comparisons are row-misaligned")
                pivot.index = pivot.index.astype(str)
                model_predictions = pivot.loc[selected_ids].to_numpy(dtype=float)
                if not np.isfinite(model_predictions).all():
                    raise ValueError("WP5 model comparison predictions must be finite")
                global_error = np.abs(
                    selected_truth
                    - pivot.loc[selected_ids, global_best_model].to_numpy(dtype=float)
                )
                oracle_error = np.min(
                    np.abs(model_predictions - selected_truth[:, None]), axis=1
                )
                global_improvement = float(global_error.mean() - metrics["MAE"])
                oracle_mae = float(oracle_error.mean())
                oracle_regret = float(metrics["MAE"] - oracle_mae)
        else:
            metrics = {"MAE": np.nan, "RMSE": np.nan, "R2": np.nan}
            coverage_90 = coverage_95 = np.nan
            mean_width_90 = mean_width_95 = np.nan
            frequencies = "{}"
            undefined = "no_selected_predictions"
            serious = np.nan
            selected_groups = 0
            global_improvement = oracle_mae = oracle_regret = np.nan
        rows.append(
            {
                "city_slug": city_slug,
                "regime": regime,
                "target": target,
                "strategy": str(strategy),
                "rows": len(level_95),
                "building_groups": len(set(groups)),
                "selected_rows": selected_count,
                "selected_building_groups": selected_groups,
                "referral_rows": len(level_95) - selected_count,
                "selection_rate": float(selected.mean()),
                "referral_rate": float((~selected).mean()),
                **metrics,
                "serious_error_rate": serious,
                "global_best_improvement": global_improvement,
                "oracle_mae": oracle_mae,
                "oracle_regret": oracle_regret,
                "coverage_90": coverage_90,
                "coverage_95": coverage_95,
                "mean_width_90": mean_width_90,
                "mean_width_95": mean_width_95,
                "selection_frequencies": frequencies,
                "undefined_reason": undefined,
            }
        )
    return pd.DataFrame(rows).loc[:, list(SELECTION_METRIC_COLUMNS)]


def property_decision_metrics(
    decisions: pd.DataFrame,
    outcomes: pd.DataFrame,
    registry: pd.DataFrame,
    *,
    city_slug: str,
    regime: str,
) -> pd.DataFrame:
    if tuple(decisions.columns) != WP5_PROPERTY_DECISION_COLUMNS:
        raise ValueError("WP5 property-decision metric schema is invalid")
    sap = _aligned_outcomes(decisions["split_row_id"], outcomes, target="SAP")
    ei = _aligned_outcomes(decisions["split_row_id"], outcomes, target="EI")
    groups = _aligned_groups(decisions["split_row_id"], registry)
    proposed = _boolean_array(decisions["proposed_accept"], label="proposed_accept")
    accepted = _boolean_array(
        decisions["operational_accept"], label="operational_accept"
    )
    modes = set(decisions["operational_mode"].astype(str))
    if len(modes) != 1:
        raise ValueError("WP5 decisions contain mixed operational modes")
    sap_prediction = decisions["sap_prediction"].to_numpy(dtype=float)
    ei_prediction = decisions["ei_prediction"].to_numpy(dtype=float)
    sap_error = np.abs(sap - sap_prediction)
    ei_error = np.abs(ei - ei_prediction)
    joint = (sap_error > GATE_SERIOUS_ERROR_THRESHOLD) | (
        ei_error > GATE_SERIOUS_ERROR_THRESHOLD
    )
    if accepted.any():
        serious_rate = float(joint[accepted].mean())
        sap_mae = float(sap_error[accepted].mean())
        ei_mae = float(ei_error[accepted].mean())
        sap_grade = float(
            (
                score_band(pd.Series(sap_prediction[accepted])).astype(str).to_numpy()
                != score_band(pd.Series(sap[accepted])).astype(str).to_numpy()
            ).mean()
        )
        ei_grade = float(
            (
                score_band(pd.Series(ei_prediction[accepted])).astype(str).to_numpy()
                != score_band(pd.Series(ei[accepted])).astype(str).to_numpy()
            ).mean()
        )
        undefined = ""
        clopper = clopper_pearson_upper(
            int(joint[accepted].sum()), int(accepted.sum())
        )
        bootstrap = grouped_bootstrap_upper(
            joint[accepted], groups[accepted]
        )
        conservative_upper = max(clopper, bootstrap)
    else:
        serious_rate = sap_mae = ei_mae = sap_grade = ei_grade = np.nan
        undefined = "no_operational_acceptances"
        conservative_upper = np.nan
    serious_total = int(joint.sum())
    failure_capture = (
        float((joint & ~accepted).sum() / serious_total)
        if serious_total
        else np.nan
    )
    risk_curve = property_risk_coverage_curve(
        decisions,
        outcomes,
        city_slug=city_slug,
        regime=regime,
    )
    finite_curve = risk_curve.loc[
        np.isfinite(risk_curve["joint_serious_error_rate"].to_numpy(dtype=float))
    ].drop_duplicates("achieved_coverage", keep="last")
    risk_coverage_auc = (
        float(
            np.trapezoid(
                finite_curve["joint_serious_error_rate"].to_numpy(dtype=float),
                finite_curve["achieved_coverage"].to_numpy(dtype=float),
            )
        )
        if len(finite_curve) >= 2
        else np.nan
    )
    row = {
        "city_slug": city_slug,
        "regime": regime,
        "rows": len(decisions),
        "building_groups": len(set(groups)),
        "proposed_accept_rows": int(proposed.sum()),
        "proposed_acceptance_rate": float(proposed.mean()),
        "operational_accept_rows": int(accepted.sum()),
        "operational_accept_building_groups": len(set(groups[accepted])),
        "operational_acceptance_rate": float(accepted.mean()),
        "referral_rows": int((~accepted).sum()),
        "referral_rate": float((~accepted).mean()),
        "joint_serious_failures": int(joint[accepted].sum()),
        "serious_error_rate": serious_rate,
        "conservative_serious_error_upper": conservative_upper,
        "sap_mae": sap_mae,
        "ei_mae": ei_mae,
        "failure_capture_rate": failure_capture,
        "risk_coverage_auc": risk_coverage_auc,
        "sap_grade_mismatch_rate": sap_grade,
        "ei_grade_mismatch_rate": ei_grade,
        "operational_mode": next(iter(modes)),
        "undefined_reason": undefined,
    }
    return pd.DataFrame([row]).loc[:, list(DECISION_METRIC_COLUMNS)]


def grouped_bootstrap_interval(
    values: np.ndarray,
    building_groups: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    *,
    replicates: int = 1_000,
    seed: int = 42,
) -> tuple[float, float, int]:
    observations = np.asarray(values)
    groups = np.asarray(building_groups).astype(str)
    if (
        len(observations) == 0
        or len(observations) != len(groups)
        or (groups == "").any()
        or replicates < 1
        or seed != 42
    ):
        raise ValueError("WP5 grouped-bootstrap inputs are invalid")
    group_keys = np.asarray(sorted(set(groups)))
    indices = {key: np.flatnonzero(groups == key) for key in group_keys}
    rng = np.random.default_rng(seed)
    estimates = np.full(replicates, np.nan, dtype=float)
    for replicate in range(replicates):
        sampled = group_keys[
            rng.integers(0, len(group_keys), size=len(group_keys), endpoint=False)
        ]
        rows = np.concatenate([indices[key] for key in sampled])
        try:
            estimates[replicate] = float(statistic(observations[rows]))
        except (ValueError, FloatingPointError, ZeroDivisionError):
            estimates[replicate] = np.nan
    finite = estimates[np.isfinite(estimates)]
    if len(finite) == 0:
        return np.nan, np.nan, 0
    lower, upper = np.quantile(finite, [0.025, 0.975])
    return float(lower), float(upper), int(len(finite))


def interval_diagnostic_associations(
    intervals: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    city_slug: str,
    regime: str,
) -> pd.DataFrame:
    if tuple(intervals.columns) != WP5_MODEL_INTERVAL_COLUMNS:
        raise ValueError("WP5 diagnostic interval schema is invalid")
    level = intervals.loc[
        intervals["nominal_coverage"].astype(int).eq(95)
    ].reset_index(drop=True)
    if level.empty:
        raise ValueError("WP5 diagnostic interval level is empty")
    model_values = set(level["model"].astype(str))
    target_values = set(level["target"].astype(str))
    if len(model_values) != 1 or len(target_values) != 1:
        raise ValueError("WP5 diagnostic association requires one model-target")
    target = next(iter(target_values))
    truth = _aligned_outcomes(level["split_row_id"], outcomes, target=target)
    absolute = np.abs(truth - level["prediction"].to_numpy(dtype=float))
    diagnostics = {
        "d_k": level["d_k"].to_numpy(dtype=float),
        "n_eff": level["n_eff"].to_numpy(dtype=float),
        "width_95": (
            level["upper"].to_numpy(dtype=float)
            - level["lower"].to_numpy(dtype=float)
        ),
    }
    rows = []
    for name, values in diagnostics.items():
        if (
            len(values) < 3
            or not np.isfinite(values).all()
            or np.ptp(values) == 0.0
            or np.ptp(absolute) == 0.0
        ):
            rho = p_value = np.nan
            reason = "constant_or_insufficient_values"
        else:
            rho, p_value = spearmanr(values, absolute)
            rho = float(rho)
            p_value = float(p_value)
            reason = ""
        rows.append(
            {
                "city_slug": city_slug,
                "regime": regime,
                "model": next(iter(model_values)),
                "target": target,
                "diagnostic": name,
                "rows": len(level),
                "spearman_rho": rho,
                "p_value": p_value,
                "undefined_reason": reason,
            }
        )
    return pd.DataFrame(rows).loc[:, list(INTERVAL_ASSOCIATION_COLUMNS)]


def subgroup_selection_metrics(
    selected_intervals: pd.DataFrame,
    outcomes: pd.DataFrame,
    registry: pd.DataFrame,
    subgroup_values: pd.DataFrame,
    *,
    city_slug: str,
    regime: str,
    target: str,
    strategy: str = "auditable_selector",
    minimum_rows: int = 200,
    minimum_groups: int = 20,
) -> pd.DataFrame:
    if tuple(selected_intervals.columns) != POST_SELECTION_INTERVAL_COLUMNS:
        raise ValueError("WP5 subgroup selected-interval schema is invalid")
    required = {"split_row_id"}
    if not required.issubset(subgroup_values.columns) or len(subgroup_values.columns) < 2:
        raise ValueError("WP5 subgroup values are incomplete")
    strategy_rows = selected_intervals.loc[
        selected_intervals["strategy"].astype(str).eq(strategy)
    ]
    level_90 = strategy_rows.loc[
        strategy_rows["nominal_coverage"].astype(int).eq(90)
    ].reset_index(drop=True)
    level_95 = strategy_rows.loc[
        strategy_rows["nominal_coverage"].astype(int).eq(95)
    ].reset_index(drop=True)
    if tuple(level_90["split_row_id"].astype(str)) != tuple(
        level_95["split_row_id"].astype(str)
    ):
        raise ValueError("WP5 subgroup interval levels are misaligned")
    truth = _aligned_outcomes(level_95["split_row_id"], outcomes, target=target)
    groups = _aligned_groups(level_95["split_row_id"], registry)
    subgroup = subgroup_values.copy()
    subgroup["split_row_id"] = subgroup["split_row_id"].astype(str)
    if subgroup["split_row_id"].duplicated().any():
        raise ValueError("WP5 subgroup rows must be unique")
    subgroup = subgroup.set_index("split_row_id").loc[
        level_95["split_row_id"].astype(str)
    ]
    selected = _boolean_array(level_95["selected"], label="selected")
    output: list[dict[str, object]] = []
    for axis in subgroup.columns:
        values = subgroup[axis].fillna("missing").astype(str).to_numpy()
        for level in sorted(set(values)):
            cell = values == level
            chosen = cell & selected
            cell_groups = len(set(groups[cell]))
            selected_groups = len(set(groups[chosen]))
            eligible = int(chosen.sum()) >= minimum_rows and selected_groups >= minimum_groups
            if eligible:
                prediction = level_95.loc[chosen, "prediction"].to_numpy(dtype=float)
                selected_truth = truth[chosen]
                absolute = np.abs(selected_truth - prediction)
                coverage_90 = float(
                    (
                        (selected_truth >= level_90.loc[chosen, "lower"].to_numpy(dtype=float))
                        & (selected_truth <= level_90.loc[chosen, "upper"].to_numpy(dtype=float))
                    ).mean()
                )
                coverage_95 = float(
                    (
                        (selected_truth >= level_95.loc[chosen, "lower"].to_numpy(dtype=float))
                        & (selected_truth <= level_95.loc[chosen, "upper"].to_numpy(dtype=float))
                    ).mean()
                )
                mean_width = float(
                    (
                        level_95.loc[chosen, "upper"].to_numpy(dtype=float)
                        - level_95.loc[chosen, "lower"].to_numpy(dtype=float)
                    ).mean()
                )
                mae = float(absolute.mean())
                serious = float((absolute > GATE_SERIOUS_ERROR_THRESHOLD).mean())
                reason = ""
            else:
                mae = serious = coverage_90 = coverage_95 = mean_width = np.nan
                reason = "insufficient_support_for_subgroup_inference"
            output.append(
                {
                    "city_slug": city_slug,
                    "regime": regime,
                    "target": target,
                    "strategy": strategy,
                    "subgroup_axis": str(axis),
                    "subgroup_level": level,
                    "rows": int(cell.sum()),
                    "building_groups": cell_groups,
                    "selected_rows": int(chosen.sum()),
                    "selected_building_groups": selected_groups,
                    "inference_eligible": eligible,
                    "MAE": mae,
                    "serious_error_rate": serious,
                    "coverage_90": coverage_90,
                    "coverage_95": coverage_95,
                    "mean_width_95": mean_width,
                    "undefined_reason": reason,
                }
            )
    return pd.DataFrame(output).loc[:, list(SUBGROUP_METRIC_COLUMNS)]


def property_risk_coverage_curve(
    decisions: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    city_slug: str,
    regime: str,
) -> pd.DataFrame:
    if tuple(decisions.columns) != WP5_PROPERTY_DECISION_COLUMNS:
        raise ValueError("WP5 risk-coverage decision schema is invalid")
    sap = _aligned_outcomes(decisions["split_row_id"], outcomes, target="SAP")
    ei = _aligned_outcomes(decisions["split_row_id"], outcomes, target="EI")
    sap_error = np.abs(sap - decisions["sap_prediction"].to_numpy(dtype=float))
    ei_error = np.abs(ei - decisions["ei_prediction"].to_numpy(dtype=float))
    joint_failure = (sap_error > GATE_SERIOUS_ERROR_THRESHOLD) | (
        ei_error > GATE_SERIOUS_ERROR_THRESHOLD
    )
    risk = np.maximum(
        decisions["sap_score"].to_numpy(dtype=float),
        decisions["ei_score"].to_numpy(dtype=float),
    )
    structural = _boolean_array(
        decisions["structurally_eligible"], label="structurally_eligible"
    )
    available = np.flatnonzero(structural & np.isfinite(risk))
    order = available[
        np.lexsort(
            (
                decisions.iloc[available]["split_row_id"].astype(str).to_numpy(),
                risk[available],
            )
        )
    ]
    rows = []
    for coverage in np.linspace(0.05, 1.0, 20):
        requested = int(np.floor(len(decisions) * coverage))
        chosen = order[:requested]
        count = len(chosen)
        if count:
            serious = float(joint_failure[chosen].mean())
            sap_mae = float(sap_error[chosen].mean())
            ei_mae = float(ei_error[chosen].mean())
            reason = ""
        else:
            serious = sap_mae = ei_mae = np.nan
            reason = "no_structurally_eligible_rows"
        rows.append(
            {
                "city_slug": city_slug,
                "regime": regime,
                "coverage_target": float(coverage),
                "selected_rows": count,
                "achieved_coverage": count / len(decisions),
                "joint_serious_error_rate": serious,
                "sap_mae": sap_mae,
                "ei_mae": ei_mae,
                "curve_type": "descriptive_frozen_risk_rank",
                "undefined_reason": reason,
            }
        )
    return pd.DataFrame(rows).loc[:, list(RISK_COVERAGE_COLUMNS)]


def referral_reason_metrics(
    decisions: pd.DataFrame,
    *,
    city_slug: str,
    regime: str,
) -> pd.DataFrame:
    if tuple(decisions.columns) != WP5_PROPERTY_DECISION_COLUMNS:
        raise ValueError("WP5 referral-reason decision schema is invalid")
    counts: dict[str, int] = {}
    for value in decisions["referral_reasons"].fillna("").astype(str):
        for reason in {item for item in value.split("|") if item}:
            counts[reason] = counts.get(reason, 0) + 1
    if not counts:
        counts["none"] = 0
    return pd.DataFrame(
        [
            {
                "city_slug": city_slug,
                "regime": regime,
                "reason": reason,
                "rows": count,
                "rate": count / len(decisions),
            }
            for reason, count in sorted(counts.items())
        ]
    ).loc[:, list(REFERRAL_REASON_COLUMNS)]
