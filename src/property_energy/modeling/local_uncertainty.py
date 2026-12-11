"""Registered WP2 nearest-neighbour and interval mathematics."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import ceil
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from property_energy.modeling.protocol import (
    FOUNDATION_MODELS,
    INTERVAL_ALPHAS,
    KNN_CANDIDATES,
    KNN_WEIGHTINGS,
    WP2_MIN_CALIBRATION_ROWS,
)


_TREE_MODELS = frozenset(
    {"random_forest", "lightgbm", "xgboost", "catboost"}
)


@dataclass(frozen=True)
class NeighborBatch:
    indices: np.ndarray
    distances: np.ndarray

    def __post_init__(self) -> None:
        indices = np.asarray(self.indices)
        distances = np.asarray(self.distances, dtype=float)
        if indices.ndim != 2 or distances.ndim != 2:
            raise ValueError("neighbour outputs must be two-dimensional")
        if indices.shape != distances.shape:
            raise ValueError("neighbour indices and distances must align")
        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("neighbour indices must be integers")
        if (indices < 0).any():
            raise ValueError("neighbour indices must be non-negative")
        if not np.isfinite(distances).all() or (distances < 0).any():
            raise ValueError("neighbour distances must be finite and non-negative")
        if distances.shape[1] > 1 and (
            np.diff(distances, axis=1) < -1e-12
        ).any():
            raise ValueError("neighbour distances must be ordered")


@dataclass(frozen=True)
class LocalDiagnostics:
    d_k: float
    mean_distance: float
    n_eff: float
    residual_median: float
    residual_iqr: float


@dataclass(frozen=True)
class SupportThresholds:
    d_k_max: float
    n_eff_min: float
    residual_iqr_max: float

    def __post_init__(self) -> None:
        values = (self.d_k_max, self.n_eff_min, self.residual_iqr_max)
        if not all(np.isfinite(value) and value >= 0 for value in values):
            raise ValueError("support thresholds must be finite and non-negative")


@dataclass(frozen=True)
class KNNSelection:
    k: int
    weighting: str
    candidates: pd.DataFrame


def _finite_matrix(values: np.ndarray, *, label: str) -> np.ndarray:
    matrix = np.asarray(values)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise ValueError(f"{label} must be a non-empty two-dimensional matrix")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{label} contains non-finite values")
    return matrix


def _validate_representation_pair(
    model_name: str,
    query: np.ndarray,
    reference: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if model_name not in FOUNDATION_MODELS:
        raise ValueError(f"unsupported model {model_name!r}")
    query_matrix = _finite_matrix(query, label="query representation")
    reference_matrix = _finite_matrix(reference, label="reference representation")
    if query_matrix.shape[1] != reference_matrix.shape[1]:
        raise ValueError("query and reference representation widths differ")
    if model_name in _TREE_MODELS:
        if not np.issubdtype(query_matrix.dtype, np.integer) or not np.issubdtype(
            reference_matrix.dtype, np.integer
        ):
            raise ValueError("tree representations must contain integer leaf indices")
    if model_name == "multimodal":
        for matrix, label in (
            (query_matrix, "query"),
            (reference_matrix, "reference"),
        ):
            norms = np.linalg.norm(matrix.astype(float), axis=1)
            if not np.allclose(norms, 1.0, rtol=1e-5, atol=1e-5):
                raise ValueError(f"{label} multimodal representations must be L2 normalized")
    return query_matrix, reference_matrix


def pairwise_model_distances(
    model_name: str,
    query: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    """Return the exact registered query-by-reference distance matrix."""
    query_matrix, reference_matrix = _validate_representation_pair(
        model_name,
        query,
        reference,
    )
    if model_name == "ridge":
        query_float = query_matrix.astype(float, copy=False)
        reference_float = reference_matrix.astype(float, copy=False)
        squared = (
            np.square(query_float).sum(axis=1)[:, None]
            + np.square(reference_float).sum(axis=1)[None, :]
            - 2.0 * query_float @ reference_float.T
        )
        return np.sqrt(np.maximum(squared, 0.0))
    if model_name == "multimodal":
        distances = 1.0 - (
            query_matrix.astype(float, copy=False)
            @ reference_matrix.astype(float, copy=False).T
        )
        return np.clip(distances, 0.0, 2.0)
    agreement = (
        query_matrix[:, None, :] == reference_matrix[None, :, :]
    ).mean(axis=2)
    return 1.0 - agreement


def _stable_top_k(
    distances: np.ndarray,
    indices: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    valid = np.asarray(indices) >= 0
    candidate_distances = np.asarray(distances, dtype=float)[valid]
    candidate_indices = np.asarray(indices, dtype=np.int64)[valid]
    if len(candidate_indices) < k:
        raise ValueError("fewer distance candidates than requested neighbours")
    threshold = np.partition(candidate_distances, k - 1)[k - 1]
    below = np.flatnonzero(candidate_distances < threshold)
    tied = np.flatnonzero(candidate_distances == threshold)
    needed = k - len(below)
    if needed < 0 or len(tied) < needed:
        raise RuntimeError("distance top-K partition is invalid")
    tied_order = np.argsort(candidate_indices[tied], kind="stable")[:needed]
    selected = np.concatenate((below, tied[tied_order]))
    order = np.lexsort(
        (candidate_indices[selected], candidate_distances[selected])
    )
    chosen = selected[order]
    return candidate_distances[chosen], candidate_indices[chosen]


class ExactKNNIndex:
    """Memory-bounded exact search with canonical-index tie-breaking."""

    def __init__(
        self,
        model_name: str,
        reference: np.ndarray,
        *,
        reference_batch_size: int = 2048,
        query_batch_size: int = 64,
        max_leaf_comparison_elements: int = 32_000_000,
        tree_workers: int = 1,
    ):
        _, reference_matrix = _validate_representation_pair(
            model_name,
            np.asarray(reference)[:1],
            reference,
        )
        for name, value in (
            ("reference_batch_size", reference_batch_size),
            ("query_batch_size", query_batch_size),
            ("max_leaf_comparison_elements", max_leaf_comparison_elements),
            ("tree_workers", tree_workers),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.model_name = model_name
        self.reference = reference_matrix
        self.reference_batch_size = reference_batch_size
        self.query_batch_size = query_batch_size
        self.max_leaf_comparison_elements = max_leaf_comparison_elements
        self.tree_workers = tree_workers
        self._tree_encoder: OneHotEncoder | None = None
        self._tree_reference_transpose = None
        if model_name in _TREE_MODELS:
            count_dtype = (
                np.uint16
                if reference_matrix.shape[1] <= np.iinfo(np.uint16).max
                else np.uint32
            )
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
                dtype=count_dtype,
            )
            encoded_reference = encoder.fit_transform(reference_matrix)
            self._tree_encoder = encoder
            self._tree_reference_transpose = encoded_reference.T.tocsc()

    @staticmethod
    def _top_k_leaf_agreement(
        agreement_counts: np.ndarray,
        *,
        k: int,
        width: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        counts = np.asarray(agreement_counts).reshape(-1)
        if len(counts) < k or (counts > width).any():
            raise RuntimeError("leaf-agreement counts are invalid")
        threshold = np.partition(counts, len(counts) - k)[len(counts) - k]
        above = np.flatnonzero(counts > threshold)
        tied = np.flatnonzero(counts == threshold)
        needed = k - len(above)
        if needed < 0 or len(tied) < needed:
            raise RuntimeError("leaf-agreement top-K partition is invalid")
        selected = np.concatenate((above, tied[:needed])).astype(np.int64, copy=False)
        order = np.lexsort(
            (selected, -counts[selected].astype(np.int64, copy=False))
        )
        indices = selected[order]
        distances = 1.0 - counts[indices].astype(float) / float(width)
        return distances, indices

    def _query_tree(self, query_matrix: np.ndarray, *, k: int) -> NeighborBatch:
        if self._tree_encoder is None or self._tree_reference_transpose is None:
            raise RuntimeError("tree index was not initialized")
        result_indices = np.empty((len(query_matrix), k), dtype=np.int64)
        result_distances = np.empty((len(query_matrix), k), dtype=float)
        width = query_matrix.shape[1]

        workers = min(self.tree_workers, len(query_matrix))
        safe_batch_size = max(
            1,
            self.max_leaf_comparison_elements
            // (workers * len(self.reference)),
        )
        batch_size = min(self.query_batch_size, safe_batch_size)
        bounds = tuple(
            (query_start, min(query_start + batch_size, len(query_matrix)))
            for query_start in range(0, len(query_matrix), batch_size)
        )
        workers = min(workers, len(bounds))

        def evaluate_block(bound: tuple[int, int]):
            query_start, query_stop = bound
            encoded_query = self._tree_encoder.transform(
                query_matrix[query_start:query_stop]
            )
            counts = (
                encoded_query @ self._tree_reference_transpose
            ).toarray()
            block_indices = np.empty((len(counts), k), dtype=np.int64)
            block_distances = np.empty((len(counts), k), dtype=float)
            for row in range(len(counts)):
                distances, indices = self._top_k_leaf_agreement(
                    counts[row],
                    k=k,
                    width=width,
                )
                block_indices[row] = indices
                block_distances[row] = distances
            return query_start, query_stop, block_indices, block_distances

        if workers == 1:
            blocks = map(evaluate_block, bounds)
        else:
            executor = ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="exact-leaf-knn",
            )
            blocks = executor.map(evaluate_block, bounds)
        try:
            for query_start, query_stop, indices, distances in blocks:
                result_indices[query_start:query_stop] = indices
                result_distances[query_start:query_stop] = distances
        finally:
            if workers > 1:
                executor.shutdown(wait=True)
        return NeighborBatch(result_indices, result_distances)

    def query(self, query: np.ndarray, *, k: int) -> NeighborBatch:
        query_matrix, _ = _validate_representation_pair(
            self.model_name,
            query,
            self.reference,
        )
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= len(
            self.reference
        ):
            raise ValueError("k must be between one and the reference row count")
        if self.model_name in _TREE_MODELS:
            return self._query_tree(query_matrix, k=k)
        batch_size = self.query_batch_size

        result_indices = np.empty((len(query_matrix), k), dtype=np.int64)
        result_distances = np.empty((len(query_matrix), k), dtype=float)
        for query_start in range(0, len(query_matrix), batch_size):
            query_stop = min(query_start + batch_size, len(query_matrix))
            query_block = query_matrix[query_start:query_stop]
            best_indices = np.full((len(query_block), k), -1, dtype=np.int64)
            best_distances = np.full((len(query_block), k), np.inf, dtype=float)
            for reference_start in range(
                0,
                len(self.reference),
                self.reference_batch_size,
            ):
                reference_stop = min(
                    reference_start + self.reference_batch_size,
                    len(self.reference),
                )
                block_distances = pairwise_model_distances(
                    self.model_name,
                    query_block,
                    self.reference[reference_start:reference_stop],
                )
                block_indices = np.arange(
                    reference_start,
                    reference_stop,
                    dtype=np.int64,
                )
                for row in range(len(query_block)):
                    distances = np.concatenate(
                        (best_distances[row], block_distances[row])
                    )
                    indices = np.concatenate((best_indices[row], block_indices))
                    selected_distances, selected_indices = _stable_top_k(
                        distances,
                        indices,
                        min(k, np.count_nonzero(indices >= 0)),
                    )
                    best_distances[row, : len(selected_distances)] = selected_distances
                    best_indices[row, : len(selected_indices)] = selected_indices
            if (best_indices < 0).any():
                raise RuntimeError("exact neighbour search did not fill every result")
            result_indices[query_start:query_stop] = best_indices
            result_distances[query_start:query_stop] = best_distances
        return NeighborBatch(result_indices, result_distances)


def weighted_quantile(
    values: np.ndarray,
    quantile: float,
    *,
    weights: np.ndarray | None = None,
) -> float:
    """Left-continuous inverse weighted empirical CDF."""
    observations = np.asarray(values, dtype=float).reshape(-1)
    if not len(observations) or not np.isfinite(observations).all():
        raise ValueError("quantile values must be non-empty and finite")
    if isinstance(quantile, bool) or not np.isfinite(quantile) or not 0 <= quantile <= 1:
        raise ValueError("quantile must be between zero and one")
    if weights is None:
        weight_values = np.ones(len(observations), dtype=float)
    else:
        weight_values = np.asarray(weights, dtype=float).reshape(-1)
        if len(weight_values) != len(observations):
            raise ValueError("quantile values and weights must align")
        if (
            not np.isfinite(weight_values).all()
            or (weight_values < 0).any()
            or weight_values.sum() <= 0
        ):
            raise ValueError("quantile weights must be finite, non-negative, and non-zero")
    order = np.argsort(observations, kind="mergesort")
    ordered_values = observations[order]
    ordered_weights = weight_values[order]
    cumulative = np.cumsum(ordered_weights)
    target = float(quantile) * float(cumulative[-1])
    index = int(np.searchsorted(cumulative, target, side="left"))
    return float(ordered_values[min(index, len(ordered_values) - 1)])


def row_weighted_quantiles(
    values: np.ndarray,
    quantiles: Iterable[float],
    *,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized row-wise form of the registered weighted empirical CDF."""
    observations = np.asarray(values, dtype=float)
    if observations.ndim != 2 or not observations.shape[0] or not observations.shape[1]:
        raise ValueError("row quantile values must be a non-empty matrix")
    if not np.isfinite(observations).all():
        raise ValueError("row quantile values must be finite")
    probabilities = np.asarray(tuple(quantiles), dtype=float)
    if probabilities.ndim != 1 or not len(probabilities) or not np.isfinite(
        probabilities
    ).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("row quantiles must be finite probabilities")
    if weights is None:
        weight_values = np.ones_like(observations, dtype=float)
    else:
        weight_values = np.asarray(weights, dtype=float)
        if weight_values.shape != observations.shape:
            raise ValueError("row quantile values and weights must align")
        if not np.isfinite(weight_values).all() or (weight_values < 0).any() or (
            weight_values.sum(axis=1) <= 0
        ).any():
            raise ValueError("row quantile weights must be finite and positive")
    order = np.argsort(observations, axis=1, kind="stable")
    ordered_values = np.take_along_axis(observations, order, axis=1)
    ordered_weights = np.take_along_axis(weight_values, order, axis=1)
    cumulative = np.cumsum(ordered_weights, axis=1)
    totals = cumulative[:, -1]
    result = np.empty((len(observations), len(probabilities)), dtype=float)
    for column, probability in enumerate(probabilities):
        target = totals * probability
        indices = np.argmax(cumulative >= target[:, None], axis=1)
        result[:, column] = ordered_values[np.arange(len(observations)), indices]
    return result


def neighbor_weights(distances: np.ndarray, weighting: str) -> np.ndarray:
    values = np.asarray(distances, dtype=float).reshape(-1)
    if not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("neighbour distances must be non-empty, finite, and non-negative")
    if weighting not in KNN_WEIGHTINGS:
        raise ValueError(f"unsupported weighting {weighting!r}")
    if weighting == "uniform":
        return np.ones(len(values), dtype=float)
    scale = max(float(values[-1]), 1e-12)
    return np.exp(-np.square(values / scale))


def row_neighbor_weights(distances: np.ndarray, weighting: str) -> np.ndarray:
    values = np.asarray(distances, dtype=float)
    if values.ndim != 2 or not values.shape[0] or not values.shape[1] or not np.isfinite(
        values
    ).all() or (values < 0).any():
        raise ValueError("row neighbour distances must be a finite non-negative matrix")
    if weighting not in KNN_WEIGHTINGS:
        raise ValueError(f"unsupported weighting {weighting!r}")
    if weighting == "uniform":
        return np.ones_like(values, dtype=float)
    scale = np.maximum(values[:, -1], 1e-12)[:, None]
    return np.exp(-np.square(values / scale))


def effective_sample_size(weights: np.ndarray) -> float:
    values = np.asarray(weights, dtype=float).reshape(-1)
    if not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("weights must be non-empty, finite, and non-negative")
    denominator = float(np.square(values).sum())
    if denominator <= 0:
        raise ValueError("weights must have positive squared sum")
    return float(np.square(values.sum()) / denominator)


def local_diagnostics(
    distances: np.ndarray,
    residuals: np.ndarray,
    *,
    weighting: str,
) -> LocalDiagnostics:
    distance_values = np.asarray(distances, dtype=float).reshape(-1)
    residual_values = np.asarray(residuals, dtype=float).reshape(-1)
    if len(distance_values) != len(residual_values) or not np.isfinite(
        residual_values
    ).all():
        raise ValueError("local distances and residuals must be finite and aligned")
    weights = neighbor_weights(distance_values, weighting)
    lower_quartile = weighted_quantile(residual_values, 0.25, weights=weights)
    upper_quartile = weighted_quantile(residual_values, 0.75, weights=weights)
    return LocalDiagnostics(
        d_k=float(distance_values[-1]),
        mean_distance=float(distance_values.mean()),
        n_eff=effective_sample_size(weights),
        residual_median=weighted_quantile(residual_values, 0.5, weights=weights),
        residual_iqr=float(upper_quartile - lower_quartile),
    )


def signed_residual_base_interval(
    prediction: float,
    residuals: np.ndarray,
    distances: np.ndarray,
    *,
    alpha: float,
    weighting: str,
) -> tuple[float, float]:
    if alpha not in INTERVAL_ALPHAS:
        raise ValueError(f"unsupported interval alpha {alpha!r}")
    weights = neighbor_weights(distances, weighting)
    lower = float(prediction) + weighted_quantile(
        residuals,
        alpha / 2.0,
        weights=weights,
    )
    upper = float(prediction) + weighted_quantile(
        residuals,
        1.0 - alpha / 2.0,
        weights=weights,
    )
    if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
        raise ValueError("base interval is invalid")
    return lower, upper


def interval_score(
    targets: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    alpha: float,
) -> np.ndarray:
    y = np.asarray(targets, dtype=float).reshape(-1)
    lo = np.asarray(lower, dtype=float).reshape(-1)
    hi = np.asarray(upper, dtype=float).reshape(-1)
    if len({len(y), len(lo), len(hi)}) != 1:
        raise ValueError("interval-score inputs must align")
    if not all(np.isfinite(values).all() for values in (y, lo, hi)) or (lo > hi).any():
        raise ValueError("interval-score inputs must be finite ordered intervals")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    score = hi - lo
    score += (2.0 / alpha) * np.maximum(lo - y, 0.0)
    score += (2.0 / alpha) * np.maximum(y - hi, 0.0)
    return score


def evaluate_knn_candidates(
    predictions: np.ndarray,
    targets: np.ndarray,
    neighbors: NeighborBatch,
    residual_bank: np.ndarray,
    *,
    k_candidates: Iterable[int] = KNN_CANDIDATES,
    weightings: Iterable[str] = KNN_WEIGHTINGS,
) -> KNNSelection:
    point = np.asarray(predictions, dtype=float).reshape(-1)
    y = np.asarray(targets, dtype=float).reshape(-1)
    residuals = np.asarray(residual_bank, dtype=float).reshape(-1)
    if len(point) != len(y) or len(point) != len(neighbors.indices):
        raise ValueError("development predictions, targets, and neighbours must align")
    if not all(np.isfinite(values).all() for values in (point, y, residuals)):
        raise ValueError("KNN development values must be finite")
    candidates = tuple(k_candidates)
    weighting_values = tuple(weightings)
    if not candidates or not weighting_values:
        raise ValueError("KNN candidate registry must not be empty")
    rows: list[dict[str, float | int | str]] = []
    for k in candidates:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("K candidates must be positive integers")
        if k > neighbors.indices.shape[1]:
            raise ValueError("neighbour batch does not contain the requested K prefix")
        selected_indices = neighbors.indices[:, :k]
        selected_distances = neighbors.distances[:, :k]
        selected_residuals = residuals[selected_indices]
        for weighting in weighting_values:
            probabilities = tuple(
                probability
                for alpha in INTERVAL_ALPHAS
                for probability in (alpha / 2.0, 1.0 - alpha / 2.0)
            )
            quantiles = row_weighted_quantiles(
                selected_residuals,
                probabilities,
                weights=row_neighbor_weights(selected_distances, weighting),
            )
            lowers = {
                alpha: point + quantiles[:, 2 * index]
                for index, alpha in enumerate(INTERVAL_ALPHAS)
            }
            uppers = {
                alpha: point + quantiles[:, 2 * index + 1]
                for index, alpha in enumerate(INTERVAL_ALPHAS)
            }
            scores = {
                alpha: float(
                    interval_score(
                        y,
                        lowers[alpha],
                        uppers[alpha],
                        alpha=alpha,
                    ).mean()
                )
                for alpha in INTERVAL_ALPHAS
            }
            widths = {
                alpha: float((uppers[alpha] - lowers[alpha]).mean())
                for alpha in INTERVAL_ALPHAS
            }
            rows.append(
                {
                    "k": k,
                    "weighting": weighting,
                    "objective": float(np.mean(list(scores.values())) / 99.0),
                    "mean_interval_width": float(np.mean(list(widths.values()))),
                    "interval_score_90": scores[0.10],
                    "interval_score_95": scores[0.05],
                    "mean_width_90": widths[0.10],
                    "mean_width_95": widths[0.05],
                }
            )
    table = pd.DataFrame(rows)
    table["weighting_order"] = table["weighting"].map(
        {name: index for index, name in enumerate(KNN_WEIGHTINGS)}
    )
    selected = table.sort_values(
        ["objective", "mean_interval_width", "k", "weighting_order"],
        kind="mergesort",
    ).iloc[0]
    return KNNSelection(
        k=int(selected["k"]),
        weighting=str(selected["weighting"]),
        candidates=table.drop(columns="weighting_order").reset_index(drop=True),
    )


def derive_support_thresholds(
    diagnostics: Iterable[LocalDiagnostics],
    *,
    k: int,
) -> SupportThresholds:
    values = tuple(diagnostics)
    if not values:
        raise ValueError("support development diagnostics must not be empty")
    d_k = np.asarray([item.d_k for item in values], dtype=float)
    residual_iqr = np.asarray([item.residual_iqr for item in values], dtype=float)
    return SupportThresholds(
        d_k_max=weighted_quantile(d_k, 0.95),
        n_eff_min=max(20.0, 0.25 * float(k)),
        residual_iqr_max=weighted_quantile(residual_iqr, 0.99),
    )


def support_reasons(
    diagnostics: LocalDiagnostics,
    thresholds: SupportThresholds,
) -> tuple[str, ...]:
    reasons: list[str] = []
    if diagnostics.d_k > thresholds.d_k_max:
        reasons.append("distance_above_limit")
    if diagnostics.n_eff < thresholds.n_eff_min:
        reasons.append("effective_sample_size_below_limit")
    if diagnostics.residual_iqr > thresholds.residual_iqr_max:
        reasons.append("residual_iqr_above_limit")
    return tuple(reasons)


def global_signed_residual_base_interval(
    prediction: float,
    residual_bank: np.ndarray,
    *,
    alpha: float,
) -> tuple[float, float]:
    if alpha not in INTERVAL_ALPHAS:
        raise ValueError(f"unsupported interval alpha {alpha!r}")
    lower = float(prediction) + weighted_quantile(residual_bank, alpha / 2.0)
    upper = float(prediction) + weighted_quantile(
        residual_bank,
        1.0 - alpha / 2.0,
    )
    return lower, upper


def conformal_scores(
    targets: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    y = np.asarray(targets, dtype=float).reshape(-1)
    lo = np.asarray(lower, dtype=float).reshape(-1)
    hi = np.asarray(upper, dtype=float).reshape(-1)
    if len({len(y), len(lo), len(hi)}) != 1:
        raise ValueError("conformal score inputs must align")
    if not all(np.isfinite(values).all() for values in (y, lo, hi)) or (lo > hi).any():
        raise ValueError("conformal score inputs must be finite ordered intervals")
    return np.maximum.reduce((lo - y, y - hi, np.zeros(len(y), dtype=float)))


def finite_sample_conformal_quantile(
    scores: np.ndarray,
    *,
    alpha: float,
    minimum_rows: int = WP2_MIN_CALIBRATION_ROWS,
) -> float:
    values = np.asarray(scores, dtype=float).reshape(-1)
    if len(values) < minimum_rows:
        raise ValueError(
            f"conformal calibration requires at least {minimum_rows} scores"
        )
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("conformal scores must be finite and non-negative")
    if alpha not in INTERVAL_ALPHAS:
        raise ValueError(f"unsupported interval alpha {alpha!r}")
    rank = min(len(values), ceil((len(values) + 1) * (1.0 - alpha)))
    return float(np.sort(values, kind="mergesort")[rank - 1])


def apply_conformal_correction(
    lower: np.ndarray,
    upper: np.ndarray,
    correction: float,
    *,
    bounds: tuple[float, float] = (1.0, 100.0),
) -> tuple[np.ndarray, np.ndarray]:
    lo = np.asarray(lower, dtype=float).reshape(-1)
    hi = np.asarray(upper, dtype=float).reshape(-1)
    if len(lo) != len(hi) or not np.isfinite(lo).all() or not np.isfinite(hi).all():
        raise ValueError("interval endpoints must be finite and aligned")
    if (lo > hi).any():
        raise ValueError("interval lower endpoint exceeds upper endpoint")
    if not np.isfinite(correction) or correction < 0:
        raise ValueError("conformal correction must be finite and non-negative")
    lower_bound, upper_bound = bounds
    if not np.isfinite(lower_bound) or not np.isfinite(upper_bound) or lower_bound >= upper_bound:
        raise ValueError("interval bounds are invalid")
    corrected_lower = np.clip(lo - correction, lower_bound, upper_bound)
    corrected_upper = np.clip(hi + correction, lower_bound, upper_bound)
    return corrected_lower, corrected_upper
