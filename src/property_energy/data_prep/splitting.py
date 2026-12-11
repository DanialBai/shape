from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from property_energy.data_prep.config import SplitRules


_BAND_LABELS = ["G", "F", "E", "D", "C", "B", "A"]
_BAND_BINS = [0, 20, 38, 54, 68, 80, 91, 100]
_FAMILY_WEIGHTS = {
    "size": 12.0,
    "sap": 2.0,
    "ei": 2.0,
    "property": 1.0,
    "age": 1.0,
}


@dataclass(frozen=True)
class SplitAssignment:
    mapping: pd.Series
    group_statistics: pd.DataFrame
    objective: float


def score_band(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="raise")
    bands = pd.cut(
        numeric,
        bins=_BAND_BINS,
        labels=_BAND_LABELS,
        include_lowest=True,
        right=True,
        ordered=True,
    )
    if bands.isna().any():
        raise ValueError("score_band received a value outside 1 to 100")
    return bands


def _one_hot(
    values: pd.Series,
    *,
    prefix: str,
    categories: list[str] | None = None,
) -> pd.DataFrame:
    text = values.fillna("Unknown").astype(str)
    if categories is None:
        categories = sorted(text.unique())
    categorical = pd.Categorical(text, categories=categories)
    return pd.get_dummies(categorical, prefix=prefix, dtype=float)


def build_group_statistics(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "dwelling_key",
        "building_group_key",
        "current_energy_efficiency",
        "environment_impact_current",
        "property_type",
        "construction_age_band",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("Missing split columns: " + ", ".join(missing))
    if frame["dwelling_key"].duplicated().any():
        raise ValueError("split assignment requires one row per dwelling_key")

    encoded_parts = [
        pd.DataFrame({"size__rows": np.ones(len(frame), dtype=float)}, index=frame.index),
        _one_hot(
            score_band(frame["current_energy_efficiency"]).astype(str),
            prefix="sap",
            categories=_BAND_LABELS,
        ).set_axis(frame.index),
        _one_hot(
            score_band(frame["environment_impact_current"]).astype(str),
            prefix="ei",
            categories=_BAND_LABELS,
        ).set_axis(frame.index),
        _one_hot(frame["property_type"], prefix="property").set_axis(frame.index),
        _one_hot(frame["construction_age_band"], prefix="age").set_axis(frame.index),
    ]
    encoded = pd.concat(encoded_parts, axis=1)
    encoded["building_group_key"] = frame["building_group_key"].astype(str)
    return encoded.groupby("building_group_key", sort=True).sum()


def _family_indices(columns: list[str]) -> dict[str, np.ndarray]:
    prefixes = {
        "size": "size__",
        "sap": "sap_",
        "ei": "ei_",
        "property": "property_",
        "age": "age_",
    }
    return {
        family: np.asarray(
            [index for index, column in enumerate(columns) if column.startswith(prefix)],
            dtype=int,
        )
        for family, prefix in prefixes.items()
    }


def _objective(
    counts: np.ndarray,
    targets: np.ndarray,
    families: dict[str, np.ndarray],
) -> float:
    total = 0.0
    for family, indices in families.items():
        if not len(indices):
            continue
        family_targets = targets[:, indices]
        denominator = np.maximum(family_targets, 1.0)
        error = (counts[:, indices] - family_targets) / denominator
        total += _FAMILY_WEIGHTS[family] * float(np.mean(np.square(error)))
    return total


def _rarity_scores(matrix: np.ndarray, size_index: int) -> np.ndarray:
    global_counts = np.maximum(matrix.sum(axis=0), 1.0)
    weights = 1.0 / global_counts
    weights[size_index] = 0.0
    return ((matrix > 0).astype(float) * weights).sum(axis=1)


def _apply_move(
    counts: np.ndarray,
    vector: np.ndarray,
    source: int,
    destination: int,
) -> np.ndarray:
    candidate = counts.copy()
    candidate[source] -= vector
    candidate[destination] += vector
    return candidate


def _apply_swap(
    counts: np.ndarray,
    left_vector: np.ndarray,
    right_vector: np.ndarray,
    left_split: int,
    right_split: int,
) -> np.ndarray:
    candidate = counts.copy()
    candidate[left_split] += right_vector - left_vector
    candidate[right_split] += left_vector - right_vector
    return candidate


def assign_building_groups(
    frame: pd.DataFrame,
    rules: SplitRules,
) -> SplitAssignment:
    statistics = build_group_statistics(frame)
    columns = list(statistics.columns)
    matrix = statistics.to_numpy(dtype=float)
    groups = statistics.index.to_numpy(dtype=str)
    families = _family_indices(columns)
    size_index = columns.index("size__rows")
    ratios = np.asarray(rules.ratios, dtype=float)
    targets = ratios[:, None] * matrix.sum(axis=0)[None, :]
    total_rows = float(matrix[:, size_index].sum())
    largest_group = float(matrix[:, size_index].max(initial=0.0))
    relaxed_margin = max(rules.size_tolerance * total_rows, largest_group)

    rng = np.random.default_rng(rules.seed)
    rarity = _rarity_scores(matrix, size_index)
    tie_break = rng.random(len(groups))
    order = np.lexsort((tie_break, -rarity, -matrix[:, size_index]))

    counts = np.zeros_like(targets)
    assignment = np.full(len(groups), -1, dtype=int)
    split_ties = rng.permutation(len(rules.split_names))

    for group_index in order:
        allocated_after = counts.sum(axis=0) + matrix[group_index]
        progress_targets = ratios[:, None] * allocated_after[None, :]
        candidate_scores: list[tuple[float, int]] = []
        for split_index in split_ties:
            candidate = counts.copy()
            candidate[split_index] += matrix[group_index]
            overshoot = max(
                0.0,
                candidate[split_index, size_index]
                - targets[split_index, size_index]
                - relaxed_margin,
            )
            score = _objective(candidate, progress_targets, families)
            score += 1000.0 * (overshoot / max(total_rows, 1.0)) ** 2
            candidate_scores.append((score, int(split_index)))
        _, chosen = min(candidate_scores)
        assignment[group_index] = chosen
        counts[chosen] += matrix[group_index]

    current_score = _objective(counts, targets, families)
    small_first = order[np.argsort(matrix[order, size_index], kind="mergesort")]

    for _ in range(rules.max_improvement_passes):
        improved = False
        for group_index in small_first:
            source = int(assignment[group_index])
            for destination in range(len(rules.split_names)):
                if destination == source:
                    continue
                candidate = _apply_move(
                    counts,
                    matrix[group_index],
                    source,
                    destination,
                )
                if np.any(candidate[:, size_index] < 0):
                    continue
                score = _objective(candidate, targets, families)
                if score + 1e-12 < current_score:
                    counts = candidate
                    assignment[group_index] = destination
                    current_score = score
                    source = destination
                    improved = True

        for left_split in range(len(rules.split_names)):
            for right_split in range(left_split + 1, len(rules.split_names)):
                left = np.flatnonzero(assignment == left_split)
                right = np.flatnonzero(assignment == right_split)
                left = left[np.argsort(-rarity[left], kind="mergesort")][
                    : rules.swap_candidate_limit
                ]
                right = right[np.argsort(-rarity[right], kind="mergesort")][
                    : rules.swap_candidate_limit
                ]
                swap_made = False
                for left_index in left:
                    for right_index in right:
                        candidate = _apply_swap(
                            counts,
                            matrix[left_index],
                            matrix[right_index],
                            left_split,
                            right_split,
                        )
                        score = _objective(candidate, targets, families)
                        if score + 1e-12 < current_score:
                            counts = candidate
                            assignment[left_index] = right_split
                            assignment[right_index] = left_split
                            current_score = score
                            improved = True
                            swap_made = True
                            break
                    if swap_made:
                        break
        if not improved:
            break

    mapping = pd.Series(
        [rules.split_names[index] for index in assignment],
        index=statistics.index,
        name="split",
        dtype="string",
    )
    return SplitAssignment(
        mapping=mapping,
        group_statistics=statistics,
        objective=current_score,
    )
