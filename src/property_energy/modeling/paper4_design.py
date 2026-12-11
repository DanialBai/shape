"""Paper 4 segment pooling study: the registered, outcome-blind design.

Registered in
``docs/superpowers/specs/2026-11-14-paper4-segment-pooling-registration.md``.
This module holds the registered constants and the pure functions that build
the never-read pools, the confirmation and development sets, the folds, the
tuning flags and the segment memberships. Nothing here reads SAP or EI.
"""

from __future__ import annotations

import math
from hashlib import sha256
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from property_energy.data_prep.cities import CITY_SPECS, CitySpec
from property_energy.modeling.paper1_study_area import age_period
from property_energy.modeling.paper2_seam_repair import nested_closest_greedy, stratum_of
from property_energy.modeling.protocol import FOUNDATION_OUTPUT_ROOT

REGISTRATION = "docs/superpowers/specs/2026-11-14-paper4-segment-pooling-registration.md"
PLAN = "docs/superpowers/plans/2026-11-14-paper4-segment-pooling-pilot-implementation.md"
SCHEMA_VERSION = "paper4_segment_pooling_v1"
SALT = "20261114|paper4_pooling"

REPOSITORY_ROOT = FOUNDATION_OUTPUT_ROOT.parent.parent
STUDY_ROOT = REPOSITORY_ROOT / "outputs" / "paper4_segment_pooling_20261114"
WP5_PROTOCOL_DIR = FOUNDATION_OUTPUT_ROOT / "final_evaluation" / "protocol"
SEAM_PREPARE_DIR = REPOSITORY_ROOT / "outputs" / "paper2_seam_20261009" / "prepare"
WP1_ALLOCATION = FOUNDATION_OUTPUT_ROOT / "protocol" / "validation_allocation.csv"
WP1_DEVELOPMENT_ROLE = "model_knn_development"

SOURCE_CITY: CitySpec = next(city for city in CITY_SPECS if city.role == "source")
EXTERNAL_CITIES: tuple[CitySpec, ...] = tuple(city for city in CITY_SPECS if city.role == "external")
ALL_CITIES: tuple[CitySpec, ...] = (SOURCE_CITY, *EXTERNAL_CITIES)
PILOT_CITY_SLUGS: tuple[str, ...] = ("E09000033_Westminster", "E08000029_Solihull")

FAMILIES: tuple[str, ...] = ("ridge", "random_forest", "lightgbm", "xgboost", "catboost")
PRIMARY_FAMILIES: tuple[str, ...] = ("ridge", "random_forest", "xgboost", "catboost")
TREE_FAMILIES: tuple[str, ...] = ("random_forest", "xgboost", "catboost")
ONE_HOT_FAMILIES: tuple[str, ...] = ("ridge", "random_forest", "lightgbm", "xgboost")
EARLY_STOPPING_FAMILIES: tuple[str, ...] = ("lightgbm", "xgboost", "catboost")
TARGETS: tuple[str, ...] = ("SAP", "EI")
PRIMARY_TARGET = "SAP"

FOLDS = 3
TUNING_PERCENT = 15
DEVELOPMENT_CAP = 87_902
CONFIRMATION_MAX = 10_000
CONFIRMATION_SHARE = 0.15
SEGMENT_MIN_DWELLINGS = 2_000
SEGMENT_MIN_GROUPS = 300
FOLD_MIN_FITTING = 1_000
FOLD_MIN_DEVELOPMENT = 150
DELTA = 0.05
SERIOUS_ERROR = 5.0
BOOTSTRAP_REPLICATES = 1_000
BOOTSTRAP_SEED = 42

UNKNOWN = "Unknown"
FALLBACK = "__fallback__"
YEAR_RECORDED = "year_recorded"
NOT_YEAR_RECORDED = "not_year_recorded"

DEVELOPMENT = "development"
CONFIRMATION = "confirmation"
CONFIRMATION_SECONDARY = "confirmation_secondary"

SCHEMES: tuple[str, ...] = ("T", "A", "TA", "F")
W_GRIDS: Mapping[str, tuple[float, ...]] = {
    "T": (0.0, 0.1, 0.25, 0.5, 1.0),
    "A": (0.0, 0.25, 1.0),
}
ARMS_BY_SCHEME: Mapping[str, tuple[str, ...]] = {
    "T": ("G", "P_0", "P_0.1", "P_0.25", "P_0.5", "P_1", "N", "B", "E"),
    "A": ("G", "P_0", "P_0.25", "P_1", "N", "B"),
    "TA": ("G", "P_0", "P_1", "N"),
    "F": ("G", "P_0", "P_1", "N"),
}
PILOT_TARGETS: tuple[str, ...] = ("SAP",)
PILOT_SCHEMES: tuple[str, ...] = ("T", "A")
PILOT_ARMS: Mapping[str, tuple[str, ...]] = {
    "T": ARMS_BY_SCHEME["T"],
    "A": ("G", "P_0", "P_1", "N"),
}

# Label-free counts registered in §3.3 (2026-11-14); the preflight must reproduce them.
EXPECTED_POOL_ROWS: Mapping[str, int] = {
    "E06000023_Bristol": 104_450,
    "E08000003_Manchester": 147_413,
    "E08000012_Liverpool": 133_119,
    "E08000025_Birmingham": 272_662,
    "E08000029_Solihull": 32_626,
}
EXPECTED_POOL_GROUPS: Mapping[str, int] = {
    "E06000023_Bristol": 81_757,
    "E08000003_Manchester": 103_844,
    "E08000012_Liverpool": 103_045,
    "E08000025_Birmingham": 213_495,
    "E08000029_Solihull": 28_889,
}
WESTMINSTER_DEVELOPMENT_ROWS = 87_902
WESTMINSTER_TEST_ROWS = 15_512
WESTMINSTER_TEST_GROUPS = 5_989


# ---------------------------------------------------------------------------
# Registered hashes
# ---------------------------------------------------------------------------


def study_digest(city_code: str, purpose: str, key: str) -> str:
    """``SHA256(20261114|paper4_pooling|<city_code>|<purpose>|<key>)`` as hex."""
    return sha256(f"{SALT}|{city_code}|{purpose}|{key}".encode("utf-8")).hexdigest()


def fold_of(city_code: str, building_group_key: str) -> int:
    return int(study_digest(city_code, "fold", str(building_group_key)), 16) % FOLDS


def tuning_flag(city_code: str, building_group_key: str) -> bool:
    return int(study_digest(city_code, "tuning", str(building_group_key)), 16) % 100 < TUNING_PERCENT


def size_purpose(scheme: str, segment: str, fold: int | str) -> str:
    """Purpose string of arm N's size-matched subset (registration §6.1)."""
    return f"{scheme}|{segment}|{fold}|size"


def ordered_groups(rows: pd.DataFrame, *, city_code: str, purpose: str) -> pd.DataFrame:
    """Building groups with row counts, ordered by the registered hash and then by key."""
    groups = rows.groupby("building_group_key", sort=False).size().rename("rows").reset_index()
    groups["building_group_key"] = groups["building_group_key"].astype(str)
    groups["tie_hash"] = groups["building_group_key"].map(
        lambda key: study_digest(city_code, purpose, key)
    )
    return groups.sort_values(["tie_hash", "building_group_key"], kind="stable").reset_index(drop=True)


def closest_greedy_groups(
    rows: pd.DataFrame,
    *,
    city_code: str,
    purpose: str,
    target_rows: int,
) -> frozenset[str]:
    """Building groups chosen by the WP5 closest-greedy rule towards ``target_rows``."""
    if target_rows <= 0:
        return frozenset()
    groups = ordered_groups(rows, city_code=city_code, purpose=purpose)
    return nested_closest_greedy(groups, {1: int(target_rows)})[1]


# ---------------------------------------------------------------------------
# Pools, confirmation and development sets (label-free)
# ---------------------------------------------------------------------------


def never_read_pool(registry: pd.DataFrame, excluded_groups: Iterable[str]) -> pd.DataFrame:
    """Train or validation rows whose building group holds no previously read row."""
    if not set(registry["split"].astype(str)).issubset({"train", "val"}):
        raise ValueError("the never-read pool draws only on train and validation partitions")
    excluded = frozenset(str(value) for value in excluded_groups)
    keep = ~registry["building_group_key"].astype(str).isin(excluded)
    return registry.loc[keep].reset_index(drop=True)


def confirmation_target(pool_rows: int) -> int:
    """min(10,000, floor(0.15 x pool dwellings)) (registration §3.4)."""
    return int(min(CONFIRMATION_MAX, math.floor(CONFIRMATION_SHARE * int(pool_rows))))


def allocate_external(pool: pd.DataFrame, *, city_code: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Confirmation set Q_c and capped development pool D_c of an external city."""
    target = confirmation_target(len(pool))
    chosen = closest_greedy_groups(pool, city_code=city_code, purpose=CONFIRMATION, target_rows=target)
    in_confirmation = pool["building_group_key"].astype(str).isin(chosen)
    confirmation = pool.loc[in_confirmation].reset_index(drop=True)
    remaining = pool.loc[~in_confirmation].reset_index(drop=True)
    if len(remaining) > DEVELOPMENT_CAP:
        kept = closest_greedy_groups(
            remaining, city_code=city_code, purpose=DEVELOPMENT, target_rows=DEVELOPMENT_CAP
        )
        remaining = remaining.loc[remaining["building_group_key"].astype(str).isin(kept)].reset_index(drop=True)
    return confirmation, remaining


def assign_folds(rows: pd.DataFrame, *, city_code: str) -> pd.DataFrame:
    """Add the registered fold and tuning flag of every row's building group."""
    keys = rows["building_group_key"].astype(str)
    unique = pd.Index(keys.unique())
    folds = pd.Series([fold_of(city_code, key) for key in unique], index=unique)
    flags = pd.Series([tuning_flag(city_code, key) for key in unique], index=unique)
    result = rows.copy()
    result["fold"] = keys.map(folds).astype(int).to_numpy()
    result["tuning"] = keys.map(flags).astype(bool).to_numpy()
    return result


# ---------------------------------------------------------------------------
# Segments (registration §5)
# ---------------------------------------------------------------------------


def _missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def property_type_segment(value: Any) -> str:
    if _missing(value):
        return UNKNOWN
    text = str(value).strip()
    return text or UNKNOWN


def period_segment(value: Any) -> str:
    if _missing(value):
        return UNKNOWN
    try:
        period = age_period(value)
    except ValueError:
        return UNKNOWN
    return period if period is not None else UNKNOWN


def format_segment(value: Any) -> str:
    if _missing(value):
        return NOT_YEAR_RECORDED
    return YEAR_RECORDED if stratum_of(value) == YEAR_RECORDED else NOT_YEAR_RECORDED


def segment_frame(descriptors: pd.DataFrame) -> pd.DataFrame:
    """Segments of T, A, TA and F from ``PROPERTY_TYPE`` and ``CONSTRUCTION_AGE_BAND``."""
    types = descriptors["PROPERTY_TYPE"].map(property_type_segment)
    periods = descriptors["CONSTRUCTION_AGE_BAND"].map(period_segment)
    combined = [
        UNKNOWN if UNKNOWN in (kind, period) else f"{kind}|{period}"
        for kind, period in zip(types, periods)
    ]
    return pd.DataFrame(
        {
            "T": types.to_numpy(),
            "A": periods.to_numpy(),
            "TA": combined,
            "F": descriptors["CONSTRUCTION_AGE_BAND"].map(format_segment).to_numpy(),
        },
        index=descriptors.index,
    )


def segment_table(segments: pd.Series, groups: pd.Series) -> pd.DataFrame:
    """Dwellings, building groups and the modelled decision of every segment level."""
    frame = pd.DataFrame({"segment": segments.astype(str).to_numpy(), "group": groups.astype(str).to_numpy()})
    table = frame.groupby("segment", sort=True).agg(dwellings=("group", "size"), building_groups=("group", "nunique"))
    table = table.reset_index()
    table["modelled"] = (
        table["segment"].ne(UNKNOWN)
        & table["dwellings"].ge(SEGMENT_MIN_DWELLINGS)
        & table["building_groups"].ge(SEGMENT_MIN_GROUPS)
    )
    return table


def modelled_segments(table: pd.DataFrame) -> tuple[str, ...]:
    return tuple(table.loc[table["modelled"], "segment"].astype(str))


def fold_roles(rows: pd.DataFrame, fold: int | None) -> dict[str, np.ndarray]:
    """Boolean masks of fitting, development and evaluation rows.

    ``fold=None`` gives the final fits: every unflagged row fits, every flagged
    row is a development row, and no development-pool row is evaluated.
    """
    folds = rows["fold"].astype(int).to_numpy()
    flags = rows["tuning"].astype(bool).to_numpy()
    if fold is None:
        return {"fitting": ~flags, "development": flags, "evaluation": np.zeros(len(rows), dtype=bool)}
    training = folds != int(fold)
    return {"fitting": training & ~flags, "development": training & flags, "evaluation": ~training}


def balanced_weights(segments: np.ndarray, modelled: Iterable[str]) -> np.ndarray:
    """Arm B: weights inversely proportional to segment size, fallback rows pooled, mean 1."""
    labels = np.asarray(segments, dtype=object)
    modelled_set = frozenset(str(value) for value in modelled)
    keyed = np.array([value if value in modelled_set else FALLBACK for value in labels], dtype=object)
    values, inverse, counts = np.unique(keyed, return_inverse=True, return_counts=True)
    weights = len(keyed) / (len(values) * counts[inverse].astype(float))
    return weights


def pooling_weights(segments: np.ndarray, segment: str, w: float) -> np.ndarray:
    """Arm P_w: weight 1 in the segment and ``w`` elsewhere."""
    labels = np.asarray(segments, dtype=object)
    return np.where(labels == segment, 1.0, float(w))
