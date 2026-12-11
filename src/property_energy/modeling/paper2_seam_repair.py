"""Paper 2 seam repair: design, calibration, routing and metric primitives.

Registered in
``docs/superpowers/specs/2026-10-09-paper2-seam-diagnosis-and-repair-amendment.md``
(Part B). These functions receive explicit frames and never discover outcome
data on their own; workbook access, the outcome loader, the access ledger and
the stage order live in :mod:`property_energy.modeling.paper2_seam_runner`.
No point model is changed: every configuration reuses the frozen WP5 point
predictors, representations, neighbourhood rules, support limits and selector.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import ceil
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from property_energy.modeling.local_uncertainty import (
    apply_conformal_correction,
    conformal_scores,
    finite_sample_conformal_quantile,
)
from property_energy.modeling.protocol import FOUNDATION_MODELS
from property_energy.modeling.sample_selection import score_risk_candidates
from property_energy.modeling.wp5 import WP5_BASE_INTERVAL_COLUMNS, WP5_MODEL_INTERVAL_COLUMNS
from property_energy.modeling.wp5_protocol import (
    EXTERNAL_PER_MODEL_CALIBRATION_ROLE,
    EXTERNAL_POST_SELECTION_CALIBRATION_ROLE,
    EXTERNAL_RESIDUAL_ROLE,
)

AMENDMENT = "docs/superpowers/specs/2026-10-09-paper2-seam-diagnosis-and-repair-amendment.md"
SCHEMA_VERSION = "paper2_seam_repair_v1"
SALT = "20261009|paper2_seam"
BUDGETS: tuple[int, ...] = (500, 2_000, 5_000)
YEAR = "year_recorded"
OTHER = "not_year_recorded"
STRATA: tuple[str, ...] = (YEAR, OTHER)
CONFIRMATION_ROWS = 10_000
CONFIRMATION_PURPOSE = "confirmation"
DIRECTED_ROLES: tuple[str, ...] = (
    EXTERNAL_RESIDUAL_ROLE,
    EXTERNAL_PER_MODEL_CALIBRATION_ROLE,
    EXTERNAL_POST_SELECTION_CALIBRATION_ROLE,
)
ROLE_SOURCE_SPLITS: Mapping[str, str] = {
    EXTERNAL_RESIDUAL_ROLE: "train",
    EXTERNAL_PER_MODEL_CALIBRATION_ROLE: "val",
    EXTERNAL_POST_SELECTION_CALIBRATION_ROLE: "val",
}
ROLE_TARGETS: Mapping[str, Mapping[int, int]] = {
    EXTERNAL_RESIDUAL_ROLE: {500: 250, 2_000: 1_000, 5_000: 2_500},
    EXTERNAL_PER_MODEL_CALIBRATION_ROLE: {500: 100, 2_000: 400, 5_000: 1_000},
    EXTERNAL_POST_SELECTION_CALIBRATION_ROLE: {500: 75, 2_000: 300, 5_000: 750},
}
REFERENCE_MODEL = "catboost"
MIN_CALIBRATION_ROWS = 20
LEVELS: tuple[int, ...] = (90, 95)
ALPHAS: Mapping[int, float] = {90: 0.10, 95: 0.05}
SERIOUS_ERROR = 5.0
BOOTSTRAP_REPLICATES = 1_000
BOOTSTRAP_SEED = 42
DIRECTED_MANIFEST_COLUMNS: tuple[str, ...] = (
    "city_code",
    "city_slug",
    "budget",
    "role",
    "group_stratum",
    "source_split",
    "split_row_id",
    "dwelling_key",
    "building_group_key",
    "workbook_row",
    "row_stratum",
    "target_rows",
    "actual_rows",
    "signed_deviation",
    "role_group_count",
)
ROUTED_COLUMNS: tuple[str, ...] = (
    "split_row_id",
    "selected",
    "selected_model",
    "routing",
    "prediction",
    "pre_lower_90",
    "pre_upper_90",
    "pre_lower_95",
    "pre_upper_95",
)


# ---------------------------------------------------------------------------
# Configurations (amendment §4.5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Configuration:
    code: str
    budget: int | None
    labels: str | None
    stratified: bool
    reference_routing: bool


def _configurations() -> tuple[Configuration, ...]:
    items = [Configuration("Z", None, None, False, False)]
    for budget in BUDGETS:
        items.extend(
            [
                Configuration(f"F_{budget}", budget, "wp5", False, False),
                Configuration(f"S_{budget}", budget, "wp5", True, False),
                Configuration(f"D_{budget}", budget, "directed", True, False),
                Configuration(f"R_{budget}", budget, "directed", True, True),
            ]
        )
    return tuple(items)


CONFIGURATIONS: tuple[Configuration, ...] = _configurations()
CONFIGURATION_BY_CODE: Mapping[str, Configuration] = {item.code: item for item in CONFIGURATIONS}


# ---------------------------------------------------------------------------
# Strata and the outcome-blind design (amendment §4.1-§4.4)
# ---------------------------------------------------------------------------


def stratum_of(level: Any) -> str:
    """``year_recorded`` when the construction-age level is digits only."""
    if level is None or (isinstance(level, float) and np.isnan(level)):
        return OTHER
    return YEAR if str(level).strip().isdigit() else OTHER


def strata_of(levels: pd.Series) -> pd.Series:
    return levels.map(stratum_of)


def group_strata(rows: pd.DataFrame) -> pd.Series:
    """Group stratum: year-recorded when at least half of its rows are."""
    share = rows["stratum"].eq(YEAR).groupby(rows["building_group_key"].astype(str)).mean()
    return share.ge(0.5).map({True: YEAR, False: OTHER})


def _hash(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def ordered_groups(rows: pd.DataFrame, *, city_code: str, purpose: str) -> pd.DataFrame:
    """Building groups ordered by the registered study hash, then by key."""
    groups = rows.groupby("building_group_key", sort=False).size().rename("rows").reset_index()
    groups["building_group_key"] = groups["building_group_key"].astype(str)
    groups["tie_hash"] = groups["building_group_key"].map(lambda key: _hash(f"{SALT}|{city_code}|{purpose}|{key}"))
    return groups.sort_values(["tie_hash", "building_group_key"], kind="stable").reset_index(drop=True)


def nested_closest_greedy(groups: pd.DataFrame, targets: Mapping[int, int]) -> dict[int, frozenset[str]]:
    """The WP5 closest-greedy rule (2026-08-15 design §8.2) for any ordered budgets.

    Budgets are processed in ascending order; each starts from the previous
    selection, scans the remaining ordered groups and adds a group when doing so
    reduces or preserves the absolute row-count deviation. Ties favour inclusion.
    """
    selected: set[str] = set()
    selected_rows = 0
    result: dict[int, frozenset[str]] = {}
    for budget in sorted(targets):
        target = int(targets[budget])
        for key, size in zip(groups["building_group_key"].astype(str), groups["rows"].astype(int)):
            if key in selected:
                continue
            if abs(selected_rows + size - target) <= abs(selected_rows - target):
                selected.add(key)
                selected_rows += size
        result[budget] = frozenset(selected)
    return result


def validation_role(city_code: str, building_group_key: str) -> str:
    """Permanent role of a validation pool group: buckets 0-3 per-model, 4-6 post-selection."""
    bucket = int(_hash(f"{SALT}|{city_code}|role|{building_group_key}"), 16) % 7
    return EXTERNAL_PER_MODEL_CALIBRATION_ROLE if bucket < 4 else EXTERNAL_POST_SELECTION_CALIBRATION_ROLE


def stratum_targets(total: int) -> dict[str, int]:
    year = int(ceil(total / 2))
    return {YEAR: year, OTHER: int(total) - year}


def never_accessed_pool(registry: pd.DataFrame, accessed_groups: Iterable[str]) -> pd.DataFrame:
    """Rows of a train or validation registry whose building group was never sampled."""
    excluded = frozenset(str(value) for value in accessed_groups)
    keep = ~registry["building_group_key"].astype(str).isin(excluded)
    return registry.loc[keep].sort_values("workbook_row", kind="stable").reset_index(drop=True)


def select_confirmation(
    train_pool: pd.DataFrame,
    *,
    city_code: str,
    target_rows: int = CONFIRMATION_ROWS,
) -> pd.DataFrame:
    """Confirmation set C: closest-greedy building groups towards ``target_rows``."""
    groups = ordered_groups(train_pool, city_code=city_code, purpose=CONFIRMATION_PURPOSE)
    chosen = nested_closest_greedy(groups, {1: target_rows})[1]
    selected = train_pool.loc[train_pool["building_group_key"].astype(str).isin(chosen)]
    return selected.sort_values("workbook_row", kind="stable").reset_index(drop=True)


def build_directed_manifest(
    train_pool: pd.DataFrame,
    validation_pool: pd.DataFrame,
    *,
    city_code: str,
    city_slug: str,
) -> pd.DataFrame:
    """Directed roles D with equal stratum halves at nested budgets.

    ``train_pool`` must already exclude the confirmation groups. Both pools carry
    ``stratum`` per row; the group stratum is derived here.
    """
    for frame in (train_pool, validation_pool):
        if not {"split_row_id", "dwelling_key", "building_group_key", "workbook_row", "stratum"}.issubset(frame.columns):
            raise ValueError("directed pools require registry columns and a row stratum")
    validation = validation_pool.copy()
    validation["_role"] = validation["building_group_key"].astype(str).map(lambda key: validation_role(city_code, key))
    sources = {
        EXTERNAL_RESIDUAL_ROLE: train_pool,
        EXTERNAL_PER_MODEL_CALIBRATION_ROLE: validation.loc[validation["_role"].eq(EXTERNAL_PER_MODEL_CALIBRATION_ROLE)],
        EXTERNAL_POST_SELECTION_CALIBRATION_ROLE: validation.loc[
            validation["_role"].eq(EXTERNAL_POST_SELECTION_CALIBRATION_ROLE)
        ],
    }
    records: list[pd.DataFrame] = []
    for role in DIRECTED_ROLES:
        source = sources[role].copy()
        source["group_stratum"] = source["building_group_key"].astype(str).map(group_strata(source))
        for stratum in STRATA:
            members = source.loc[source["group_stratum"].eq(stratum)]
            targets = {budget: stratum_targets(ROLE_TARGETS[role][budget])[stratum] for budget in BUDGETS}
            groups = ordered_groups(members, city_code=city_code, purpose=f"{role}|{stratum}") if not members.empty else None
            selections = (
                nested_closest_greedy(groups, targets) if groups is not None else {budget: frozenset() for budget in BUDGETS}
            )
            for budget in BUDGETS:
                chosen = selections[budget]
                rows = members.loc[members["building_group_key"].astype(str).isin(chosen)].sort_values(
                    "workbook_row", kind="stable"
                )
                frame = pd.DataFrame(
                    {
                        "city_code": city_code,
                        "city_slug": city_slug,
                        "budget": budget,
                        "role": role,
                        "group_stratum": stratum,
                        "source_split": ROLE_SOURCE_SPLITS[role],
                        "split_row_id": rows["split_row_id"].astype(str).to_numpy(),
                        "dwelling_key": rows["dwelling_key"].astype(str).to_numpy(),
                        "building_group_key": rows["building_group_key"].astype(str).to_numpy(),
                        "workbook_row": rows["workbook_row"].astype(int).to_numpy(),
                        "row_stratum": rows["stratum"].astype(str).to_numpy(),
                        "target_rows": targets[budget],
                        "actual_rows": len(rows),
                        "signed_deviation": len(rows) - targets[budget],
                        "role_group_count": len(chosen),
                    }
                )
                records.append(frame.loc[:, list(DIRECTED_MANIFEST_COLUMNS)])
    manifest = pd.concat(records, ignore_index=True)
    largest = manifest.loc[manifest["budget"].eq(max(BUDGETS))]
    if largest.groupby("building_group_key")["role"].nunique().gt(1).any():
        raise ValueError("a building group crosses directed roles")
    if largest["split_row_id"].duplicated().any():
        raise ValueError("a dwelling appears twice in the directed manifest")
    return manifest


def directed_role_rows(manifest: pd.DataFrame, *, budget: int, role: str) -> pd.DataFrame:
    rows = manifest.loc[manifest["budget"].eq(budget) & manifest["role"].eq(role)]
    return rows.sort_values("workbook_row", kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Stratum-conditional corrections (amendment §4.6)
# ---------------------------------------------------------------------------


def _quantile_or_none(scores: np.ndarray, alpha: float, minimum_rows: int) -> float | None:
    if len(scores) < minimum_rows:
        return None
    return finite_sample_conformal_quantile(scores, alpha=alpha, minimum_rows=minimum_rows)


def stratum_corrections(
    scores: pd.DataFrame,
    strata: Mapping[str, str],
    *,
    stratified: bool,
    minimum_rows: int = MIN_CALIBRATION_ROWS,
) -> dict[str, Any]:
    """Split-conformal corrections per stratum with a flagged pooled fallback.

    ``scores`` has ``split_row_id``, ``nominal_coverage`` and ``score``. The
    pooled correction is the WP5 correction on every row; a stratum with fewer
    than ``minimum_rows`` rows uses it. A pooled correction that cannot be fitted
    is ``None`` (the WP5 referral state).
    """
    frame = scores.copy()
    frame["stratum"] = frame["split_row_id"].astype(str).map(strata)
    if frame["stratum"].isna().any():
        raise ValueError("calibration rows lack a stratum")
    result: dict[str, Any] = {"pooled": {}, "rows": {}, "fallback": {}}
    for stratum in STRATA:
        result[stratum] = {}
    for level in LEVELS:
        at_level = frame.loc[pd.to_numeric(frame["nominal_coverage"]).round(0).astype(int).eq(level)]
        alpha = ALPHAS[level]
        pooled = _quantile_or_none(at_level["score"].to_numpy(dtype=float), alpha, minimum_rows)
        result["pooled"][level] = pooled
        result["rows"].setdefault("pooled", len(at_level))
        for stratum in STRATA:
            block = at_level.loc[at_level["stratum"].eq(stratum)]
            result["rows"][stratum] = len(block)
            own = _quantile_or_none(block["score"].to_numpy(dtype=float), alpha, minimum_rows) if stratified else None
            result["fallback"][stratum] = bool(stratified and own is None)
            result[stratum][level] = own if own is not None else pooled
    return result


def apply_stratum_corrections(
    base: pd.DataFrame,
    strata: Mapping[str, str],
    corrections: Mapping[str, Mapping[int, float | None]],
) -> pd.DataFrame:
    """Widen WP5 base intervals by each row's stratum correction, preserving row order."""
    if tuple(base.columns) != WP5_BASE_INTERVAL_COLUMNS:
        raise ValueError("stratum corrections require WP5 base intervals")
    result = base.copy()
    stratum = result["split_row_id"].astype(str).map(strata)
    if stratum.isna().any():
        raise ValueError("interval rows lack a stratum")
    level = pd.to_numeric(result["nominal_coverage"]).round(0).astype(int)
    result["conformal_correction"] = np.nan
    result["lower"] = np.nan
    result["upper"] = np.nan
    for name in STRATA:
        for coverage in LEVELS:
            mask = (stratum.eq(name) & level.eq(coverage)).to_numpy()
            if not mask.any():
                continue
            correction = corrections[name][coverage]
            if correction is None:
                raise ValueError("a per-model correction could not be fitted")
            lower, upper = apply_conformal_correction(
                result.loc[mask, "base_lower"].to_numpy(dtype=float),
                result.loc[mask, "base_upper"].to_numpy(dtype=float),
                float(correction),
            )
            result.loc[mask, "conformal_correction"] = float(correction)
            result.loc[mask, "lower"] = lower
            result.loc[mask, "upper"] = upper
    return result.loc[:, list(WP5_MODEL_INTERVAL_COLUMNS)]


def uniform_corrections(levels: Mapping[int, float]) -> dict[str, dict[int, float]]:
    """The same correction for both strata (frozen or pooled configurations)."""
    return {name: {int(level): float(value) for level, value in levels.items()} for name in STRATA}


def per_model_scores(base: pd.DataFrame, truth: Mapping[str, float]) -> pd.DataFrame:
    """WP5 nonconformity scores of base intervals for labelled rows."""
    values = base["split_row_id"].astype(str).map(truth)
    if values.isna().any():
        raise ValueError("per-model calibration rows lack outcomes")
    return pd.DataFrame(
        {
            "split_row_id": base["split_row_id"].astype(str),
            "nominal_coverage": pd.to_numeric(base["nominal_coverage"]).round(0).astype(int),
            "score": conformal_scores(
                values.to_numpy(dtype=float),
                base["base_lower"].to_numpy(dtype=float),
                base["base_upper"].to_numpy(dtype=float),
            ),
        }
    )


# ---------------------------------------------------------------------------
# Routing (frozen selector and reference routing, amendment §4.7)
# ---------------------------------------------------------------------------


def choose_auditable(risk: pd.DataFrame, configuration: Mapping[str, Any]) -> pd.Series:
    """Frozen auditable-selector winner per row; '' when no family is eligible.

    Same eligibility, score and tie order as WP3/WP5 (score, 95% width, global
    MAE, fixed family order), vectorised as in the verified Paper 1 replay.
    """
    scored = score_risk_candidates(
        risk,
        dict(configuration["global_errors"]),
        kappa=float(configuration["primary"]["kappa"]),
        lambda_value=float(configuration["primary"]["lambda"]),
    )
    scored["model_order"] = scored["model"].map({model: i for i, model in enumerate(FOUNDATION_MODELS)})
    eligible = scored.loc[scored["eligible"].astype(bool)].sort_values(
        ["score", "width_95", "global_mae", "model_order"], kind="stable"
    )
    winner = eligible.drop_duplicates("split_row_id").set_index("split_row_id")["model"]
    ids = pd.Index(risk["split_row_id"].astype(str).drop_duplicates())
    return pd.Series(ids.map(winner).fillna("").astype(str), index=ids, name="selected_model")


def _reference_valid(rows: pd.DataFrame) -> pd.Series:
    numeric = rows[["prediction", "lower_90", "upper_90", "lower_95", "upper_95"]].to_numpy(dtype=float)
    finite = np.isfinite(numeric).all(axis=1)
    ordered = (rows["lower_90"].to_numpy(dtype=float) <= rows["upper_90"].to_numpy(dtype=float)) & (
        rows["lower_95"].to_numpy(dtype=float) <= rows["upper_95"].to_numpy(dtype=float)
    )
    in_range = ~rows["prediction_out_of_range"].astype(bool).to_numpy()
    return pd.Series(finite & ordered & in_range, index=rows.index)


def route(
    risk: pd.DataFrame,
    configuration: Mapping[str, Any],
    *,
    reference_rows: Iterable[str] = (),
) -> pd.DataFrame:
    """Routed family and pre-correction interval for every row.

    Rows in ``reference_rows`` go to the reference family (its local interval
    when supported, its declared fallback otherwise) unless the reference
    candidate is structurally invalid, in which case the frozen selector applies.
    """
    winners = choose_auditable(risk, configuration)
    routing = pd.Series(np.where(winners.ne(""), "selector", "none"), index=winners.index)
    reference_set = frozenset(str(value) for value in reference_rows)
    if reference_set:
        candidates = risk.loc[risk["model"].astype(str).eq(REFERENCE_MODEL)].copy()
        candidates["split_row_id"] = candidates["split_row_id"].astype(str)
        candidates = candidates.loc[candidates["split_row_id"].isin(reference_set)]
        valid = candidates.loc[_reference_valid(candidates), "split_row_id"].tolist()
        winners.loc[valid] = REFERENCE_MODEL
        routing.loc[valid] = "reference"
        fallback = [row for row in reference_set.difference(valid) if row in routing.index and routing.loc[row] == "selector"]
        routing.loc[fallback] = "selector_after_invalid_reference"
    keyed = risk.assign(split_row_id=risk["split_row_id"].astype(str)).set_index(["split_row_id", "model"])
    chosen = [(row, model) for row, model in winners.items() if model]
    picked = keyed.loc[chosen] if chosen else keyed.iloc[0:0]
    result = pd.DataFrame({"split_row_id": winners.index, "selected_model": winners.to_numpy()})
    result["selected"] = result["selected_model"].ne("")
    result["routing"] = routing.loc[result["split_row_id"]].to_numpy()
    for column, source in (
        ("prediction", "prediction"),
        ("pre_lower_90", "lower_90"),
        ("pre_upper_90", "upper_90"),
        ("pre_lower_95", "lower_95"),
        ("pre_upper_95", "upper_95"),
    ):
        values = pd.Series(np.nan, index=result.index, dtype=float)
        if chosen:
            lookup = pd.Series(picked[source].to_numpy(dtype=float), index=[row for row, _ in chosen])
            values = result["split_row_id"].map(lookup).astype(float)
        result[column] = values.to_numpy()
    return result.loc[:, list(ROUTED_COLUMNS)]


# ---------------------------------------------------------------------------
# Post-selection correction
# ---------------------------------------------------------------------------


def post_selection_scores(routed: pd.DataFrame, truth: Mapping[str, float]) -> pd.DataFrame:
    selected = routed.loc[routed["selected"].astype(bool)].reset_index(drop=True)
    values = selected["split_row_id"].astype(str).map(truth)
    if values.isna().any():
        raise ValueError("post-selection calibration rows lack outcomes")
    frames = []
    for level in LEVELS:
        frames.append(
            pd.DataFrame(
                {
                    "split_row_id": selected["split_row_id"].astype(str),
                    "nominal_coverage": level,
                    "score": conformal_scores(
                        values.to_numpy(dtype=float),
                        selected[f"pre_lower_{level}"].to_numpy(dtype=float),
                        selected[f"pre_upper_{level}"].to_numpy(dtype=float),
                    ),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def apply_post_selection(
    routed: pd.DataFrame,
    strata: Mapping[str, str],
    corrections: Mapping[str, Mapping[int, float | None]],
) -> pd.DataFrame:
    """Final intervals; a row is referred when unrouted or its correction is undefined."""
    result = routed.copy()
    stratum = result["split_row_id"].astype(str).map(strata)
    if stratum.isna().any():
        raise ValueError("routed rows lack a stratum")
    result["stratum"] = stratum.to_numpy()
    selected = result["selected"].astype(bool).to_numpy()
    for level in LEVELS:
        result[f"post_correction_{level}"] = np.nan
        result[f"lower_{level}"] = np.nan
        result[f"upper_{level}"] = np.nan
        for name in STRATA:
            correction = corrections[name][level]
            mask = selected & stratum.eq(name).to_numpy()
            if not mask.any() or correction is None:
                continue
            lower, upper = apply_conformal_correction(
                result.loc[mask, f"pre_lower_{level}"].to_numpy(dtype=float),
                result.loc[mask, f"pre_upper_{level}"].to_numpy(dtype=float),
                float(correction),
            )
            result.loc[mask, f"post_correction_{level}"] = float(correction)
            result.loc[mask, f"lower_{level}"] = lower
            result.loc[mask, f"upper_{level}"] = upper
    result["routed"] = np.isfinite(result["lower_95"].to_numpy(dtype=float))
    return result


# ---------------------------------------------------------------------------
# Metrics, bootstrap and hypotheses (amendment §4.9-§4.11)
# ---------------------------------------------------------------------------


def row_evaluation(final: pd.DataFrame, truth: Mapping[str, float]) -> pd.DataFrame:
    """Per-row hits, widths, interval-score terms and errors for routed rows."""
    frame = final.loc[final["routed"].astype(bool)].copy()
    y = frame["split_row_id"].astype(str).map(truth)
    if y.isna().any():
        raise ValueError("confirmation rows lack outcomes")
    y = y.to_numpy(dtype=float)
    error = y - frame["prediction"].to_numpy(dtype=float)
    frame["abs_error"] = np.abs(error)
    frame["serious"] = (np.abs(error) > SERIOUS_ERROR).astype(float)
    for level in LEVELS:
        lower = frame[f"lower_{level}"].to_numpy(dtype=float)
        upper = frame[f"upper_{level}"].to_numpy(dtype=float)
        alpha = ALPHAS[level]
        below = y < lower
        above = y > upper
        frame[f"hit_{level}"] = (~below & ~above).astype(float)
        frame[f"below_{level}"] = below.astype(float)
        frame[f"above_{level}"] = above.astype(float)
        frame[f"width_{level}"] = upper - lower
        frame[f"interval_score_{level}"] = (
            (upper - lower) + (2.0 / alpha) * (lower - y) * below + (2.0 / alpha) * (y - upper) * above
        )
    return frame


MEAN_METRICS: tuple[str, ...] = (
    *(f"{name}_{level}" for level in LEVELS for name in ("hit", "below", "above", "width", "interval_score")),
    "abs_error",
    "serious",
)


def summarise(frame: pd.DataFrame) -> dict[str, float]:
    record: dict[str, float] = {"rows": float(len(frame)), "building_groups": float(frame["building_group_key"].nunique())}
    for name in MEAN_METRICS:
        record[name] = float(frame[name].mean()) if len(frame) else float("nan")
    return record


def bootstrap_counts(
    groups_by_city: Mapping[str, Sequence[str]],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[list[str], np.ndarray]:
    """Building-group resampling counts within city, columns in city order."""
    rng = np.random.default_rng(seed)
    order: list[str] = []
    blocks: list[np.ndarray] = []
    for city in sorted(groups_by_city):
        keys = sorted(str(value) for value in set(groups_by_city[city]))
        draws = rng.integers(0, len(keys), size=(replicates, len(keys)))
        counts = np.stack([np.bincount(row, minlength=len(keys)) for row in draws]).astype(np.int32)
        order.extend(f"{city}|{key}" for key in keys)
        blocks.append(counts)
    return order, np.concatenate(blocks, axis=1)


def grouped_sums(frame: pd.DataFrame, column: str, order: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per-group sums of ``column`` and row counts aligned to ``order``."""
    keys = frame["city_slug"].astype(str) + "|" + frame["building_group_key"].astype(str)
    sums = frame[column].groupby(keys).sum()
    counts = frame[column].groupby(keys).size()
    index = pd.Index(order)
    return (
        sums.reindex(index, fill_value=0.0).to_numpy(dtype=float),
        counts.reindex(index, fill_value=0).to_numpy(dtype=float),
    )


def replicate_means(frame: pd.DataFrame, column: str, order: Sequence[str], counts: np.ndarray) -> np.ndarray:
    sums, rows = grouped_sums(frame, column, order)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (counts @ sums) / (counts @ rows)


def interval_summary(values: np.ndarray, point: float) -> dict[str, float]:
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {"estimate": point, "lower_95": float("nan"), "upper_95": float("nan"), "one_sided_upper_95": float("nan")}
    return {
        "estimate": point,
        "lower_95": float(np.quantile(finite, 0.025)),
        "upper_95": float(np.quantile(finite, 0.975)),
        "one_sided_upper_95": float(np.quantile(finite, 0.95)),
    }


def mechanism_class(row: pd.Series) -> str:
    """H2 classes for year-recorded rows: reference support and routed family."""
    if not bool(row["routed"]):
        return "referred"
    reference = "reference_supported" if bool(row["reference_supported"]) else "reference_unsupported"
    family = "routed_reference" if row["selected_model"] == REFERENCE_MODEL else "routed_other"
    return f"{reference}|{family}"
