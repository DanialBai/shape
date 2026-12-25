"""Part A of the supplementary national analyses: the frozen forecasts, no new fit (registration of 2026-12-23, §4).

Every quantity is computed after the later ratings had been read and carries no registered verdict. The module
reads the frozen forecasts, the stored outcome cache, stored fit receipts and one authority-level table written
on CREATE from the development frames. It fits nothing and decrypts nothing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from property_energy.national_validation.evaluation import CARRY, DRAWS, read_json
from property_energy.national_validation.supplement_engine import (
    KEYS, PRIMARY_THRESHOLD, TENTHS, THRESHOLDS, between_authority_sd, combine, contrast, evaluate, interval,
    multiplicities, ratio,
)

FAMILIES = ("catboost", "ridge")
ALPHAS = tuple(round(0.1 * step, 1) for step in range(1, 10))
POOL_CLASSES = ((1_000, "1,000-1,499"), (1_500, "1,500-1,999"), (2_000, "2,000-2,999"), (3_000, "3,000-3,999"),
                (4_000, "4,000-5,999"), (6_000, "6,000-7,999"), (8_000, "8,000-11,999"), (12_000, "12,000 and above"))
TYPE_SHARES = ((0.0, "below 5%"), (0.05, "5-15%"), (0.15, "15-30%"), (0.30, "30-60%"), (0.60, "60% and above"))
TEST_LOW = ((0, "below 20"), (20, "20-39"), (40, "40-59"), (60, "60-99"), (100, "100-199"), (200, "200 and above"))
SIZE_CLASSES = ("1,000-3,999", "4,000-7,999", "8,000 and above")
REGIONS = {"E12000001": "North East", "E12000002": "North West", "E12000003": "Yorkshire and The Humber",
           "E12000004": "East Midlands", "E12000005": "West Midlands", "E12000006": "East of England",
           "E12000007": "London", "E12000008": "South East", "E12000009": "South West", "W99999999": "Wales"}
CURVE_TENTHS = tuple(range(50, 201))
K10, T55 = TENTHS.index(100), THRESHOLDS.index(PRIMARY_THRESHOLD)


def blend(family: str, alpha: float) -> str:
    return f"{family}_blend_{alpha:.1f}"


def classify(values: pd.Series, classes: Sequence[tuple[float, str]]) -> pd.Series:
    """Label of the last class whose lower bound does not exceed the value."""
    bounds = np.array([bound for bound, _ in classes], dtype=float)
    labels = np.array([label for _, label in classes], dtype=object)
    position = np.searchsorted(bounds, values.to_numpy(dtype=float), side="right") - 1
    if (position < 0).any():
        raise ValueError("A value lies below the first class")
    return pd.Series(labels[position], index=values.index)


def quintile_classes(counts: pd.Series) -> tuple[pd.Series, list[dict]]:
    """Five classes of authorities at the quintiles of a count; ties stay in one class."""
    edges = np.unique(np.quantile(counts.to_numpy(dtype=float), [0.2, 0.4, 0.6, 0.8]))
    position = np.searchsorted(edges, counts.to_numpy(dtype=float), side="right")
    labels, record = {}, []
    for number in sorted(set(position)):
        inside = counts[position == number]
        labels[number] = f"{int(inside.min()):,}-{int(inside.max()):,}"
        record.append({"class": labels[number], "authorities": len(inside), "minimum": int(inside.min()),
                       "maximum": int(inside.max())})
    return pd.Series([labels[number] for number in position], index=counts.index), record


def prepare(rows: pd.DataFrame, catalogue: pd.DataFrame, preparation: Mapping[str, Mapping]) -> pd.DataFrame:
    """Add the mixed forecasts and the class of each home's housing type in its authority's development pool."""
    rows = rows.copy()
    for family in FAMILIES:
        for alpha in ALPHAS:
            rows[blend(family, alpha)] = alpha * rows[f"{family}_global"] + (1 - alpha) * rows[f"{family}_shared"]
    share = {}
    for authority, summary in preparation.items():
        total = summary["pool"]["dwellings"]
        for kind, count in summary["pool_by_type"].items():
            share[(authority, kind)] = count["dwellings"] / total if total else 0.0
    values = pd.Series([share.get(key, 0.0) for key in zip(rows["authority"], rows["form"])], index=rows.index)
    rows["type_share"] = values
    labels = classify(values, TYPE_SHARES)
    for _, label in TYPE_SHARES:
        rows[f"mask::{label}"] = labels.eq(label).to_numpy()
    if not set(rows["authority"]) <= set(catalogue["authority"]):
        raise ValueError("A test home lies outside the catalogue")
    return rows


def arms() -> list[str]:
    names = [CARRY]
    for family in FAMILIES:
        names += [f"{family}_global", f"{family}_partial", f"{family}_shared", *(blend(family, alpha) for alpha in ALPHAS)]
    return names


# ---------------------------------------------------------------------------
# A1: differences by authority
# ---------------------------------------------------------------------------


def authority_table(results: Mapping[str, dict], catalogue: pd.DataFrame, primary: Sequence[str]) -> pd.DataFrame:
    table = catalogue.set_index("authority")
    lines = []
    for authority, result in sorted(results.items()):
        line = {"authority": authority, "label": table.at[authority, "label"], "region": REGIONS[table.at[authority, "region"]],
                "reported_separately": authority not in set(primary), "pool_homes": int(table.at[authority, "pool_dwellings"]),
                "development_low": int(table.at[authority, "development_low"]), "test_homes": result["n"],
                "later_low": int(result["low"][T55]), "places": int(result["places"][K10])}
        index = result["arms"].index
        line["mae_earlier"] = result["abs_error"][index(CARRY)] / result["n"]
        line["listed_low_earlier"] = int(result["found"][index(CARRY), K10, T55])
        for family in FAMILIES:
            local, shared = index(f"{family}_global"), index(f"{family}_shared")
            draws = (result["error_draws"][:, shared] - result["error_draws"][:, local]) / result["weight"]
            hits = result["found_draws"][:, shared, K10, T55] - result["found_draws"][:, local, K10, T55]
            line.update({f"{family}_mae_local": result["abs_error"][local] / result["n"],
                         f"{family}_mae_shared": result["abs_error"][shared] / result["n"],
                         f"{family}_mae_difference": (result["abs_error"][shared] - result["abs_error"][local]) / result["n"],
                         f"{family}_mae_lo": interval(draws)[0], f"{family}_mae_hi": interval(draws)[1],
                         f"{family}_mae_variance": float(np.var(draws, ddof=1)),
                         f"{family}_listed_low_local": int(result["found"][local, K10, T55]),
                         f"{family}_listed_low_shared": int(result["found"][shared, K10, T55]),
                         f"{family}_listed_low_lo": interval(hits)[0], f"{family}_listed_low_hi": interval(hits)[1]})
        lines.append(line)
    return pd.DataFrame(lines)


def authority_summary(table: pd.DataFrame) -> pd.DataFrame:
    lines = []
    for label, part in (("307 authorities", table.loc[~table["reported_separately"]]),
                        ("eight reported separately", table.loc[table["reported_separately"]])):
        for family in FAMILIES:
            d, low, high = (part[f"{family}_mae_{name}"] for name in ("difference", "lo", "hi"))
            spread = between_authority_sd(d.to_numpy(), part[f"{family}_mae_variance"].to_numpy())
            gain = part[f"{family}_listed_low_shared"] - part[f"{family}_listed_low_local"]
            lines.append({"set": label, "family": family, "authorities": len(part), "shared_mae_lower": int((d < 0).sum()),
                          "interval_below_zero": int((high < 0).sum()), "local_mae_lower": int((d > 0).sum()),
                          "interval_above_zero": int((low > 0).sum()), "median_difference": float(d.median()),
                          "mean_difference_random_effects": spread["mean"], "between_authority_sd": spread["tau"],
                          "share_true_local_advantage_percent": spread["share_above_zero_percent"],
                          "shared_list_covers_more": int((gain > 0).sum()), "lists_equal": int((gain == 0).sum()),
                          "local_list_covers_more": int((gain < 0).sum())})
    return pd.DataFrame(lines)


def class_lines(results: Mapping[str, dict], groups: Mapping[str, Sequence[str]], kind: str) -> list[dict]:
    """Shared against local, and both against the earlier rating, pooled over each class of authorities."""
    lines = []
    for label, members in groups.items():
        if not len(members):
            continue
        pooled = combine(results, members)
        earlier = contrast(pooled, "catboost_global", CARRY, k=K10, t=T55)
        for family in FAMILIES:
            line = contrast(pooled, f"{family}_shared", f"{family}_global", k=K10, t=T55)
            lines.append({"classification": kind, "class": label, "family": family, "authorities": line["authorities"],
                          "homes": line["homes"], "later_low": line["low_total"], "places": line["places"],
                          "mae_earlier": earlier["mae_second"], "mae_local": line["mae_second"], "mae_shared": line["mae_first"],
                          "mae_difference": line["mae_difference"], "mae_lo": line["mae_lo"], "mae_hi": line["mae_hi"],
                          "coverage_earlier": earlier["coverage_second"], "coverage_local": line["coverage_second"],
                          "coverage_shared": line["coverage_first"], "coverage_difference": line["coverage_difference"],
                          "coverage_lo": line["coverage_lo"], "coverage_hi": line["coverage_hi"],
                          "listed_low_difference": line["found_difference"], "listed_low_lo": line["found_lo"],
                          "listed_low_hi": line["found_hi"]})
    return lines


def groups_by(table: pd.DataFrame, column: str, order: Sequence[str] | None = None) -> dict[str, list[str]]:
    found = {label: sorted(part["authority"]) for label, part in table.groupby(column, sort=True)}
    return found if order is None else {label: found[label] for label in order if label in found}


# ---------------------------------------------------------------------------
# A2: where the homes sought are rare
# ---------------------------------------------------------------------------


def type_share_table(results: Mapping[str, dict], members: Sequence[str]) -> pd.DataFrame:
    lines = []
    names = results[members[0]]["arms"]
    for _, label in TYPE_SHARES:
        parts = [results[authority]["masks"][f"mask::{label}"] for authority in members]
        homes = sum(part["n"] for part in parts)
        if not homes:
            continue
        error = sum(part["abs_error"] for part in parts)
        weight = sum(part["weight"] for part in parts)
        draws = sum(part["error_draws"] for part in parts)
        for family in FAMILIES:
            local, shared = names.index(f"{family}_global"), names.index(f"{family}_shared")
            low, high = interval(ratio(draws[:, shared] - draws[:, local], weight))
            lines.append({"share_of_pool_with_the_type": label, "family": family, "homes": int(homes),
                          "mae_earlier": error[names.index(CARRY)] / homes, "mae_local": error[local] / homes,
                          "mae_shared": error[shared] / homes, "mae_difference": (error[shared] - error[local]) / homes,
                          "mae_lo": low, "mae_hi": high})
    return pd.DataFrame(lines)


def rarity_table(results: Mapping[str, dict], members: Sequence[str]) -> pd.DataFrame:
    """Shared against local lists for the rarer and the commoner target, as a percentage of the local list's homes."""
    pooled = combine(results, members)
    lines = []
    for family in FAMILIES:
        local, shared = pooled["arms"].index(f"{family}_global"), pooled["arms"].index(f"{family}_shared")
        for k, tenth in enumerate(TENTHS):
            for t, threshold in enumerate(THRESHOLDS):
                found = pooled["found"][[shared, local], k, t]
                draws = pooled["found_draws"][:, shared, k, t], pooled["found_draws"][:, local, k, t]
                low, high = interval(100 * ratio(draws[0] - draws[1], draws[1]))
                lines.append({"family": family, "capacity_percent": tenth / 10, "sap_below": threshold,
                              "later_below_threshold": int(pooled["low"][t]),
                              "share_of_test_homes_percent": 100 * pooled["low"][t] / pooled["n"],
                              "listed_shared": int(found[0]), "listed_local": int(found[1]),
                              "relative_difference_percent": 100 * (found[0] - found[1]) / found[1],
                              "relative_lo": low, "relative_hi": high})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------------------
# A3: cost
# ---------------------------------------------------------------------------


def algorithm_table(results: Mapping[str, dict], members: Sequence[str]) -> pd.DataFrame:
    pooled = combine(results, members)
    lines = []
    for first, second in (("ridge_shared", "catboost_global"), ("ridge_shared", CARRY), ("catboost_shared", "ridge_shared"),
                          ("ridge_shared", "ridge_global"), ("catboost_shared", "catboost_global")):
        for k, tenth in enumerate(TENTHS):
            lines.append({"capacity_percent": tenth / 10, "sap_below": PRIMARY_THRESHOLD,
                          **contrast(pooled, first, second, k=k, t=T55)})
    return pd.DataFrame(lines)


def fit_time_table(selection: Mapping) -> pd.DataFrame:
    """Recorded fitting time at 16 cores: the final stock-wide local fits of each family and its shared fit."""
    local: dict[str, list[float]] = {}
    for job in selection["jobs"]:
        if str(job["stage"]) == "final":
            local.setdefault(job["family"], []).extend(
                fit["seconds"] for fit in job["fits"] if fit["segment"] == "Global" and not fit["derived"])
    lines = []
    for family, seconds in sorted(local.items()):
        shared = selection["shared"][family]
        lines.append({"family": family, "local_fits": len(seconds), "local_seconds_total": float(sum(seconds)),
                      "local_seconds_median": float(np.median(seconds)), "local_seconds_maximum": float(max(seconds)),
                      "shared_seconds": float(shared["seconds"]), "shared_fit_rows": int(shared["fit_rows"]),
                      "shared_validation_mae": float(shared["validation_mae"]),
                      "shared_over_local_total": float(shared["seconds"] / sum(seconds))})
    return pd.DataFrame(lines)


def curve_authority(authority: str, part: pd.DataFrame, names: Sequence[str], *, tenths: Sequence[int] = CURVE_TENTHS,
                    threshold: int = PRIMARY_THRESHOLD, draws: int = DRAWS) -> dict:
    """Listed homes below the threshold at many capacities, by the registered rule and resamples."""
    ids = part.index.to_numpy()
    y = part["later_sap"].to_numpy(dtype=float)
    n = len(y)
    low = (y < threshold).astype(np.int64)
    quotas = np.asarray(tenths, dtype=np.int64)
    _, group_number = np.unique(part["group"].to_numpy(), return_inverse=True)
    resampled = multiplicities(authority, group_number, draws).astype(np.int64)
    weight = resampled.sum(axis=1)
    places, quota_draws = n * quotas // 1000, weight[:, None] * quotas[None, :] // 1000
    found = np.zeros((len(names), len(quotas)), dtype=np.int64)
    found_draws = np.zeros((draws, len(names), len(quotas)), dtype=np.int64)
    for j, name in enumerate(names):
        rank = np.lexsort((ids, part[name].to_numpy(dtype=float)))
        ranked_low = low[rank]
        found[j] = np.concatenate([[0], np.cumsum(ranked_low)])[places]
        counts = resampled[:, rank]
        taken = np.concatenate([np.zeros((draws, 1), dtype=np.int64), np.cumsum(counts, axis=1)], axis=1)
        listed = np.concatenate([np.zeros((draws, 1), dtype=np.int64), np.cumsum(counts * ranked_low, axis=1)], axis=1)
        padded = np.append(ranked_low, 0)
        for draw in range(draws):
            full = np.searchsorted(taken[draw, 1:], quota_draws[draw], side="right")
            found_draws[draw, j] = listed[draw, full] + (quota_draws[draw] - taken[draw, full]) * padded[full]
    return {"n": n, "low": int(low.sum()), "low_draws": resampled @ low, "places": places, "quota_draws": quota_draws,
            "found": found, "found_draws": found_draws}


def capacity_curves(rows: pd.DataFrame, members: Sequence[str], names: Sequence[str], *, draws: int = DRAWS) -> dict:
    total: dict = {}
    for authority, part in rows.loc[rows["authority"].isin(set(members))].groupby("authority", sort=True):
        result = curve_authority(authority, part.set_index("row_id").sort_index(), names, draws=draws)
        for key, value in result.items():
            total[key] = value if key not in total else total[key] + value
    total["names"] = list(names)
    return total


def smallest_capacity(coverage: np.ndarray, target: float) -> int | None:
    """Position of the smallest capacity whose coverage reaches the target; None when no capacity of the grid does."""
    reached = np.flatnonzero(coverage >= target - 1e-12)
    return int(reached[0]) if len(reached) else None


def equal_coverage(curves: Mapping, reference: str, others: Sequence[str]) -> pd.DataFrame:
    """Capacity and places at which other lists reach the reference list's coverage at 10%, and the reverse."""
    names, tenths = curves["names"], np.asarray(CURVE_TENTHS)
    ten = int(np.flatnonzero(tenths == 100)[0])
    coverage = 100 * curves["found"] / curves["low"]
    coverage_draws = 100 * curves["found_draws"] / curves["low_draws"][:, None, None]
    lines = []

    def line(seeker: str, target_arm: str) -> dict:
        s, g = names.index(seeker), names.index(target_arm)
        position = smallest_capacity(coverage[s], coverage[g, ten])
        capacities, places = [], []
        for draw in range(coverage_draws.shape[0]):
            found = smallest_capacity(coverage_draws[draw, s], coverage_draws[draw, g, ten])
            capacities.append(np.nan if found is None else tenths[found] / 10)
            places.append(np.nan if found is None else 100 * (curves["quota_draws"][draw, found] / curves["quota_draws"][draw, ten] - 1))
        beyond = int(np.isnan(capacities).sum())
        result = {"list": seeker, "reaches_the_coverage_of": target_arm, "target_coverage_at_10": float(coverage[g, ten]),
                  "places_at_10": int(curves["places"][ten]), "draws_beyond_the_grid": beyond}
        if position is None:
            return {**result, "capacity_percent": np.nan}
        return {**result, "capacity_percent": tenths[position] / 10, "capacity_lo": interval(np.array(capacities))[0],
                "capacity_hi": interval(np.array(capacities))[1], "places": int(curves["places"][position]),
                "places_difference_percent": 100 * (curves["places"][position] / curves["places"][ten] - 1),
                "places_lo": interval(np.array(places))[0], "places_hi": interval(np.array(places))[1]}

    for other in others:
        lines.append(line(other, reference))
        lines.append(line(reference, other))
    return pd.DataFrame(lines)


def curve_table(curves: Mapping) -> pd.DataFrame:
    table = pd.DataFrame({"capacity_percent": np.asarray(CURVE_TENTHS) / 10, "places": curves["places"]})
    for j, name in enumerate(curves["names"]):
        table[f"listed_low_{name}"] = curves["found"][j]
        table[f"coverage_{name}"] = 100 * curves["found"][j] / curves["low"]
    return table


# ---------------------------------------------------------------------------
# A4: what a local model adds to the shared one
# ---------------------------------------------------------------------------


def blend_table(results: Mapping[str, dict], groups: Mapping[str, Sequence[str]]) -> pd.DataFrame:
    lines = []
    for label, members in groups.items():
        pooled = combine(results, members)
        for family in FAMILIES:
            shared = f"{family}_shared"
            columns = [(0.0, shared), *((alpha, blend(family, alpha)) for alpha in ALPHAS), (1.0, f"{family}_global")]
            errors = [pooled["abs_error"][pooled["arms"].index(name)] / pooled["n"] for _, name in columns]
            for (alpha, name), error in zip(columns, errors):
                line = contrast(pooled, name, shared, k=K10, t=T55)
                lines.append({"set": label, "family": family, "weight_on_local": alpha, "authorities": line["authorities"],
                              "homes": line["homes"], "mae": error, "lowest_mae_of_the_set": bool(error == min(errors)),
                              "mae_minus_shared": line["mae_difference"], "mae_lo": line["mae_lo"], "mae_hi": line["mae_hi"],
                              "coverage": line["coverage_first"], "listed_low_minus_shared": line["found_difference"],
                              "listed_low_lo": line["found_lo"], "listed_low_hi": line["found_hi"]})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------------------
# The whole of Part A
# ---------------------------------------------------------------------------


def run(rows: pd.DataFrame, catalogue: pd.DataFrame, preparation: Mapping, selection: Mapping, classes: pd.DataFrame,
        sets: Mapping[str, Sequence[str]], *, draws: int = DRAWS) -> dict[str, pd.DataFrame]:
    """Every table of Part A. ``catalogue`` is the authority table of the supplement, with its development counts."""
    rows = prepare(rows, catalogue, preparation)
    local = sorted(catalogue.loc[catalogue["local_model"], "authority"])
    primary = [authority for authority in sets["N1"]]
    eight = sorted(set(local) - set(primary))
    masks = {f"mask::{label}": f"mask::{label}" for _, label in TYPE_SHARES}
    results = evaluate(rows, arms(), local, tenths=TENTHS, thresholds=THRESHOLDS, draws=draws, masks=masks)
    table = authority_table(results, catalogue, primary)
    main = table.loc[~table["reported_separately"]].copy()
    main["pool_class"] = classify(main["pool_homes"], POOL_CLASSES)
    main["test_low_class"] = classify(main["later_low"], TEST_LOW)
    main["development_low_class"], quintiles = quintile_classes(main["development_low"])
    main = main.merge(classes[["authority", "flag", "category"]], on="authority", how="left", validate="one_to_one")
    if main[["flag", "category"]].isna().any().any():
        raise ValueError("An authority has no rural urban class")
    lines = class_lines(results, {"All": primary}, "all")
    lines += class_lines(results, groups_by(main, "pool_class", [label for _, label in POOL_CLASSES]), "development pool")
    lines += class_lines(results, groups_by(main, "region"), "region")
    lines += class_lines(results, groups_by(main, "flag"), "rural urban flag")
    lines += class_lines(results, groups_by(main, "category"), "rural urban category")
    lines += class_lines(results, {"Eight authorities reported separately": eight}, "reported separately")
    examples = class_lines(results, groups_by(main, "development_low_class", [q["class"] for q in quintiles]),
                           "development-pool homes rated below 55")
    examples += class_lines(results, groups_by(main, "test_low_class", [label for _, label in TEST_LOW]),
                            "later E-G test homes")
    curves = capacity_curves(rows, primary, [CARRY, "catboost_global", "catboost_shared", "ridge_shared"], draws=draws)
    size = catalogue.set_index("authority")["size_class"]
    blend_groups = {label: [a for a in primary if size[a] == label] for label in SIZE_CLASSES}
    blend_groups = {"All 307": primary, **blend_groups, "Eight authorities reported separately": eight}
    equal = pd.concat([equal_coverage(curves, "catboost_shared", ["catboost_global", CARRY]),
                       equal_coverage(curves, "ridge_shared", ["catboost_global", CARRY])], ignore_index=True)
    return {"a1_authorities": table, "a1_summary": authority_summary(table), "a1_classes": pd.DataFrame(lines),
            "a2_housing_type_share": type_share_table(results, primary), "a2_target_examples": pd.DataFrame(examples),
            "a2_target_example_classes": pd.DataFrame(quintiles), "a2_target_rarity": rarity_table(results, primary),
            "a3_algorithm_and_data": algorithm_table(results, primary), "a3_fit_time": fit_time_table(selection),
            "a3_capacity_curve": curve_table(curves), "a3_equal_coverage": equal,
            "a4_mixed_forecasts": blend_table(results, blend_groups), "_results": results}


def load_inputs(national: Path, tables: Path, classes: Path) -> dict:
    """Stored inputs of Part A; the tables folder is the copy of the supplement's tables with its manifest."""
    from property_energy.external_validation.prepare import digest

    manifest = read_json(tables / "manifest.json")
    for name, checksum in manifest["files"].items():
        if digest(tables / name) != checksum:
            raise ValueError(f"{name} differs from the tables manifest")
    catalogue = pd.read_csv(tables / "authorities.csv", keep_default_na=False)
    catalogue["local_model"] = catalogue["local_model"].astype(str).eq("True")
    frozen = read_json(national / "freeze.json")
    return {"catalogue": catalogue, "preparation": read_json(national / "preparation_summary.json"),
            "selection": read_json(national / "exports" / "model_selection.json"), "classes": pd.read_csv(classes),
            "sets": frozen["analysis_sets"], "tables_manifest": manifest}


__all__ = ["KEYS", "run", "load_inputs", "arms", "prepare"]
