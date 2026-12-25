"""Part B of the supplementary national analyses (registration of 2026-12-23, §6).

A pooled model fitted without the authority's own records, one other authority's model, pools of increasing size
and regional models, each against the registered local and shared models. Every result is a subsequent
analysis, computed after the later ratings had been read. S1 to S3 carry criteria fixed before the models were
fitted. The module reads forecasts and the stored outcomes; it fits nothing and decrypts nothing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from property_energy.national_validation.evaluation import CARRY, DRAWS
from property_energy.national_validation.supplement_engine import (
    KEYS, PRIMARY_THRESHOLD, TENTHS, THRESHOLDS, combine, contrast, evaluate, interval, ratio,
)
from property_energy.national_validation.supplement_part_a import (
    POOL_CLASSES, REGIONS, classify, groups_by, quintile_classes,
)

FAMILIES = ("catboost", "ridge")
RULES = (("nearest_stock", "donor_nearest"), ("largest_in_region", "donor_region"), ("largest_overall", "donor_largest"))
MARGIN = 0.01
K10, T55 = TENTHS.index(100), THRESHOLDS.index(PRIMARY_THRESHOLD)
CONTRASTS = (
    ("S1", "pooled_without", "global"),
    ("S2", "shared", "pooled_without"),
    ("S3", "donor_nearest", "global"),
    ("largest in the region against own", "donor_region", "global"),
    ("largest overall against own", "donor_largest", "global"),
    ("nearest stock against shared", "donor_nearest", "shared"),
    ("largest in the region against shared", "donor_region", "shared"),
    ("largest overall against shared", "donor_largest", "shared"),
    ("pooled without own records against earlier rating", "pooled_without", CARRY),
    ("nearest stock against earlier rating", "donor_nearest", CARRY),
    ("regional against shared", "regional", "shared"),
    ("regional against own", "regional", "global"),
    ("regional against pooled without own records", "regional", "pooled_without"),
    ("shared against own, registered arms", "shared", "global"),
)


def arm(family: str, name: str) -> str:
    return CARRY if name == CARRY else f"{family}_{name}"


def pool_arm(family: str, size: int, replicate: int) -> str:
    return f"{family}_pool_{size}_{replicate}"


# ---------------------------------------------------------------------------
# Forecasts of the new arms
# ---------------------------------------------------------------------------


def attach(rows: pd.DataFrame, forecasts: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Join the exported forecasts to the eligible test homes; return them with each home's place in the export."""
    forecasts = forecasts.reset_index(drop=True)
    if forecasts.duplicated(KEYS).any():
        raise ValueError("A test candidate occurs twice in the export")
    place = pd.Series(np.arange(len(forecasts)), index=pd.MultiIndex.from_frame(forecasts[KEYS]))
    merged = rows.merge(forecasts, on=KEYS, validate="one_to_one")
    if len(merged) != len(rows):
        raise ValueError("The export does not hold every eligible test home")
    return merged, place.reindex(pd.MultiIndex.from_frame(merged[KEYS])).to_numpy(dtype=np.int64)


def donor_arms(rows: pd.DataFrame, places: np.ndarray, matrices: Mapping[str, np.ndarray], donors: Sequence[str],
               rules: pd.DataFrame) -> pd.DataFrame:
    """Forecasts of the donor that each rule assigns to a home's authority."""
    lookup = {code: number for number, code in enumerate(donors)}
    table = rules.set_index("authority")
    columns = {}
    for column, name in RULES:
        donor = rows["authority"].map(table[column])
        if donor.isna().any() or donor.eq(rows["authority"]).any() or not set(donor) <= set(lookup):
            raise ValueError(f"The rule {column} names an authority that is no donor of the target")
        position = donor.map(lookup).to_numpy(dtype=np.int64)
        for family in FAMILIES:
            columns[arm(family, name)] = np.asarray(matrices[family][position, places], dtype=np.float64)
    return pd.concat([rows, pd.DataFrame(columns, index=rows.index)], axis=1)


def main_arms(local: bool) -> list[str]:
    names = [CARRY]
    for family in FAMILIES:
        names += [arm(family, name) for name in (("global",) if local else ())]
        names += [arm(family, name) for name in ("shared", "pooled_without", "regional", *(rule for _, rule in RULES))]
    return names


def pool_arms(pools: pd.DataFrame) -> list[str]:
    names = []
    for family in FAMILIES:
        names += [arm(family, "global"), arm(family, "shared"), arm(family, "regional")]
        names += [pool_arm(family, int(size), int(replicate)) for size, replicate in zip(pools["size"], pools["replicate"])]
    return names


# ---------------------------------------------------------------------------
# S1 to S3 and the other contrasts
# ---------------------------------------------------------------------------


def contrast_table(results: Mapping[str, dict], sets: Mapping[str, Sequence[str]]) -> pd.DataFrame:
    lines = []
    for label, members in sets.items():
        pooled = combine(results, members)
        for family in FAMILIES:
            for name, first, second in CONTRASTS:
                if arm(family, first) not in pooled["arms"] or arm(family, second) not in pooled["arms"]:
                    continue
                for k, tenth in enumerate(TENTHS):
                    for t, threshold in enumerate(THRESHOLDS):
                        line = contrast(pooled, arm(family, first), arm(family, second), k=k, t=t)
                        lines.append({"set": label, "family": family, "contrast": name, "capacity_percent": tenth / 10,
                                      "sap_below": threshold, **line})
    return pd.DataFrame(lines)


def verdicts(table: pd.DataFrame, primary: str) -> dict:
    """The three statements of registration §6: CatBoost, the 307 authorities, 10% capacity, later SAP below 55."""
    part = table.loc[table["set"].eq(primary) & table["family"].eq("catboost") & table["capacity_percent"].eq(10.0)
                     & table["sap_below"].eq(PRIMARY_THRESHOLD)].set_index("contrast")
    result = {}
    for name in ("S1", "S2", "S3"):
        line = part.loc[name]
        margin = MARGIN * float(line["places"])
        supported = {"S1": line["found_lo"] > 0,
                     "S2": line["found_lo"] >= -margin and line["found_hi"] <= margin,
                     "S3": line["found_hi"] < 0}[name]
        result[name] = {"supported": bool(supported), "first": line["first"], "second": line["second"],
                        "authorities": int(line["authorities"]), "places": int(line["places"]),
                        "found_first": int(line["found_first"]), "found_second": int(line["found_second"]),
                        "found_difference": int(line["found_difference"]), "found_lo": float(line["found_lo"]),
                        "found_hi": float(line["found_hi"]), "coverage_first": float(line["coverage_first"]),
                        "coverage_second": float(line["coverage_second"]), "mae_first": float(line["mae_first"]),
                        "mae_second": float(line["mae_second"]), "mae_difference": float(line["mae_difference"]),
                        "mae_lo": float(line["mae_lo"]), "mae_hi": float(line["mae_hi"]),
                        **({"margin": margin} if name == "S2" else {})}
    return result


# ---------------------------------------------------------------------------
# Every donor for every target
# ---------------------------------------------------------------------------


def total_variation(profile: pd.DataFrame) -> pd.DataFrame:
    shares = profile.div(profile.sum(axis=1), axis=0).to_numpy(dtype=float)
    distance = np.zeros((len(profile), len(profile)))
    for position, row in enumerate(shares):
        distance[position] = 0.5 * np.abs(shares - row).sum(axis=1)
    return pd.DataFrame(distance, index=profile.index, columns=profile.index)


def donor_statistics(rows: pd.DataFrame, places: np.ndarray, matrix: np.ndarray, donors: Sequence[str],
                     catalogue: pd.DataFrame, distance: pd.DataFrame, rules: pd.DataFrame, family: str,
                     *, tenth: int = 100, threshold: int = PRIMARY_THRESHOLD) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MAE and listed low-rated homes of every donor's model in every target authority (point values)."""
    table, assigned = catalogue.set_index("authority"), rules.set_index("authority")
    donors = list(donors)
    donor_pool = table.loc[donors, "pool_rows"].to_numpy(dtype=float)
    donor_region = table.loc[donors, "region"].to_numpy()
    frame = rows.assign(_place=places)
    pairs, targets = [], []
    for authority, part in frame.groupby("authority", sort=True):
        part = part.sort_values("row_id")
        ids, y = part["row_id"].to_numpy(), part["later_sap"].to_numpy(dtype=float)
        low = y < threshold
        quota = len(part) * tenth // 1000
        block = np.asarray(matrix[:, part["_place"].to_numpy()], dtype=np.float64)
        mae = np.abs(block - y).mean(axis=1)
        order = np.lexsort((np.broadcast_to(ids, block.shape), block), axis=1)
        hits = low[order[:, :quota]].sum(axis=1)
        other = np.array([code != authority for code in donors])
        local = bool(table.at[authority, "local_model"])
        own_mae = float((part[arm(family, "global")] - y).abs().mean()) if local else np.nan
        shared = part[arm(family, "shared")].to_numpy(dtype=float)
        line = {"authority": authority, "family": family, "test_homes": len(part), "later_low": int(low.sum()),
                "places": int(quota), "mae_local": own_mae, "mae_shared": float(np.abs(shared - y).mean()),
                "donors": int(other.sum()), "mae_donors_mean": float(mae[other].mean()),
                "mae_donors_q25": float(np.quantile(mae[other], 0.25)), "mae_donors_median": float(np.median(mae[other])),
                "mae_donors_q75": float(np.quantile(mae[other], 0.75)), "listed_low_donors_mean": float(hits[other].mean())}
        if local:
            own_order = np.lexsort((ids, part[arm(family, "global")].to_numpy(dtype=float)))
            line["listed_low_local"] = int(low[own_order[:quota]].sum())
        best = int(np.flatnonzero(other)[np.argmin(mae[other])])
        line.update({"best_donor": donors[best], "mae_best_donor": float(mae[best]), "listed_low_best_donor": int(hits[best]),
                     "donors_with_lower_mae_than_local": int((mae[other] < own_mae).sum()) if local else np.nan})
        for column, name in RULES:
            chosen = donors.index(assigned.at[authority, column])
            line.update({f"{name}": donors[chosen], f"mae_{name}": float(mae[chosen]), f"listed_low_{name}": int(hits[chosen])})
        targets.append(line)
        pairs.append(pd.DataFrame({
            "authority": authority, "donor": np.array(donors)[other], "family": family, "mae": mae[other],
            "listed_low": hits[other], "transfer_loss": mae[other] - own_mae,
            "stock_distance": distance.loc[authority, np.array(donors)[other]].to_numpy(),
            "log2_pool_ratio": np.log2(donor_pool[other] / float(table.at[authority, "pool_rows"])),
            "same_region": donor_region[other] == table.at[authority, "region"]}))
    return pd.concat(pairs, ignore_index=True), pd.DataFrame(targets)


def spearman(a: pd.Series, b: pd.Series) -> float:
    return float(np.corrcoef(a.rank().to_numpy(), b.rank().to_numpy())[0, 1])


def transfer_relation(pairs: pd.DataFrame, targets: pd.DataFrame, members: Sequence[str]) -> pd.DataFrame:
    """How the loss of a borrowed model varies with stock distance, relative pool size and region (descriptive)."""
    lines = []
    for family in FAMILIES:
        part = pairs.loc[pairs["family"].eq(family) & pairs["authority"].isin(set(members))].dropna(subset=["transfer_loss"])
        if part.empty:
            continue
        weight =part["authority"].map(targets.loc[targets["family"].eq(family)].set_index("authority")["test_homes"]).to_numpy(dtype=float)
        x = np.column_stack([np.ones(len(part)), part["stock_distance"], part["log2_pool_ratio"], part["same_region"].astype(float)])
        scaled = x * np.sqrt(weight)[:, None]
        beta, *_ = np.linalg.lstsq(scaled, part["transfer_loss"].to_numpy() * np.sqrt(weight), rcond=None)
        inside, outside = part.loc[part["same_region"]], part.loc[~part["same_region"]]
        lines.append({"family": family, "pairs": len(part), "targets": int(part["authority"].nunique()),
                      "mean_transfer_loss": float(np.average(part["transfer_loss"], weights=weight)),
                      "share_of_pairs_with_a_gain_percent": 100 * float((part["transfer_loss"] < 0).mean()),
                      "spearman_stock_distance": spearman(part["transfer_loss"], part["stock_distance"]),
                      "spearman_log2_pool_ratio": spearman(part["transfer_loss"], part["log2_pool_ratio"]),
                      "mean_loss_same_region": float(inside["transfer_loss"].mean()),
                      "mean_loss_other_regions": float(outside["transfer_loss"].mean()),
                      "fit_intercept": float(beta[0]), "fit_per_unit_stock_distance": float(beta[1]),
                      "fit_per_doubling_of_donor_pool": float(beta[2]), "fit_same_region": float(beta[3])})
    return pd.DataFrame(lines)


def donor_summary(targets: pd.DataFrame, members: Sequence[str], label: str) -> pd.DataFrame:
    """Homes-weighted MAE and summed listed homes over a set of targets, for every way of choosing a donor."""
    lines = []
    for family in FAMILIES:
        part = targets.loc[targets["family"].eq(family) & targets["authority"].isin(set(members))]
        homes, low = part["test_homes"].sum(), part["later_low"].sum()
        mean = lambda column: float((part[column] * part["test_homes"]).sum() / homes)  # noqa: E731
        choices = [("own model", "mae_local", "listed_low_local"), ("all donors, mean", "mae_donors_mean", "listed_low_donors_mean"),
                   ("best donor in hindsight", "mae_best_donor", "listed_low_best_donor"),
                   *((name.replace("donor_", "donor rule: "), f"mae_{name}", f"listed_low_{name}") for _, name in RULES)]
        for choice, mae_column, hit_column in choices:
            if part[mae_column].isna().any():
                continue
            lines.append({"set": label, "family": family, "donor": choice, "authorities": len(part), "homes": int(homes),
                          "mae": mean(mae_column), "listed_low": float(part[hit_column].sum()),
                          "coverage": 100 * float(part[hit_column].sum()) / low})
        if not part["mae_local"].isna().any():
            lines.append({"set": label, "family": family, "donor": "targets where some donor beats the own model",
                          "authorities": int((part["donors_with_lower_mae_than_local"] > 0).sum()), "homes": int(homes)})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------------------
# Pools of increasing size
# ---------------------------------------------------------------------------


def size_means(pooled: Mapping, family: str, pools: pd.DataFrame, full: int) -> dict:
    """Replicate means of every pool size, with the registered shared model as the full pool."""
    names = pooled["arms"]
    sizes, error, found, error_draws, found_draws, spread = [], [], [], [], [], []
    for size, part in pools.groupby("size", sort=True):
        index = [names.index(pool_arm(family, int(size), int(replicate))) for replicate in part["replicate"]]
        sizes.append(float(size))
        error.append(pooled["abs_error"][index].mean())
        found.append(pooled["found"][index, 0, 0].mean())
        error_draws.append(pooled["error_draws"][:, index].mean(axis=1))
        found_draws.append(pooled["found_draws"][:, index, 0, 0].mean(axis=1))
        spread.append((len(index), pooled["abs_error"][index].min(), pooled["abs_error"][index].max(),
                       pooled["found"][index, 0, 0].min(), pooled["found"][index, 0, 0].max()))
    shared = names.index(arm(family, "shared"))
    sizes.append(float(full))
    error.append(pooled["abs_error"][shared])
    found.append(pooled["found"][shared, 0, 0])
    error_draws.append(pooled["error_draws"][:, shared])
    found_draws.append(pooled["found_draws"][:, shared, 0, 0])
    spread.append((1, pooled["abs_error"][shared], pooled["abs_error"][shared], pooled["found"][shared, 0, 0],
                   pooled["found"][shared, 0, 0]))
    return {"sizes": np.array(sizes), "error": np.array(error), "found": np.array(found),
            "error_draws": np.stack(error_draws, axis=1), "found_draws": np.stack(found_draws, axis=1), "spread": spread}


def quantiles(values, levels: Sequence[float]) -> np.ndarray:
    """Quantiles of values that may be infinite (a break-even above the national pool); such quantiles are infinite."""
    values = np.asarray(values, dtype=float)
    huge = 1e300
    result = np.quantile(np.where(np.isinf(values), huge, values), levels)
    return np.where(result > 1e150, np.inf, result)


def crossing(log_sizes: np.ndarray, values: np.ndarray, target: float) -> tuple[float, str]:
    """Base-2 logarithm of the smallest pool size at which the values are at most the target (lower is better)."""
    reached = np.flatnonzero(values <= target)
    if not len(reached):
        return np.inf, "above the national pool"
    first = int(reached[0])
    if first == 0:
        return float(log_sizes[0]), "at most the smallest pool"
    x0, x1, v0, v1 = log_sizes[first - 1], log_sizes[first], values[first - 1], values[first]
    return float(x0 + (v0 - target) / (v0 - v1) * (x1 - x0)), "interpolated"


def curve_table(pooled: Mapping, pools: pd.DataFrame, full: int, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The pooled model at every size against the local models, and the break-even pool size."""
    lines, breaks = [], []
    for family in FAMILIES:
        means = size_means(pooled, family, pools, full)
        local = pooled["arms"].index(arm(family, "global"))
        n, low, weight = pooled["n"], pooled["low"][0], pooled["weight"]
        local_error, local_found = pooled["abs_error"][local], pooled["found"][local, 0, 0]
        for s, size in enumerate(means["sizes"]):
            error_draws = (means["error_draws"][:, s] - pooled["error_draws"][:, local]) / weight
            found_draws = means["found_draws"][:, s] - pooled["found_draws"][:, local, 0, 0]
            replicates, error_min, error_max, found_min, found_max = means["spread"][s]
            lines.append({"set": label, "family": family, "pool_homes": int(size), "replicates": replicates,
                          "mae": means["error"][s] / n, "mae_lowest_replicate": error_min / n, "mae_highest_replicate": error_max / n,
                          "mae_local": local_error / n, "mae_minus_local": (means["error"][s] - local_error) / n,
                          "mae_lo": interval(error_draws)[0], "mae_hi": interval(error_draws)[1],
                          "coverage": 100 * means["found"][s] / low, "coverage_lowest_replicate": 100 * found_min / low,
                          "coverage_highest_replicate": 100 * found_max / low, "coverage_local": 100 * local_found / low,
                          "listed_low_minus_local": means["found"][s] - local_found,
                          "listed_low_lo": interval(found_draws)[0], "listed_low_hi": interval(found_draws)[1]})
        log_sizes = np.log2(means["sizes"])
        for measure, values, target, draws, target_draws in (
                ("MAE", means["error"], local_error, means["error_draws"], pooled["error_draws"][:, local]),
                ("listed later E-G homes", -means["found"], -local_found, -means["found_draws"], -pooled["found_draws"][:, local, 0, 0])):
            point, status = crossing(log_sizes, values, target)
            each = np.array([crossing(log_sizes, draws[b], target_draws[b])[0] for b in range(draws.shape[0])])
            low_q, high_q = quantiles(each, [0.025, 0.975])
            breaks.append({"set": label, "family": family, "measure": measure, "status": status,
                           "break_even_pool_homes": float(2 ** point) if np.isfinite(point) else np.inf,
                           "break_even_lo": float(2 ** low_q) if np.isfinite(low_q) else np.inf,
                           "break_even_hi": float(2 ** high_q) if np.isfinite(high_q) else np.inf,
                           "draws_above_the_national_pool": int(np.isinf(each).sum()),
                           "local_fitting_homes_total": np.nan})
    return pd.DataFrame(lines), pd.DataFrame(breaks)


def bracket(log_sizes: np.ndarray, value: float) -> tuple[int, int, float]:
    """Neighbouring sizes of a value on the base-2 logarithmic scale, and the weight of the larger one."""
    if not log_sizes[0] <= value <= log_sizes[-1]:
        raise ValueError("The size lies outside the pools")
    upper = int(min(np.searchsorted(log_sizes, value, side="left"), len(log_sizes) - 1))
    upper = max(upper, 1)
    lower = upper - 1
    return lower, upper, float((value - log_sizes[lower]) / (log_sizes[upper] - log_sizes[lower]))


def authority_curves(results: Mapping[str, dict], catalogue: pd.DataFrame, pools: pd.DataFrame, full: int,
                     members: Sequence[str], primary: Sequence[str]) -> pd.DataFrame:
    """Quantity, specialisation, break-even pool and exchange rate of every authority (point values)."""
    table = catalogue.set_index("authority")
    lines = []
    for authority in members:
        result = results[authority]
        single = combine({authority: result}, [authority])
        fitting = float(table.at[authority, "fit_rows"])
        for family in FAMILIES:
            means = size_means(single, family, pools, full)
            log_sizes, values = np.log2(means["sizes"]), means["error"] / result["n"]
            local = result["abs_error"][result["arms"].index(arm(family, "global"))] / result["n"]
            lower, upper, weight = bracket(log_sizes, np.log2(fitting))
            matched = (1 - weight) * values[lower] + weight * values[upper]
            point, status = crossing(log_sizes, values, local)
            lines.append({"authority": authority, "label": table.at[authority, "label"], "family": family,
                          "reported_separately": authority not in set(primary), "region": REGIONS[table.at[authority, "region"]],
                          "fitting_homes": int(fitting), "pool_homes": int(table.at[authority, "pool_rows"]),
                          "development_low": int(table.at[authority, "development_low"]), "test_homes": result["n"],
                          "mae_local": local, "mae_pool_of_equal_size": matched, "mae_shared": values[-1],
                          "specialisation": local - matched, "quantity": matched - values[-1],
                          "local_minus_shared": local - values[-1], "break_even_status": status,
                          "break_even_pool_homes": float(2 ** point) if np.isfinite(point) else np.inf,
                          "exchange_rate": float(2 ** point / fitting) if np.isfinite(point) else np.inf,
                          **{f"mae_pool_{int(size)}": value for size, value in zip(means["sizes"][:-1], values[:-1])}})
    return pd.DataFrame(lines)


def exchange_summary(curves: pd.DataFrame, sizes: Sequence[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quartiles over authorities, and the share of authorities for which a pool of each size has the lower MAE."""
    lines, shares = [], []
    main = curves.loc[~curves["reported_separately"]]
    for family in FAMILIES:
        part = main.loc[main["family"].eq(family)]
        for column in ("specialisation", "quantity", "local_minus_shared", "break_even_pool_homes", "exchange_rate"):
            q25, q50, q75 = quantiles(part[column], [0.25, 0.5, 0.75])
            lines.append({"family": family, "quantity": column, "authorities": len(part), "q25": float(q25),
                          "median": float(q50), "q75": float(q75), "mean": float(part[column].replace(np.inf, np.nan).mean()),
                          "share_positive_percent": 100 * float((part[column] > 0).mean())})
        lines.append({"family": family, "quantity": "break-even status", "authorities": len(part),
                      **{f"count: {status}": int(count) for status, count in part["break_even_status"].value_counts().items()}})
        for size in sizes:
            column = f"mae_pool_{int(size)}"
            shares.append({"family": family, "pool_homes": int(size), "authorities": len(part),
                           "pool_mae_lower_than_local_percent": 100 * float((part[column] < part["mae_local"]).mean())})
        shares.append({"family": family, "pool_homes": "national pool (registered shared model)", "authorities": len(part),
                       "pool_mae_lower_than_local_percent": 100 * float((part["mae_shared"] < part["mae_local"]).mean())})
    return pd.DataFrame(lines), pd.DataFrame(shares)


def interpolated_draws(results: Mapping[str, dict], members: Sequence[str], family: str, pools: pd.DataFrame, full: int,
                       sizes_of: Mapping[str, float]) -> dict:
    """Sums over authorities of a pooled model's errors and listed homes, interpolated at a size per authority."""
    total = {"error": 0.0, "found": 0.0, "error_draws": 0.0, "found_draws": 0.0}
    for authority in members:
        means = size_means(combine({authority: results[authority]}, [authority]), family, pools, full)
        lower, upper, weight = bracket(np.log2(means["sizes"]), np.log2(sizes_of[authority]))
        for name in total:
            values = means[name]
            total[name] = total[name] + (1 - weight) * values[..., lower] + weight * values[..., upper]
    return total


def decomposition_table(results: Mapping[str, dict], catalogue: pd.DataFrame, pools: pd.DataFrame, full: int,
                        groups: Mapping[str, Mapping[str, Sequence[str]]]) -> pd.DataFrame:
    """Local minus shared MAE split into specialisation and quantity, pooled over classes of authorities."""
    fitting = catalogue.set_index("authority")["fit_rows"].astype(float).to_dict()
    lines = []
    for kind, classes in groups.items():
        for label, members in classes.items():
            if not len(members):
                continue
            pooled = combine(results, members)
            for family in FAMILIES:
                local, shared = pooled["arms"].index(arm(family, "global")), pooled["arms"].index(arm(family, "shared"))
                matched = interpolated_draws(results, members, family, pools, full, fitting)
                n, weight = pooled["n"], pooled["weight"]
                special = (pooled["error_draws"][:, local] - matched["error_draws"]) / weight
                quantity = (matched["error_draws"] - pooled["error_draws"][:, shared]) / weight
                lines.append({"classification": kind, "class": label, "family": family, "authorities": pooled["authorities"],
                              "homes": int(n), "mae_local": pooled["abs_error"][local] / n,
                              "mae_pool_of_equal_size": matched["error"] / n, "mae_shared": pooled["abs_error"][shared] / n,
                              "specialisation": (pooled["abs_error"][local] - matched["error"]) / n,
                              "specialisation_lo": interval(special)[0], "specialisation_hi": interval(special)[1],
                              "quantity": (matched["error"] - pooled["abs_error"][shared]) / n,
                              "quantity_lo": interval(quantity)[0], "quantity_hi": interval(quantity)[1],
                              "local_minus_shared": (pooled["abs_error"][local] - pooled["abs_error"][shared]) / n})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------------------
# Regional models
# ---------------------------------------------------------------------------


def regional_table(results: Mapping[str, dict], catalogue: pd.DataFrame, pools: pd.DataFrame, full: int,
                   primary: Sequence[str]) -> pd.DataFrame:
    table = catalogue.set_index("authority")
    region_fit = catalogue.groupby("region")["fit_rows"].sum().astype(float)
    lines = []
    for region, part in catalogue.loc[catalogue["authority"].isin(set(primary))].groupby("region", sort=True):
        members = sorted(part["authority"])
        pooled = combine(results, members)
        n, low, weight = pooled["n"], pooled["low"][0], pooled["weight"]
        for family in FAMILIES:
            regional = pooled["arms"].index(arm(family, "regional"))
            matched = interpolated_draws(results, members, family, pools, full, {a: region_fit[region] for a in members})
            error = (pooled["error_draws"][:, regional] - matched["error_draws"]) / weight
            found = pooled["found_draws"][:, regional, 0, 0] - matched["found_draws"]
            line = {"region": REGIONS[region], "family": family, "authorities": len(members), "homes": int(n),
                    "later_low": int(low), "regional_fitting_homes": int(region_fit[region]),
                    "authorities_in_the_regional_pool": int(table["region"].eq(region).sum()),
                    "mae_regional": pooled["abs_error"][regional] / n,
                    "coverage_regional": 100 * pooled["found"][regional, 0, 0] / low,
                    "mae_national_pool_of_equal_size": matched["error"] / n,
                    "mae_minus_equal_size": (pooled["abs_error"][regional] - matched["error"]) / n,
                    "mae_minus_equal_size_lo": interval(error)[0], "mae_minus_equal_size_hi": interval(error)[1],
                    "listed_low_minus_equal_size": pooled["found"][regional, 0, 0] - matched["found"],
                    "listed_low_minus_equal_size_lo": interval(found)[0], "listed_low_minus_equal_size_hi": interval(found)[1]}
            for other in ("shared", "global"):
                versus = contrast(pooled, arm(family, "regional"), arm(family, other), k=0, t=0)
                name = "shared" if other == "shared" else "local"
                line.update({f"mae_{name}": versus["mae_second"], f"coverage_{name}": versus["coverage_second"],
                             f"mae_minus_{name}": versus["mae_difference"], f"mae_minus_{name}_lo": versus["mae_lo"],
                             f"mae_minus_{name}_hi": versus["mae_hi"], f"listed_low_minus_{name}": versus["found_difference"],
                             f"listed_low_minus_{name}_lo": versus["found_lo"], f"listed_low_minus_{name}_hi": versus["found_hi"]})
            lines.append(line)
    return pd.DataFrame(lines)


# ---------------------------------------------------------------------------
# The whole of Part B
# ---------------------------------------------------------------------------


def run(rows: pd.DataFrame, forecasts: pd.DataFrame, matrices: Mapping[str, np.ndarray], donors: Sequence[str],
        tables: Mapping[str, pd.DataFrame], sets: Mapping[str, Sequence[str]], full: int, *, draws: int = DRAWS) -> dict:
    """Every table of Part B. ``tables`` holds the supplement's authority, donor, pool and stock-profile tables."""
    catalogue, rules, pools = tables["authorities"], tables["donors"], tables["pools"]
    rows, places = attach(rows, forecasts)
    rows = donor_arms(rows, places, matrices, donors, rules)
    local = sorted(catalogue.loc[catalogue["local_model"], "authority"])
    primary = list(sets["N1"])
    eight = sorted(set(local) - set(primary))
    small = sorted(set(catalogue["authority"]) - set(local))
    main = evaluate(rows, main_arms(True), local, tenths=TENTHS, thresholds=THRESHOLDS, draws=draws)
    rest = evaluate(rows, main_arms(False), small, tenths=TENTHS, thresholds=THRESHOLDS, draws=draws)
    contrasts = pd.concat([contrast_table(main, {"307 authorities": primary, "eight reported separately": eight}),
                           contrast_table(rest, {"three without a local model": small})], ignore_index=True)
    summary = {"statements": verdicts(contrasts, "307 authorities")}
    distance = total_variation(tables["stock_profile"].set_index("authority"))
    pair_tables, target_tables = [], []
    for family in FAMILIES:
        pairs, targets = donor_statistics(rows, places, matrices[family], donors, catalogue, distance, rules, family)
        pair_tables.append(pairs)
        target_tables.append(targets)
    pairs, targets = pd.concat(pair_tables, ignore_index=True), pd.concat(target_tables, ignore_index=True)
    donors_summary = pd.concat([donor_summary(targets, primary, "307 authorities"),
                                donor_summary(targets, eight, "eight reported separately"),
                                donor_summary(targets, small, "three without a local model")], ignore_index=True)
    pooled_results = evaluate(rows, pool_arms(pools), local, tenths=(100,), thresholds=(PRIMARY_THRESHOLD,), draws=draws)
    curve, breaks = curve_table(combine(pooled_results, primary), pools, full, "307 authorities")
    fit_rows = catalogue.set_index("authority")["fit_rows"]
    breaks["local_fitting_homes_total"] = int(fit_rows.loc[primary].sum())
    breaks["local_fitting_homes_median"] = float(fit_rows.loc[primary].median())
    curves = authority_curves(pooled_results, catalogue, pools, full, local, primary)
    quartiles, shares = exchange_summary(curves, sorted(pools["size"].unique()))
    frame = catalogue.loc[catalogue["authority"].isin(set(primary))].copy()
    frame["region_name"] = frame["region"].map(REGIONS)
    frame["pool_class"] = classify(frame["pool_dwellings"], POOL_CLASSES)
    labels, quintiles = quintile_classes(frame.set_index("authority")["development_low"])
    frame["development_low_class"] = labels.to_numpy()
    groups = {"all": {"All": primary},
              "development pool": groups_by(frame, "pool_class", [label for _, label in POOL_CLASSES]),
              "region": groups_by(frame, "region_name"),
              "development-pool homes rated below 55": groups_by(frame, "development_low_class",
                                                                 [line["class"] for line in quintiles]),
              "reported separately": {"Eight authorities reported separately": eight}}
    decomposition = decomposition_table(pooled_results, catalogue, pools, full, groups)
    regional = regional_table(pooled_results, catalogue, pools, full, primary)
    return {"b_contrasts": contrasts, "b_donor_targets": targets, "b_donor_pairs": pairs, "b_donor_summary": donors_summary,
            "b_transfer_relation": transfer_relation(pairs, targets, primary), "b_pool_curve": curve,
            "b_pool_break_even": breaks, "b_pool_authorities": curves, "b_pool_quartiles": quartiles,
            "b_pool_share_of_authorities": shares, "b_decomposition": decomposition, "b_regional": regional,
            "_summary": summary}
