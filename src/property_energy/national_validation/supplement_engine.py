"""Inference engine of the supplementary national analyses (registration of 2026-12-23, §6).

It repeats the registered inference of the national test for any set of forecasts. Whole building groups are
resampled within each authority with the registered generator, every strategy fills its places by the
registered rule, and intervals are percentiles of the draws. The later ratings come from the stored cache of
the one-time unsealing; nothing is decrypted and no model is opened. Capacities are given in tenths of a per
cent, so that 100 is the registered 10%.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterable, Mapping, Sequence
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from property_energy.external_validation.prepare import digest
from property_energy.national_validation.evaluation import CARRY, DRAWS, SEED, read_json

KEYS = ["authority", "row_id"]
TENTHS = (50, 100, 200)
THRESHOLDS = (55, 69)
PRIMARY_TENTHS, PRIMARY_THRESHOLD = 100, 55
SUMS = ("n", "low", "places", "abs_error", "found", "weight", "error_draws", "low_draws", "quota_draws", "found_draws")


def load_rows(national: Path, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Eligible test homes with the frozen forecasts and the later ratings of the stored cache, after hash checks."""
    frozen = read_json(national / "freeze.json")
    receipt = read_json(national / "test_access.json")
    cache = national / "private" / "test_quality.parquet"
    if digest(cache) != receipt["cache_sha256"] or receipt["freeze_sha256"] != digest(national / "freeze.json") or \
            any(digest(national / "exports" / name) != checksum for name, checksum in frozen["exports"].items()):
        raise ValueError("Forecasts or the stored cache differ from the freeze")
    rows = pd.read_parquet(national / "exports" / "test_map.parquet").merge(pd.read_parquet(cache), on=KEYS, validate="one_to_one")
    wanted = None if columns is None else [*KEYS, *columns]
    forecasts = pd.read_parquet(national / "exports" / "forecasts.parquet", columns=wanted)
    return rows.loc[rows["eligible"]].merge(forecasts, on=KEYS, validate="one_to_one")


def multiplicities(authority: str, group_number: np.ndarray, draws: int) -> np.ndarray:
    """Registered resamples of whole building groups: appearances of every home in every draw."""
    groups = int(group_number.max()) + 1
    rng = np.random.default_rng([SEED, zlib.crc32(authority.encode())])
    table = np.empty((draws, groups), dtype=np.int32)
    for draw in range(draws):
        table[draw] = np.bincount(rng.integers(groups, size=groups), minlength=groups)
    return table[:, group_number]


def evaluate_authority(authority: str, part: pd.DataFrame, arms: Sequence[str], *, tenths: Sequence[int] = TENTHS,
                       thresholds: Sequence[int] = THRESHOLDS, draws: int = DRAWS,
                       masks: Mapping[str, np.ndarray] | None = None) -> dict:
    """Point values and paired draws of one authority. ``part`` is indexed by row number, in ascending order."""
    if not part.index.is_monotonic_increasing or not part.index.is_unique:
        raise ValueError("Test rows must be sorted by row order")
    ids = part.index.to_numpy()
    y = part["later_sap"].to_numpy(dtype=float)
    forecast = part[list(arms)].to_numpy(dtype=float)
    if not np.isfinite(forecast).all() or not np.isfinite(y).all():
        raise ValueError(f"{authority}: a forecast or a later rating is missing")
    n = len(y)
    quotas = np.asarray(tenths, dtype=np.int64)
    low = np.stack([y < threshold for threshold in thresholds], axis=1).astype(np.float64)
    _, group_number = np.unique(part["group"].to_numpy(), return_inverse=True)
    resampled = multiplicities(authority, group_number, draws)
    weight = resampled.sum(axis=1, dtype=np.int64)
    abs_error = np.abs(forecast - y[:, None])
    as_float = resampled.astype(np.float64)
    result = {"authority": authority, "arms": list(arms), "n": n, "low": low.sum(axis=0), "places": n * quotas // 1000,
              "abs_error": abs_error.sum(axis=0), "weight": weight, "error_draws": as_float @ abs_error,
              "low_draws": as_float @ low, "quota_draws": weight[:, None] * quotas[None, :] // 1000,
              "found": np.zeros((len(arms), len(quotas), len(thresholds))),
              "found_draws": np.zeros((draws, len(arms), len(quotas), len(thresholds)))}
    for j in range(len(arms)):
        rank = np.lexsort((ids, forecast[:, j]))
        ranked_low = low[rank]
        counts = resampled[:, rank].astype(np.int64)
        before = np.cumsum(counts, axis=1) - counts
        for k in range(len(quotas)):
            result["found"][j, k] = ranked_low[: result["places"][k]].sum(axis=0)
            selected = np.minimum(counts, np.maximum(result["quota_draws"][:, k][:, None] - before, 0))
            result["found_draws"][:, j, k] = selected.astype(np.float64) @ ranked_low
    if masks:
        result["masks"] = {}
        for name, mask in masks.items():
            member = np.asarray(mask, dtype=np.float64)
            result["masks"][name] = {"n": float(member.sum()), "abs_error": member @ abs_error,
                                     "weight": as_float @ member, "error_draws": as_float @ (abs_error * member[:, None])}
    return result


def evaluate(rows: pd.DataFrame, arms: Sequence[str], members: Iterable[str], **settings) -> dict[str, dict]:
    """Evaluate the authorities of ``members``; every one of them must hold test homes."""
    wanted = set(members)
    masks = settings.pop("masks", None)
    results = {}
    for authority, part in rows.loc[rows["authority"].isin(wanted)].groupby("authority", sort=True):
        part = part.set_index("row_id").sort_index()
        chosen = None if masks is None else {name: part[column].to_numpy() for name, column in masks.items()}
        results[authority] = evaluate_authority(authority, part, arms, masks=chosen, **settings)
    if set(results) != wanted:
        raise ValueError("An authority of the analysis set has no test home")
    return results


def combine(results: Mapping[str, dict], members: Iterable[str]) -> dict:
    """Sums over authorities, the form in which the registered contrasts are computed."""
    use = [results[authority] for authority in members]
    if not use:
        raise ValueError("An empty set of authorities")
    pooled = {"arms": use[0]["arms"], "authorities": len(use)}
    for name in SUMS:
        pooled[name] = sum(result[name] for result in use)
    return pooled


def interval(draws: np.ndarray) -> tuple[float, float]:
    """2.5th and 97.5th percentiles of the draws; draws without a defined value are left out."""
    low, high = np.nanquantile(draws, [0.025, 0.975])
    return float(low), float(high)


def ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Draw-wise ratio that is undefined where the denominator is zero."""
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator != 0)


def contrast(pooled: Mapping, first: str, second: str, *, k: int = 1, t: int = 0) -> dict:
    """First strategy minus second over one set: listed homes, coverage and MAE, with percentile intervals."""
    a, b = pooled["arms"].index(first), pooled["arms"].index(second)
    hits = pooled["found"][[a, b], k, t]
    hit_draws = pooled["found_draws"][:, a, k, t] - pooled["found_draws"][:, b, k, t]
    mae = pooled["abs_error"][[a, b]] / pooled["n"]
    mae_draws = (pooled["error_draws"][:, a] - pooled["error_draws"][:, b]) / pooled["weight"]
    coverage_draws = 100 * ratio(hit_draws, pooled["low_draws"][:, t])
    line = {"first": first, "second": second, "authorities": pooled["authorities"], "homes": int(pooled["n"]),
            "places": int(pooled["places"][k]), "low_total": int(pooled["low"][t]),
            "found_first": int(round(hits[0])), "found_second": int(round(hits[1])),
            "found_difference": int(round(hits[0] - hits[1])), "coverage_first": 100 * hits[0] / pooled["low"][t],
            "coverage_second": 100 * hits[1] / pooled["low"][t],
            "coverage_difference": 100 * (hits[0] - hits[1]) / pooled["low"][t],
            "mae_first": float(mae[0]), "mae_second": float(mae[1]), "mae_difference": float(mae[0] - mae[1])}
    for name, values in (("found", hit_draws), ("coverage", coverage_draws), ("mae", mae_draws)):
        line[f"{name}_lo"], line[f"{name}_hi"] = interval(values)
    return line


def between_authority_sd(differences: np.ndarray, variances: np.ndarray) -> dict:
    """Spread of an authority-level difference after sampling variance is removed (DerSimonian and Laird)."""
    weights = 1 / variances
    mean = float((weights * differences).sum() / weights.sum())
    q = float((weights * (differences - mean) ** 2).sum())
    k = len(differences)
    tau2 = max(0.0, (q - (k - 1)) / (weights.sum() - (weights ** 2).sum() / weights.sum()))
    random = 1 / (variances + tau2)
    centre = float((random * differences).sum() / random.sum())
    tau = sqrt(tau2)
    above = 0.5 * (1 + erf(centre / tau / sqrt(2))) if tau > 0 else float(centre > 0)
    return {"authorities": k, "mean": centre, "tau": tau, "q": q, "share_above_zero_percent": 100 * above}


def reproduce(national: Path, results: Mapping[str, dict], sets: Mapping[str, Sequence[str]], *, tenths: Sequence[int],
              thresholds: Sequence[int], family: str = "catboost", tolerance: float = 1e-9) -> dict:
    """Stop unless the stored registered contrasts and the stored accuracy table are reproduced."""
    stored = pd.read_csv(national / "results" / "contrasts.csv")
    checked = 0
    arm = lambda name: CARRY if name == CARRY else f"{family}_{name}"  # noqa: E731
    for name, (first, second) in (("N1", ("global", CARRY)), ("N2", ("partial", "global")), ("N3", ("shared", "global"))):
        pooled = combine(results, sets[name])
        for k, capacity in enumerate(tenths):
            for t, threshold in enumerate(thresholds):
                line = stored.loc[stored["set"].eq(name) & stored["family"].eq(family) & stored["contrast"].eq(name)
                                  & stored["capacity_percent"].eq(capacity // 10) & stored["sap_below"].eq(threshold)]
                if len(line) != 1:
                    raise ValueError("A stored contrast is missing")
                line, mine = line.iloc[0], contrast(pooled, arm(first), arm(second), k=k, t=t)
                exact = [(mine["authorities"], line["authorities"]), (mine["homes"], line["dwellings"]),
                         (mine["places"], line["nominations"]), (mine["low_total"], line["low_total"]),
                         (mine["found_first"], line["found_a"]), (mine["found_second"], line["found_b"])]
                # Percentiles are interpolated between whole numbers of homes, so they agree to rounding only.
                close = [(mine["found_lo"], line["found_lo"]), (mine["found_hi"], line["found_hi"]),
                         (mine["mae_first"], line["mae_a"]), (mine["mae_second"], line["mae_b"]),
                         (mine["mae_lo"], line["mae_lo"]), (mine["mae_hi"], line["mae_hi"])]
                if any(float(a) != float(b) for a, b in exact) or any(abs(float(a) - float(b)) > tolerance for a, b in close):
                    raise ValueError(f"The stored contrast {name} at {capacity / 10}% and {threshold} is not reproduced")
                checked += 1
    accuracy = pd.read_csv(national / "results" / "accuracy.csv").set_index(["set", "model"])
    pooled = combine(results, sets["N1"])
    for j, name in enumerate(pooled["arms"]):
        if ("N1", name) in accuracy.index:
            if abs(pooled["abs_error"][j] / pooled["n"] - accuracy.at[("N1", name), "mae"]) > tolerance:
                raise ValueError(f"The stored MAE of {name} is not reproduced")
            checked += 1
    return {"stored_values_reproduced": checked, "family": family}
