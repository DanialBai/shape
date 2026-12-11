"""Paper 4 segment pooling study: pilot metrics, decomposition, bootstrap and report.

Registered in
``docs/superpowers/specs/2026-11-14-paper4-segment-pooling-registration.md``
(§7, §9) and the pilot plan (Tasks 5 and 9). Everything is computed from the
cached out-of-fold predictions of the pilot and the pilot's ledgered outcomes;
no new outcome is read. The pilot report gives effect sizes descriptively and
no hypothesis verdict.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from property_energy.config import MODEL_FEATURES
from property_energy.data_prep.cities import CITY_BY_SLUG
from property_energy.data_prep.reporting import sha256_file
from property_energy.modeling import paper4_design as design
from property_energy.modeling import paper4_runner as runner
from property_energy.modeling import paper4_training as training
from property_energy.preprocessing import build_one_hot_preprocessor

SEGMENT_SCHEMES = ("T", "A")
DIFFERENCE_ARMS = ("P_0", "P_0.1", "P_0.25", "P_0.5", "P_1", "N", "B", "E")
BUDGET_DAYS = 21.0
GPU_TRIGGER_DAYS = 14.0
PRECISION_WIDTH = 2 * design.DELTA
MAX_FALLBACK_SHARE = 0.10
GPU_FAMILIES: tuple[str, ...] = ("xgboost", "catboost")
CODE_FILES: tuple[str, ...] = (
    "src/property_energy/modeling/paper4_design.py",
    "src/property_energy/modeling/paper4_training.py",
    "src/property_energy/modeling/paper4_runner.py",
    "src/property_energy/modeling/paper4_analysis.py",
    "scripts/run_paper4_segment_pooling.py",
)
OPEN_QUESTIONS = "open_questions.md"
FIELDS_BY_SCHEME: Mapping[str, tuple[str, ...]] = {
    "T": ("PROPERTY_TYPE",),
    "A": ("CONSTRUCTION_AGE_BAND",),
    "TA": ("PROPERTY_TYPE", "CONSTRUCTION_AGE_BAND"),
    "F": ("CONSTRUCTION_AGE_BAND",),
}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def metrics(y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    error = prediction - y
    total = float(np.sum((y - y.mean()) ** 2))
    return {
        "dwellings": int(len(y)),
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(math.sqrt(np.mean(error**2))),
        "R2": float(1.0 - np.sum(error**2) / total) if total > 0 else float("nan"),
        "serious_error_rate": float(np.mean(np.abs(error) > design.SERIOUS_ERROR)),
    }


# ---------------------------------------------------------------------------
# Assembling out-of-fold predictions
# ---------------------------------------------------------------------------


def arm_index(root: Path) -> pd.DataFrame:
    path = Path(root) / "pilot" / "arm_index.csv"
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def assemble(root: Path, index: pd.DataFrame) -> dict[tuple[str, str], pd.DataFrame]:
    """Per (city, family): one column per arm, aligned to the city's development rows.

    Column ``G`` covers every row; ``<scheme>|<arm>`` covers the rows of the
    scheme's modelled segments (``B`` covers every row). Each value is the
    out-of-fold operational prediction of the fold that held the row out.
    """
    cache = Path(root) / "cache"
    frames: dict[tuple[str, str], pd.DataFrame] = {}
    for (city, family), block in index.groupby(["city", "family"], sort=True):
        rows = runner.load_rows(root, CITY_BY_SLUG[city])
        ids = rows.loc[rows["role"].eq(design.DEVELOPMENT), "split_row_id"].astype(str)
        table = pd.DataFrame(index=pd.Index(ids, name="split_row_id"))
        for _, entry in block.iterrows():
            column = "G" if entry["arm"] == "G" else f"{entry['scheme']}|{entry['arm']}"
            result = training.load_result(cache, entry["key"])
            if result is None:
                raise ValueError(f"cache entry {entry['key']} is missing")
            series = result.series("evaluation")
            if column not in table:
                table[column] = np.nan
            if table.loc[series.index, column].notna().any():
                raise ValueError(f"{city} {family} {column}: a row was predicted twice")
            table.loc[series.index, column] = series.to_numpy()
        frames[(city, family)] = table
    return frames


def city_context(root: Path, city: str) -> pd.DataFrame:
    rows = runner.load_rows(root, CITY_BY_SLUG[city])
    rows = rows.loc[rows["role"].eq(design.DEVELOPMENT)].set_index("split_row_id")
    outcomes = runner.read_outcomes(root, stage="pilot", city=CITY_BY_SLUG[city], rows=rows.reset_index())
    context = rows.loc[:, ["building_group_key", "fold", "tuning", *design.SCHEMES]].copy()
    context["y"] = outcomes.loc[context.index, design.PRIMARY_TARGET].to_numpy(dtype=float)
    return context


# ---------------------------------------------------------------------------
# Cells, decomposition and pooling curves
# ---------------------------------------------------------------------------


def _modelled(root: Path, city: str, scheme: str) -> tuple[str, ...]:
    table = runner.load_segments(root, CITY_BY_SLUG[city])
    return design.modelled_segments(table.loc[table["scheme"].eq(scheme)])


def cell_table(root: Path, frames: Mapping[tuple[str, str], pd.DataFrame], contexts: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Accuracy of every arm in every segment cell, plus pooled and all-dwelling rows."""
    records: list[dict[str, Any]] = []
    for (city, family), table in frames.items():
        context = contexts[city]
        y = context.loc[table.index, "y"].to_numpy()
        for scheme in SEGMENT_SCHEMES:
            modelled = _modelled(root, city, scheme)
            labels = context.loc[table.index, scheme].to_numpy(dtype=object)
            arms = ["G", *[arm for arm in DIFFERENCE_ARMS if f"{scheme}|{arm}" in table]]
            subsets = {segment: labels == segment for segment in modelled}
            subsets["__modelled__"] = np.isin(labels, list(modelled))
            for segment, mask in subsets.items():
                for arm in arms:
                    column = "G" if arm == "G" else f"{scheme}|{arm}"
                    values = table.loc[mask, column].to_numpy(dtype=float)
                    if np.isnan(values).any():
                        continue
                    records.append({"city": city, "family": family, "scheme": scheme, "segment": segment, "arm": arm,
                                    **metrics(y[mask], values)})
            # All dwellings: the scheme's segmented model uses G for fallback dwellings.
            for arm in arms:
                column = "G" if arm == "G" else f"{scheme}|{arm}"
                values = table[column].to_numpy(dtype=float).copy()
                fallback = np.isnan(values)
                values[fallback] = table["G"].to_numpy(dtype=float)[fallback]
                records.append({"city": city, "family": family, "scheme": scheme, "segment": "__all__", "arm": arm,
                                **metrics(y, values)})
    return pd.DataFrame(records)


def decomposition(cells: pd.DataFrame) -> pd.DataFrame:
    """Net, tuning, quantity and specialisation terms with the identity check (registration §7.2)."""
    wide = cells.pivot_table(index=["city", "family", "scheme", "segment"], columns="arm", values="MAE")
    out = pd.DataFrame(index=wide.index)
    out["net"] = wide["P_0"] - wide["G"]
    if {"P_1", "N"}.issubset(wide.columns):
        out["tuning"] = wide["P_1"] - wide["G"]
        out["quantity"] = wide["N"] - wide["P_1"]
        out["specialisation"] = wide["P_0"] - wide["N"]
        out["identity_error"] = (out["tuning"] + out["quantity"] + out["specialisation"] - out["net"]).abs()
    if "B" in wide.columns:
        out["loss_share"] = wide["B"] - wide["G"]
    if "E" in wide.columns:
        out["encoding"] = wide["P_0"] - wide["E"]
    return out.reset_index()


def pooling_curves(cells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scheme in SEGMENT_SCHEMES:
        grid = design.W_GRIDS[scheme]
        for (city, family, segment), block in cells.loc[cells["scheme"].eq(scheme)].groupby(["city", "family", "segment"]):
            mae = block.set_index("arm")["MAE"]
            available = [(w, mae[_arm(w)]) for w in grid if _arm(w) in mae]
            if len(available) < 2:
                continue
            best = min(available, key=lambda item: (item[1], -item[0]))
            for w, value in available:
                rows.append({"city": city, "family": family, "scheme": scheme, "segment": segment, "w": w,
                             "MAE": value, "w_star": best[0]})
    return pd.DataFrame(rows)


def _arm(w: float) -> str:
    return "P_" + format(w, "g")


# ---------------------------------------------------------------------------
# Building-group bootstrap (registration §9)
# ---------------------------------------------------------------------------


def bootstrap_counts(contexts: Mapping[str, pd.DataFrame], replicates: int = design.BOOTSTRAP_REPLICATES) -> dict[str, np.ndarray]:
    """Resampled building-group counts per city: replicate by replicate, cities in fixed order."""
    rng = np.random.default_rng(design.BOOTSTRAP_SEED)
    groups = {city: pd.Index(context["building_group_key"].astype(str).unique()) for city, context in contexts.items()}
    counts = {city: np.zeros((replicates, len(index)), dtype=np.float64) for city, index in groups.items()}
    order = sorted(contexts)
    for replicate in range(replicates):
        for city in order:
            size = len(groups[city])
            counts[city][replicate] = np.bincount(rng.integers(0, size, size=size), minlength=size)
    return counts


def _group_codes(context: pd.DataFrame, index: pd.Index) -> np.ndarray:
    keys = pd.Index(context["building_group_key"].astype(str).unique())
    return keys.get_indexer(context.loc[index, "building_group_key"].astype(str))


def bootstrap_mae(
    contexts: Mapping[str, pd.DataFrame],
    counts: Mapping[str, np.ndarray],
    quantities: Mapping[str, Mapping[str, tuple[np.ndarray, np.ndarray]]],
) -> dict[str, np.ndarray]:
    """Replicate MAEs of named quantities pooled over cities.

    ``quantities[name][city] = (group codes of the rows, absolute errors)``.
    """
    results: dict[str, np.ndarray] = {}
    for name, per_city in quantities.items():
        numerator = 0.0
        denominator = 0.0
        for city, (codes, errors) in per_city.items():
            size = counts[city].shape[1]
            sums = np.bincount(codes, weights=errors, minlength=size)
            rows = np.bincount(codes, minlength=size).astype(float)
            numerator = numerator + counts[city] @ sums
            denominator = denominator + counts[city] @ rows
        results[name] = numerator / denominator
    return results


def interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def _pooled_mae(per_city: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> float:
    """Full-sample MAE over the rows of every city in the pool."""
    return float(sum(errors.sum() for _, errors in per_city.values()) / sum(len(errors) for _, errors in per_city.values()))


def _difference_terms(mae: Mapping[str, Any]) -> dict[str, Any]:
    """Arm-minus-G differences and the decomposition terms, for scalar MAEs or replicate arrays alike."""
    terms = {f"{arm} - G": mae[arm] - mae["G"] for arm in mae if arm != "G"}
    if {"P_0", "P_1", "N"}.issubset(mae):
        terms["tuning"] = mae["P_1"] - mae["G"]
        terms["quantity"] = mae["N"] - mae["P_1"]
        terms["specialisation"] = mae["P_0"] - mae["N"]
    if {"P_0", "E"}.issubset(mae):
        terms["encoding"] = mae["P_0"] - mae["E"]
    return terms


def bootstrap_differences(
    frames: Mapping[tuple[str, str], pd.DataFrame],
    contexts: Mapping[str, pd.DataFrame],
    counts: Mapping[str, np.ndarray],
    root: Path,
) -> pd.DataFrame:
    """Percentile intervals of every arm-minus-G difference and of the decomposition terms.

    Pools: each pilot city alone and both cities together, over the dwellings of
    modelled segments of the scheme.
    """
    records: list[dict[str, Any]] = []
    families = sorted({family for _, family in frames})
    pools = {city: [city] for city in contexts} | {"pilot_pool": sorted(contexts)}
    for family in families:
        for scheme in SEGMENT_SCHEMES:
            quantities: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
            for city in contexts:
                table = frames.get((city, family))
                if table is None:
                    continue
                context = contexts[city]
                modelled = _modelled(root, city, scheme)
                labels = context.loc[table.index, scheme].to_numpy(dtype=object)
                mask = np.isin(labels, list(modelled))
                index = table.index[mask]
                codes = _group_codes(context, index)
                y = context.loc[index, "y"].to_numpy(dtype=float)
                for arm in ["G", *DIFFERENCE_ARMS]:
                    column = "G" if arm == "G" else f"{scheme}|{arm}"
                    if column not in table:
                        continue
                    values = table.loc[index, column].to_numpy(dtype=float)
                    if np.isnan(values).any():
                        continue
                    quantities.setdefault(arm, {})[city] = (codes, np.abs(values - y))
            for pool, members in pools.items():
                subset = {arm: {city: data for city, data in per_city.items() if city in members}
                          for arm, per_city in quantities.items()}
                subset = {arm: per_city for arm, per_city in subset.items() if set(per_city) == set(members)}
                if "G" not in subset:
                    continue
                estimates = _difference_terms({arm: _pooled_mae(per_city) for arm, per_city in subset.items()})
                for term, values in _difference_terms(bootstrap_mae(contexts, counts, subset)).items():
                    low, high = interval(values)
                    records.append({"pool": pool, "family": family, "scheme": scheme, "term": term,
                                    "estimate": float(estimates[term]), "low": low, "high": high, "width": high - low})
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Segment features (registration §7.4) and timing projection
# ---------------------------------------------------------------------------


def input_divergence(features: pd.DataFrame, labels: np.ndarray, groups: pd.Series, *, city_code: str, scheme: str, segment: str) -> float:
    """Label-free AUC separating a segment from the other rows, 2-fold building-group cross-fitting."""
    blinded = features.copy()
    for field in FIELDS_BY_SCHEME[scheme]:
        blinded[field] = "blinded"
    target = (np.asarray(labels, dtype=object) == segment).astype(int)
    halves = np.array([int(design.study_digest(city_code, "divergence", str(key)), 16) % 2 for key in groups])
    scores = []
    for held in (0, 1):
        train, test = halves != held, halves == held
        if len(set(target[train])) < 2 or len(set(target[test])) < 2:
            continue
        preprocessor = build_one_hot_preprocessor(scale_numerical=True)
        model = LogisticRegression(C=1.0, max_iter=1_000)
        model.fit(preprocessor.fit_transform(blinded.loc[train]), target[train])
        scores.append(roc_auc_score(target[test], model.predict_proba(preprocessor.transform(blinded.loc[test]))[:, 1]))
    return float(np.mean(scores)) if scores else float("nan")


def segment_features(root: Path, index: pd.DataFrame, contexts: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    records = []
    cache = Path(root) / "cache"
    for city, context in contexts.items():
        features = runner.load_features(root, CITY_BY_SLUG[city]).loc[context.index]
        context_rows = context.reset_index()
        for scheme in SEGMENT_SCHEMES:
            for segment in _modelled(root, city, scheme):
                per_fold = []
                for fold in range(design.FOLDS):
                    roles = design.fold_roles(context_rows.assign(fold=context_rows["fold"].astype(int)), fold)
                    fitting = context_rows.loc[roles["fitting"]]
                    labels = fitting[scheme].to_numpy(dtype=object)
                    n_s = int((labels == segment).sum())
                    divergence = input_divergence(
                        features.loc[fitting["split_row_id"]], labels, fitting["building_group_key"],
                        city_code=CITY_BY_SLUG[city].code, scheme=scheme, segment=segment,
                    )
                    bias = []
                    for family in sorted(index["family"].unique()):
                        entry = index.loc[index["city"].eq(city) & index["fold"].eq(str(fold)) & index["family"].eq(family) & index["arm"].eq("G")]
                        if entry.empty:
                            continue
                        result = training.load_result(cache, entry.iloc[0]["key"])
                        development = pd.Series(result.operational("development"), index=result.row_ids["development"])
                        y = context.loc[development.index, "y"]
                        residual = development - y
                        in_segment = context.loc[development.index, scheme].eq(segment)
                        bias.append({"family": family, "relative_bias": float(abs(residual[in_segment].mean()) / residual.abs().mean())})
                    per_fold.append({"fold": fold, "n_s": n_s, "share": n_s / len(fitting), "divergence": divergence, "bias": bias})
                for family in sorted({item["family"] for fold in per_fold for item in fold["bias"]}):
                    records.append({
                        "city": city, "scheme": scheme, "segment": segment, "family": family,
                        "log_n_s": float(np.mean([math.log(fold["n_s"]) for fold in per_fold])),
                        "share": float(np.mean([fold["share"] for fold in per_fold])),
                        "input_divergence": float(np.nanmean([fold["divergence"] for fold in per_fold])),
                        "relative_bias": float(np.mean([item["relative_bias"] for fold in per_fold for item in fold["bias"] if item["family"] == family])),
                    })
    return pd.DataFrame(records)


FIT_KEY: tuple[str, ...] = ("city", "fold", "family", "scheme", "segment", "arm")
LOG_LINE = re.compile(
    r"^(?P<end>\S+) \[pilot\] (?P<city>\S+) fold (?P<fold>\d+) (?P<family>\S+) (?P<scheme>[^/\s]+)/(?P<segment>.+) "
    r"(?P<arm>\S+): (?P<seconds>[\d.]+) s on (?P<rows>\d+) rows$"
)


def fit_log_times(lines: Iterable[str]) -> pd.DataFrame:
    """Start and end time of every logged fit; the last line of an entry wins."""
    records = [match.groupdict() for line in lines if (match := LOG_LINE.match(line.strip()))]
    frame = pd.DataFrame(records, columns=["end", *FIT_KEY, "seconds", "rows"])
    frame["end"] = pd.to_datetime(frame["end"], utc=True)
    frame["start"] = frame["end"] - pd.to_timedelta(frame["seconds"].astype(float), unit="s")
    return frame.drop_duplicates(list(FIT_KEY), keep="last").loc[:, [*FIT_KEY, "start", "end"]].reset_index(drop=True)


def measured_fits(index: pd.DataFrame, *, log_times: pd.DataFrame | None = None, started_from: str | None = None) -> pd.DataFrame:
    """Every fit that ran, with its fitting rows and seconds.

    Cache hits keep the seconds of the fit that produced them; the Ridge and
    Random Forest P_1 reselections are derived from G and are not fits. With
    ``started_from``, only fits whose logged start is at or after that UTC time
    are kept.
    """
    derived = index.get("derived_from", pd.Series("", index=index.index)).astype(str).ne("")
    fits = index.loc[~derived & index["fitting_rows"].astype(str).ne("")].copy()
    fits["seconds"] = fits["seconds"].astype(float)
    fits["rows"] = fits["fitting_rows"].astype(int)
    fits = fits.loc[fits["seconds"].gt(0)]
    if started_from is not None:
        if log_times is None:
            raise ValueError("a timing basis needs the logged fit times")
        fits = fits.merge(log_times, on=list(FIT_KEY), how="inner")
        fits = fits.loc[fits["start"].ge(pd.Timestamp(started_from))]
    return fits.loc[:, [*FIT_KEY, "rows", "seconds"]].reset_index(drop=True)


def timing_table(index: pd.DataFrame) -> pd.DataFrame:
    fits = measured_fits(index)
    return fits.groupby(["family", "arm"]).agg(fits=("seconds", "size"), seconds=("seconds", "sum"),
                                                rows=("rows", "sum")).reset_index()


def fold_time_ratios(index: pd.DataFrame, city: str = design.SOURCE_CITY.slug) -> pd.DataFrame:
    """Per family: fold-0 fit seconds relative to the mean of the later folds for the same arm entry.

    A diagnostic of machine conditions: the folds fit equal-sized data, so a
    ratio far from one marks a fold that ran under different conditions.
    """
    fits = measured_fits(index)
    wide = fits.loc[fits["city"].eq(city)].pivot_table(index=["family", "scheme", "segment", "arm"], columns="fold",
                                                       values="seconds")
    later = [fold for fold in wide.columns if fold != "0"]
    if "0" not in wide.columns or not later:
        return pd.DataFrame(columns=["family", "entries", "mean", "median", "minimum", "maximum"])
    ratio = (wide["0"] / wide[later].mean(axis=1)).dropna()
    return (ratio.groupby(level="family")
            .agg(entries="size", mean="mean", median="median", minimum="min", maximum="max").reset_index())


# The plan's criterion C2 projects the study from measured per-fit times and
# registered fit counts. A fit's time is not proportional to its fitting rows
# (grid, iteration and early-stopping costs), so each fit is predicted as
# constant(family, arm) * (rows / REFERENCE_ROWS) ** exponent(family, class).
# The exponent is the within-arm slope of log seconds on log rows (1 when the
# pilot's sizes of a class do not vary enough to estimate it); the constant is
# the arithmetic mean of the arm's size-normalised seconds.
FULL_ROW_ARMS: tuple[str, ...] = ("G", "B", "P_0.1", "P_0.25", "P_0.5", "P_1")
SEGMENT_ROW_ARMS: tuple[str, ...] = ("P_0", "N", "E")
REFERENCE_ROWS = 50_000
MIN_SIZE_RATIO = 1.5
FIT_SHARE = 1 - design.TUNING_PERCENT / 100
DEVELOPMENT_FIT_SHARE = FIT_SHARE * (design.FOLDS - 1) / design.FOLDS
X1_FRACTIONS: tuple[float, ...] = (1 / 8, 1 / 4, 1 / 2)
X2_SCHEMES: tuple[str, ...] = ("K", "L")
X2_SEGMENTS = 8
X3_CITY_CAP = 20_000
SCALE_DOWN_ORDER: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("X3", ("X3",)),
    ("X2", ("X2",)),
    ("X1", ("X1",)),
    ("A P_0.25", ("A:P_0.25",)),
    ("TA P_1 and N", ("TA:P_1", "TA:N")),
)


def _fit_class(arm: str) -> str:
    return "segment" if arm in SEGMENT_ROW_ARMS else "full"


def _within_arm_slope(fits: pd.DataFrame) -> float:
    """Slope of log seconds on log rows with arm fixed effects; 1 when sizes barely vary within arms."""
    usable = fits.groupby("arm").filter(lambda part: part["rows"].max() >= MIN_SIZE_RATIO * part["rows"].min())
    if usable.empty:
        return 1.0
    arms = usable["arm"].to_numpy()
    x = np.log(usable["rows"].to_numpy(dtype=float))
    y = np.log(usable["seconds"].to_numpy(dtype=float))
    x = x - pd.Series(x).groupby(arms).transform("mean").to_numpy()
    y = y - pd.Series(y).groupby(arms).transform("mean").to_numpy()
    return float(np.clip(np.sum(x * y) / np.sum(x**2), 0.0, 2.0))


def fit_time_model(fits: pd.DataFrame, *, fixed_exponent: float | None = None) -> dict[str, dict[str, Any]]:
    model: dict[str, dict[str, Any]] = {}
    for family, block in fits.groupby("family", sort=True):
        classes = block["arm"].map(_fit_class)
        exponents = {name: (fixed_exponent if fixed_exponent is not None else _within_arm_slope(block.loc[classes.eq(name)]))
                     for name in ("full", "segment")}
        # Arithmetic mean of size-normalised seconds: times of one arm vary several-fold between
        # segments (early stopping on the segment's development rows), and the total is a sum.
        constants = {}
        for arm, part in block.groupby("arm", sort=True):
            scale = (part["rows"].to_numpy(dtype=float) / REFERENCE_ROWS) ** exponents[_fit_class(arm)]
            constants[arm] = float(np.mean(part["seconds"].to_numpy(dtype=float) / scale))
        model[family] = {"exponents": exponents, "constants": constants}
    return model


def predict_seconds(model: Mapping[str, Mapping[str, Any]], family: str, arm: str, rows: float) -> float:
    """Predicted seconds of one fit; an arm the pilot did not run takes its class's G or P_0 constant."""
    entry = model[family]
    constants = entry["constants"]
    proxy = arm if arm in constants else ("P_0" if _fit_class(arm) == "segment" else "G")
    return constants[proxy] * (rows / REFERENCE_ROWS) ** entry["exponents"][_fit_class(arm)]


def registered_fits(development_rows: int, segments: Mapping[str, Mapping[str, int]], family: str) -> list[dict[str, Any]]:
    """Every development and final fit of one family in one city (registration §6, §10).

    ``segments[scheme][segment]`` is the modelled segment's dwellings in the
    development pool. Ridge and Random Forest P_1 are reselections of G, and
    arm E applies to the one-hot families only.
    """
    fits: list[dict[str, Any]] = []
    stages = (("development", DEVELOPMENT_FIT_SHARE, design.FOLDS * len(design.TARGETS)),
              ("final", FIT_SHARE, len(design.TARGETS)))
    for stage, share, repeats in stages:
        full = share * development_rows
        fits.append({"stage": stage, "item": "G", "arm": "G", "rows": full, "repeats": repeats})
        for scheme in design.SCHEMES:
            for arm in design.ARMS_BY_SCHEME[scheme]:
                if arm == "G" or (arm == "E" and family not in design.ONE_HOT_FAMILIES) or (
                        arm == "P_1" and family not in design.EARLY_STOPPING_FAMILIES):
                    continue
                item = f"{scheme}:{arm}"
                if arm == "B":
                    fits.append({"stage": stage, "item": item, "arm": arm, "rows": full, "repeats": repeats})
                    continue
                for dwellings in segments.get(scheme, {}).values():
                    rows = share * dwellings if arm in SEGMENT_ROW_ARMS else full
                    fits.append({"stage": stage, "item": item, "arm": arm, "rows": rows, "repeats": repeats})
    return fits


def exploratory_fits(development_rows: int, t_segments: Mapping[str, int], family: str) -> list[dict[str, Any]]:
    """The development-stage fits of X1 and X2 in one city (registration §11)."""
    repeats = design.FOLDS * len(design.TARGETS)
    full = DEVELOPMENT_FIT_SHARE * development_rows
    fits: list[dict[str, Any]] = []
    if family in design.PRIMARY_FAMILIES:
        for fraction in X1_FRACTIONS:
            fits.append({"stage": "exploratory", "item": "X1", "arm": "G", "rows": fraction * full, "repeats": repeats})
            for dwellings in t_segments.values():
                fits.append({"stage": "exploratory", "item": "X1", "arm": "P_0",
                             "rows": fraction * DEVELOPMENT_FIT_SHARE * dwellings, "repeats": repeats})
                fits.append({"stage": "exploratory", "item": "X1", "arm": "P_0.25", "rows": fraction * full, "repeats": repeats})
    for _ in X2_SCHEMES:
        for _ in range(X2_SEGMENTS):
            fits.append({"stage": "exploratory", "item": "X2", "arm": "P_0", "rows": full / X2_SEGMENTS, "repeats": repeats})
            fits.append({"stage": "exploratory", "item": "X2", "arm": "N", "rows": full / X2_SEGMENTS, "repeats": repeats})
            if family in design.EARLY_STOPPING_FAMILIES:
                fits.append({"stage": "exploratory", "item": "X2", "arm": "P_1", "rows": full, "repeats": repeats})
    return fits


def city_pooling_fits(development_rows: Mapping[str, int], family: str) -> list[dict[str, Any]]:
    """The development-stage fits of X3: cities as segments, at most 20,000 dwellings each (registration §11)."""
    if family not in design.PRIMARY_FAMILIES:
        return []
    repeats = design.FOLDS * len(design.TARGETS)
    city_rows = [DEVELOPMENT_FIT_SHARE * min(X3_CITY_CAP, rows) for rows in development_rows.values()]
    pooled = float(sum(city_rows))
    fits = [{"stage": "exploratory", "item": "X3", "arm": "G", "rows": pooled, "repeats": repeats}]
    for rows in city_rows:
        fits += [{"stage": "exploratory", "item": "X3", "arm": "P_0", "rows": rows, "repeats": repeats},
                 {"stage": "exploratory", "item": "X3", "arm": "N", "rows": rows, "repeats": repeats},
                 {"stage": "exploratory", "item": "X3", "arm": "P_0.25", "rows": pooled, "repeats": repeats}]
    return fits


def scale_down(days_by_item: Mapping[str, float], budget_days: float = BUDGET_DAYS) -> tuple[list[str], float]:
    """Drop items in the registered order (§13) until the projection fits the budget."""
    remaining = float(sum(days_by_item.values()))
    dropped: list[str] = []
    for name, items in SCALE_DOWN_ORDER:
        if remaining <= budget_days:
            break
        remaining -= sum(days_by_item.get(item, 0.0) for item in items)
        dropped.append(name)
    return dropped, remaining


def _projected_days(model: Mapping[str, Mapping[str, Any]], cities: Mapping[str, tuple[int, Mapping[str, Mapping[str, int]]]],
                    ratios: Mapping[str, float] | None = None) -> pd.DataFrame:
    rows = []
    for family in sorted(model):
        factor = (ratios or {}).get(family, 1.0)
        fits = []
        for slug, (development, segments) in cities.items():
            fits += [{**fit, "city": slug} for fit in registered_fits(development, segments, family)]
            fits += [{**fit, "city": slug} for fit in exploratory_fits(development, segments.get("T", {}), family)]
        fits += [{**fit, "city": "pooled"} for fit in city_pooling_fits({slug: value[0] for slug, value in cities.items()}, family)]
        for fit in fits:
            seconds = fit["repeats"] * predict_seconds(model, family, fit["arm"], fit["rows"]) * factor
            rows.append({"family": family, "city": fit["city"], "stage": fit["stage"], "item": fit["item"],
                         "fits": fit["repeats"], "days": seconds / 86_400})
    return pd.DataFrame(rows)


def _summarise(days: pd.DataFrame) -> dict[str, Any]:
    by_item = days.groupby("item")["days"].sum()
    item_days = {item: float(value) for item, value in by_item.items() if item not in ("X1", "X2", "X3")}
    item_days |= {item: float(by_item.get(item, 0.0)) for item in ("X1", "X2", "X3")}
    stages = days.loc[days["stage"].ne("exploratory")].groupby("stage")["days"].sum()
    cpu = {"development": float(stages.get("development", 0.0)), "final": float(stages.get("final", 0.0)),
           **{item: float(by_item.get(item, 0.0)) for item in ("X1", "X2", "X3")}}
    cpu["registered"] = cpu["development"] + cpu["final"]
    cpu["total"] = cpu["registered"] + cpu["X1"] + cpu["X2"] + cpu["X3"]
    dropped, remaining = scale_down(item_days)
    return {"days": cpu, "fits": int(days["fits"].sum()), "dropped": dropped, "after_scale_down": remaining,
            "by_family": {family: float(value) for family, value in days.groupby("family")["days"].sum().items()}}


def projection(root: Path, index: pd.DataFrame, *, gpu_ratios: Mapping[str, float] | None = None,
               timing_basis: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Projected CPU days of the registered study (plan criterion C2), with the scale-down order applied.

    With a recorded ``timing_basis`` the time model uses the fits that started
    at or after its ``from_utc``; a family without such fits keeps the model of
    all its fits. The projection from all fits is reported alongside.
    """
    all_fits = measured_fits(index)
    fits = all_fits
    basis = None
    if timing_basis:
        log_path = Path(root) / "logs" / "pilot.log"
        log_times = fit_log_times(log_path.read_text(encoding="utf-8").splitlines())
        fits = measured_fits(index, log_times=log_times, started_from=timing_basis["from_utc"])
        basis = {"from_utc": timing_basis["from_utc"], "fits": int(len(fits)), "all_fits": int(len(all_fits)),
                 "families_without_basis_fits": sorted(set(all_fits["family"]) - set(fits["family"]))}
    record = runner.preflight_record(root, verify=False)
    cities: dict[str, tuple[int, dict[str, dict[str, int]]]] = {}
    for slug, summary in record["cities"].items():
        table = runner.load_segments(root, CITY_BY_SLUG[slug])
        table = table.loc[table["modelled"].astype(str).str.casefold().eq("true")]
        cities[slug] = (int(summary["development_rows"]),
                        {scheme: {str(item.segment): int(item.dwellings) for item in table.loc[table["scheme"].eq(scheme)].itertuples()}
                         for scheme in design.SCHEMES})
    model_all = fit_time_model(all_fits)
    model = {**model_all, **fit_time_model(fits)}
    linear_fits = fit_time_model(fits, fixed_exponent=1.0)
    linear_model = {**fit_time_model(all_fits, fixed_exponent=1.0), **linear_fits}
    primary = _summarise(_projected_days(model, cities))
    linear = _summarise(_projected_days(linear_model, cities))
    every_fit = _summarise(_projected_days(model_all, cities)) if timing_basis else None
    gpu = None if not gpu_ratios else {"ratios": dict(gpu_ratios), **_summarise(_projected_days(model, cities, gpu_ratios))}
    return {
        "method": "measured per-fit times (constant per family and arm, size exponent per family and fit class) "
                  "times the registered fit counts of every city, stage and target",
        "timing_basis": basis, "time_model": model, "cpu_days": primary["days"], "fits": primary["fits"],
        "cpu_days_by_family": primary["by_family"], "within_budget_after": primary["dropped"],
        "projected_days_after_scale_down": primary["after_scale_down"], "linear_sensitivity": linear,
        "all_fits_sensitivity": every_fit, "gpu": gpu, "budget_days": BUDGET_DAYS,
        "gpu_condition_met": primary["days"]["total"] > GPU_TRIGGER_DAYS,
        "note": "A planning estimate: EI fits are assumed to take as long as SAP fits.",
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def ledger_check(root: Path) -> dict[str, Any]:
    ledger = runner.read_ledger(root)
    plan = runner.preflight_record(root)["access_plan"]
    unexpected = [event for event in ledger["events"]
                  if event["stage"] not in ("reproduce", "pilot") or event["city_slug"] not in plan[event["stage"]]
                  or not set(event["targets"]).issubset(plan[event["stage"]][event["city_slug"]]["targets"])]
    return {"events": len(ledger["events"]), "unexpected": len(unexpected),
            "by_stage": pd.Series([event["stage"] for event in ledger["events"]]).value_counts().to_dict()}


def segment_sizes(root: Path, contexts: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Dwellings and building groups of every segment of the pilot schemes in each development pool (label-free).

    ``shared_groups`` counts the segment's building groups that also hold
    dwellings of another segment of the same scheme.
    """
    records = []
    for city, context in contexts.items():
        groups = context["building_group_key"].astype(str)
        for scheme in SEGMENT_SCHEMES:
            modelled = set(_modelled(root, city, scheme))
            labels = context[scheme].astype(str)
            segments_per_group = labels.groupby(groups).nunique()
            for segment in sorted(labels.unique()):
                in_segment = labels.eq(segment)
                segment_groups = pd.Index(groups[in_segment].unique())
                records.append({
                    "city": city, "scheme": scheme, "segment": segment, "modelled": segment in modelled,
                    "dwellings": int(in_segment.sum()), "share": float(in_segment.mean()),
                    "building_groups": int(len(segment_groups)),
                    "shared_groups": int((segments_per_group.loc[segment_groups] > 1).sum()),
                })
    return pd.DataFrame(records)


def _utc(value: pd.Timestamp) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def run_summary(root: Path, index: pd.DataFrame) -> dict[str, Any]:
    """What ran: fits per city and family, the fit window, the ledger events and the hashes of inputs and code."""
    root = Path(root)
    derived = index["derived_from"].astype(str).ne("")
    real = index.loc[~derived].assign(seconds=lambda frame: frame["seconds"].astype(float))
    by_city = (real.groupby(["city", "family"], sort=True)
               .agg(fits=("key", "size"), seconds=("seconds", "sum")).reset_index())
    times = fit_log_times((root / "logs" / "pilot.log").read_text(encoding="utf-8").splitlines())
    ledger = runner.read_ledger(root)
    hashes = {name: sha256_file(root / name)
              for name in ("preflight/preflight_record.json", "pilot/arm_index.csv", runner.LEDGER_NAME)}
    hashes.update({name: sha256_file(design.REPOSITORY_ROOT / name) for name in CODE_FILES})
    return {
        "fits": int(len(real)), "derived_entries": int(derived.sum()), "entries": int(len(index)),
        "devices": sorted(real["device"].unique()), "fit_hours": float(real["seconds"].sum() / 3600),
        "first_fit_start_utc": _utc(times["start"].min()), "last_fit_end_utc": _utc(times["end"].max()),
        "by_city_family": by_city.to_dict("records"),
        "ledger_events": [{key: event.get(key) for key in ("sequence", "stage", "city_slug", "split", "targets", "rows",
                                                          "accessed_at_utc")} for event in ledger["events"]],
        "ledger_head_sha256": ledger["events"][-1]["event_sha256"] if ledger["events"] else None,
        "hashes": hashes,
    }


def device_conditions(reproduce: Mapping[str, Any], device_arm: Mapping[str, Any] | None,
                      projected: Mapping[str, Any]) -> dict[str, Any]:
    """The three conditions of registration §4 under which XGBoost and CatBoost may move to the GPU."""
    families = (device_arm or {}).get("families", {})
    repeats = {family: bool(families.get(family, {}).get("identical")) for family in GPU_FAMILIES}
    return {
        "reproduce_passed_on_cpu": bool(reproduce["passed"]),
        "gpu_repeats_identical": repeats,
        "cpu_projection_above_trigger": bool(projected["gpu_condition_met"]),
        "all_hold": {family: bool(reproduce["passed"] and repeats[family] and projected["gpu_condition_met"])
                     for family in GPU_FAMILIES},
    }


def _fmt(value: float, digits: int = 3) -> str:
    return "–" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{digits}f}"


def _optional_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def gpu_ratios(device_arm: Mapping[str, Any] | None) -> dict[str, float] | None:
    """GPU-to-CPU seconds of the repeated real-arm fits, for the families whose GPU repeats were bit-identical."""
    if not device_arm:
        return None
    ratios = {family: float(result["gpu_to_cpu_seconds"]) for family, result in device_arm.get("families", {}).items()
              if result.get("identical") and result.get("gpu_to_cpu_seconds")}
    return ratios or None


def evaluate_criteria(*, reproduce: Mapping[str, Any], identity_error: float, ledger: Mapping[str, Any],
                      determinism: Mapping[str, Any] | None, tests: Mapping[str, Any] | None,
                      projected: Mapping[str, Any], intervals: pd.DataFrame, record: Mapping[str, Any],
                      independent: Mapping[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Plan criteria C1–C4, each with the evidence it was decided on.

    A recorded independent preflight check (plan Task 11) must also pass for C1.
    """
    tests_ok = bool(tests and tests.get("failed") == 0 and tests.get("errors") == 0 and tests.get("passed", 0) > 0)
    repeat_ok = bool(determinism and determinism.get("identical"))
    independent_ok = independent is None or bool(independent.get("passed"))
    c1 = bool(reproduce["passed"] and identity_error <= 1e-9 and ledger["unexpected"] == 0 and repeat_ok and tests_ok
              and independent_ok)
    precision = intervals.loc[intervals["pool"].eq(design.SOURCE_CITY.slug) & intervals["scheme"].eq("T")
                              & intervals["term"].eq("P_0 - G") & intervals["family"].isin(design.PRIMARY_FAMILIES)]
    widths = precision.set_index("family")["width"]
    c3 = bool(len(widths) == len(design.PRIMARY_FAMILIES) and (widths <= PRECISION_WIDTH + 1e-12).all())
    segments = {slug: (len(record["cities"][slug]["T_modelled_segments"]), float(record["cities"][slug]["T_fallback_share"]))
                for slug in design.PILOT_CITY_SLUGS}
    c4 = all(count >= 2 and share <= MAX_FALLBACK_SHARE for count, share in segments.values())
    days = projected["cpu_days"]
    dropped = ", ".join(projected["within_budget_after"]) or "nothing"
    return {
        "C1": {"met": c1, "evidence": (
            f"reproduce {'passed' if reproduce['passed'] else 'failed'}; decomposition identity error {identity_error:.1e}; "
            f"{ledger['unexpected']} outcome reads outside the access plan; repeated fit "
            f"{'bit-identical' if repeat_ok else 'missing or different'}; tests "
            + (f"{tests.get('passed')} passed, {tests.get('failed')} failed, {tests.get('errors')} errors" if tests else "not recorded")
            + "; independent preflight rerun and ledger-block check "
            + ("not run" if independent is None else "passed" if independent_ok else "failed"))},
        "C2": {"met": bool(projected["projected_days_after_scale_down"] <= BUDGET_DAYS), "evidence": (
            f"CPU projection {days['total']:.1f} days (registered stages {days['registered']:.1f}); "
            f"{projected['projected_days_after_scale_down']:.1f} after dropping {dropped}; budget {BUDGET_DAYS:.0f}")},
        "C3": {"met": c3, "evidence": (
            "widest Westminster T interval of P_0 − G: "
            + (f"{widths.max():.3f} ({widths.idxmax()})" if len(widths) else "missing") + f"; limit {PRECISION_WIDTH:.2f}")},
        "C4": {"met": c4, "evidence": "; ".join(
            f"{CITY_BY_SLUG[slug].name} {count} T segments, fallback {100 * share:.2f}%" for slug, (count, share) in segments.items())},
    }


def write_pilot_report(root: Path = design.STUDY_ROOT) -> Path:
    root = Path(root)
    out = root / "pilot"
    index = arm_index(root)
    contexts = {city: city_context(root, city) for city in sorted(index["city"].unique())}
    frames = assemble(root, index)
    cells = cell_table(root, frames, contexts)
    terms = decomposition(cells.loc[~cells["segment"].isin(["__all__"])])
    curves = pooling_curves(cells.loc[~cells["segment"].isin(["__all__", "__modelled__"])])
    counts = bootstrap_counts(contexts)
    intervals = bootstrap_differences(frames, contexts, counts, root)
    agreement = intervals.loc[intervals["pool"].isin(list(contexts)) & intervals["term"].eq("P_0 - G")].merge(
        terms.loc[terms["segment"].eq("__modelled__"), ["city", "family", "scheme", "net"]],
        left_on=["pool", "family", "scheme"], right_on=["city", "family", "scheme"])
    if agreement.empty or not np.allclose(agreement["estimate"], agreement["net"], rtol=0, atol=1e-12):
        raise ValueError("pooled interval estimates differ from the decomposition of the modelled dwellings")
    features = segment_features(root, index, contexts)
    timings = timing_table(index)
    fold_ratios = fold_time_ratios(index)
    determinism = _optional_json(out / "determinism.json")
    device = _optional_json(out / "device.json")
    device_arm = _optional_json(out / "device_arm.json")
    tests = _optional_json(out / "test_record.json")
    timing_basis = _optional_json(out / "timing_basis.json")
    independent = _optional_json(out / "independent_preflight_check.json")
    projected = projection(root, index, gpu_ratios=gpu_ratios(device_arm), timing_basis=timing_basis)
    ledger = ledger_check(root)
    record = runner.preflight_record(root)
    reproduce = json.loads((root / "reproduce" / "record.json").read_text(encoding="utf-8"))

    identity_error = float(terms["identity_error"].max()) if "identity_error" in terms else float("nan")
    criteria = evaluate_criteria(reproduce=reproduce, identity_error=identity_error, ledger=ledger, determinism=determinism,
                                 tests=tests, projected=projected, intervals=intervals, record=record, independent=independent)
    sizes = segment_sizes(root, contexts)
    run = run_summary(root, index)
    conditions = device_conditions(reproduce, device_arm, projected)
    questions_path = out / OPEN_QUESTIONS
    questions = questions_path.read_text(encoding="utf-8").strip() if questions_path.exists() else None

    for name, frame in (("cells", cells), ("decomposition", terms), ("pooling_curves", curves),
                        ("bootstrap_intervals", intervals), ("segment_features", features), ("timings", timings),
                        ("segment_sizes", sizes), ("fold_time_ratios", fold_ratios)):
        frame.to_csv(out / f"{name}.csv", index=False)
    (out / "projection.json").write_text(json.dumps(projected, indent=2, sort_keys=True), encoding="utf-8")
    summary = {"created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "criteria": criteria,
               "identity_max_error": identity_error, "ledger": ledger, "determinism": determinism, "device": device,
               "device_arm": device_arm, "device_conditions": conditions, "tests": tests, "run": run,
               "independent_preflight_check": independent}
    (out / "pilot_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")

    lines = _report_lines(record, reproduce, cells, terms, curves, intervals, features, timings, projected,
                          ledger, determinism, device, device_arm, criteria, identity_error, contexts,
                          run=run, sizes=sizes, conditions=conditions, questions=questions, fold_ratios=fold_ratios)
    report = out / "pilot_report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {name: sha256_file(out / name) for name in sorted(path.name for path in out.iterdir()
                                                                   if path.is_file() and path.name != "manifest.json")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return report


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _report_lines(record, reproduce, cells, terms, curves, intervals, features, timings, projected, ledger,
                  determinism, device, device_arm, criteria, identity_error, contexts, *, run=None, sizes=None,
                  conditions=None, questions=None, fold_ratios=None) -> list[str]:
    city_names = {slug: CITY_BY_SLUG[slug].name for slug in contexts}
    lines = [
        "# Paper 4 pilot report",
        "",
        f"Registration: `{design.REGISTRATION}`. Pilot plan: `{design.PLAN}`.",
        "Scope: SAP of the Westminster and Solihull development pools, three building-group folds,",
        "schemes T (all registered T arms) and A (G, P_0, P_1, N), five families.",
        "The pilot gives effect sizes descriptively, with 95% building-group bootstrap intervals",
        "(1,000 replicates, seed 42). It gives no hypothesis verdict.",
        "",
        "## Go/no-go criteria",
        "",
    ]
    lines += _table(["Criterion", "Status", "Evidence"],
                    [[name, "met" if item["met"] else "not met", item["evidence"]] for name, item in criteria.items()])
    lines += ["", f"Decomposition identity: largest error {identity_error:.2e}.",
              f"Ledger: {ledger['events']} outcome reads, {ledger['unexpected']} outside the access plan.",
              f"Repeated fit: {'bit-identical' if determinism and determinism.get('identical') else 'not checked or different'}"
              + (f" ({determinism.get('entry')})" if determinism else "") + ".", ""]
    if run:
        lines += ["## What ran", "",
                  f"{run['fits']:,} fits on {', '.join(run['devices']).upper()} and {run['derived_entries']} derived Ridge and "
                  f"Random Forest P_1 reselections ({run['entries']:,} arm entries); {run['fit_hours']:.1f} fit hours, "
                  f"first fit started {run['first_fit_start_utc']}, last fit ended {run['last_fit_end_utc']}.", ""]
        lines += _table(["City", "Family", "Fits", "Fit hours"],
                        [[city_names.get(item["city"], item["city"]), item["family"], str(item["fits"]), _fmt(item["seconds"] / 3600, 2)]
                         for item in run["by_city_family"]])
        lines += ["", f"Outcome reads (hash-chained ledger, head `{run['ledger_head_sha256']}`):", ""]
        lines += _table(["Sequence", "Stage", "City", "Split", "Targets", "Rows", "Accessed (UTC)"],
                        [[str(event["sequence"]), event["stage"], CITY_BY_SLUG[event["city_slug"]].name, event["split"],
                          ", ".join(event["targets"]), f"{event['rows']:,}", str(event["accessed_at_utc"])]
                         for event in run["ledger_events"]])
        lines += ["", "SHA-256 of the pilot's inputs, index and code (`manifest.json` lists every pilot output):", ""]
        lines += _table(["File", "SHA-256"], [[f"`{name}`", f"`{digest}`"] for name, digest in run["hashes"].items()])
        lines += [""]
    lines += ["## Reproduction of the WP1 Westminster fits", ""]
    lines += _table(["Family", "Target", "Params equal", "Largest validation gap", "Largest test gap"],
                    [[item["family"], item["target"], str(item["selected_params"] == item["stored_params"]),
                      f"{item['validation_max_abs_gap']:.1e}", f"{item['test_max_abs_gap']:.1e}"] for item in reproduce["results"]])
    lines += ["", "## Pools and segments", ""]
    rows = []
    for slug, summary in record["cities"].items():
        rows.append([CITY_BY_SLUG[slug].name, f"{summary['development_rows']:,}", f"{summary['confirmation_rows']:,}",
                     ", ".join(summary["T_modelled_segments"]), _fmt(100 * summary["T_fallback_share"], 2) + "%",
                     str(len(summary["A_modelled_segments"])), _fmt(100 * summary["A_fallback_share"], 2) + "%"])
    lines += _table(["City", "Development", "Confirmation", "T segments", "T fallback", "A segments", "A fallback"], rows)
    if sizes is not None:
        lines += ["", "Segments of the development pools (label-free). A shared building group also holds dwellings of "
                  "another segment of the same scheme.", ""]
        lines += _table(["City", "Scheme", "Segment", "Modelled", "Dwellings", "Share", "Building groups", "Shared groups"],
                        [[city_names[item["city"]], item["scheme"], item["segment"], "yes" if item["modelled"] else "fallback",
                          f"{item['dwellings']:,}", _fmt(100 * item["share"], 1) + "%", f"{item['building_groups']:,}",
                          f"{item['shared_groups']:,}"] for _, item in sizes.iterrows()])
    lines += ["", "## Accuracy by segment (SAP, out-of-fold)", ""]
    for city in contexts:
        lines += [f"### {city_names[city]}", ""]
        block = cells.loc[cells["city"].eq(city) & cells["arm"].isin(["G", "P_0", "P_1", "N", "B", "E", "P_0.25"])]
        rows = []
        for (scheme, segment, family), part in block.groupby(["scheme", "segment", "family"], sort=True):
            mae = part.set_index("arm")["MAE"]
            rows.append([scheme, segment.replace("__", ""), family, f"{int(part['dwellings'].iloc[0]):,}"]
                        + [_fmt(mae.get(arm, float("nan"))) for arm in ("G", "P_0", "P_0.25", "P_1", "N", "B", "E")])
        lines += _table(["Scheme", "Segment", "Family", "Dwellings", "G", "P_0", "P_0.25", "P_1", "N", "B", "E"], rows)
        lines += [""]
    lines += ["## Pooled accuracy, all dwellings (SAP, out-of-fold; fallback dwellings take G)", "",
              "`cells.csv` holds these four metrics for every arm in every segment cell.", ""]
    for city in contexts:
        lines += [f"### {city_names[city]}", ""]
        block = cells.loc[cells["city"].eq(city) & cells["segment"].eq("__all__")]
        order = {arm: position for position, arm in enumerate(["G", *DIFFERENCE_ARMS])}
        block = block.assign(order=block["arm"].map(order)).sort_values(["scheme", "family", "order"], kind="stable")
        rows = [[item["scheme"], item["family"], item["arm"], f"{int(item['dwellings']):,}", _fmt(item["MAE"]), _fmt(item["RMSE"]),
                 _fmt(item["R2"]), _fmt(100 * item["serious_error_rate"], 2) + "%"] for _, item in block.iterrows()]
        lines += _table(["Scheme", "Family", "Arm", "Dwellings", "MAE", "RMSE", "R²", "Serious errors"], rows)
        lines += [""]
    lines += ["## Decomposition of P_0 − G (MAE, score points)", ""]
    rows = []
    for _, item in terms.loc[terms["segment"].ne("__all__")].iterrows():
        rows.append([city_names[item["city"]], item["scheme"], str(item["segment"]).replace("__", ""), item["family"],
                     _fmt(item["net"]), _fmt(item.get("tuning", float("nan"))), _fmt(item.get("quantity", float("nan"))),
                     _fmt(item.get("specialisation", float("nan"))), _fmt(item.get("loss_share", float("nan"))),
                     _fmt(item.get("encoding", float("nan")))])
    lines += _table(["City", "Scheme", "Segment", "Family", "Net", "Tuning", "Quantity", "Specialisation", "Loss share", "Encoding"], rows)
    lines += ["", "## Intervals of pooled differences (modelled-segment dwellings)", ""]
    rows = []
    for _, item in intervals.loc[intervals["term"].isin(["P_0 - G", "P_0.25 - G", "B - G", "tuning", "quantity", "specialisation", "encoding"])].iterrows():
        pool = city_names.get(item["pool"], "Both pilot cities")
        rows.append([pool, item["scheme"], item["family"], item["term"], _fmt(item.get("estimate", float("nan"))),
                     f"[{item['low']:.3f}, {item['high']:.3f}]", f"{item['width']:.3f}"])
    lines += _table(["Pool", "Scheme", "Family", "Term", "Estimate", "95% interval", "Width"], rows)
    lines += ["", "## Pooling curves and chosen weights (T: w ∈ {0, 0.1, 0.25, 0.5, 1}; A: w ∈ {0, 1} in the pilot)", ""]
    rows = []
    for (city, family, scheme, segment), block in curves.groupby(["city", "family", "scheme", "segment"], sort=True):
        values = {float(w): mae for w, mae in zip(block["w"], block["MAE"])}
        rows.append([city_names[city], scheme, segment, family]
                    + [_fmt(values.get(w, float("nan"))) for w in design.W_GRIDS["T"]] + [format(block["w_star"].iloc[0], "g")])
    lines += _table(["City", "Scheme", "Segment", "Family", "w=0", "0.1", "0.25", "0.5", "1", "w*"], rows)
    lines += ["", "## Segment features (label-free divergence; relative bias of G on development rows)", ""]
    rows = [[city_names[item["city"]], item["scheme"], item["segment"], item["family"], _fmt(math.exp(item["log_n_s"]), 0),
             _fmt(item["share"]), _fmt(item["input_divergence"]), _fmt(item["relative_bias"])] for _, item in features.iterrows()]
    lines += _table(["City", "Scheme", "Segment", "Family", "n_s (geometric mean over folds)", "Share", "Divergence AUC",
                     "Relative bias"], rows)
    lines += ["", "## Compute", ""]
    rows = [[item["family"], item["arm"], str(int(item["fits"])), _fmt(item["seconds"] / 3600, 2), _fmt(item["seconds"] / item["fits"], 1)]
            for _, item in timings.iterrows()]
    lines += _table(["Family", "Arm", "Fits", "Hours", "Seconds per fit"], rows)
    days = projected["cpu_days"]
    lines += ["", f"Projection method: {projected['method']}. {projected['note']}", ""]
    basis = projected.get("timing_basis")
    if basis:
        lines += [f"Timing basis: the {basis['fits']:,} of {basis['all_fits']:,} fits that started at or after {basis['from_utc']}, "
                  "when the pilot process was opted out of Windows power throttling (`pilot/timing_basis.json` gives the reason)"
                  + (f"; families without such fits keep all their fits: {', '.join(basis['families_without_basis_fits'])}"
                     if basis["families_without_basis_fits"] else "") + ".", ""]
    if fold_ratios is not None and len(fold_ratios):
        lines += ["Westminster fold 0 fit time relative to the same arm entries in folds 1 and 2:", ""]
        lines += _table(["Family", "Entries", "Mean ratio", "Median", "Minimum", "Maximum"],
                        [[item["family"], str(int(item["entries"])), _fmt(item["mean"], 2), _fmt(item["median"], 2),
                          _fmt(item["minimum"], 2), _fmt(item["maximum"], 2)] for _, item in fold_ratios.iterrows()])
        lines += [""]
    rows = [[family, _fmt(entry["exponents"]["full"], 2), _fmt(entry["exponents"]["segment"], 2),
             _fmt(projected["cpu_days_by_family"].get(family, float("nan")), 1)] for family, entry in projected["time_model"].items()]
    lines += _table(["Family", "Size exponent, full-row fits", "Size exponent, segment fits", "Projected CPU days"], rows)
    linear = projected["linear_sensitivity"]
    lines += ["", f"Projected CPU days ({projected['fits']:,} fits): development {days['development']:.1f}, final fits {days['final']:.1f}, "
              f"X1 {days['X1']:.1f}, X2 {days['X2']:.1f}, X3 {days['X3']:.1f}; total {days['total']:.1f} "
              f"(budget {projected['budget_days']:.0f}). Registered scale-down applied: "
              f"{', '.join(projected['within_budget_after']) or 'none'}; {projected['projected_days_after_scale_down']:.1f} days remain.",
              f"Sensitivity, fit time proportional to fitting rows: total {linear['days']['total']:.1f} days; "
              f"{linear['after_scale_down']:.1f} after dropping {', '.join(linear['dropped']) or 'nothing'}."]
    if projected.get("all_fits_sensitivity"):
        every = projected["all_fits_sensitivity"]
        lines += [f"Sensitivity, every pilot fit including throttled ones: total {every['days']['total']:.1f} days; "
                  f"{every['after_scale_down']:.1f} after dropping {', '.join(every['dropped']) or 'nothing'}."]
    if conditions is None:
        lines += [f"GPU condition 3 (CPU projection above {GPU_TRIGGER_DAYS:.0f} days): "
                  f"{'met' if projected['gpu_condition_met'] else 'not met'}."]
    if projected.get("gpu"):
        gpu = projected["gpu"]
        lines += [f"With the families whose two GPU fits were bit-identical moved to the GPU (measured GPU/CPU time ratio "
                  f"{', '.join(f'{family} {ratio:.2f}' for family, ratio in gpu['ratios'].items())}): total {gpu['days']['total']:.1f} days; "
                  f"{gpu['after_scale_down']:.1f} after dropping {', '.join(gpu['dropped']) or 'nothing'}. "
                  "The ratio was measured on one full-row arm and is applied to every fit of the family; "
                  "small segment fits may gain less from the GPU."]
    lines += ["The projection counts every registered fit, including the pilot's SAP fits, which the development stage may "
              "reuse when code and inputs are unchanged by hash (registration §10, step 3)"
              + (f"; the pilot's fits took {run['fit_hours'] / 24:.1f} CPU days." if run else ".")]
    if device or device_arm or conditions:
        lines += ["", "### Device (registration §4)", ""]
    if device:
        lines += ["Synthetic repeat check on the GPU (400 unweighted rows, one grid point, 200 rounds): " + ", ".join(
            f"{family} {'bit-identical' if device.get(family, {}).get('identical') else 'not identical or unavailable'}"
            for family in GPU_FAMILIES) + ". Condition 2 is decided on the real pilot arm below.", ""]
    if device_arm:
        entry = device_arm.get("entry", {})
        city = CITY_BY_SLUG[entry["city"]].name if entry.get("city") in CITY_BY_SLUG else entry.get("city")
        lines += [f"Real pilot arm: {city}, fold {entry.get('fold')}, {entry.get('target')}, {entry.get('scheme')}/{entry.get('segment')} "
                  f"{entry.get('arm')}; per family, one CPU refit and two GPU fits.", ""]
        lines += _table(
            ["Family", "GPU repeats identical", "CPU refit identical to pilot fit", "CPU refit s", "GPU s", "GPU/CPU time",
             "Same grid point as CPU", "Best iteration GPU / CPU", "GPU − CPU gap, max / mean"],
            [[family, "yes" if item["identical"] else "no", "yes" if item["refit_identical_to_cached"] else "no",
              _fmt(item["refit_seconds"], 1), " / ".join(_fmt(value, 1) for value in item["device_seconds"]),
              "–" if item.get("gpu_to_cpu_seconds") is None else _fmt(item["gpu_to_cpu_seconds"], 2),
              "yes" if item["params_equal_to_cached"] else "no", f"{item.get('best_iteration')} / {item.get('cached_best_iteration')}",
              f"{item['max_abs_gap_to_cached']:.3f} / {item['mean_abs_gap_to_cached']:.3f}"]
             for family, item in device_arm.get("families", {}).items()])
        lines += [""]
    if conditions:
        lines += ["Conditions: (1) reproduce passed on CPU: " + ("met" if conditions["reproduce_passed_on_cpu"] else "not met")
                  + "; (2) two GPU fits of the same arm bit-identical: "
                  + ", ".join(f"{family} {'met' if held else 'not met'}" for family, held in conditions["gpu_repeats_identical"].items())
                  + f"; (3) CPU projection above {GPU_TRIGGER_DAYS:.0f} days: "
                  + ("met" if conditions["cpu_projection_above_trigger"] else "not met") + ".",
                  "When all three hold for a family, the registration permits, and does not require, moving it to the GPU. "
                  "The device of each family is then fixed for every arm and stage, and recorded with the gate decision."]
    lines += ["", "## Notes", "",
              "- Effect sizes are descriptive; registered hypotheses are tested only on the sealed confirmation sets.",
              "- The input-divergence AUC uses a 2-fold building-group split by the hash of purpose `divergence`.",
              "- Scheme A runs G, P_0, P_1 and N in the pilot, so its pooling curve has two points."]
    lines += ["", "## Open questions for the author", ""]
    lines += [questions] if questions else ["None recorded."]
    return lines
