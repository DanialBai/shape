"""Paper 4 segment pooling study: freeze, the one-time unsealing and evaluation.

Registration §8–§10, steps 7–9; gate decision §16.

- **Freeze** (step 7). Everything the evaluation uses is fixed and hashed before any
  confirmation outcome is read:
  - every final-fit confirmation prediction, including the P_{w*} assembly from the
    frozen w* table;
  - the confirmation-cell features for H6;
  - the code, the inputs, the rule and the w* table.

  It also writes the unsealing access plan.
- **Unseal** (step 8). The loader refuses unless the freeze verifies and the author's
  confirmation is on record (``access_plans/unseal_authorisation.json``, bound to the
  freeze's hash). It reads SAP and EI of Q_c (five cities) and of the Westminster test
  partition once, through the ledgered loader. After the freeze the access ledger may
  grow only by these reads.
- **Evaluate** (step 9).
  - The registered metrics and the decomposition on the confirmation sets.
  - H1–H6, with building groups resampled within city (1,000 replicates, seed 42) and
    percentile intervals.
  - The primary pool is the five external cities, for scheme T and SAP. EI is
    secondary; the Westminster test partition is reported separately as previously
    read.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from property_energy.data_prep.cities import CITY_BY_SLUG
from property_energy.data_prep.reporting import sha256_file
from property_energy.modeling import paper4_analysis as analysis
from property_energy.modeling import paper4_design as design
from property_energy.modeling import paper4_develop as develop
from property_energy.modeling import paper4_dispatch as dispatch
from property_energy.modeling import paper4_runner as runner
from property_energy.modeling import paper4_training as training

FIVE_CITY_POOL: tuple[str, ...] = tuple(city.slug for city in design.EXTERNAL_CITIES)
WESTMINSTER = design.SOURCE_CITY.slug
W_STAR_ARM = "P_w*"
CONFIRM_ARMS: tuple[str, ...] = (*develop.REGISTERED_ARMS, W_STAR_ARM)
TREE_FAMILIES: tuple[str, ...] = design.TREE_FAMILIES
FREEZE_DIR = "freeze"
CODE_MODULES: tuple[str, ...] = (*dispatch.CODE_MODULES, "paper4_develop", "paper4_confirm", "paper4_analysis")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def code_hashes() -> dict[str, str]:
    package = Path(training.__file__).resolve().parent
    return {name: sha256_file(package / f"{name}.py") for name in CODE_MODULES}


# ---------------------------------------------------------------------------
# Confirmation rows and outcome-blind predictions
# ---------------------------------------------------------------------------


def confirmation_rows(root: Path, city: str) -> pd.DataFrame:
    rows = runner.load_rows(root, CITY_BY_SLUG[city])
    return rows.loc[rows["role"].isin(dispatch.CONFIRMATION_ROLES)].reset_index(drop=True)


def prediction_tables(root: Path, index: pd.DataFrame, cache_dir: Path, w_star: pd.DataFrame) -> dict[tuple[str, str, str], pd.DataFrame]:
    """Per (city, target, family): every final arm's operational predictions on the confirmation rows.

    Columns ``<scheme>|P_w*`` assemble, segment by segment, the P_w arm the frozen w*_s names (T and A).
    """
    tables: dict[tuple[str, str, str], pd.DataFrame] = {}
    for (city, target, family), block in index.groupby(["city", "target", "family"], sort=True):
        rows = confirmation_rows(root, city)
        table = pd.DataFrame(index=pd.Index(rows["split_row_id"].astype(str), name="split_row_id"))
        for _, entry in block.iterrows():
            result = training.load_result(cache_dir, entry["key"])
            if result is None:
                raise ValueError(f"cache entry {entry['key']} is missing")
            name = develop.column(entry["scheme"], entry["arm"])
            series = result.series(dispatch.CONFIRMATION)
            if name not in table:
                table[name] = np.nan
            if table.loc[series.index, name].notna().any():
                raise ValueError(f"{city} {target} {family} {name}: a confirmation row was predicted twice")
            table.loc[series.index, name] = series.to_numpy()
        segments = rows.set_index("split_row_id")
        chosen = w_star.loc[w_star["city"].eq(city) & w_star["target"].eq(target) & w_star["family"].eq(family)]
        for scheme in develop.CURVE_SCHEMES:
            assembled = pd.Series(np.nan, index=table.index)
            for _, item in chosen.loc[chosen["scheme"].eq(scheme)].iterrows():
                source = develop.column(scheme, develop.w_label(float(item["w_star"])))
                if source not in table:
                    continue
                in_segment = segments.loc[table.index, scheme].eq(item["segment"]).to_numpy()
                assembled[in_segment] = table.loc[in_segment, source].to_numpy()
            if assembled.notna().any():
                table[develop.column(scheme, W_STAR_ARM)] = assembled
        tables[(city, target, family)] = table
    return tables


def long_predictions(tables: Mapping[tuple[str, str, str], pd.DataFrame]) -> pd.DataFrame:
    frames = []
    for (city, target, family), table in tables.items():
        stacked = table.stack().rename("prediction").reset_index().rename(columns={"level_1": "column"})
        stacked.insert(0, "family", family)
        stacked.insert(0, "target", target)
        stacked.insert(0, "city", city)
        frames.append(stacked)
    return pd.concat(frames, ignore_index=True)


def tables_from_long(frame: pd.DataFrame) -> dict[tuple[str, str, str], pd.DataFrame]:
    tables = {}
    for (city, target, family), block in frame.groupby(["city", "target", "family"], sort=True):
        tables[(city, target, family)] = block.pivot(index="split_row_id", columns="column", values="prediction")
    return tables


# ---------------------------------------------------------------------------
# Confirmation-cell features (H6), from the final fits only
# ---------------------------------------------------------------------------


def _final_divergence_job(root: Path, city: str, scheme: str, segment: str) -> dict[str, Any]:
    rows, features, _, _ = dispatch.city_inputs(root, "develop", city)
    fitting = rows.loc[design.fold_roles(rows, None)["fitting"]]
    labels = fitting[scheme].to_numpy(dtype=object)
    divergence = analysis.input_divergence(
        features.loc[fitting["split_row_id"]], labels, fitting["building_group_key"],
        city_code=CITY_BY_SLUG[city].code, scheme=scheme, segment=segment,
    )
    n_s = int((labels == segment).sum())
    return {"city": city, "scheme": scheme, "segment": segment, "n_s": n_s, "log_n_s": float(np.log(n_s)),
            "share": n_s / len(fitting), "input_divergence": divergence}


def confirmation_features(root: Path, index: pd.DataFrame, cache_dir: Path, *, n_jobs: int = -1) -> pd.DataFrame:
    """Size, share and divergence from the final fitting rows; relative bias of the final G on the flagged rows."""
    from joblib import Parallel, delayed

    modelled = {(city, scheme): develop.modelled_segments(root, city, scheme)
                for city in sorted(index["city"].unique()) for scheme in design.SCHEMES}
    jobs = [(city, scheme, segment) for (city, scheme), segments in sorted(modelled.items()) for segment in segments]
    label_free = pd.DataFrame(Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_final_divergence_job)(root, city, scheme, segment) for city, scheme, segment in jobs))
    records = []
    for _, entry in index.loc[index["arm"].eq("G") & index["scheme"].isin(["*", ""])].iterrows():
        city, target, family = entry["city"], entry["target"], entry["family"]
        rows, _, outcomes, _ = dispatch.city_inputs(root, "develop", city)
        context = rows.set_index("split_row_id")
        result = training.load_result(cache_dir, entry["key"])
        development = pd.Series(result.operational("development"), index=result.row_ids["development"])
        residual = development - outcomes.loc[development.index, target]
        scale = float(residual.abs().mean())
        for scheme in design.SCHEMES:
            labels = context.loc[development.index, scheme]
            for segment in modelled[(city, scheme)]:
                in_segment = labels.eq(segment).to_numpy()
                if in_segment.any():
                    records.append({"city": city, "target": target, "family": family, "scheme": scheme, "segment": segment,
                                    "relative_bias": float(abs(residual[in_segment].mean()) / scale)})
    return pd.DataFrame(records).merge(label_free, on=["city", "scheme", "segment"], how="left")


# ---------------------------------------------------------------------------
# Freeze (step 7)
# ---------------------------------------------------------------------------


def unseal_access_plan(root: Path) -> dict[str, Any]:
    plan: dict[str, Any] = {
        "stage": "unseal",
        "registration_step": "§10 step 8",
        "preflight_record_sha256": sha256_file(Path(root) / "preflight" / "preflight_record.json"),
        "cities": {},
    }
    for spec in design.ALL_CITIES:
        rows = confirmation_rows(root, spec.slug)
        plan["cities"][spec.slug] = {"targets": list(design.TARGETS), "rows_sha256": runner.ids_sha256(sorted(rows["split_row_id"].astype(str))),
                                     "rows": int(len(rows)), "roles": sorted(set(rows["role"]))}
    return plan


def freeze(root: Path, *, cache_dir: Path | None = None, n_jobs: int = -1) -> Path:
    """Hash every input of the evaluation and write the unsealing access plan; nothing may change afterwards."""
    root = Path(root)
    cache_dir = Path(cache_dir) if cache_dir is not None else root / "cache_hpc"
    folder = root / FREEZE_DIR
    if (folder / "freeze.json").exists():
        raise FileExistsError("the study is already frozen")
    if not (root / "rule" / "manifest.json").exists():
        raise PermissionError("freeze needs the frozen rule (registration §10 step 5)")
    folder.mkdir(parents=True, exist_ok=True)
    index = develop.read_index(root, "final")
    w_star = pd.read_csv(root / "rule" / "w_star.csv", dtype={"segment": str})
    tables = prediction_tables(root, index, cache_dir, w_star)
    predictions = long_predictions(tables)
    predictions.to_parquet(folder / "confirmation_predictions.parquet", index=False)
    features = confirmation_features(root, index, cache_dir, n_jobs=n_jobs)
    features.to_csv(folder / "confirmation_features.csv", index=False)
    plan_path = root / runner.ACCESS_PLANS_DIR / "unseal.json"
    if plan_path.exists():
        raise FileExistsError(f"{plan_path} already exists")
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(unseal_access_plan(root), indent=2, sort_keys=True), encoding="utf-8")
    files = ["freeze/confirmation_predictions.parquet", "freeze/confirmation_features.csv", "final/arm_index.csv",
             "rule/manifest.json", "rule/rule.json", "rule/w_star.csv", "access_plans/unseal.json",
             "develop/development_summary.json", "develop/arm_index.csv", "develop/segment_features.csv"]
    record = {
        "frozen_at_utc": _now(),
        "registration": "§10 step 7",
        "versions": training.library_versions(),
        "training_code_sha256": training.code_sha256(),
        "code_sha256": code_hashes(),
        "inputs": dispatch.input_hashes(root, "develop", [spec.slug for spec in design.ALL_CITIES]),
        "files": {name: sha256_file(root / name) for name in files},
        "predictions": int(len(predictions)),
    }
    path = folder / "freeze.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    return path


def ledger_events_after(root: Path, head: str) -> list[dict[str, Any]]:
    """The access-ledger events appended after ``head``; reading the ledger verifies its hash chain."""
    events = runner.read_ledger(root)["events"]
    if head == runner.ZERO_HASH:
        return list(events)
    positions = [number for number, event in enumerate(events) if event["event_sha256"] == head]
    if not positions:
        raise ValueError("the frozen ledger head is not in the access ledger")
    return events[positions[0] + 1:]


def verify_freeze(root: Path) -> dict[str, Any]:
    """Raise unless every frozen file, the code, the versions and the inputs still match the freeze.

    The access ledger may grow after the freeze only through the unsealing (§10 step 8): the frozen head must
    still be in the hash chain, and every later event must be a read of stage ``unseal``.
    """
    root = Path(root)
    record = json.loads((root / FREEZE_DIR / "freeze.json").read_text(encoding="utf-8"))
    problems = [name for name, digest in record["files"].items() if sha256_file(root / name) != digest]
    if training.library_versions() != record["versions"] or training.code_sha256() != record["training_code_sha256"]:
        problems.append("training code or library versions")
    if code_hashes() != record["code_sha256"]:
        problems.append("Paper 4 code")
    frozen = dict(record["inputs"])
    head = frozen.pop("ledger_head", None)
    current = dispatch.input_hashes(root, "develop", [spec.slug for spec in design.ALL_CITIES])
    current.pop("ledger_head", None)
    if current != frozen:
        problems.append("inputs (preflight record or development extracts)")
    if head is not None:
        try:
            later = ledger_events_after(root, head)
        except ValueError:
            problems.append("access ledger (broken chain or frozen head missing)")
        else:
            if any(event.get("stage") != "unseal" for event in later):
                problems.append("access ledger (an outcome read other than the unsealing followed the freeze)")
    if problems:
        raise ValueError("the freeze does not verify: " + ", ".join(problems))
    return record


# ---------------------------------------------------------------------------
# Unseal (step 8)
# ---------------------------------------------------------------------------


def authorise_unseal(root: Path, confirmation: str) -> Path:
    """Record the author's confirmation of the one-time unsealing, bound to the verified freeze."""
    root = Path(root)
    text = confirmation.strip()
    if not text:
        raise ValueError("the author's confirmation must be quoted")
    path = root / runner.ACCESS_PLANS_DIR / runner.UNSEAL_AUTHORISATION
    if path.exists():
        raise FileExistsError(f"{path} already exists")
    verify_freeze(root)
    record = {"stage": "unseal", "registration_step": "§10 step 8", "author_confirmation": text,
              "recorded_at_utc": _now(), "freeze_sha256": sha256_file(root / FREEZE_DIR / "freeze.json")}
    path.write_text(json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return path


def stage_unseal(root: Path) -> Path:
    """Read SAP and EI of every confirmation set once, after the freeze verifies."""
    root = Path(root)
    authorisation = root / runner.ACCESS_PLANS_DIR / runner.UNSEAL_AUTHORISATION
    if not runner.stage_authorised(root, "unseal") or not authorisation.exists():
        raise PermissionError("unsealing waits for the author's confirmation after the freeze")
    if json.loads(authorisation.read_text(encoding="utf-8")).get("freeze_sha256") != sha256_file(root / FREEZE_DIR / "freeze.json"):
        raise PermissionError("the author's confirmation names another freeze")
    if (root / "unseal" / "read_record.json").exists():
        raise FileExistsError("the confirmation outcomes have already been unsealed")
    freeze_record = verify_freeze(root)
    record: dict[str, Any] = {"stage": "unseal", "created_at_utc": _now(),
                              "freeze_sha256": sha256_file(root / FREEZE_DIR / "freeze.json"),
                              "authorisation_sha256": sha256_file(authorisation),
                              "frozen_at_utc": freeze_record["frozen_at_utc"], "cities": {}}
    for spec in design.ALL_CITIES:
        rows = confirmation_rows(root, spec.slug)
        outcomes = runner.read_outcomes(root, stage="unseal", city=spec, rows=rows)
        record["cities"][spec.slug] = {"rows": int(len(outcomes)), "targets": list(outcomes.columns),
                                       "extract_sha256": sha256_file(runner._outcome_cache(root, "unseal", spec))}
    path = root / "unseal" / "read_record.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Evaluate (step 9)
# ---------------------------------------------------------------------------


def confirmation_contexts(root: Path) -> dict[str, pd.DataFrame]:
    result = {}
    for spec in design.ALL_CITIES:
        rows = confirmation_rows(root, spec.slug)
        outcomes = runner.read_outcomes(root, stage="unseal", city=spec, rows=rows)
        context = rows.set_index("split_row_id").loc[:, ["building_group_key", *design.SCHEMES]].copy()
        for target in design.TARGETS:
            context[target] = outcomes.loc[context.index, target].to_numpy(dtype=float)
        result[spec.slug] = context
    return result


def pooled_terms(tables: Mapping[tuple[str, str, str], pd.DataFrame], contexts_: Mapping[str, pd.DataFrame],
                 modelled: Mapping[tuple[str, str], Sequence[str]], counts: Mapping[str, np.ndarray],
                 pools: Mapping[str, Sequence[str]], *, schemes: Sequence[str] = design.SCHEMES) -> pd.DataFrame:
    """Pooled MAE differences over modelled dwellings with percentile intervals, per pool, target, family and scheme."""
    records = []
    families = sorted({family for _, _, family in tables})
    for target in design.TARGETS:
        for family in families:
            for scheme in schemes:
                quantities: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
                for city, context in contexts_.items():
                    table = tables.get((city, target, family))
                    if table is None:
                        continue
                    labels = context.loc[table.index, scheme].to_numpy(dtype=object)
                    mask = np.isin(labels, list(modelled.get((city, scheme), ())))
                    index = table.index[mask]
                    if not len(index):
                        continue
                    codes = analysis._group_codes(context, index)
                    y = context.loc[index, target].to_numpy(dtype=float)
                    for arm in ("G", *CONFIRM_ARMS):
                        name = "G" if arm == "G" else develop.column(scheme, arm)
                        if name not in table:
                            continue
                        values = table.loc[index, name].to_numpy(dtype=float)
                        if np.isnan(values).any():
                            continue
                        quantities.setdefault(arm, {})[city] = (codes, np.abs(values - y))
                for pool, members in pools.items():
                    subset = {arm: {city: data for city, data in per_city.items() if city in members}
                              for arm, per_city in quantities.items()}
                    subset = {arm: per_city for arm, per_city in subset.items() if set(per_city) == set(members)}
                    if "G" not in subset:
                        continue
                    point = {arm: analysis._pooled_mae(per_city) for arm, per_city in subset.items()}
                    replicates = analysis.bootstrap_mae(contexts_, counts, subset)
                    terms = {**analysis._difference_terms(point)}
                    replicate_terms = {**analysis._difference_terms(replicates)}
                    if {W_STAR_ARM, "P_0", "G"}.issubset(point):
                        terms["w_star_gap"] = point[W_STAR_ARM] - min(point["P_0"], point["G"])
                        replicate_terms["w_star_gap"] = replicates[W_STAR_ARM] - np.minimum(replicates["P_0"], replicates["G"])
                    for term, estimate in terms.items():
                        low, high = analysis.interval(replicate_terms[term])
                        records.append({"pool": pool, "target": target, "family": family, "scheme": scheme, "term": term,
                                        "estimate": float(estimate), "low": low, "high": high,
                                        "dwellings": int(sum(len(errors) for _, errors in subset["G"].values()))})
    return pd.DataFrame(records)


def _term(terms: pd.DataFrame, family: str, term: str, *, pool: str, target: str, scheme: str = "T") -> pd.Series:
    row = terms.loc[terms["pool"].eq(pool) & terms["target"].eq(target) & terms["scheme"].eq(scheme)
                    & terms["family"].eq(family) & terms["term"].eq(term)]
    if row.empty:
        raise ValueError(f"missing term {term} for {family} ({pool}, {target}, {scheme})")
    return row.iloc[0]


def hypotheses_h1_h4(terms: pd.DataFrame, *, pool: str = "five_city", target: str = "SAP") -> dict[str, Any]:
    delta = design.DELTA
    result: dict[str, Any] = {}
    ridge = _term(terms, "ridge", "P_0 - G", pool=pool, target=target)
    result["H1"] = {"met": bool(ridge["estimate"] < -delta and ridge["high"] < 0),
                    "ridge": {"estimate": ridge["estimate"], "high": ridge["high"]}}
    h2 = {family: _term(terms, family, "P_0 - G", pool=pool, target=target) for family in TREE_FAMILIES}
    result["H2"] = {"met": bool(all(row["low"] > -delta for row in h2.values())),
                    "families": {family: {"estimate": row["estimate"], "low": row["low"]} for family, row in h2.items()}}
    specialisation = {family: _term(terms, family, "specialisation", pool=pool, target=target) for family in design.PRIMARY_FAMILIES}
    quantity = {family: _term(terms, family, "quantity", pool=pool, target=target) for family in TREE_FAMILIES}
    result["H3"] = {
        "met": bool(all(row["high"] < 0 for row in specialisation.values()) and all(row["low"] > 0 for row in quantity.values())),
        "specialisation": {family: {"estimate": row["estimate"], "high": row["high"]} for family, row in specialisation.items()},
        "quantity": {family: {"estimate": row["estimate"], "low": row["low"]} for family, row in quantity.items()},
    }
    gaps = {family: _term(terms, family, "w_star_gap", pool=pool, target=target) for family in design.PRIMARY_FAMILIES}
    result["H4"] = {"met": bool(all(row["high"] < delta for row in gaps.values())),
                    "families": {family: {"estimate": row["estimate"], "high": row["high"]} for family, row in gaps.items()}}
    return result


def compact_bootstrap_counts(contexts_: Mapping[str, pd.DataFrame], replicates: int = design.BOOTSTRAP_REPLICATES) -> dict[str, np.ndarray]:
    """The resampling of :func:`paper4_analysis.bootstrap_counts` (same generator, same order) stored as uint8.

    The development pools hold tens of thousands of building groups per city, so
    float64 counts for 1,000 replicates would need gigabytes.
    """
    rng = np.random.default_rng(design.BOOTSTRAP_SEED)
    groups = {city: pd.Index(context["building_group_key"].astype(str).unique()) for city, context in contexts_.items()}
    counts = {city: np.zeros((replicates, len(index)), dtype=np.uint8) for city, index in groups.items()}
    for replicate in range(replicates):
        for city in sorted(contexts_):
            size = len(groups[city])
            drawn = np.bincount(rng.integers(0, size, size=size), minlength=size)
            if drawn.max() > 255:
                raise OverflowError("a building group was drawn more than 255 times")
            counts[city][replicate] = drawn
    return counts


def replicate_mae(counts: np.ndarray, codes: np.ndarray, errors: np.ndarray) -> np.ndarray:
    """Replicate MAEs of one city's rows from its compact counts, using only the groups the rows touch."""
    groups, inverse = np.unique(codes, return_inverse=True)
    sums = np.bincount(inverse, weights=errors)
    rows = np.bincount(inverse).astype(float)
    block = counts[:, groups].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (block @ sums) / (block @ rows)


def w_star_choice(stacked: np.ndarray, grid: Sequence[float]) -> np.ndarray:
    """Per row, the w with the lowest MAE; ties go to the larger w (the grid is ascending)."""
    best = np.nanmin(stacked, axis=1, keepdims=True)
    choice = np.where(stacked == best, np.arange(len(grid)), -1).max(axis=1)
    values = np.asarray(grid, dtype=float)[np.clip(choice, 0, None)]
    values[choice < 0] = np.nan
    return values


def h5(root: Path, *, cache_dir: Path, target: str = "SAP") -> dict[str, Any]:
    """Spearman(w*_s, log n_s) over the T and A development cells of six cities, per primary family, with its bootstrap.

    w* is recomputed in every replicate on the resampled building groups; log n_s, a
    label-free design quantity of the segment, is held fixed.
    """
    index = develop.read_index(root, "develop")
    index = index.loc[index["target"].eq(target) & index["family"].isin(design.PRIMARY_FAMILIES)]
    contexts_ = develop.contexts(root)
    tables = develop.oof_tables(index, contexts_, cache_dir)
    features = pd.read_csv(Path(root) / "develop" / "segment_features.csv", dtype={"segment": str})
    counts = compact_bootstrap_counts(contexts_)
    result: dict[str, Any] = {"met": True, "families": {}}
    for family in design.PRIMARY_FAMILIES:
        estimates, replicate_w = [], []
        sizes = []
        for (city, _, cell_family), table in tables.items():
            if cell_family != family:
                continue
            context = contexts_[city]
            for scheme in develop.CURVE_SCHEMES:
                for segment in develop.modelled_segments(root, city, scheme):
                    mask = context.loc[table.index, scheme].eq(segment).to_numpy()
                    index_rows = table.index[mask]
                    codes = analysis._group_codes(context, index_rows)
                    y = context.loc[index_rows, target].to_numpy(dtype=float)
                    grid = design.W_GRIDS[scheme]
                    errors = {w: np.abs(table.loc[index_rows, develop.column(scheme, develop.w_label(w))].to_numpy(dtype=float) - y)
                              for w in grid}
                    point = {w: float(errors[w].mean()) for w in grid}
                    estimates.append(min(grid, key=lambda w: (point[w], -w)))
                    stacked = np.column_stack([replicate_mae(counts[city], codes, errors[w]) for w in grid])
                    replicate_w.append(w_star_choice(stacked, grid))
                    size = features.loc[features["city"].eq(city) & features["scheme"].eq(scheme) & features["segment"].eq(segment), "log_n_s"]
                    sizes.append(float(size.iloc[0]))
        sizes_array = np.asarray(sizes)
        point_rho = float(spearmanr(estimates, sizes_array).correlation)
        replicate_matrix = np.column_stack(replicate_w)
        rhos = np.array([spearmanr(row, sizes_array).correlation for row in replicate_matrix])
        upper = float(np.nanpercentile(rhos, 97.5))
        result["families"][family] = {"spearman": point_rho, "upper_97_5": upper, "cells": len(estimates), "met": bool(upper < 0)}
        result["met"] = result["met"] and upper < 0
    return result


def h6(tables: Mapping[tuple[str, str, str], pd.DataFrame], contexts_: Mapping[str, pd.DataFrame],
       modelled: Mapping[tuple[str, str], Sequence[str]], counts: Mapping[str, np.ndarray], rule: Mapping[str, Any],
       features: pd.DataFrame, *, target: str = "SAP", cities: Sequence[str] = FIVE_CITY_POOL) -> dict[str, Any]:
    """AUC of the frozen rule's scores against confirmation net < 0 over the five-city T, A, TA and F cells."""
    cells = []
    for city in cities:
        context = contexts_[city]
        for family in design.PRIMARY_FAMILIES:
            table = tables.get((city, target, family))
            if table is None:
                continue
            for scheme in develop.RULE_SCHEMES:
                for segment in modelled.get((city, scheme), ()):
                    mask = context.loc[table.index, scheme].eq(segment).to_numpy()
                    rows = table.index[mask]
                    if not len(rows) or develop.column(scheme, "P_0") not in table:
                        continue
                    p0 = table.loc[rows, develop.column(scheme, "P_0")].to_numpy(dtype=float)
                    if np.isnan(p0).any():
                        continue
                    codes = analysis._group_codes(context, rows)
                    y = context.loc[rows, target].to_numpy(dtype=float)
                    g = table.loc[rows, "G"].to_numpy(dtype=float)
                    cells.append({"city": city, "family": family, "scheme": scheme, "segment": segment,
                                  "quantities": {"P_0": {city: (codes, np.abs(p0 - y))}, "G": {city: (codes, np.abs(g - y))}}})
    data = pd.DataFrame([{key: value for key, value in cell.items() if key != "quantities"} for cell in cells])
    data = data.merge(features.loc[features["target"].eq(target)], on=["city", "family", "scheme", "segment"], how="left")
    scores = develop.rule_scores(rule, data)
    nets, replicate_nets = [], []
    for cell in cells:
        point = {arm: analysis._pooled_mae(per_city) for arm, per_city in cell["quantities"].items()}
        replicates = analysis.bootstrap_mae(contexts_, counts, cell["quantities"])
        nets.append(point["P_0"] - point["G"])
        replicate_nets.append(replicates["P_0"] - replicates["G"])
    helps = (np.asarray(nets) < 0).astype(int)
    auc = float(roc_auc_score(helps, scores)) if len(set(helps)) == 2 else float("nan")
    matrix = (np.column_stack(replicate_nets) < 0).astype(int)
    aucs = np.array([roc_auc_score(row, scores) if len(set(row)) == 2 else np.nan for row in matrix])
    low = float(np.nanpercentile(aucs, 2.5))
    return {"auc": auc, "low_2_5": low, "cells": int(len(cells)), "helps_share": float(helps.mean()), "met": bool(low > 0.5)}


def evaluate(root: Path, *, cache_dir: Path | None = None) -> Path:
    """The registered confirmation metrics, decomposition terms and H1–H6 (no other verdict)."""
    root = Path(root)
    cache_dir = Path(cache_dir) if cache_dir is not None else root / "cache_hpc"
    verify_freeze(root)
    if not (root / "unseal" / "read_record.json").exists():
        raise PermissionError("evaluation follows the one-time unsealing")
    predictions = pd.read_parquet(root / FREEZE_DIR / "confirmation_predictions.parquet")
    tables = tables_from_long(predictions)
    contexts_ = confirmation_contexts(root)
    modelled = {(city, scheme): develop.modelled_segments(root, city, scheme) for city in contexts_ for scheme in design.SCHEMES}
    cells = develop.cell_table(tables, contexts_, modelled, arms_list=CONFIRM_ARMS)
    decomp = develop.decomposition(cells)
    counts = analysis.bootstrap_counts(contexts_)
    pools = {"five_city": FIVE_CITY_POOL, "westminster": (WESTMINSTER,)}
    terms = pooled_terms(tables, contexts_, modelled, counts, pools)
    rules = json.loads((root / "rule" / "rule.json").read_text(encoding="utf-8"))
    features = pd.read_csv(root / FREEZE_DIR / "confirmation_features.csv", dtype={"segment": str})
    hypotheses = {
        "primary": {**hypotheses_h1_h4(terms, pool="five_city", target="SAP"),
                    "H5": h5(root, cache_dir=cache_dir, target="SAP"),
                    "H6": h6(tables, contexts_, modelled, counts, rules["SAP"], features, target="SAP")},
        "secondary_EI": {**hypotheses_h1_h4(terms, pool="five_city", target="EI"),
                         "H5": h5(root, cache_dir=cache_dir, target="EI"),
                         "H6": h6(tables, contexts_, modelled, counts, rules["EI"], features, target="EI")},
        "westminster": "previously read secondary set: descriptive terms only, in pooled_terms.csv (pool 'westminster')",
    }
    folder = root / "evaluate"
    folder.mkdir(parents=True, exist_ok=True)
    cells.to_csv(folder / "cells.csv", index=False)
    decomp.to_csv(folder / "decomposition.csv", index=False)
    terms.to_csv(folder / "pooled_terms.csv", index=False)
    path = folder / "hypotheses.json"
    path.write_text(json.dumps({"created_at_utc": _now(), "delta": design.DELTA, **hypotheses}, indent=2, sort_keys=True, default=float),
                    encoding="utf-8")
    return path
