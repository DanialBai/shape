"""Paper 4 segment pooling study: the development stage on the coordinator.

Registration §6, §7 and §10 steps 4–5; gate decision §16; HPC plan §3.5.

- **Assembly.** Every fit of a dispatched stage is read from the cluster cache
  (``cache_hpc/``). Each record's code hash and library versions must equal the
  stage manifest's. Ridge and Random Forest P_1 are derived here by re-selecting
  G's candidates on the segment's development rows, as in the pilot. Nothing is
  fitted; a missing key stops the assembly.
- **Development analysis.** Accuracy is computed from out-of-fold operational
  predictions on the development pools:
  - cells, decomposition and pooling curves with w*;
  - segment features: size, share, input divergence and relative bias;
  - the decision rule's leave-one-city-out AUC.
- **Rule and freeze.** The rule fitted on all development cells and the w* table
  are frozen with their hashes before the final fits (§7.5).

No outcome is read beyond the ledgered development extracts, and no hypothesis
verdict is given here (§10 step 9).
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from property_energy.data_prep.cities import CITY_BY_SLUG
from property_energy.data_prep.reporting import sha256_file
from property_energy.modeling import paper4_analysis as analysis
from property_energy.modeling import paper4_design as design
from property_energy.modeling import paper4_dispatch as dispatch
from property_energy.modeling import paper4_runner as runner
from property_energy.modeling import paper4_training as training

INDEX_FIELDS: tuple[str, ...] = dispatch.TASK_FIELDS
ASSEMBLY_PATHS: Mapping[str, str] = {
    "develop": "develop/arm_index.csv",
    "explore": "explore/arm_index_x1_x3.csv",
    "explore_x2": "explore/arm_index_x2.csv",
    "final": "final/arm_index.csv",
}
REGISTERED_ARMS: tuple[str, ...] = ("P_0", "P_0.1", "P_0.25", "P_0.5", "P_1", "N", "B", "E")
CURVE_SCHEMES: tuple[str, ...] = ("T", "A")
RULE_FEATURES: tuple[str, ...] = ("log_n_s", "share", "input_divergence", "relative_bias")
RULE_SCHEMES: tuple[str, ...] = design.SCHEMES


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Assembly of cluster fits
# ---------------------------------------------------------------------------


def receipts_by_key(root: Path, stage: str) -> dict[str, dict[str, Any]]:
    """The producing receipt of every key (the first fit that was not a cache hit)."""
    table = dispatch.read_receipts(Path(root) / "hpc" / stage)
    if table.empty:
        return {}
    produced = table.loc[~table["from_cache"].astype(bool)]
    return {row["key"]: dict(row) for _, row in produced.drop_duplicates("key").iterrows()}


def derived_key(global_key: str, development_ids: Iterable[str], evaluation_ids: Iterable[str]) -> str:
    """The pilot's key of a re-selected P_1 (``paper4_runner.stage_pilot``)."""
    blob = f"{global_key}|reselect|{runner.ids_sha256(development_ids)}|{runner.ids_sha256(evaluation_ids)}"
    return sha256(blob.encode("utf-8")).hexdigest()


def _record_matches(cache_dir: Path, key: str, manifest: Mapping[str, Any]) -> bool:
    record = json.loads((Path(cache_dir) / key[:2] / key / "record.json").read_text(encoding="utf-8"))
    payload = record.get("payload", {})
    return (record.get("key") == key and payload.get("code_sha256") == manifest["training_code_sha256"]
            and payload.get("versions") == manifest["versions"] and record.get("device") == "cpu")


def assemble(root: Path, stage: str, *, cache_dir: Path | None = None) -> Path:
    """Write the stage's arm index from the cluster cache; derive Ridge and Random Forest P_1; fit nothing."""
    root = Path(root)
    cache_dir = Path(cache_dir) if cache_dir is not None else root / "cache_hpc"
    manifest = dispatch.read_manifest(root / "hpc" / stage / "manifest.json")
    receipts = receipts_by_key(root, stage)
    entries: list[dict[str, Any]] = []
    missing: list[str] = []
    for task in dispatch.stage_tasks(root, stage, manifest["scope"]):
        fields = {name: task.entry.get(name, "") for name in INDEX_FIELDS}
        if task.kind == "fit":
            key = task.cache_key()
            result = training.load_result(cache_dir, key)
            if result is None:
                missing.append(key)
                continue
            if not _record_matches(cache_dir, key, manifest):
                raise ValueError(f"cache record {key} was fitted with other code or library versions")
            receipt = receipts.get(key, {})
            entries.append({**fields, **runner._entry_fields(result, task.request, True), "derived_from": "",
                            "confirmation_rows": len(result.row_ids.get(dispatch.CONFIRMATION, ())),
                            "platform": "cluster", "host": receipt.get("host", ""), "cpu_model": receipt.get("cpu_model", "")})
            continue
        global_result = training.load_result(cache_dir, task.global_key)
        if global_result is None:
            missing.append(task.global_key)
            continue
        derived = training.reselect(global_result, task.development_ids, task.development_y,
                                    {task.prediction: (task.prediction, task.evaluation_ids)})
        derived.key = derived_key(global_result.key, task.development_ids, task.evaluation_ids)
        training.save_result(cache_dir, derived.key, derived, {"derived_from": global_result.key, "rule": "reselect"})
        entries.append({**fields, **runner._entry_fields(derived, None, True), "fitting_rows": "",
                        "confirmation_rows": len(derived.row_ids.get(dispatch.CONFIRMATION, ())),
                        "derived_from": global_result.key, "platform": "cluster", "host": "", "cpu_model": ""})
    if missing:
        raise ValueError(f"{len(set(missing))} planned fits are not in {cache_dir}; collect or resubmit their shards first")
    frame = pd.DataFrame(entries)
    path = root / ASSEMBLY_PATHS[stage]
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.sort_values(["city", "target", "fold", "family", "scheme", "segment", "arm", "variant"], kind="stable").to_csv(path, index=False)
    return path


def read_index(root: Path, stage: str) -> pd.DataFrame:
    return pd.read_csv(Path(root) / ASSEMBLY_PATHS[stage], dtype=str, keep_default_na=False)


# ---------------------------------------------------------------------------
# Out-of-fold predictions and contexts
# ---------------------------------------------------------------------------


def contexts(root: Path, cities: Sequence[str] | None = None) -> dict[str, pd.DataFrame]:
    """Development rows of every city with groups, folds, flags, segments and both ledgered targets."""
    result = {}
    for city in cities or [spec.slug for spec in design.ALL_CITIES]:
        rows, _, outcomes, _ = dispatch.city_inputs(root, "develop", city)
        context = rows.set_index("split_row_id").loc[:, ["building_group_key", "fold", "tuning", *design.SCHEMES]].copy()
        for target in design.TARGETS:
            context[target] = outcomes.loc[context.index, target].to_numpy(dtype=float)
        result[city] = context
    return result


def column(scheme: str, arm: str, variant: str = "") -> str:
    if arm == "G" and scheme in ("*", ""):
        return "G"
    prefix = f"{scheme}@{variant}" if variant else scheme
    return f"{prefix}|{arm}"


def oof_tables(index: pd.DataFrame, contexts_: Mapping[str, pd.DataFrame], cache_dir: Path) -> dict[tuple[str, str, str], pd.DataFrame]:
    """Per (city, target, family): one column per arm of the out-of-fold operational predictions."""
    tables: dict[tuple[str, str, str], pd.DataFrame] = {}
    for (city, target, family), block in index.groupby(["city", "target", "family"], sort=True):
        if city not in contexts_:
            continue
        values: dict[str, pd.Series] = {}
        for _, entry in block.iterrows():
            name = column(entry["scheme"], entry["arm"], entry.get("variant", ""))
            result = training.load_result(cache_dir, entry["key"])
            if result is None:
                raise ValueError(f"cache entry {entry['key']} is missing")
            series = result.series("evaluation")
            current = values.get(name)
            if current is not None and current.index.intersection(series.index).size:
                raise ValueError(f"{city} {target} {family} {name}: a row was predicted twice")
            values[name] = series if current is None else pd.concat([current, series])
        table = pd.DataFrame(index=contexts_[city].index)
        for name, series in values.items():
            table[name] = series.reindex(table.index)
        tables[(city, target, family)] = table
    return tables


def modelled_segments(root: Path, city: str, scheme: str) -> tuple[str, ...]:
    table = runner.load_segments(root, CITY_BY_SLUG[city])
    return design.modelled_segments(table.loc[table["scheme"].eq(scheme)].assign(
        modelled=lambda frame: frame["modelled"].astype(str).str.casefold().eq("true")))


# ---------------------------------------------------------------------------
# Cells, decomposition, pooling curves
# ---------------------------------------------------------------------------


def cell_table(tables: Mapping[tuple[str, str, str], pd.DataFrame], contexts_: Mapping[str, pd.DataFrame],
               modelled: Mapping[tuple[str, str], Sequence[str]], *, arms_list: Sequence[str] = REGISTERED_ARMS) -> pd.DataFrame:
    """Accuracy of every arm in every segment cell, the modelled-dwelling union and all dwellings (§7.1)."""
    records: list[dict[str, Any]] = []
    for (city, target, family), table in tables.items():
        context = contexts_[city]
        y = context.loc[table.index, target].to_numpy(dtype=float)
        groups = context.loc[table.index, "building_group_key"].astype(str).to_numpy()
        for scheme in design.SCHEMES:
            segments = tuple(modelled.get((city, scheme), ()))
            labels = context.loc[table.index, scheme].to_numpy(dtype=object)
            arms = ["G", *[arm for arm in arms_list if column(scheme, arm) in table]]
            subsets = {segment: labels == segment for segment in segments}
            subsets["__modelled__"] = np.isin(labels, list(segments))
            for segment, mask in subsets.items():
                if not mask.any():
                    continue
                for arm in arms:
                    values = table.loc[mask, column(scheme, arm) if arm != "G" else "G"].to_numpy(dtype=float)
                    if np.isnan(values).any():
                        continue
                    records.append({"city": city, "target": target, "family": family, "scheme": scheme, "segment": segment,
                                    "arm": arm, "building_groups": int(len(set(groups[mask]))), **analysis.metrics(y[mask], values)})
            for arm in arms:
                values = table[column(scheme, arm) if arm != "G" else "G"].to_numpy(dtype=float).copy()
                fallback = np.isnan(values)
                values[fallback] = table["G"].to_numpy(dtype=float)[fallback]
                records.append({"city": city, "target": target, "family": family, "scheme": scheme, "segment": "__all__",
                                "arm": arm, "building_groups": int(len(set(groups))), "fallback_share": float(fallback.mean()),
                                **analysis.metrics(y, values)})
    return pd.DataFrame(records)


def decomposition(cells: pd.DataFrame) -> pd.DataFrame:
    """Net, tuning, quantity and specialisation terms with the identity check; loss share and encoding (§7.2)."""
    wide = cells.pivot_table(index=["city", "target", "family", "scheme", "segment"], columns="arm", values="MAE")
    out = pd.DataFrame(index=wide.index)
    out["net"] = wide["P_0"] - wide["G"]
    out["tuning"] = wide["P_1"] - wide["G"]
    out["quantity"] = wide["N"] - wide["P_1"]
    out["specialisation"] = wide["P_0"] - wide["N"]
    out["identity_error"] = (out["tuning"] + out["quantity"] + out["specialisation"] - out["net"]).abs()
    if "B" in wide.columns:
        out["loss_share"] = wide["B"] - wide["G"]
    if "E" in wide.columns:
        out["encoding"] = wide["P_0"] - wide["E"]
    return out.reset_index()


def w_label(w: float) -> str:
    return "P_" + format(float(w), "g")


def pooling_curves(cells: pd.DataFrame) -> pd.DataFrame:
    """Out-of-fold MAE against w for T and A segments, with w* (lowest MAE; ties to the larger w) (§7.3)."""
    rows = []
    segment_cells = cells.loc[cells["scheme"].isin(CURVE_SCHEMES) & ~cells["segment"].isin(["__all__", "__modelled__"])]
    for (city, target, family, scheme, segment), block in segment_cells.groupby(["city", "target", "family", "scheme", "segment"]):
        mae = block.set_index("arm")["MAE"]
        available = [(w, float(mae[w_label(w)])) for w in design.W_GRIDS[scheme] if w_label(w) in mae]
        if len(available) != len(design.W_GRIDS[scheme]):
            continue
        best = min(available, key=lambda item: (item[1], -item[0]))
        for w, value in available:
            rows.append({"city": city, "target": target, "family": family, "scheme": scheme, "segment": segment,
                         "w": w, "MAE": value, "w_star": best[0]})
    return pd.DataFrame(rows)


def w_star_table(curves: pd.DataFrame) -> pd.DataFrame:
    return curves.drop_duplicates(["city", "target", "family", "scheme", "segment"]).loc[
        :, ["city", "target", "family", "scheme", "segment", "w_star"]].reset_index(drop=True)


def pooled(cells: pd.DataFrame, *, segment: str = "__modelled__") -> pd.DataFrame:
    """Six-city dwelling-weighted MAE per target, family, scheme and arm over modelled (or all) dwellings."""
    block = cells.loc[cells["segment"].eq(segment)].copy()
    block["abs_sum"] = block["MAE"] * block["dwellings"]
    grouped = block.groupby(["target", "family", "scheme", "arm"]).agg(dwellings=("dwellings", "sum"), abs_sum=("abs_sum", "sum"))
    grouped["MAE"] = grouped["abs_sum"] / grouped["dwellings"]
    return grouped.drop(columns="abs_sum").reset_index()


# ---------------------------------------------------------------------------
# Segment features (§7.4)
# ---------------------------------------------------------------------------


def _divergence_job(root: Path, city: str, scheme: str, segment: str, fold: int, context: pd.DataFrame) -> dict[str, Any]:
    features = runner.load_features(root, CITY_BY_SLUG[city])
    rows = context.reset_index()
    fitting = rows.loc[design.fold_roles(rows, fold)["fitting"]]
    labels = fitting[scheme].to_numpy(dtype=object)
    divergence = analysis.input_divergence(
        features.loc[fitting["split_row_id"]], labels, fitting["building_group_key"],
        city_code=CITY_BY_SLUG[city].code, scheme=scheme, segment=segment,
    )
    n_s = int((labels == segment).sum())
    return {"city": city, "scheme": scheme, "segment": segment, "fold": fold, "n_s": n_s,
            "share": n_s / len(fitting), "input_divergence": divergence}


def label_free_features(root: Path, contexts_: Mapping[str, pd.DataFrame],
                        modelled: Mapping[tuple[str, str], Sequence[str]], *, n_jobs: int = -1) -> pd.DataFrame:
    """Size, share and input divergence of every modelled segment, averaged over the three folds."""
    from joblib import Parallel, delayed

    jobs = [(city, scheme, segment, fold) for (city, scheme), segments in sorted(modelled.items())
            for segment in segments for fold in range(design.FOLDS)]
    results = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_divergence_job)(root, city, scheme, segment, fold, contexts_[city]) for city, scheme, segment, fold in jobs)
    frame = pd.DataFrame(results)
    frame["log_n_s"] = np.log(frame["n_s"].astype(float))
    return frame.groupby(["city", "scheme", "segment"]).agg(
        log_n_s=("log_n_s", "mean"), share=("share", "mean"), input_divergence=("input_divergence", "mean"),
        n_s=("n_s", "mean")).reset_index()


def relative_bias(index: pd.DataFrame, contexts_: Mapping[str, pd.DataFrame],
                  modelled: Mapping[tuple[str, str], Sequence[str]], cache_dir: Path) -> pd.DataFrame:
    """|mean signed residual of G in s| / MAE of G, on the fold's development rows, averaged over folds."""
    records = []
    globals_ = index.loc[index["arm"].eq("G") & index["scheme"].isin(["*", ""])]
    for _, entry in globals_.iterrows():
        city, target = entry["city"], entry["target"]
        if city not in contexts_:
            continue
        result = training.load_result(cache_dir, entry["key"])
        development = pd.Series(result.operational("development"), index=result.row_ids["development"])
        context = contexts_[city]
        residual = development - context.loc[development.index, target]
        scale = float(residual.abs().mean())
        for scheme in design.SCHEMES:
            labels = context.loc[development.index, scheme]
            for segment in modelled.get((city, scheme), ()):
                in_segment = labels.eq(segment).to_numpy()
                if in_segment.any():
                    records.append({"city": city, "target": target, "family": entry["family"], "scheme": scheme,
                                    "segment": segment, "fold": entry["fold"],
                                    "relative_bias": float(abs(residual[in_segment].mean()) / scale)})
    frame = pd.DataFrame(records)
    return frame.groupby(["city", "target", "family", "scheme", "segment"])["relative_bias"].mean().reset_index()


# ---------------------------------------------------------------------------
# Decision rule (§7.5)
# ---------------------------------------------------------------------------


def rule_data(decomp: pd.DataFrame, features: pd.DataFrame, bias: pd.DataFrame, target: str) -> pd.DataFrame:
    """Development cells of T, A, TA and F for the primary families: features and the response net < 0."""
    cells = decomp.loc[decomp["target"].eq(target) & decomp["scheme"].isin(RULE_SCHEMES)
                       & decomp["family"].isin(design.PRIMARY_FAMILIES)
                       & ~decomp["segment"].isin(["__all__", "__modelled__"])]
    data = cells.merge(features, on=["city", "scheme", "segment"], how="left").merge(
        bias, on=["city", "target", "family", "scheme", "segment"], how="left")
    data["helps"] = (data["net"] < 0).astype(int)
    return data.dropna(subset=list(RULE_FEATURES)).reset_index(drop=True)


def _design_matrix(data: pd.DataFrame, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    numeric = (data.loc[:, list(RULE_FEATURES)].to_numpy(dtype=float) - mean) / scale
    indicators = np.column_stack([(data["family"] == family).to_numpy(dtype=float) for family in design.PRIMARY_FAMILIES])
    return np.hstack([numeric, indicators])


def fit_rule(data: pd.DataFrame) -> dict[str, Any]:
    """L2 logistic regression (C = 1) on standardised features plus family indicators."""
    mean = data.loc[:, list(RULE_FEATURES)].to_numpy(dtype=float).mean(axis=0)
    scale = data.loc[:, list(RULE_FEATURES)].to_numpy(dtype=float).std(axis=0)
    scale[scale == 0] = 1.0
    model = LogisticRegression(C=1.0, max_iter=1_000)
    model.fit(_design_matrix(data, mean, scale), data["helps"].to_numpy())
    return {
        "features": list(RULE_FEATURES),
        "families": list(design.PRIMARY_FAMILIES),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coefficients": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "cells": int(len(data)),
        "helps_share": float(data["helps"].mean()),
    }


def rule_scores(rule: Mapping[str, Any], data: pd.DataFrame) -> np.ndarray:
    matrix = _design_matrix(data, np.asarray(rule["mean"]), np.asarray(rule["scale"]))
    return 1.0 / (1.0 + np.exp(-(matrix @ np.asarray(rule["coefficients"]) + rule["intercept"])))


def leave_one_city_out(data: pd.DataFrame) -> dict[str, Any]:
    """Held-out-city scores of rules fitted on the other cities; pooled and per-city AUCs."""
    scores = pd.Series(np.nan, index=data.index)
    per_city = {}
    for city in sorted(data["city"].unique()):
        held = data["city"].eq(city)
        train = data.loc[~held]
        if train["helps"].nunique() < 2:
            continue
        scores.loc[held] = rule_scores(fit_rule(train), data.loc[held])
        if data.loc[held, "helps"].nunique() == 2:
            per_city[city] = float(roc_auc_score(data.loc[held, "helps"], scores.loc[held]))
    usable = scores.notna()
    pooled_auc = float(roc_auc_score(data.loc[usable, "helps"], scores.loc[usable])) if data.loc[usable, "helps"].nunique() == 2 else float("nan")
    return {"pooled_auc": pooled_auc, "per_city_auc": per_city, "cells": int(usable.sum())}


# ---------------------------------------------------------------------------
# The development report and the frozen rule
# ---------------------------------------------------------------------------


def development_analysis(root: Path, *, cache_dir: Path | None = None, n_jobs: int = -1) -> Path:
    """Write the development tables, the leave-one-city-out rule evaluation and a summary (no verdicts)."""
    root = Path(root)
    cache_dir = Path(cache_dir) if cache_dir is not None else root / "cache_hpc"
    index = read_index(root, "develop")
    contexts_ = contexts(root)
    modelled = {(city, scheme): modelled_segments(root, city, scheme) for city in contexts_ for scheme in design.SCHEMES}
    tables = oof_tables(index, contexts_, cache_dir)
    cells = cell_table(tables, contexts_, modelled)
    decomp = decomposition(cells)
    curves = pooling_curves(cells)
    features = label_free_features(root, contexts_, modelled, n_jobs=n_jobs)
    bias = relative_bias(index, contexts_, modelled, cache_dir)
    out = root / "develop"
    out.mkdir(parents=True, exist_ok=True)
    outputs = {
        "cells.csv": cells, "decomposition.csv": decomp, "pooling_curves.csv": curves,
        "w_star.csv": w_star_table(curves), "segment_features.csv": features, "relative_bias.csv": bias,
        "pooled_modelled.csv": pooled(cells), "pooled_all.csv": pooled(cells, segment="__all__"),
    }
    for name, frame in outputs.items():
        frame.to_csv(out / name, index=False)
    loco = {}
    for target in design.TARGETS:
        data = rule_data(decomp, features, bias, target)
        data.to_csv(out / f"rule_cells_{target}.csv", index=False)
        loco[target] = leave_one_city_out(data)
    summary = {
        "created_at_utc": _now(),
        "index_sha256": sha256_file(root / ASSEMBLY_PATHS["develop"]),
        "identity_error_max": float(decomp["identity_error"].max()),
        "leave_one_city_out": loco,
        "files": {name: sha256_file(out / name) for name in outputs},
    }
    path = out / "development_summary.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return path


def freeze_rule(root: Path) -> Path:
    """Fit the rule on all development cells per target and freeze it, with the w* table, before the final fits."""
    root = Path(root)
    out = root / "rule"
    if (out / "manifest.json").exists():
        raise FileExistsError("the rule is already frozen")
    out.mkdir(parents=True, exist_ok=True)
    develop = root / "develop"
    rules = {}
    for target in design.TARGETS:
        data = pd.read_csv(develop / f"rule_cells_{target}.csv")
        rules[target] = fit_rule(data)
    (out / "rule.json").write_text(json.dumps(rules, indent=2, sort_keys=True), encoding="utf-8")
    w_star = pd.read_csv(develop / "w_star.csv")
    w_star.to_csv(out / "w_star.csv", index=False)
    manifest = {
        "frozen_at_utc": _now(),
        "registration": "§7.3, §7.5, §10 step 5",
        "rule_sha256": sha256_file(out / "rule.json"),
        "w_star_sha256": sha256_file(out / "w_star.csv"),
        "development_summary_sha256": sha256_file(develop / "development_summary.json"),
        "rule_cells_sha256": {target: sha256_file(develop / f"rule_cells_{target}.csv") for target in design.TARGETS},
    }
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Exploratory analyses (registration §11): descriptive summaries, no verdicts
# ---------------------------------------------------------------------------


def _mae(values: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.abs(values - y)))


def x1_summary(root: Path, contexts_: Mapping[str, pd.DataFrame], cache_dir: Path) -> pd.DataFrame:
    """X1: P_0 − G and P_0.25 − G over modelled T dwellings at 1/8, 1/4 and 1/2 of the fitting rows."""
    index = read_index(root, "explore")
    index = index.loc[index["scheme"].eq("X1")]
    tables = oof_tables(index, contexts_, cache_dir)
    records = []
    for (city, target, family), table in tables.items():
        y_all = contexts_[city][target]
        for level in dispatch.X1_LEVELS:
            variant = format(level, "g")
            names = {arm: column("X1", arm, variant) for arm in ("G", "P_0", "P_0.25")}
            if not set(names.values()) <= set(table.columns):
                continue
            covered = table[names["P_0"]].notna() & table[names["P_0.25"]].notna() & table[names["G"]].notna()
            y = y_all.loc[covered[covered].index].to_numpy(dtype=float)
            mae = {arm: _mae(table.loc[covered, name].to_numpy(dtype=float), y) for arm, name in names.items()}
            fitting = index.loc[index["city"].eq(city) & index["target"].eq(target) & index["family"].eq(family)
                                & index["variant"].eq(variant) & index["arm"].eq("G"), "fitting_rows"].astype(float).mean()
            records.append({"city": city, "target": target, "family": family, "level": level, "fitting_rows": float(fitting),
                            "dwellings": int(covered.sum()), "MAE_G": mae["G"], "net": mae["P_0"] - mae["G"],
                            "pooled_0.25_minus_G": mae["P_0.25"] - mae["G"]})
    return pd.DataFrame(records)


def x2_summary(root: Path, contexts_: Mapping[str, pd.DataFrame], cache_dir: Path) -> pd.DataFrame:
    """X2: decomposition over the dwellings of modelled K clusters and L leaves (labels differ by fold)."""
    explore = read_index(root, "explore_x2")
    globals_ = read_index(root, "develop")
    globals_ = globals_.loc[globals_["arm"].eq("G") & globals_["scheme"].isin(["*", ""])]
    tables = oof_tables(pd.concat([explore, globals_], ignore_index=True), contexts_, cache_dir)
    records = []
    for (city, target, family), table in tables.items():
        y_all = contexts_[city][target]
        for scheme in ("K", "L"):
            names = {"G": "G", **{arm: column(scheme, arm) for arm in ("P_0", "P_1", "N")}}
            if not set(names.values()) <= set(table.columns):
                continue
            covered = table[list(names.values())].notna().all(axis=1)
            y = y_all.loc[covered[covered].index].to_numpy(dtype=float)
            mae = {arm: _mae(table.loc[covered, name].to_numpy(dtype=float), y) for arm, name in names.items()}
            records.append({"city": city, "target": target, "family": family, "scheme": scheme, "dwellings": int(covered.sum()),
                            "net": mae["P_0"] - mae["G"], "tuning": mae["P_1"] - mae["G"],
                            "quantity": mae["N"] - mae["P_1"], "specialisation": mae["P_0"] - mae["N"]})
    return pd.DataFrame(records)


def x3_summary(root: Path, cache_dir: Path) -> pd.DataFrame:
    """X3: each city's own model (P_0), partial pooling (P_0.25) and size match (N) against the six-city G."""
    index = read_index(root, "explore")
    index = index.loc[index["scheme"].eq("X3")]
    if index.empty:
        return pd.DataFrame()
    cities = [spec.slug for spec in design.ALL_CITIES]
    pooled_rows, _, outcomes = dispatch.city_pool(root, "develop", cities)
    city_of = pooled_rows.set_index("split_row_id")["pool_city"]
    records = []
    for (target, family), block in index.groupby(["target", "family"], sort=True):
        series: dict[str, list[pd.Series]] = {}
        for _, entry in block.iterrows():
            name = "G" if entry["arm"] == "G" else f"{entry['segment']}|{entry['arm']}"
            series.setdefault(name, []).append(training.load_result(cache_dir, entry["key"]).series("evaluation"))
        g = pd.concat(series["G"])
        for city in cities:
            arms = {arm: pd.concat(series.get(f"{city}|{arm}", [])) if series.get(f"{city}|{arm}") else None
                    for arm in ("P_0", "P_0.25", "N")}
            if any(value is None for value in arms.values()):
                continue
            rows = arms["P_0"].index
            y = outcomes.loc[rows, target].to_numpy(dtype=float)
            base = _mae(g.loc[rows].to_numpy(dtype=float), y)
            records.append({"city": city, "target": target, "family": family, "dwellings": int(len(rows)),
                            "MAE_pooled_G": base, "own_minus_pooled": _mae(arms["P_0"].to_numpy(dtype=float), y) - base,
                            "partial_minus_pooled": _mae(arms["P_0.25"].loc[rows].to_numpy(dtype=float), y) - base,
                            "size_match_minus_pooled": _mae(arms["N"].loc[rows].to_numpy(dtype=float), y) - base,
                            "rows_city_check": bool(city_of.loc[rows].eq(city).all())})
    return pd.DataFrame(records)


def exploratory_analysis(root: Path, *, cache_dir: Path | None = None) -> Path:
    """Write the X1, X2 and X3 summaries that are available (§11; exploratory, no verdicts)."""
    root = Path(root)
    cache_dir = Path(cache_dir) if cache_dir is not None else root / "cache_hpc"
    out = root / "explore"
    out.mkdir(parents=True, exist_ok=True)
    contexts_ = contexts(root)
    written = {}
    if (root / ASSEMBLY_PATHS["explore"]).exists():
        x1_summary(root, contexts_, cache_dir).to_csv(out / "x1_data_size.csv", index=False)
        x3_summary(root, cache_dir).to_csv(out / "x3_city_pooling.csv", index=False)
        written.update({name: sha256_file(out / name) for name in ("x1_data_size.csv", "x3_city_pooling.csv")})
    if (root / ASSEMBLY_PATHS["explore_x2"]).exists():
        x2_summary(root, contexts_, cache_dir).to_csv(out / "x2_learned_segments.csv", index=False)
        written["x2_learned_segments.csv"] = sha256_file(out / "x2_learned_segments.csv")
    path = out / "exploratory_summary.json"
    path.write_text(json.dumps({"created_at_utc": _now(), "registration": "§11 (exploratory; no verdicts)", "files": written},
                               indent=2, sort_keys=True), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Development report (descriptive; no verdicts)
# ---------------------------------------------------------------------------


def _fmt(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(number):
        return "–"
    return f"{number:+.{digits}f}" if digits and abs(number) < 100 else f"{number:.{digits}f}"


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def pooled_terms_table(pooled_cells: pd.DataFrame, scheme: str) -> pd.DataFrame:
    """Six-city pooled MAE differences over modelled dwellings from ``pooled_modelled.csv``."""
    wide = pooled_cells.loc[pooled_cells["scheme"].eq(scheme)].pivot_table(index=["target", "family"], columns="arm", values="MAE")
    if wide.empty or not {"G", "P_0", "P_1", "N"} <= set(wide.columns):
        return pd.DataFrame()
    out = pd.DataFrame(index=wide.index)
    out["MAE_G"] = wide["G"]
    out["net"] = wide["P_0"] - wide["G"]
    out["tuning"] = wide["P_1"] - wide["G"]
    out["quantity"] = wide["N"] - wide["P_1"]
    out["specialisation"] = wide["P_0"] - wide["N"]
    out["B_minus_G"] = wide["B"] - wide["G"] if "B" in wide else np.nan
    out["P0_minus_E"] = wide["P_0"] - wide["E"] if "E" in wide else np.nan
    return out.reset_index()


def w_star_gap(cells: pd.DataFrame, w_star: pd.DataFrame) -> pd.DataFrame:
    """Dwelling-weighted MAE(P_{w*}) − min(MAE(P_0), MAE(G)) over T and A segment cells, per target and family."""
    segment_cells = cells.loc[cells["scheme"].isin(CURVE_SCHEMES) & ~cells["segment"].isin(["__all__", "__modelled__"])]
    mae = segment_cells.pivot_table(index=["city", "target", "family", "scheme", "segment"], columns="arm", values="MAE")
    dwellings = segment_cells.loc[segment_cells["arm"].eq("G")].set_index(["city", "target", "family", "scheme", "segment"])["dwellings"]
    chosen = w_star.set_index(["city", "target", "family", "scheme", "segment"])["w_star"]
    rows = []
    for key, w in chosen.items():
        if key not in mae.index:
            continue
        row = mae.loc[key]
        gap = row[w_label(float(w))] - min(row["P_0"], row["G"])
        rows.append({"target": key[1], "family": key[2], "scheme": key[3], "gap": gap, "dwellings": dwellings.loc[key], "w_star": w})
    frame = pd.DataFrame(rows)
    frame["weighted"] = frame["gap"] * frame["dwellings"]
    out = frame.groupby(["target", "family", "scheme"]).agg(weighted=("weighted", "sum"), dwellings=("dwellings", "sum"),
                                                              cells=("gap", "size")).reset_index()
    out["gap"] = out["weighted"] / out["dwellings"]
    return out.drop(columns="weighted")


def write_development_report(root: Path) -> Path:
    """``develop/report.md``: the development results in tables (registration §7, §11), without verdicts."""
    root = Path(root)
    develop_dir = root / "develop"
    summary = json.loads((develop_dir / "development_summary.json").read_text(encoding="utf-8"))
    cells = pd.read_csv(develop_dir / "cells.csv", dtype={"segment": str})
    pooled_cells = pd.read_csv(develop_dir / "pooled_modelled.csv")
    w_star = pd.read_csv(develop_dir / "w_star.csv", dtype={"segment": str})
    index = read_index(root, "develop")
    receipts = dispatch.read_receipts(root / "hpc" / "develop")
    lines = [
        "# Paper 4 development stage",
        "",
        f"Created {_now()} from `develop/arm_index.csv` (SHA-256 `{summary['index_sha256'][:16]}…`).",
        "Registration §10 step 4; gate decision §16. Out-of-fold operational predictions on the six development",
        "pools; development estimates condition on the fitted fold models (§9). This report gives no hypothesis",
        "verdict; H1–H6 are evaluated only after the one-time unsealing (§10 step 9).",
        "",
        "## What ran",
        "",
        f"- Arm entries: {len(index):,}, of which {int(index['derived_from'].astype(str).ne('').sum()):,} are derived "
        "Ridge and Random Forest P_1 re-selections.",
    ]
    if not receipts.empty:
        produced = receipts.loc[~receipts["from_cache"].astype(bool)]
        lines.append(f"- Cluster fits: {len(produced):,} on {produced['host'].nunique()} nodes, "
                     f"{produced['fit_seconds'].sum() / 3600:,.1f} fit hours.")
    lines += [f"- Decomposition identity: largest |tuning + quantity + specialisation − net| = {summary['identity_error_max']:.1e}.", ""]
    for scheme in design.SCHEMES:
        terms = pooled_terms_table(pooled_cells, scheme)
        if terms.empty:
            continue
        lines += [f"## Scheme {scheme}: six-city pooled differences over modelled dwellings", ""]
        lines += _table(["Target", "Family", "MAE G", "P_0 − G", "tuning", "quantity", "specialisation", "B − G", "P_0 − E"],
                        [[row.target, row.family, f"{row.MAE_G:.3f}", _fmt(row.net), _fmt(row.tuning), _fmt(row.quantity),
                          _fmt(row.specialisation), _fmt(row.B_minus_G), _fmt(row.P0_minus_E)] for row in terms.itertuples()])
        lines.append("")
    gaps = w_star_gap(cells, w_star)
    lines += ["## Partial pooling (T and A)", "",
              "w* is the weight with the lowest out-of-fold MAE (ties to the larger weight). The gap is the",
              "dwelling-weighted MAE(P_{w*}) − min(MAE(P_0), MAE(G)) over segment cells (descriptive here; H4 is",
              "evaluated on the confirmation sets).", ""]
    distribution = w_star.groupby(["target", "family", "scheme", "w_star"]).size().unstack(fill_value=0)
    rows = []
    for (target, family, scheme), counts in distribution.iterrows():
        gap = gaps.loc[gaps["target"].eq(target) & gaps["family"].eq(family) & gaps["scheme"].eq(scheme), "gap"]
        rows.append([target, family, scheme, ", ".join(f"{w:g}: {int(n)}" for w, n in counts.items() if n),
                     _fmt(gap.iloc[0] if len(gap) else float("nan"))])
    lines += _table(["Target", "Family", "Scheme", "w* counts (segments)", "gap"], rows) + [""]
    lines += ["## Decision rule (leave one city out)", "",
              "An L2 logistic regression (C = 1) on standardised log n_s, share, input divergence and relative bias,",
              "with family indicators, predicting net < 0 in the T, A, TA and F cells of the primary families.", ""]
    lines += _table(["Target", "Cells", "Pooled AUC", "Per-city AUC"],
                    [[target, value["cells"], f"{value['pooled_auc']:.3f}",
                      ", ".join(f"{city.split('_')[1]} {auc:.2f}" for city, auc in value["per_city_auc"].items())]
                     for target, value in summary["leave_one_city_out"].items()]) + [""]
    explore_dir = root / "explore"
    if (explore_dir / "x1_data_size.csv").exists():
        x1 = pd.read_csv(explore_dir / "x1_data_size.csv")
        x1 = x1.assign(weighted=x1["net"] * x1["dwellings"]).groupby(["target", "family", "level"]).agg(
            weighted=("weighted", "sum"), dwellings=("dwellings", "sum")).reset_index()
        lines += ["## X1, data size (exploratory)", "", "Six-city pooled P_0 − G over modelled T dwellings at each fitting share.", ""]
        lines += _table(["Target", "Family", "Share of fitting rows", "P_0 − G"],
                        [[row.target, row.family, f"{row.level:g}", _fmt(row.weighted / row.dwellings)] for row in x1.itertuples()]) + [""]
    if (explore_dir / "x2_learned_segments.csv").exists():
        x2 = pd.read_csv(explore_dir / "x2_learned_segments.csv")
        weighted = x2.assign(**{term: x2[term] * x2["dwellings"] for term in ("net", "tuning", "quantity", "specialisation")})
        x2p = weighted.groupby(["target", "family", "scheme"]).sum(numeric_only=True).reset_index()
        lines += ["## X2, learned and clustered segments (exploratory; L is outcome-defined)", ""]
        lines += _table(["Target", "Family", "Scheme", "P_0 − G", "tuning", "quantity", "specialisation"],
                        [[row.target, row.family, row.scheme, *[_fmt(getattr(row, term) / row.dwellings) for term in
                                                                ("net", "tuning", "quantity", "specialisation")]]
                         for row in x2p.itertuples()]) + [""]
    if (explore_dir / "x3_city_pooling.csv").exists():
        x3 = pd.read_csv(explore_dir / "x3_city_pooling.csv")
        if not x3.empty:
            lines += ["## X3, city pooling (exploratory)", "", "Each city's own model and partial pooling against the six-city G.", ""]
            lines += _table(["Target", "Family", "City", "own − pooled", "P_0.25 − pooled", "N − pooled"],
                            [[row.target, row.family, row.city.split("_")[1], _fmt(row.own_minus_pooled),
                              _fmt(row.partial_minus_pooled), _fmt(row.size_match_minus_pooled)] for row in x3.itertuples()]) + [""]
    path = develop_dir / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def math_log(value: float) -> float:  # pragma: no cover - kept for readable feature formulas
    return math.log(value)
