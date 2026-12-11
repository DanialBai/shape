"""Freeze forecasts before reading any held-out follow-up score, then evaluate fixed capacity."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from property_energy.config import MODEL_FEATURES
from property_energy.data_prep.cleaning import apply_cleaning_rules
from property_energy.data_prep.config import CleaningRules
from property_energy.external_validation.fitting import CITIES, FAMILIES, load_inputs
from property_energy.external_validation.prepare import (
    ID, SAP, SOURCE_SHA, digest, select_quality, write_json, write_once, write_table,
)
from property_energy.modeling.paper4_analysis import input_divergence
from property_energy.modeling.paper4_develop import rule_scores


CAPACITIES = (5, 10, 20)
RULE_SHA = "b53329f6d02042fce3bba84de0be5b9d39382c59fbb49de10b2711249ecdcfab"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows) -> None:
    write_once(path, pd.DataFrame(rows).to_csv(index=False, lineterminator="\n").encode())


def freeze(root: Path, repo: Path) -> dict:
    exports = root / "exports"
    manifest = read_json(exports / "model_manifest.json")
    expected = {f"{city}_forecasts.parquet" for city in CITIES} | {"model_selection.json"}
    if set(manifest) != expected or any(digest(exports / n) != h for n, h in manifest.items()):
        raise ValueError("The two-city prediction export is incomplete")
    rule_path = repo / "outputs/paper4_segment_pooling_20261114/rule/rule.json"
    if digest(rule_path) != RULE_SHA:
        raise ValueError("The original logistic rule has changed")
    selection = read_json(exports / "model_selection.json")
    expected_jobs = {(city, family, stage) for city in CITIES for family in FAMILIES
                     for stage in ("0", "1", "2", "final")}
    submitted = [(x["city"], x["family"], x["stage"]) for x in selection["jobs"]]
    adapter_sha = digest(repo / "src/property_energy/modeling/paper4_training.py")
    if (len(submitted) != len(expected_jobs) or set(submitted) != expected_jobs or
            any(j["training_sha256"] != adapter_sha for j in selection["jobs"])):
        raise ValueError("Incomplete fit receipts or unexpected training adapter")
    cells = pd.DataFrame(selection["cells"])
    rule = read_json(rule_path)["SAP"]
    rule_rows = []
    maps, inputs = {}, {}
    names = [f"{f}_{m}" for f in FAMILIES for m in ("global", "separate", "partial")]
    for city in CITIES:
        local = root / "private" / city
        prepared = read_json(root / f"{city}_preparation.json")
        maps[city] = prepared["eligible_map_sha256"]
        if digest(local / "eligible.parquet") != maps[city] or digest(local / "roles.parquet") != prepared["frozen_roles_sha256"]:
            raise ValueError("Local join map differs from preparation")
        transferred = root / "transfer" / city / "manifest.json"
        if read_json(transferred)["files"] != prepared["transfer_checksums"]:
            raise ValueError("Transferred inputs differ from locally prepared inputs")
        inputs[city] = {"transfer_manifest_sha256": digest(transferred), "role_map_sha256": prepared["frozen_roles_sha256"],
                        "raw_sha256": prepared["raw_sha256"]}
        dev, held, parts = load_inputs(root / "transfer" / city)
        local_rows = pd.read_parquet(local / "eligible.parquet").set_index("row_id")
        test = local_rows.loc[local_rows.role.eq("test")]
        forecasts = pd.read_parquet(exports / f"{city}_forecasts.parquet").set_index("row_id")
        if (list(forecasts) != names or not forecasts.index.is_unique or set(forecasts.index) != set(test.index)
                or set(test.index) != set(held.index) or not np.isfinite(forecasts.to_numpy()).all()
                or not test.carry_sap.between(1, 100).all()):
            raise ValueError("A required forecast is missing before freezing")
        fitting = parts["stages"]["final"]["fit"]
        features = dev.loc[fitting, list(MODEL_FEATURES)]
        groups = local_rows.loc[fitting, "group"]
        forms = local_rows.loc[fitting, "form"].to_numpy()
        for segment in parts["segments"]:
            count = int((forms == segment).sum())
            divergence = input_divergence(features, forms, groups, city_code=city, scheme="T", segment=segment)
            subset = cells.loc[cells.city.eq(city) & cells.segment.eq(segment)].copy()
            if set(subset.family) != set(FAMILIES) or len(subset) != len(FAMILIES):
                raise ValueError("Pooling selection is incomplete")
            subset["log_n_s"] = np.log(count)
            subset["share"] = count / len(forms)
            subset["input_divergence"] = divergence
            subset["rule_probability"] = rule_scores(rule, subset)
            rule_rows.extend(subset.drop(columns="curve").to_dict("records"))
    write_csv(exports / "frozen_rule_scores.csv", rule_rows)
    files = {**manifest, "frozen_rule_scores.csv": digest(exports / "frozen_rule_scores.csv")}
    protocols = ("2026-11-19-paper4-two-authority-external-validation.md", "2026-11-19-paper4-external-execution.md")
    result = {"forecasts": files, "local_maps": maps, "inputs": inputs, "rule_sha256": RULE_SHA,
              "protocols": {n: digest(repo / "docs/superpowers/specs" / n) for n in protocols},
              "evaluation_code_sha256": digest(Path(__file__)),
              "fit_receipts": len(submitted), "training_adapter_sha256": adapter_sha,
              "capacities_percent": list(CAPACITIES), "sap_below": 55, "resamples": 1000, "seed": 42}
    path = root / "freeze.json"
    if path.exists():
        existing = read_json(path)
        if result != {k: v for k, v in existing.items() if k != "frozen_at_utc"}:
            raise ValueError("An incompatible freeze already exists")
        return existing
    result["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(path, result)
    return result


def read_test_once(source: Path, city: str, root: Path, frozen: dict) -> pd.DataFrame:
    private = root / "private" / city
    if (digest(source) != SOURCE_SHA[city] or digest(private / "eligible.parquet") != frozen["local_maps"][city]
            or digest(Path(__file__)) != frozen["evaluation_code_sha256"]):
        raise ValueError("The source, local map or evaluation code differs from the freeze")
    if any(digest(root / "exports" / name) != checksum for name, checksum in frozen["forecasts"].items()):
        raise ValueError("Frozen predictions or rule changed before access")
    path = private / "test_quality.parquet"
    receipt_path = root / f"{city}_test_access.json"
    rows = pd.read_parquet(private / "eligible.parquet")
    rows = rows.loc[rows.role.eq("test")].set_index("row_id")
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if digest(path) != receipt["cache_sha256"] or receipt["freeze_sha256"] != digest(root / "freeze.json"):
            raise ValueError("Held-out rating cache differs from the recorded access")
        return pd.read_parquet(path).set_index("row_id")
    if not path.exists():
        intent = {"source_sha256": SOURCE_SHA[city], "freeze_sha256": digest(root / "freeze.json"),
                  "requested_rows": len(rows), "started_utc": datetime.now(timezone.utc).isoformat()}
        # An incomplete read requires inspection before any second access.
        with (private / "test_access_started.json").open("x", encoding="utf-8") as f:
            json.dump(intent, f, sort_keys=True)
        data = select_quality(source, set(rows["followup_id"]), start="2023-10-01", end="2026-10-01")
        quality = apply_cleaning_rules(data, CleaningRules())
        audited = quality.audit.set_index(ID).reindex(rows.followup_id)
        valid = quality.eligible.set_index(ID)[SAP]
        cached = pd.DataFrame({"row_id": rows.index, "eligible": audited.eligible.to_numpy(),
                               "reason": audited.reason_codes.to_numpy(),
                               "later_sap": rows.followup_id.map(valid).to_numpy()})
        write_table(path, cached)
    result = pd.read_parquet(path).set_index("row_id")
    if not result.index.equals(rows.index) or not result.loc[result.eligible, "later_sap"].between(1, 100).all():
        raise ValueError("Incomplete held-out outcome cache")
    write_json(receipt_path, {"city": city, "rows_requested": len(rows), "accepted": int(result.eligible.sum()),
                              "exclusions": result.loc[~result.eligible, "reason"].value_counts().to_dict(),
                              "cache_sha256": digest(path), "freeze_sha256": digest(root / "freeze.json"),
                              "read_completed_utc": datetime.now(timezone.utc).isoformat()})
    return result


def selections(order: np.ndarray, multiplicity: np.ndarray, capacity: int) -> np.ndarray:
    """Number of appearances of each ranked row admitted under an exact, floored quota."""
    counts = multiplicity[order]
    k = int(counts.sum()) * capacity // 100
    before = np.cumsum(counts) - counts
    return np.minimum(counts, np.maximum(k - before, 0))


def evaluate_city(city: str, rows: pd.DataFrame, forecasts: pd.DataFrame, *, draws: int = 1000):
    if not forecasts.index.equals(rows.index) or not rows.index.is_unique:
        raise ValueError("Test rows are misaligned")
    ids = rows.index.to_numpy()
    y = rows.later_sap.to_numpy(dtype=float)
    low = y < 55
    forms = rows.form.to_numpy()
    type_names, type_number = np.unique(forms, return_inverse=True)
    eras = rows.regime.to_numpy()
    _, group_number = np.unique(rows.group.to_numpy(), return_inverse=True)
    groups = int(group_number.max()) + 1
    n = len(y)
    names = list(forecasts)
    predictions = forecasts.to_numpy(dtype=float)
    if not np.isfinite(predictions).all() or not np.isfinite(y).all():
        raise ValueError("Missing scores in paired comparison")
    errors = predictions - y[:, None]
    ranks = [np.lexsort((ids, predictions[:, j])) for j in range(len(names))]
    found_draw = np.empty((draws, len(names), len(CAPACITIES)), dtype=int)
    typed_draw = np.zeros((*found_draw.shape, len(type_names)), dtype=int)
    mae_draw = np.empty((draws, len(names)))
    typed_mae = np.full((draws, len(names), len(type_names)), np.nan)
    point_found = np.empty((len(names), len(CAPACITIES)), dtype=int)
    point_typed = np.zeros((*point_found.shape, len(type_names)), dtype=int)
    metrics, screening, comparisons, cells = [], [], [], []
    unit = np.ones(n, dtype=int)
    strata = [("all", "All", np.ones(n, dtype=bool))]
    strata += [("housing_type", f, forms == f) for f in sorted(set(forms))]
    strata += [("lodgement_period", e, eras == e) for e in sorted(set(eras))]
    for j, (name, rank) in enumerate(zip(names, ranks)):
        for category, label, mask in strata:
            observed = y[mask]
            err = errors[mask, j]
            residual = float(np.square(observed - observed.mean()).sum())
            metrics.append({"city": city, "model": name, "stratum": category, "level": label,
                            "n": int(mask.sum()), "buildings": int(len(np.unique(group_number[mask]))),
                            "mae": float(abs(err).mean()), "rmse": float(np.sqrt(np.square(err).mean())),
                            "r2": 1.0 - float(np.square(err).sum()) / residual if residual else np.nan})
        for c, capacity in enumerate(CAPACITIES):
            selected = selections(rank, unit, capacity).astype(bool)
            point_found[j, c] = int(low[rank][selected].sum())
            point_typed[j, c] = np.bincount(type_number[rank][selected & low[rank]], minlength=len(type_names))
            for category, label, mask in strata:
                nominated = selected & mask[rank]
                detected = int(low[rank][nominated].sum())
                total_low = int((low & mask).sum())
                count = int(nominated.sum())
                screening.append({"city": city, "model": name, "capacity_percent": capacity,
                                  "stratum": category, "level": label, "dwellings": int(mask.sum()),
                                  "low_total": total_low, "nominated": count, "found": detected,
                                  "missed": total_low - detected, "precision": detected / count if count else np.nan,
                                  "recall": detected / total_low if total_low else np.nan})
    rng = np.random.default_rng(42)
    for b in range(draws):
        multiplicity = np.bincount(rng.integers(groups, size=groups), minlength=groups)[group_number]
        weighted_errors = np.abs(errors) * multiplicity[:, None]
        mae_draw[b] = weighted_errors.sum(axis=0) / multiplicity.sum()
        for t in range(len(type_names)):
            in_type = type_number == t
            size = multiplicity[in_type].sum()
            if size:
                typed_mae[b, :, t] = weighted_errors[in_type].sum(axis=0) / size
        for j, rank in enumerate(ranks):
            ranked_low = low[rank]
            for c, cap in enumerate(CAPACITIES):
                hits = selections(rank, multiplicity, cap) * ranked_low
                typed_draw[b, j, c] = np.bincount(type_number[rank], weights=hits, minlength=len(type_names))
                found_draw[b, j, c] = hits.sum()
    all_mae = np.abs(errors).mean(axis=0)
    for j, name in enumerate(names):
        family = name.rsplit("_", 1)[0]
        refs = dict.fromkeys(["carry_sap", "catboost_global", family + "_global"])
        for ref in refs:
            if ref not in names or ref == name:
                continue
            r = names.index(ref)
            ci = np.quantile(mae_draw[:, j] - mae_draw[:, r], [.025, .975])
            for c, cap in enumerate(CAPACITIES):
                diff = point_found[j, c] - point_found[r, c]
                interval = np.quantile(found_draw[:, j, c] - found_draw[:, r, c], [.025, .975])
                comparisons.append({"city": city, "model": name, "reference": ref, "capacity_percent": cap,
                                    "stratum": "all", "level": "All",
                                    "found_difference": int(diff), "found_lo": interval[0], "found_hi": interval[1],
                                    "missed_difference": -int(diff), "mae_difference": all_mae[j] - all_mae[r],
                                    "mae_lo": ci[0], "mae_hi": ci[1]})
                for t, form in enumerate(type_names):
                    change = int(point_typed[j, c, t] - point_typed[r, c, t])
                    limits = np.quantile(typed_draw[:, j, c, t] - typed_draw[:, r, c, t], [.025, .975])
                    e = np.abs(errors[type_number == t])
                    mae_limits = np.nanquantile(typed_mae[:, j, t] - typed_mae[:, r, t], [.025, .975])
                    comparisons.append({"city": city, "model": name, "reference": ref, "capacity_percent": cap,
                                        "stratum": "housing_type", "level": form, "found_difference": change,
                                        "found_lo": limits[0], "found_hi": limits[1], "missed_difference": -change,
                                        "mae_difference": e[:, j].mean() - e[:, r].mean(),
                                        "mae_lo": mae_limits[0], "mae_hi": mae_limits[1]})
    for (family, form) in ((f, t) for f in FAMILIES for t in set(forms)):
        if family + "_separate" not in names:
            continue
        mask = forms == form
        separate = abs(errors[mask, names.index(family + "_separate")]).mean()
        stock = abs(errors[mask, names.index(family + "_global")]).mean()
        cells.append({"city": city, "family": family, "segment": form, "n": int(mask.sum()),
                      "separate_minus_global_mae": separate - stock})
    return metrics, screening, comparisons, cells


def evaluate(root: Path, sources: dict[str, Path]) -> None:
    frozen = read_json(root / "freeze.json")
    results = [[] for _ in range(4)]
    for city in CITIES:
        outcomes = read_test_once(sources[city], city, root, frozen)
        rows = pd.read_parquet(root / "private" / city / "eligible.parquet").set_index("row_id")
        rows = rows.loc[outcomes.index[outcomes.eligible]].join(outcomes[["later_sap"]])
        forecast = pd.read_parquet(root / "exports" / f"{city}_forecasts.parquet").set_index("row_id").loc[rows.index]
        forecast.insert(0, "carry_sap", rows.carry_sap)
        for acc, new in zip(results, evaluate_city(city, rows, forecast, draws=frozen["resamples"])):
            acc.extend(new)
    table_dir = root / "results"
    for name, rows in zip(("accuracy", "screening", "paired_comparisons"), results):
        write_csv(table_dir / f"{name}.csv", rows)
    rule = pd.read_csv(root / "exports" / "frozen_rule_scores.csv")
    rule = rule.merge(pd.DataFrame(results[3]), on=["city", "family", "segment"], validate="one_to_one")
    rule = rule.sort_values(["city", "rule_probability"], ascending=[True, False])
    write_csv(table_dir / "external_rule.csv", rule)
    good = rule.separate_minus_global_mae < 0
    auc = float(roc_auc_score(good, rule.rule_probability)) if good.nunique() > 1 else None
    write_json(table_dir / "summary.json", {"rule_cells": len(rule), "rule_auc_descriptive": auc,
                                           "rule_cells_helped": int(good.sum()),
                                           "freeze_sha256": digest(root / "freeze.json"),
                                           "files": {f.name: digest(f) for f in sorted(table_dir.glob("*.csv"))}})
