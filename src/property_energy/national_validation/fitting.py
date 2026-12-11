"""Local and shared fits of the national study on CREATE (registration of 2026-11-21, §5).

Local fits repeat the two-authority procedure of 19 November 2026 for any authority. The shared
model is one fit per family on the train rows of all authorities. Later ratings are sealed and
never reach this module.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from property_energy.config import MODEL_FEATURES
from property_energy.external_validation.fitting import FAMILIES, STAGES, WEIGHTS, load_inputs
from property_energy.external_validation.prepare import digest, write_json, write_once, write_table
from property_energy.modeling import paper4_training as training


RULE_SHA = "b53329f6d02042fce3bba84de0be5b9d39382c59fbb49de10b2711249ecdcfab"
ARMS = ("global", "separate", "partial")
SHARED = "_shared"


def run_fit(root: Path, authority: str, family: str, stage: str) -> None:
    """One family and stage of one authority: the stock-wide fit and every housing-type weight."""
    folder = root / "inputs" / authority
    dev, held, config = load_inputs(folder)
    roles = config["stages"][stage]
    fit, tune, pred = [pd.Index(roles[k], name="row_id") for k in ("fit", "tune", "predict")]
    if (set(fit) & set(tune)) or (set(fit) & set(pred)) or (set(tune) & set(pred)):
        raise ValueError("Row leakage across roles")
    future = held if stage == "final" else dev
    if (set(fit) | set(tune) | (set(pred) if stage != "final" else set())) != set(dev.index):
        raise ValueError("Incomplete development partition")
    if stage == "final" and set(pred) != set(held.index):
        raise ValueError("Incomplete confirmation partition")
    dst = root / "runs" / authority / family / stage
    receipt = dst / "fits.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved["predictions_sha256"] != digest(dst / "predictions.parquet"):
            raise ValueError("Incomplete previous output")
        return
    cache = root / "cache" / authority / digest(folder / "manifest.json")
    fields = list(MODEL_FEATURES)
    y = dev["later_sap"]
    fit_x = dev.loc[fit, fields]
    tune_x = dev.loc[tune, fields]
    pred_x = future.loc[pred, fields]
    outcomes = []
    receipts = []

    def run(fit_ids, tune_ids, predict_ids, weights=None):
        request = training.FitRequest(family, "SAP", fit_x.loc[fit_ids], y.loc[fit_ids].to_numpy(),
                                      tune_x.loc[tune_ids], y.loc[tune_ids].to_numpy(),
                                      {"predict": pred_x.loc[predict_ids]}, weights=weights)
        return training.cached_fit(cache, request)[0]

    def record(result, segment, weight, predict_ids, derived=False):
        operational = result.operational("predict")
        if not np.isfinite(operational).all() or tuple(map(str, predict_ids)) != tuple(result.row_ids["predict"]):
            raise ValueError("Misaligned model predictions")
        outcomes.append(pd.DataFrame({"row_id": predict_ids, "segment": segment,
                                      "weight": weight, "forecast": operational}))
        receipts.append({"segment": segment, "weight": weight, "derived": derived, "key": result.key,
                         "candidate_count": len(result.candidates), "selected": result.selected,
                         "selected_params": result.chosen.params, "best_iteration": result.chosen.best_iteration,
                         "seconds": result.seconds, "validation_mae": result.chosen.development_mae})

    stock = run(fit, tune, pred)
    record(stock, "Global", None, pred)
    residual = pd.Series(stock.operational("development"), index=tune) - y.loc[tune]
    relative_bias = {}
    for segment in config["segments"]:
        in_fit = fit_x["PROPERTY_TYPE"].str.casefold().eq(segment.casefold()).to_numpy()
        these_tune = tune[tune_x["PROPERTY_TYPE"].str.casefold().eq(segment.casefold())]
        these_pred = pred[pred_x["PROPERTY_TYPE"].str.casefold().eq(segment.casefold())]
        relative_bias[segment] = float(abs(residual.loc[these_tune].mean()) / residual.abs().mean())
        for weight in WEIGHTS:
            derived = weight == 1 and family in ("ridge", "random_forest")
            if derived:
                result = training.reselect(stock, these_tune, y.loc[these_tune].to_numpy(),
                                           {"predict": ("predict", these_pred)})
            elif weight == 0:
                result = run(fit[in_fit], these_tune, these_pred)
            else:
                result = run(fit, these_tune, these_pred, np.where(in_fit, 1.0, weight))
            record(result, segment, weight, these_pred, derived)
    write_table(dst / "predictions.parquet", pd.concat(outcomes, ignore_index=True))
    write_json(receipt, {"city": authority, "family": family, "stage": stage, "fits": receipts,
                         "relative_bias": relative_bias, "library_versions": training.library_versions(),
                         "training_sha256": training.code_sha256(), "job_id": os.getenv("SLURM_JOB_ID"),
                         "node": os.getenv("SLURMD_NODENAME"), "cpus": os.getenv("SLURM_CPUS_PER_TASK"),
                         "predictions_sha256": digest(dst / "predictions.parquet")})


def _rule(root: Path) -> dict:
    path = root / "rule" / "rule.json"
    if digest(path) != RULE_SHA:
        raise ValueError("The original logistic rule has changed")
    return json.loads(path.read_text(encoding="utf-8"))["SAP"]


def assemble_authority(root: Path, authority: str) -> dict:
    """Choose the weights from out-of-fold development errors and write the local forecasts."""
    dev, held, config = load_inputs(root / "inputs" / authority)
    stages = STAGES if config["segments"] else ("final",)
    predictions = pd.DataFrame(index=held.index)
    cells, jobs = [], []
    for family in FAMILIES:
        errors = []
        for stage in stages:
            folder = root / "runs" / authority / family / stage
            receipt = json.loads((folder / "fits.json").read_text())
            path = folder / "predictions.parquet"
            if receipt["predictions_sha256"] != digest(path):
                raise ValueError("Forecast checksum mismatch")
            table = pd.read_parquet(path)
            jobs.append(receipt)
            if stage == "final":
                final = table
                bias = receipt["relative_bias"]
            else:
                curve = table.loc[table.segment != "Global"].copy()
                curve["error"] = (curve["forecast"] - curve["row_id"].map(dev["later_sap"])).abs()
                errors.append(curve)
        global_pred = final.loc[final.segment.eq("Global")].set_index("row_id")["forecast"].reindex(held.index)
        predictions[family + "_global"] = global_pred
        separate, partial = global_pred.copy(), global_pred.copy()
        if config["segments"]:
            outfold = pd.concat(errors, ignore_index=True)
            if outfold.duplicated(["row_id", "segment", "weight"]).any():
                raise ValueError("Duplicate out-of-fold forecast")
        for segment in config["segments"]:
            curve = outfold.loc[outfold.segment.eq(segment)]
            target_ids = set(dev.index[dev.PROPERTY_TYPE.str.casefold() == segment.casefold()])
            if any(set(curve.loc[curve.weight.eq(w), "row_id"]) != target_ids for w in WEIGHTS):
                raise ValueError("Incomplete out-of-fold pooling curve")
            values = curve.groupby("weight")["error"].mean()
            best = min(WEIGHTS, key=lambda w: (values[w], -w))
            subset = final.loc[final.segment.eq(segment)]
            for series, weight in ((separate, 0.0), (partial, best)):
                result = subset.loc[subset.weight.eq(weight)].set_index("row_id")["forecast"]
                needed = set(held.index[held.PROPERTY_TYPE.str.casefold() == segment.casefold()])
                if set(result.index) != needed:
                    raise ValueError("Incomplete final segment forecast")
                series.loc[result.index] = result
            cells.append({"city": authority, "family": family, "segment": segment, "weight": best,
                          "oof_mae": float(values[best]), "relative_bias": bias[segment],
                          "curve": {format(w, "g"): float(values[w]) for w in WEIGHTS}})
        predictions[family + "_separate"] = separate
        predictions[family + "_partial"] = partial
    if predictions.isna().any().any() or not np.isfinite(predictions.to_numpy()).all():
        raise ValueError("Missing forecast")
    rule_rows = []
    if config["segments"]:
        from property_energy.modeling.paper4_analysis import input_divergence
        from property_energy.modeling.paper4_develop import rule_scores

        rule = _rule(root)
        local = pd.read_parquet(root / "private" / authority / "eligible.parquet").set_index("row_id")
        fitting = config["stages"]["final"]["fit"]
        features = dev.loc[fitting, list(MODEL_FEATURES)]
        groups = local.loc[fitting, "group"]
        forms = local.loc[fitting, "form"].to_numpy()
        table = pd.DataFrame(cells)
        for segment in config["segments"]:
            count = int((forms == segment).sum())
            subset = table.loc[table.segment.eq(segment)].copy()
            subset["log_n_s"] = np.log(count)
            subset["share"] = count / len(forms)
            subset["input_divergence"] = input_divergence(features, forms, groups, city_code=authority,
                                                          scheme="T", segment=segment)
            subset["rule_probability"] = rule_scores(rule, subset)
            rule_rows.extend(subset.drop(columns="curve").to_dict("records"))
    folder = root / "assembled" / authority
    write_table(folder / "forecasts.parquet", predictions.reset_index())
    result = {"authority": authority, "cells": cells, "rule": rule_rows, "jobs": jobs,
              "forecasts_sha256": digest(folder / "forecasts.parquet")}
    write_json(folder / "selection.json", result)
    return result


def fit_authority(root: Path, authority: str) -> None:
    """Every local fit of one authority, then its assembly. Authorities without a local model are skipped."""
    config = json.loads((root / "inputs" / authority / "partitions.json").read_text(encoding="utf-8"))
    if not config["local_model"]:
        raise ValueError("This authority has no local model")
    if (root / "assembled" / authority / "selection.json").exists():
        return
    for family in FAMILIES:
        for stage in (STAGES if config["segments"] else ("final",)):
            run_fit(root, authority, family, stage)
    assemble_authority(root, authority)


def authorities(root: Path) -> list[str]:
    return sorted(path.parent.name for path in (root / "inputs").glob("*/manifest.json"))


def shared_frames(root: Path):
    """Train, validation and test rows of all authorities, indexed by authority and row number."""
    fit, tune, predict = [], [], []
    for authority in authorities(root):
        dev, held, config = load_inputs(root / "inputs" / authority)
        final = config["stages"]["final"]
        for rows, ids, target in ((dev, final["fit"], fit), (dev, final["tune"], tune), (held, list(held.index), predict)):
            part = rows.loc[ids]
            target.append(part.set_axis([f"{authority}:{row}" for row in part.index]))
    return [pd.concat(parts) for parts in (fit, tune, predict)]


def run_shared(root: Path, family: str) -> dict:
    dst = root / "runs" / SHARED / family
    receipt_path = dst / "fits.json"
    if receipt_path.exists():
        return json.loads(receipt_path.read_text(encoding="utf-8"))
    fit, tune, predict = shared_frames(root)
    fields = list(MODEL_FEATURES)
    request = training.FitRequest(family, "SAP", fit[fields], fit["later_sap"].to_numpy(), tune[fields],
                                  tune["later_sap"].to_numpy(), {"predict": predict[fields]})
    result = training.cached_fit(root / "cache" / SHARED, request)[0]
    operational = result.operational("predict")
    if not np.isfinite(operational).all() or tuple(predict.index) != tuple(result.row_ids["predict"]):
        raise ValueError("Misaligned shared predictions")
    keys = pd.Series(predict.index).str.split(":", n=1, expand=True)
    table = pd.DataFrame({"authority": keys[0].to_numpy(), "row_id": keys[1].astype(int).to_numpy(),
                          "forecast": operational})
    write_table(dst / "predictions.parquet", table)
    receipt = {"family": family, "key": result.key, "fit_rows": len(fit), "tune_rows": len(tune),
               "predict_rows": len(predict), "authorities": len(authorities(root)),
               "candidate_count": len(result.candidates), "selected": result.selected,
               "selected_params": result.chosen.params, "best_iteration": result.chosen.best_iteration,
               "seconds": result.seconds, "validation_mae": result.chosen.development_mae,
               "library_versions": training.library_versions(), "training_sha256": training.code_sha256(),
               "job_id": os.getenv("SLURM_JOB_ID"), "node": os.getenv("SLURMD_NODENAME"),
               "cpus": os.getenv("SLURM_CPUS_PER_TASK"), "predictions_sha256": digest(dst / "predictions.parquet")}
    write_json(receipt_path, receipt)
    return receipt


def export(root: Path) -> dict:
    """Join local and shared forecasts of every test dwelling and list what the laptop receives."""
    shared = {}
    for family in FAMILIES:
        receipt = json.loads((root / "runs" / SHARED / family / "fits.json").read_text(encoding="utf-8"))
        path = root / "runs" / SHARED / family / "predictions.parquet"
        if receipt["predictions_sha256"] != digest(path):
            raise ValueError("Shared forecast checksum mismatch")
        shared[family] = (receipt, pd.read_parquet(path).set_index(["authority", "row_id"])["forecast"])
    columns = [f"{family}_{arm}" for family in FAMILIES for arm in (*ARMS, "shared")]
    forecasts, maps, rows, cells, rule, jobs = [], [], [], [], [], []
    for authority in authorities(root):
        summary = json.loads((root / "preparation" / f"{authority}.json").read_text(encoding="utf-8"))
        scope = json.loads((root / "preflight" / "authorities" / f"{authority}.json").read_text(encoding="utf-8"))["scope"]
        eligible = pd.read_parquet(root / "private" / authority / "eligible.parquet")
        if digest(root / "private" / authority / "eligible.parquet") != summary["eligible_map_sha256"]:
            raise ValueError("Eligible map differs from the preparation")
        test = eligible.loc[eligible.role.eq("test")].set_index("row_id")
        table = pd.DataFrame(index=test.index, columns=columns, dtype=float)
        if summary["local_model"]:
            selection = json.loads((root / "assembled" / authority / "selection.json").read_text(encoding="utf-8"))
            path = root / "assembled" / authority / "forecasts.parquet"
            if selection["forecasts_sha256"] != digest(path):
                raise ValueError("Local forecast checksum mismatch")
            local = pd.read_parquet(path).set_index("row_id")
            if set(local.index) != set(test.index):
                raise ValueError("Local forecasts do not cover the test dwellings")
            table.loc[:, list(local.columns)] = local.reindex(test.index)
            cells.extend(selection["cells"])
            rule.extend(selection["rule"])
            jobs.extend(selection["jobs"])
        for family in FAMILIES:
            keys = pd.MultiIndex.from_product([[authority], test.index])
            table[f"{family}_shared"] = shared[family][1].reindex(keys).to_numpy()
        needed = columns if summary["local_model"] else [c for c in columns if c.endswith("_shared")]
        if not np.isfinite(table[needed].to_numpy(dtype=float)).all() or not test.carry_sap.between(1, 100).all():
            raise ValueError(f"A required forecast is missing for {authority}")
        forecasts.append(table.reset_index().assign(authority=authority))
        maps.append(test.reset_index().assign(authority=authority)[
            ["authority", "row_id", "followup_id", "group", "form", "tenure_class", "carry_sap", "regime"]])
        rows.append({"authority": authority, "label": scope["label"], "region": scope["region"],
                     "country": scope["country"], "local_model": summary["local_model"],
                     "modelled_types": "+".join(summary["modelled_types"]), "size_class": summary["size_class"],
                     "pool_dwellings": summary["pool"]["dwellings"], "pool_buildings": summary["pool"]["buildings"],
                     "test_dwellings": summary["test"]["dwellings"], "test_buildings": summary["test"]["buildings"],
                     "eligible_map_sha256": summary["eligible_map_sha256"]})
    folder = root / "exports"
    write_table(folder / "forecasts.parquet", pd.concat(forecasts, ignore_index=True)[["authority", "row_id", *columns]])
    write_table(folder / "test_map.parquet", pd.concat(maps, ignore_index=True))
    write_once(folder / "authorities.csv", pd.DataFrame(rows).to_csv(index=False, lineterminator="\n").encode())
    write_json(folder / "model_selection.json", {"cells": cells, "rule": rule, "jobs": jobs,
                                                 "shared": {family: shared[family][0] for family in FAMILIES}})
    names = ["forecasts.parquet", "test_map.parquet", "authorities.csv", "model_selection.json"]
    manifest = {name: digest(folder / name) for name in names}
    write_json(folder / "manifest.json", manifest)
    return manifest
