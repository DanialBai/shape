"""CREATE jobs for the two-city external validation. Future outcomes stay local."""

from __future__ import annotations

import json
import os
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from property_energy.config import MODEL_FEATURES
from property_energy.external_validation.prepare import digest, write_json, write_table
from property_energy.modeling import paper4_training as training


FAMILIES = ("random_forest", "catboost", "xgboost", "ridge")
CITIES = ("E08000035", "E06000043")
STAGES = ("final", "0", "1", "2")
WEIGHTS = (0.0, 0.1, 0.25, 0.5, 1.0)
TASKS = tuple((city, family, stage) for family, city, stage in product(FAMILIES, CITIES, STAGES))


def load_inputs(folder: Path):
    manifest = json.loads((folder / "manifest.json").read_text())
    names = {"development.parquet", "confirmation.parquet", "partitions.json"}
    if set(manifest["files"]) != names or any(digest(folder / k) != v for k, v in manifest["files"].items()):
        raise ValueError("Transfer manifest mismatch")
    dev = pd.read_parquet(folder / "development.parquet")
    test = pd.read_parquet(folder / "confirmation.parquet")
    fields = ["row_id", *MODEL_FEATURES]
    if list(dev) != [*fields, "later_sap"] or list(test) != fields:
        raise ValueError("Unexpected model-table schema")
    if not dev["row_id"].is_unique or not test["row_id"].is_unique or set(dev.row_id) & set(test.row_id):
        raise ValueError("Nonunique case identifiers")
    if not dev["later_sap"].between(1, 100).all():
        raise ValueError("Invalid development rating")
    part = json.loads((folder / "partitions.json").read_text())
    if part["authority"] != manifest["city"]:
        raise ValueError("Partition authority mismatch")
    return dev.set_index("row_id"), test.set_index("row_id"), part


def run_task(root: Path, task: int) -> None:
    city, family, stage = TASKS[task]
    folder = root / "inputs" / city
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
    dst = root / "runs" / city / family / stage
    receipt = dst / "fits.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved["predictions_sha256"] != digest(dst / "predictions.parquet"):
            raise ValueError("Incomplete previous output")
        return
    cache = root / "cache" / city / digest(folder / "manifest.json")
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
    write_json(receipt, {"city": city, "family": family, "stage": stage, "fits": receipts,
                         "relative_bias": relative_bias, "library_versions": training.library_versions(),
                         "training_sha256": training.code_sha256(), "job_id": os.getenv("SLURM_JOB_ID"),
                         "node": os.getenv("SLURMD_NODENAME"), "cpus": os.getenv("SLURM_CPUS_PER_TASK"),
                         "predictions_sha256": digest(dst / "predictions.parquet")})


def assemble(root: Path) -> None:
    """Choose weights from out-of-fold development errors and publish only final compact predictions."""
    rows, fits = [], []
    for city in CITIES:
        dev, held, config = load_inputs(root / "inputs" / city)
        predictions = pd.DataFrame(index=held.index)
        for family in FAMILIES:
            errors = []
            for stage in STAGES:
                folder = root / "runs" / city / family / stage
                receipt = json.loads((folder / "fits.json").read_text())
                path = folder / "predictions.parquet"
                if receipt["predictions_sha256"] != digest(path):
                    raise ValueError("Forecast checksum mismatch")
                table = pd.read_parquet(path)
                fits.append(receipt)
                if stage == "final":
                    final = table
                    bias = receipt["relative_bias"]
                else:
                    curve = table.loc[table.segment != "Global"].copy()
                    curve["error"] = (curve["forecast"] - curve["row_id"].map(dev["later_sap"])).abs()
                    errors.append(curve)
            outfold = pd.concat(errors, ignore_index=True)
            if outfold.duplicated(["row_id", "segment", "weight"]).any():
                raise ValueError("Duplicate out-of-fold forecast")
            global_pred = final.loc[final.segment.eq("Global")].set_index("row_id")["forecast"].reindex(held.index)
            predictions[family + "_global"] = global_pred
            separate, partial = global_pred.copy(), global_pred.copy()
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
                rows.append({"city": city, "family": family, "segment": segment, "weight": best,
                             "oof_mae": values[best], "relative_bias": bias[segment],
                             "curve": {format(w, "g"): float(values[w]) for w in WEIGHTS}})
            predictions[family + "_separate"] = separate
            predictions[family + "_partial"] = partial
        if predictions.isna().any().any() or not np.isfinite(predictions.to_numpy()).all():
            raise ValueError("Missing forecast")
        write_table(root / "exports" / f"{city}_forecasts.parquet", predictions.reset_index())
    write_json(root / "exports" / "model_selection.json", {"cells": rows, "jobs": fits})
    names = [f"{c}_forecasts.parquet" for c in CITIES] + ["model_selection.json"]
    write_json(root / "exports" / "model_manifest.json", {name: digest(root / "exports" / name) for name in names})
