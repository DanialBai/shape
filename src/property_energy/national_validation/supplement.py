"""Own, borrowed and shared models of the national test: tables and fits on CREATE.

Supplementary registration of 2026-12-23, §5, and the authority-level table of §4 A2. Every fit uses the
training adapter unchanged and reads the prepared frames of the national namespace, which hold ratings of the
development window only. Ratings of the test window are sealed and never reach this module. It writes to its
own namespace and to nothing under the national one.
"""

from __future__ import annotations

import io
import json
import os
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from property_energy.config import MODEL_FEATURES
from property_energy.external_validation.fitting import load_inputs
from property_energy.external_validation.prepare import digest, write_json, write_once, write_table
from property_energy.modeling import paper4_training as training
from property_energy.modeling.paper4_design import segment_frame
from property_energy.national_validation.fitting import authorities, shared_frames

FAMILIES = ("catboost", "ridge")
FOLDS = 10
SIZES = (500, 1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 64_000, 128_000, 256_000, 512_000)
SALT = "paper4-supplement"
LOW = 55
TOLERANCE = 1e-9
FIELDS = list(MODEL_FEATURES)
KEYS = ["authority", "row_id"]
FRAMES = ("fit", "tune", "predict")
TABLES = ("authorities.csv", "stock_profile.csv", "folds.csv", "donors.csv", "pools.csv", "donor_tasks.json")
DONOR_BATCH = 15


def replicates(size: int) -> int:
    """Replicates of a pool size (registration §5.3)."""
    return 5 if size <= 16_000 else 3 if size <= 128_000 else 1


POOLS = tuple((size, replicate) for size in SIZES for replicate in range(1, replicates(size) + 1))


def _hash(*parts: object) -> str:
    return sha256("|".join(map(str, (SALT, *parts))).encode("utf-8")).hexdigest()


def _csv(path: Path, frame: pd.DataFrame) -> None:
    write_once(path, frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))


# ---------------------------------------------------------------------------
# Outcome-free rules
# ---------------------------------------------------------------------------


def fold_table(codes) -> dict[str, int]:
    """Fold of every authority: position in the hash order, modulo the number of folds (§5.1)."""
    order = sorted(codes, key=lambda code: _hash("pooled-without", code))
    return {code: position % FOLDS for position, code in enumerate(order)}


def group_sizes(frame: pd.DataFrame) -> pd.DataFrame:
    """Homes of every building group, one line per authority and group."""
    return frame.groupby(["authority", "group"], sort=True).size().rename("homes").reset_index()


def pool_order(groups: pd.DataFrame, replicate: int) -> pd.DataFrame:
    """Building groups in the hash order of one replicate, with the running number of homes (§5.3)."""
    keys = [_hash("pool", replicate, authority, group) for authority, group in zip(groups["authority"], groups["group"])]
    order = groups.assign(key=keys).sort_values("key", kind="stable").reset_index(drop=True)
    order["cumulative"] = order["homes"].cumsum()
    return order


def prefix(order: pd.DataFrame, target: float) -> pd.DataFrame:
    """The shortest prefix of an order that holds at least ``target`` homes."""
    cumulative = order["cumulative"].to_numpy()
    if target <= 0 or target > cumulative[-1]:
        raise ValueError("The pool size lies outside the available homes")
    return order.iloc[: int(np.searchsorted(cumulative, target, side="left")) + 1]


def members(frame: pd.DataFrame, chosen: pd.DataFrame) -> np.ndarray:
    """Rows of a frame whose building group is in the chosen prefix."""
    return pd.MultiIndex.from_frame(frame[["authority", "group"]]).isin(pd.MultiIndex.from_frame(chosen[["authority", "group"]]))


def pool_frames(fit: pd.DataFrame, tune: pd.DataFrame, size: int, replicate: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fitting and tuning rows of one pool: whole building groups, tuning in the national proportion."""
    fit_rows = fit.loc[members(fit, prefix(pool_order(group_sizes(fit), replicate), size))]
    tune_rows = tune.loc[members(tune, prefix(pool_order(group_sizes(tune), replicate), size * len(tune) / len(fit)))]
    return fit_rows, tune_rows


def stock_distance(profile: pd.DataFrame) -> pd.DataFrame:
    """Total variation distance between the shares of two authorities over the segments (§5.2)."""
    shares = profile.div(profile.sum(axis=1), axis=0).to_numpy(dtype=float)
    distance = np.zeros((len(profile), len(profile)))
    for position, row in enumerate(shares):
        distance[position] = 0.5 * np.abs(shares - row).sum(axis=1)
    return pd.DataFrame(distance, index=profile.index, columns=profile.index)


def donor_table(catalogue: pd.DataFrame, distance: pd.DataFrame) -> pd.DataFrame:
    """The donor of every target under the three rules that use no rating of the test window (§5.2)."""
    table = catalogue.set_index("authority")
    donors = sorted(table.index[table["local_model"]])
    largest = lambda codes: min(codes, key=lambda code: (-table.at[code, "pool_rows"], code))  # noqa: E731
    lines = []
    for target in sorted(table.index):
        others = [code for code in donors if code != target]
        nearest = min(others, key=lambda code: (distance.at[target, code], code))
        regional = [code for code in others if table.at[code, "region"] == table.at[target, "region"]]
        lines.append({"authority": target, "nearest_stock": nearest, "stock_distance": float(distance.at[target, nearest]),
                      "largest_in_region": largest(regional), "largest_overall": largest(others)})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------------------
# Frames and tables
# ---------------------------------------------------------------------------


def national_frames(national: Path) -> dict[str, pd.DataFrame]:
    """Fitting, tuning and test-candidate rows of all authorities, exactly as the registered shared fit read them.

    The frames are built in memory from the prepared inputs. Each carries the authority, the row number and the
    building group beside the model fields; the fitting and tuning frames also hold the development rating.
    """
    groups: dict[str, str] = {}
    for authority in authorities(national):
        eligible = pd.read_parquet(national / "private" / authority / "eligible.parquet", columns=["row_id", "group"])
        groups.update({f"{authority}:{row}": group for row, group in zip(eligible["row_id"], eligible["group"])})
    frames = {}
    for name, frame in zip(FRAMES, shared_frames(national)):
        keys = pd.Series(frame.index, index=frame.index).str.split(":", n=1, expand=True)
        table = frame.copy()
        table["authority"] = keys[0]
        table["row_id"] = keys[1].astype(int)
        table["group"] = [groups[key] for key in frame.index]
        if not table.index.is_unique:
            raise ValueError("A row occurs twice in a national frame")
        frames[name] = table
    return frames


def frame_record(frames: dict[str, pd.DataFrame]) -> dict:
    """Row counts and row-key hashes of the frames, for the receipts."""
    return {name: {"rows": len(frame), "row_keys_sha256": sha256("\n".join(frame.index).encode("utf-8")).hexdigest()}
            for name, frame in frames.items()}


def build_tables(national: Path, root: Path) -> dict:
    """Authority table, stock profiles, folds, donors, pools and the donor batches. No rating of the test window."""
    path = root / "tables" / "manifest.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    frames = national_frames(national)
    fit, tune, predict = (frames[name] for name in FRAMES)
    pool = pd.concat([fit, tune])
    catalogue = pd.read_csv(national / "exports" / "authorities.csv", keep_default_na=False)
    catalogue["local_model"] = catalogue["local_model"].astype(str).eq("True")
    count = lambda frame: frame.groupby("authority").size()  # noqa: E731
    table = catalogue[["authority", "label", "region", "country", "local_model", "size_class", "pool_dwellings"]].copy()
    table["fit_rows"] = table["authority"].map(count(fit)).fillna(0).astype(int)
    table["tune_rows"] = table["authority"].map(count(tune)).fillna(0).astype(int)
    table["pool_rows"] = table["fit_rows"] + table["tune_rows"]
    table["test_candidates"] = table["authority"].map(count(predict)).fillna(0).astype(int)
    table["development_low"] = table["authority"].map(count(pool.loc[pool["later_sap"] < LOW])).fillna(0).astype(int)
    table["development_low_fit"] = table["authority"].map(count(fit.loc[fit["later_sap"] < LOW])).fillna(0).astype(int)
    if not table["pool_rows"].eq(table["pool_dwellings"]).all() or set(table["authority"]) != set(predict["authority"]):
        raise ValueError("The frames do not reproduce the registered development pools")
    table["fold"] = table["authority"].map(fold_table(table["authority"]))
    segments = segment_frame(pool[["PROPERTY_TYPE", "CONSTRUCTION_AGE_BAND"]])["TA"].to_numpy()
    profile = pd.crosstab(pool["authority"].to_numpy(), segments).reindex(sorted(table["authority"]), fill_value=0)
    donors = donor_table(table, stock_distance(profile))
    orders = {(name, replicate): pool_order(group_sizes(frame), replicate)
              for name, frame in (("fit", fit), ("tune", tune)) for replicate in range(1, replicates(SIZES[0]) + 1)}
    lines = []
    for size, replicate in POOLS:
        chosen = prefix(orders[("fit", replicate)], size)
        tuning = prefix(orders[("tune", replicate)], size * len(tune) / len(fit))
        ids = "\n".join(chosen["authority"] + "|" + chosen["group"])
        lines.append({"size": size, "replicate": replicate, "fit_groups": len(chosen), "fit_rows": int(chosen["homes"].sum()),
                      "tune_groups": len(tuning), "tune_rows": int(tuning["homes"].sum()),
                      "authorities": int(chosen["authority"].nunique()),
                      "fit_groups_sha256": sha256(ids.encode("utf-8")).hexdigest()})
    local = table.loc[table["local_model"]].sort_values(["pool_rows", "authority"], ascending=[False, True])["authority"].tolist()
    batches = -(-len(local) // DONOR_BATCH)
    folder = root / "tables"
    _csv(folder / "authorities.csv", table.sort_values("authority"))
    _csv(folder / "stock_profile.csv", profile.rename_axis("authority").reset_index())
    _csv(folder / "folds.csv", table[["authority", "fold"]].sort_values("authority"))
    _csv(folder / "donors.csv", donors)
    _csv(folder / "pools.csv", pd.DataFrame(lines))
    write_json(folder / "donor_tasks.json", {"tasks": [local[batch::batches] for batch in range(batches)]})
    manifest = {"files": {name: digest(folder / name) for name in TABLES}, "authorities": len(table),
                "donors": len(local), "pools": len(lines), "frames": frame_record(frames),
                "input_manifests": {code: digest(national / "inputs" / code / "manifest.json") for code in authorities(national)}}
    write_json(path, manifest)
    return manifest


def read_table(root: Path, name: str) -> pd.DataFrame:
    manifest = json.loads((root / "tables" / "manifest.json").read_text(encoding="utf-8"))
    if digest(root / "tables" / name) != manifest["files"][name]:
        raise ValueError(f"{name} differs from its manifest")
    table = pd.read_csv(root / "tables" / name, keep_default_na=False)
    if "local_model" in table:
        table["local_model"] = table["local_model"].astype(str).eq("True")
    return table


def checked_frames(national: Path, root: Path) -> dict[str, pd.DataFrame]:
    """The national frames, after checking that they are the frames the tables were built from."""
    frames = national_frames(national)
    manifest = json.loads((root / "tables" / "manifest.json").read_text(encoding="utf-8"))
    if frame_record(frames) != manifest["frames"]:
        raise ValueError("The national frames differ from those of the tables")
    return frames


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------


def _fit(family: str, fit: pd.DataFrame, tune: pd.DataFrame, predict: pd.DataFrame, **settings) -> training.FitResult:
    if set(fit.index) & set(predict.index) or set(tune.index) & set(predict.index) or set(fit.index) & set(tune.index):
        raise ValueError("Row leakage across roles")
    request = training.FitRequest(family, "SAP", fit[FIELDS], fit["later_sap"].to_numpy(), tune[FIELDS],
                                  tune["later_sap"].to_numpy(), {"predict": predict[FIELDS]}, **settings)
    result = training.fit_family(request)
    result.key = request.cache_key()
    forecast = result.operational("predict")
    if not np.isfinite(forecast).all() or tuple(predict.index) != tuple(result.row_ids["predict"]):
        raise ValueError("Misaligned model predictions")
    return result


def _receipt(result: training.FitResult, fit: pd.DataFrame, tune: pd.DataFrame, predict: pd.DataFrame, **extra) -> dict:
    return {**extra, "family": result.family, "key": result.key, "fit_rows": len(fit), "tune_rows": len(tune),
            "predict_rows": len(predict), "candidate_count": len(result.candidates), "selected": result.selected,
            "selected_params": result.chosen.params, "best_iteration": result.chosen.best_iteration,
            "seconds": result.seconds, "validation_mae": result.chosen.development_mae,
            "library_versions": training.library_versions(), "training_sha256": training.code_sha256(),
            "job_id": os.getenv("SLURM_JOB_ID"), "node": os.getenv("SLURMD_NODENAME"), "cpus": os.getenv("SLURM_CPUS_PER_TASK")}


def _done(folder: Path) -> dict | None:
    receipt = folder / "fits.json"
    if not receipt.exists():
        return None
    saved = json.loads(receipt.read_text(encoding="utf-8"))
    if saved["predictions_sha256"] != digest(folder / "predictions.parquet"):
        raise ValueError("Incomplete previous output")
    return saved


def _store(folder: Path, result: training.FitResult, fit, tune, predict, **extra) -> dict:
    table = predict[KEYS].reset_index(drop=True).assign(forecast=result.operational("predict"))
    write_table(folder / "predictions.parquet", table)
    receipt = _receipt(result, fit, tune, predict, predictions_sha256=digest(folder / "predictions.parquet"), **extra)
    write_json(folder / "fits.json", receipt)
    return receipt


def run_pooled_without(root: Path, family: str, fold: int, frames: dict[str, pd.DataFrame]) -> dict:
    """One fold of §5.1: the pooled model fitted without the authorities whose test candidates it forecasts."""
    folder = root / "runs" / "pooled_without" / family / f"fold_{fold}"
    saved = _done(folder)
    if saved:
        return saved
    folds = read_table(root, "folds.csv")
    inside = set(folds.loc[folds["fold"].eq(fold), "authority"])
    fit = frames["fit"].loc[~frames["fit"]["authority"].isin(inside)]
    tune = frames["tune"].loc[~frames["tune"]["authority"].isin(inside)]
    predict = frames["predict"].loc[frames["predict"]["authority"].isin(inside)]
    if (set(fit["authority"]) | set(tune["authority"])) & inside or not len(predict):
        raise ValueError("A fold's authority lies in its own fit")
    return _store(folder, _fit(family, fit, tune, predict), fit, tune, predict, arm="pooled_without", fold=fold,
                  authorities_forecast=len(inside), authorities_fitted=int(fit["authority"].nunique()))


def run_pool(root: Path, family: str, size: int, replicate: int, frames: dict[str, pd.DataFrame]) -> dict:
    """One pool of §5.3: whole building groups in the hash order of the replicate."""
    if (size, replicate) not in POOLS:
        raise ValueError("Unregistered pool")
    folder = root / "runs" / "pool" / family / f"m{size}_r{replicate}"
    saved = _done(folder)
    if saved:
        return saved
    fit, tune = pool_frames(frames["fit"], frames["tune"], size, replicate)
    recorded = read_table(root, "pools.csv").set_index(["size", "replicate"]).loc[(size, replicate)]
    if (len(fit), len(tune)) != (int(recorded["fit_rows"]), int(recorded["tune_rows"])):
        raise ValueError("The pool differs from the recorded table")
    predict = frames["predict"]
    return _store(folder, _fit(family, fit, tune, predict), fit, tune, predict, arm="pool", size=size, replicate=replicate,
                  authorities_fitted=int(fit["authority"].nunique()))


def run_regional(root: Path, family: str, region: str, frames: dict[str, pd.DataFrame]) -> dict:
    """One regional model of §5.4."""
    folder = root / "runs" / "regional" / family / region
    saved = _done(folder)
    if saved:
        return saved
    table = read_table(root, "authorities.csv")
    inside = set(table.loc[table["region"].eq(region), "authority"])
    if not inside:
        raise ValueError("Unknown region")
    fit, tune, predict = (frames[name].loc[frames[name]["authority"].isin(inside)] for name in FRAMES)
    return _store(folder, _fit(family, fit, tune, predict), fit, tune, predict, arm="regional", region=region,
                  authorities_fitted=int(fit["authority"].nunique()))


def donor_rows(national: Path, authority: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Index]:
    """Fitting and tuning rows of the registered local stock-wide model, and the row numbers of its test candidates."""
    dev, held, config = load_inputs(national / "inputs" / authority)
    if not config["local_model"]:
        raise ValueError("This authority has no local model")
    final = config["stages"]["final"]
    rows = lambda ids: dev.loc[pd.Index(ids, name="row_id")].set_axis([f"{authority}:{row}" for row in ids])  # noqa: E731
    return rows(final["fit"]), rows(final["tune"]), held.index


def run_donor(national: Path, root: Path, family: str, authority: str, predict: pd.DataFrame) -> dict:
    """One donor of §5.2: the registered local stock-wide model, forecasting every authority's test candidates."""
    folder = root / "runs" / "donor" / family
    receipt_path, array_path = folder / f"{authority}.json", folder / f"{authority}.f32"
    if receipt_path.exists():
        saved = json.loads(receipt_path.read_text(encoding="utf-8"))
        if saved["forecasts_sha256"] != digest(array_path):
            raise ValueError("Incomplete previous output")
        return saved
    fit, tune, own_ids = donor_rows(national, authority)
    result = _fit(family, fit, tune, predict)
    forecast = result.operational("predict")
    own = predict["authority"].eq(authority).to_numpy()
    own_rows = predict.loc[own, "row_id"].to_numpy()
    if set(own_rows) != set(own_ids):
        raise ValueError("The national frame does not hold the donor's test candidates")
    stored = pd.read_parquet(national / "assembled" / authority / "forecasts.parquet").set_index("row_id")[f"{family}_global"]
    difference = float(np.abs(forecast[own] - stored.reindex(own_rows).to_numpy(dtype=float)).max())
    if not difference <= TOLERANCE:
        raise ValueError(f"{authority} {family}: the registered local forecasts are not reproduced ({difference:.3g})")
    write_once(array_path, np.ascontiguousarray(forecast, dtype="<f4").tobytes())
    receipt = _receipt(result, fit, tune, predict, arm="donor", donor=authority, own_rows=int(own.sum()),
                       own_max_abs_difference=difference, forecasts_sha256=digest(array_path))
    write_json(receipt_path, receipt)
    return receipt


def run_donor_batch(national: Path, root: Path, task: int, frames: dict[str, pd.DataFrame]) -> list[dict]:
    batch = json.loads((root / "tables" / "donor_tasks.json").read_text(encoding="utf-8"))["tasks"][task]
    return [run_donor(national, root, family, authority, frames["predict"]) for authority in batch for family in FAMILIES]


# ---------------------------------------------------------------------------
# Timing probe and export
# ---------------------------------------------------------------------------


def probe(national: Path, root: Path, frames: dict[str, pd.DataFrame]) -> dict:
    """Timings for the compute plan (registration §9 step 4). It writes timings only."""
    path = root / "probe" / "timings.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    folds = read_table(root, "folds.csv")
    table = read_table(root, "authorities.csv")
    timings = []

    def timed(label: str, family: str, fit, tune, predict, **settings) -> None:
        started = perf_counter()
        result = _fit(family, fit, tune, predict, **settings)
        timings.append({"fit": label, "family": family, "fit_rows": len(fit), "tune_rows": len(tune),
                        "predict_rows": len(predict), "max_rounds": settings.get("max_rounds", training.MAX_ROUNDS),
                        "candidates": len(result.candidates), "seconds": perf_counter() - started,
                        "fit_seconds": result.seconds,
                        "best_iterations": [candidate.best_iteration for candidate in result.candidates]})

    inside = set(folds.loc[folds["fold"].eq(0), "authority"])
    outside = [frames[name].loc[~frames[name]["authority"].isin(inside)] for name in ("fit", "tune")]
    held = frames["predict"].loc[frames["predict"]["authority"].isin(inside)]
    timed("pooled_without fold 0, 60 rounds", "catboost", *outside, held, max_rounds=60)
    timed("pooled_without fold 0", "ridge", *outside, held)
    local = table.loc[table["local_model"]].sort_values(["pool_rows", "authority"])["authority"].tolist()
    for authority in (local[0], local[len(local) // 2], local[-1]):
        fit, tune, _ = donor_rows(national, authority)
        for family in FAMILIES:
            timed(f"donor {authority}", family, fit, tune, frames["predict"])
    for size, settings in ((2_000, {}), (512_000, {"max_rounds": 60})):
        fit, tune = pool_frames(frames["fit"], frames["tune"], size, 1)
        timed(f"pool {size}" + (", 60 rounds" if settings else ""), "catboost", fit, tune, frames["predict"], **settings)
    result = {"timings": timings, "job_id": os.getenv("SLURM_JOB_ID"), "node": os.getenv("SLURMD_NODENAME"),
              "cpus": os.getenv("SLURM_CPUS_PER_TASK"), "library_versions": training.library_versions()}
    write_json(path, result)
    return result


def export(national: Path, root: Path) -> dict:
    """Join the forecasts of every new arm and list what the laptop receives."""
    path = root / "exports" / "manifest.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    predict = checked_frames(national, root)["predict"]
    base = predict[KEYS].reset_index(drop=True)
    index = pd.MultiIndex.from_frame(base)
    table = read_table(root, "authorities.csv")
    receipts = []

    def column(folders: list[Path]) -> np.ndarray:
        parts = []
        for folder in folders:
            saved = _done(folder)
            if saved is None:
                raise ValueError(f"Missing fit: {folder}")
            receipts.append(saved)
            parts.append(pd.read_parquet(folder / "predictions.parquet"))
        joined = pd.concat(parts, ignore_index=True)
        if joined.duplicated(KEYS).any() or len(joined) != len(base):
            raise ValueError("The forecasts of an arm do not cover every test candidate once")
        values = joined.set_index(KEYS)["forecast"].reindex(index).to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("A forecast is missing")
        return values

    columns = {}
    regions = sorted(table["region"].unique())
    for family in FAMILIES:
        columns[f"{family}_pooled_without"] = column(
            [root / "runs" / "pooled_without" / family / f"fold_{fold}" for fold in range(FOLDS)])
        columns[f"{family}_regional"] = column([root / "runs" / "regional" / family / region for region in regions])
        for size, replicate in POOLS:
            columns[f"{family}_pool_{size}_{replicate}"] = column([root / "runs" / "pool" / family / f"m{size}_r{replicate}"])
    folder = root / "exports"
    write_table(folder / "forecasts.parquet", pd.concat([base, pd.DataFrame(columns)], axis=1))
    donors = sorted(table.loc[table["local_model"], "authority"])
    names = ["forecasts.parquet"]
    for family in FAMILIES:
        matrix = np.empty((len(donors), len(base)), dtype="<f4")
        for position, authority in enumerate(donors):
            saved = json.loads((root / "runs" / "donor" / family / f"{authority}.json").read_text(encoding="utf-8"))
            array_path = root / "runs" / "donor" / family / f"{authority}.f32"
            if saved["forecasts_sha256"] != digest(array_path) or saved["predict_rows"] != len(base):
                raise ValueError(f"Donor forecast checksum mismatch: {authority}")
            receipts.append(saved)
            matrix[position] = np.frombuffer(array_path.read_bytes(), dtype="<f4")
        buffer = io.BytesIO()
        np.save(buffer, matrix, allow_pickle=False)
        write_once(folder / f"donor_{family}.npy", buffer.getvalue())
        names.append(f"donor_{family}.npy")
    write_json(folder / "donor_index.json", {
        "donors": donors, "rows": len(base),
        "row_keys_sha256": sha256("\n".join(predict.index).encode("utf-8")).hexdigest()})
    write_json(folder / "receipts.json", {"fits": receipts})
    for name in TABLES:
        write_once(folder / "tables" / name, (root / "tables" / name).read_bytes())
    names += ["donor_index.json", "receipts.json", *(f"tables/{name}" for name in TABLES)]
    manifest = {"files": {name: digest(folder / name) for name in names}, "fits": len(receipts),
                "tables_manifest_sha256": digest(root / "tables" / "manifest.json")}
    write_json(path, manifest)
    return manifest
