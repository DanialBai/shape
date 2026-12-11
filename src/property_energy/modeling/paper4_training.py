"""Paper 4 segment pooling study: weighted fits of the five frozen families.

Registered in
``docs/superpowers/specs/2026-11-14-paper4-segment-pooling-registration.md``
(§4). Each family repeats its frozen WP1 adapter
(``property_energy.modeling.traditional``): the same preprocessing, grid,
learning rate, round limit, early-stopping patience, seed, operational clipping
and selection rule (the first candidate with the strictly lowest development
MAE). Three registered extensions apply:

- row weights enter the fitting loss (``sample_weight`` or CatBoost ``Pool``
  weights); weights that are all exactly 1 are passed as no weights, which is
  the frozen code path;
- preprocessing is fitted, without weights, on the fitting rows, or on a
  separate frame for arm E;
- grid selection and early stopping use the unweighted MAE of operational
  predictions on the request's development rows.

Fits are cached by content so that interrupted runs resume. The frozen modules
are imported, never edited.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from property_energy.config import CATEGORICAL_FEATURES, MODEL_FEATURES, TEXT_FEATURES
from property_energy.modeling.contracts import clip_operational_predictions
from property_energy.modeling.protocol import TRADITIONAL_GRIDS
from property_energy.modeling.traditional import _catboost_features
from property_energy.preprocessing import build_one_hot_preprocessor

MAX_ROUNDS = 2_000
EARLY_STOPPING_ROUNDS = 50
LEARNING_RATE = 0.05
SEED = 42
FAMILY_ORDER: tuple[str, ...] = ("ridge", "random_forest", "lightgbm", "xgboost", "catboost")
DEVICES: tuple[str, ...] = ("cpu", "cuda")
CODE_PATH = Path(__file__).resolve()


def synthetic_frame(rows: int, seed: int, prefix: str) -> tuple[pd.DataFrame, np.ndarray]:
    """A synthetic MODEL_FEATURES frame and target for tests and the device check (no register data)."""
    from property_energy.config import NUMERICAL_FEATURES

    rng = np.random.default_rng(seed)
    data: dict[str, object] = {}
    for index, name in enumerate(CATEGORICAL_FEATURES):
        data[name] = rng.choice([f"{name[:3]}{level}" for level in range(3 + index)], size=rows)
    for name in NUMERICAL_FEATURES:
        values = rng.normal(50.0, 15.0, size=rows)
        values[rng.random(rows) < 0.05] = np.nan
        data[name] = values
    for name in TEXT_FEATURES:
        values = rng.choice([f"{name[:4]} text {level}" for level in range(4)], size=rows).astype(object)
        values[rng.random(rows) < 0.03] = np.nan
        data[name] = values
    frame = pd.DataFrame(data).loc[:, list(MODEL_FEATURES)]
    frame.index = pd.Index([f"{prefix}{row}" for row in range(rows)], name="split_row_id")
    signal = 0.3 * np.nan_to_num(frame["TOTAL_FLOOR_AREA"].to_numpy(dtype=float), nan=50.0)
    signal += 8.0 * (frame["PROPERTY_TYPE"] == "PRO0").to_numpy() + 4.0 * (frame["WALLS_DESCRIPTION"] == "WALL text 1").to_numpy()
    target = np.clip(40.0 + signal + rng.normal(0.0, 3.0, size=rows), 1.0, 100.0)
    return frame, target


def library_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in ("numpy", "pandas", "sklearn", "xgboost", "lightgbm", "catboost"):
        try:
            versions[name] = str(import_module(name).__version__)
        except ModuleNotFoundError:  # pragma: no cover - reported, never assumed
            versions[name] = "missing"
    return versions


def code_sha256() -> str:
    return sha256(CODE_PATH.read_bytes()).hexdigest()


@dataclass
class FitRequest:
    """One registered fit: frames are indexed by ``split_row_id``."""

    family: str
    target: str
    fitting: pd.DataFrame
    fitting_y: np.ndarray
    development: pd.DataFrame
    development_y: np.ndarray
    predict: Mapping[str, pd.DataFrame] = field(default_factory=dict)
    weights: np.ndarray | None = None
    preprocess_on: pd.DataFrame | None = None
    grid: tuple[dict[str, float | int], ...] | None = None
    max_rounds: int = MAX_ROUNDS
    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS
    device: str = "cpu"
    seed: int = SEED

    def __post_init__(self) -> None:
        if self.family not in FAMILY_ORDER:
            raise ValueError(f"unsupported family {self.family!r}")
        if self.device not in DEVICES:
            raise ValueError(f"unsupported device {self.device!r}")
        for name, frame in (("fitting", self.fitting), ("development", self.development), *self.predict.items()):
            if tuple(frame.columns) != tuple(MODEL_FEATURES):
                raise ValueError(f"{name} frame must hold exactly MODEL_FEATURES")
        self.fitting_y = np.asarray(self.fitting_y, dtype=float)
        self.development_y = np.asarray(self.development_y, dtype=float)
        if len(self.fitting_y) != len(self.fitting) or len(self.development_y) != len(self.development):
            raise ValueError("targets and frames are misaligned")
        if len(self.fitting) == 0 or len(self.development) == 0:
            raise ValueError("fitting and development rows must be non-empty")
        if self.weights is not None:
            weights = np.asarray(self.weights, dtype=float)
            if weights.shape != (len(self.fitting),) or not np.isfinite(weights).all() or (weights <= 0).any():
                raise ValueError("weights must be finite, positive and aligned with the fitting rows")
            self.weights = None if np.all(weights == 1.0) else weights
        if self.preprocess_on is not None and tuple(self.preprocess_on.columns) != tuple(MODEL_FEATURES):
            raise ValueError("preprocess_on must hold exactly MODEL_FEATURES")
        if self.preprocess_on is not None and self.family == "catboost":
            raise ValueError("CatBoost has no separate encoder (arm E is for one-hot families)")
        if self.grid is None:
            self.grid = TRADITIONAL_GRIDS[self.family]
        if not self.grid:
            raise ValueError("grid must contain at least one candidate")

    def cache_payload(self) -> dict[str, Any]:
        def ids(frame: pd.DataFrame) -> str:
            return sha256("\n".join(frame.index.astype(str)).encode("utf-8")).hexdigest()

        def values(array: np.ndarray | None) -> str | None:
            if array is None:
                return None
            return sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()

        return {
            "family": self.family,
            "target": self.target,
            "fitting_ids": ids(self.fitting),
            "fitting_y": values(self.fitting_y),
            "development_ids": ids(self.development),
            "development_y": values(self.development_y),
            "predict": {name: ids(frame) for name, frame in sorted(self.predict.items())},
            "weights": values(self.weights),
            "preprocess_on": None if self.preprocess_on is None else ids(self.preprocess_on),
            "grid": [dict(candidate) for candidate in self.grid],
            "max_rounds": int(self.max_rounds),
            "early_stopping_rounds": int(self.early_stopping_rounds),
            "device": self.device,
            "seed": int(self.seed),
            "code_sha256": code_sha256(),
            "versions": library_versions(),
        }

    def cache_key(self) -> str:
        payload = json.dumps(self.cache_payload(), sort_keys=True, separators=(",", ":"))
        return sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class CandidateFit:
    params: dict[str, float | int]
    development_mae: float
    best_iteration: int | None
    predictions: dict[str, np.ndarray]


@dataclass
class FitResult:
    family: str
    target: str
    candidates: list[CandidateFit]
    selected: int
    seconds: float
    device: str
    row_ids: dict[str, tuple[str, ...]]
    key: str | None = None

    @property
    def chosen(self) -> CandidateFit:
        return self.candidates[self.selected]

    def raw(self, name: str) -> np.ndarray:
        return self.chosen.predictions[name]

    def operational(self, name: str) -> np.ndarray:
        return clip_operational_predictions(self.raw(name))[0]

    def series(self, name: str) -> pd.Series:
        return pd.Series(self.operational(name), index=pd.Index(self.row_ids[name], name="split_row_id"))


def _mae(y: np.ndarray, raw: np.ndarray) -> float:
    operational, _ = clip_operational_predictions(raw)
    return float(mean_absolute_error(y, operational))


def _select(candidates: list[CandidateFit]) -> int:
    best, best_mae = -1, float("inf")
    for index, candidate in enumerate(candidates):
        if candidate.development_mae < best_mae:
            best, best_mae = index, candidate.development_mae
    if best < 0:
        raise RuntimeError("no candidate was fitted")
    return best


def _frames(request: FitRequest) -> dict[str, pd.DataFrame]:
    return {"development": request.development, **dict(request.predict)}


# ---------------------------------------------------------------------------
# Families
# ---------------------------------------------------------------------------


def _sklearn_estimator(request: FitRequest, params: Mapping[str, float | int]):
    if request.family == "ridge":
        return Ridge(alpha=float(params["alpha"]))
    return RandomForestRegressor(
        n_estimators=int(params["n_estimators"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        random_state=request.seed,
        n_jobs=-1,
    )


def _fit_sklearn(request: FitRequest) -> list[CandidateFit]:
    """Ridge and Random Forest, as ``_SklearnOneHotAdapter._fit_grid``."""
    scale = request.family == "ridge"
    frames = _frames(request)
    candidates: list[CandidateFit] = []
    for params in request.grid:
        if request.preprocess_on is None:
            pipeline = Pipeline(
                [
                    ("preprocessor", build_one_hot_preprocessor(scale_numerical=scale)),
                    ("model", _sklearn_estimator(request, params)),
                ]
            )
            kwargs = {} if request.weights is None else {"model__sample_weight": request.weights}
            pipeline.fit(request.fitting, request.fitting_y, **kwargs)
            predict = pipeline.predict
        else:
            preprocessor = build_one_hot_preprocessor(scale_numerical=scale).fit(request.preprocess_on)
            model = _sklearn_estimator(request, params)
            kwargs = {} if request.weights is None else {"sample_weight": request.weights}
            model.fit(preprocessor.transform(request.fitting), request.fitting_y, **kwargs)

            def predict(frame, preprocessor=preprocessor, model=model):
                return model.predict(preprocessor.transform(frame))

        predictions = {name: np.asarray(predict(frame), dtype=float) for name, frame in frames.items()}
        candidates.append(
            CandidateFit(dict(params), _mae(request.development_y, predictions["development"]), None, predictions)
        )
        del predict
    return candidates


def _boosting_model(request: FitRequest, library, params: Mapping[str, float | int]):
    if request.family == "lightgbm":
        return library.LGBMRegressor(
            objective="regression",
            n_estimators=request.max_rounds,
            learning_rate=LEARNING_RATE,
            num_leaves=int(params["num_leaves"]),
            min_child_samples=int(params["min_child_samples"]),
            random_state=request.seed,
            n_jobs=-1,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
    extra = {"device": "cuda"} if request.device == "cuda" else {}
    return library.XGBRegressor(
        objective="reg:squarederror",
        eval_metric="mae",
        n_estimators=request.max_rounds,
        learning_rate=LEARNING_RATE,
        max_depth=int(params["max_depth"]),
        min_child_weight=float(params["min_child_weight"]),
        subsample=0.9,
        colsample_bytree=0.9,
        tree_method="hist",
        random_state=request.seed,
        n_jobs=-1,
        early_stopping_rounds=request.early_stopping_rounds,
        **extra,
    )


def _fit_boosting(request: FitRequest) -> list[CandidateFit]:
    """LightGBM and XGBoost, as ``_BoostingOneHotAdapter.fit``."""
    library = import_module(request.family)
    preprocessor = build_one_hot_preprocessor(scale_numerical=False)
    if request.preprocess_on is None:
        transformed_fitting = preprocessor.fit_transform(request.fitting)
    else:
        preprocessor.fit(request.preprocess_on)
        transformed_fitting = preprocessor.transform(request.fitting)
    transformed = {name: preprocessor.transform(frame) for name, frame in _frames(request).items()}
    candidates: list[CandidateFit] = []
    for params in request.grid:
        model = _boosting_model(request, library, params)
        weight = {} if request.weights is None else {"sample_weight": request.weights}
        if request.family == "lightgbm":
            model.fit(
                transformed_fitting,
                request.fitting_y,
                eval_set=[(transformed["development"], request.development_y)],
                eval_metric="mae",
                callbacks=[library.early_stopping(request.early_stopping_rounds, verbose=False)],
                **weight,
            )
            best = int(model.best_iteration_) if model.best_iteration_ else None
        else:
            model.fit(
                transformed_fitting,
                request.fitting_y,
                eval_set=[(transformed["development"], request.development_y)],
                verbose=False,
                **weight,
            )
            best = int(model.best_iteration)
        predictions = {name: np.asarray(model.predict(frame), dtype=float) for name, frame in transformed.items()}
        candidates.append(
            CandidateFit(dict(params), _mae(request.development_y, predictions["development"]), best, predictions)
        )
        del model
    return candidates


def catboost_pool(frame: pd.DataFrame, target: str, *, label: np.ndarray | None = None, weight: np.ndarray | None = None):
    catboost = import_module("catboost")
    return catboost.Pool(
        _catboost_features(frame, target),
        label=label,
        cat_features=[*CATEGORICAL_FEATURES, *TEXT_FEATURES],
        weight=weight,
    )


def _fit_catboost(request: FitRequest) -> list[CandidateFit]:
    """CatBoost, as ``CatBoostAdapter.fit``."""
    catboost = import_module("catboost")
    fitting_pool = catboost_pool(request.fitting, request.target, label=request.fitting_y, weight=request.weights)
    development_pool = catboost_pool(request.development, request.target, label=request.development_y)
    pools = {name: catboost_pool(frame, request.target) for name, frame in request.predict.items()}
    pools["development"] = development_pool
    extra = {"task_type": "GPU"} if request.device == "cuda" else {}
    candidates: list[CandidateFit] = []
    for params in request.grid:
        model = catboost.CatBoostRegressor(
            loss_function="RMSE",
            eval_metric="MAE",
            iterations=request.max_rounds,
            learning_rate=LEARNING_RATE,
            depth=int(params["depth"]),
            l2_leaf_reg=float(params["l2_leaf_reg"]),
            random_seed=request.seed,
            verbose=False,
            allow_writing_files=False,
            **extra,
        )
        model.fit(
            fitting_pool,
            eval_set=development_pool,
            use_best_model=True,
            early_stopping_rounds=request.early_stopping_rounds,
            verbose=False,
        )
        predictions = {name: np.asarray(model.predict(pool), dtype=float) for name, pool in pools.items()}
        candidates.append(
            CandidateFit(
                dict(params),
                _mae(request.development_y, predictions["development"]),
                int(model.get_best_iteration()),
                predictions,
            )
        )
        del model
    return candidates


def fit_family(request: FitRequest) -> FitResult:
    started = perf_counter()
    if request.family in ("ridge", "random_forest"):
        if request.device != "cpu":
            raise ValueError("Ridge and Random Forest run on the CPU")
        candidates = _fit_sklearn(request)
    elif request.family in ("lightgbm", "xgboost"):
        if request.family == "lightgbm" and request.device != "cpu":
            raise ValueError("LightGBM runs on the CPU")
        candidates = _fit_boosting(request)
    else:
        candidates = _fit_catboost(request)
    row_ids = {name: tuple(frame.index.astype(str)) for name, frame in _frames(request).items()}
    return FitResult(
        family=request.family,
        target=request.target,
        candidates=candidates,
        selected=_select(candidates),
        seconds=perf_counter() - started,
        device=request.device,
        row_ids=row_ids,
    )


def reselect(
    result: FitResult,
    development_ids: pd.Index,
    development_y: np.ndarray,
    predict: Mapping[str, tuple[str, pd.Index]],
) -> FitResult:
    """Arm P_1 for Ridge and Random Forest: re-select G's fitted candidates on other development rows.

    Neither family early-stops, so a refit on the same rows and weights yields
    the same candidates; only the selection rows change. ``predict`` maps each
    output name to the source frame of ``result`` and the rows to take from it.
    """
    if result.family not in ("ridge", "random_forest"):
        raise ValueError("re-selection is exact only for families without early stopping")

    def positions(source: str, ids: pd.Index) -> np.ndarray:
        lookup = {value: index for index, value in enumerate(result.row_ids[source])}
        return np.array([lookup[str(value)] for value in ids], dtype=int)

    development_positions = positions("development", development_ids)
    picks = {name: (source, positions(source, ids)) for name, (source, ids) in predict.items()}
    candidates = []
    for candidate in result.candidates:
        development_raw = candidate.predictions["development"][development_positions]
        predictions = {"development": development_raw}
        for name, (source, chosen) in picks.items():
            predictions[name] = candidate.predictions[source][chosen]
        candidates.append(
            CandidateFit(dict(candidate.params), _mae(development_y, development_raw), None, predictions)
        )
    row_ids = {"development": tuple(str(value) for value in development_ids)}
    row_ids.update({name: tuple(str(value) for value in ids) for name, (_, ids) in predict.items()})
    return FitResult(result.family, result.target, candidates, _select(candidates), 0.0, result.device, row_ids, result.key)


# ---------------------------------------------------------------------------
# Content-addressed cache
# ---------------------------------------------------------------------------


def _cache_dir(root: Path, key: str) -> Path:
    return Path(root) / key[:2] / key


def save_result(root: Path, key: str, result: FitResult, payload: Mapping[str, Any]) -> Path:
    final = _cache_dir(root, key)
    if final.exists():
        return final
    final.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{key[:8]}.", dir=final.parent))
    try:
        arrays: dict[str, np.ndarray] = {}
        for index, candidate in enumerate(result.candidates):
            for name, values in candidate.predictions.items():
                arrays[f"c{index}__{name}"] = np.asarray(values, dtype=float)
        for name, ids in result.row_ids.items():
            arrays[f"ids__{name}"] = np.asarray(ids, dtype=str)
        np.savez_compressed(staging / "predictions.npz", **arrays)
        record = {
            "key": key,
            "family": result.family,
            "target": result.target,
            "selected": int(result.selected),
            "seconds": float(result.seconds),
            "device": result.device,
            "candidates": [
                {
                    "params": candidate.params,
                    "development_mae": candidate.development_mae,
                    "best_iteration": candidate.best_iteration,
                }
                for candidate in result.candidates
            ],
            "payload": dict(payload),
        }
        (staging / "record.json").write_text(json.dumps(record, indent=2, sort_keys=True, default=str), encoding="utf-8")
        os.replace(staging, final)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return final


def load_result(root: Path, key: str) -> FitResult | None:
    directory = _cache_dir(root, key)
    record_path = directory / "record.json"
    arrays_path = directory / "predictions.npz"
    if not (record_path.is_file() and arrays_path.is_file()):
        return None
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("key") != key:
        raise ValueError(f"cache record {key} does not match its key")
    with np.load(arrays_path, allow_pickle=False) as arrays:
        names = sorted({name.split("__", 1)[1] for name in arrays.files if name.startswith("ids__")})
        row_ids = {name: tuple(str(value) for value in arrays[f"ids__{name}"]) for name in names}
        candidates = []
        for index, item in enumerate(record["candidates"]):
            predictions = {name: np.asarray(arrays[f"c{index}__{name}"], dtype=float) for name in names}
            candidates.append(CandidateFit(item["params"], float(item["development_mae"]), item["best_iteration"], predictions))
    return FitResult(
        family=record["family"],
        target=record["target"],
        candidates=candidates,
        selected=int(record["selected"]),
        seconds=float(record["seconds"]),
        device=record["device"],
        row_ids=row_ids,
        key=key,
    )


def cached_fit(root: Path, request: FitRequest) -> tuple[FitResult, bool]:
    """Fit once per content key; return the result and whether it came from the cache."""
    key = request.cache_key()
    cached = load_result(root, key)
    if cached is not None:
        expected = {name: tuple(frame.index.astype(str)) for name, frame in _frames(request).items()}
        if cached.row_ids != expected:
            raise ValueError(f"cache entry {key} does not hold the requested rows")
        return cached, True
    result = fit_family(request)
    result.key = key
    save_result(root, key, result, request.cache_payload())
    return result, False
