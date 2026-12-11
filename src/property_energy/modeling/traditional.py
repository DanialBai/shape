from __future__ import annotations

from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from property_energy.config import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERICAL_FEATURES,
    TEXT_FEATURES,
)
from property_energy.modeling.contracts import (
    FitSummary,
    ModelAdapter,
    PredictionBatch,
    clip_operational_predictions,
    validate_model_frame,
)
from property_energy.modeling.protocol import TRADITIONAL_GRIDS
from property_energy.preprocessing import (
    build_one_hot_preprocessor,
    fitted_one_hot_feature_groups,
)


class MissingModelDependencyError(RuntimeError):
    """Raised when a required formal-model dependency is unavailable."""


class _JoblibAdapterMixin:
    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "_JoblibAdapterMixin":
        loaded = joblib.load(path)
        if not isinstance(loaded, cls):
            raise TypeError(f"artifact is not {cls.__name__}")
        return loaded


def _xy(frame: pd.DataFrame, target: str) -> tuple[pd.DataFrame, np.ndarray]:
    selected = validate_model_frame(frame, target=target, require_target=True)
    return (
        selected.loc[:, list(MODEL_FEATURES)],
        selected[target].to_numpy(dtype=float),
    )


def _x(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    selected = validate_model_frame(frame, target=target, require_target=False)
    return selected.loc[:, list(MODEL_FEATURES)]


class _SklearnOneHotAdapter(_JoblibAdapterMixin, ModelAdapter):
    """Shared train-fitted one-hot workflow for tabular sklearn models."""

    scale_numerical = False

    def __init__(
        self,
        *,
        target: str,
        seed: int = 42,
        grid: tuple[dict[str, float | int], ...] | None = None,
    ):
        super().__init__(target=target, seed=seed)
        if grid is None:
            self.grid = TRADITIONAL_GRIDS[self.model_name]
        elif not grid:
            raise ValueError("grid must contain at least one candidate")
        else:
            self.grid = tuple(dict(candidate) for candidate in grid)

    def _fit_grid(
        self,
        train: pd.DataFrame,
        development: pd.DataFrame,
        *,
        candidates: tuple[dict[str, float | int], ...],
        estimator_factory: Callable[[dict[str, float | int]], object],
    ) -> FitSummary:
        train_x, train_y = _xy(train, self.target)
        development_x, development_y = _xy(development, self.target)
        started = perf_counter()
        best_pipeline: Pipeline | None = None
        best_params: dict[str, float | int] | None = None
        best_mae = float("inf")
        for params in candidates:
            pipeline = Pipeline(
                [
                    (
                        "preprocessor",
                        build_one_hot_preprocessor(
                            scale_numerical=self.scale_numerical
                        ),
                    ),
                    ("model", estimator_factory(params)),
                ]
            )
            pipeline.fit(train_x, train_y)
            raw = np.asarray(pipeline.predict(development_x), dtype=float)
            operational, _ = clip_operational_predictions(raw)
            mae = float(mean_absolute_error(development_y, operational))
            if mae < best_mae:
                best_pipeline = pipeline
                best_params = dict(params)
                best_mae = mae
        if best_pipeline is None or best_params is None:
            raise RuntimeError(f"no candidates fitted for {self.model_name}")
        self.pipeline_ = best_pipeline
        return FitSummary(
            model_name=self.model_name,
            target=self.target,
            selected_params=best_params,
            development_mae=best_mae,
            train_seconds=perf_counter() - started,
        )

    def predict(
        self,
        frame: pd.DataFrame,
        *,
        row_ids: tuple[str, ...],
    ) -> PredictionBatch:
        raw = np.asarray(self.pipeline_.predict(_x(frame, self.target)), dtype=float)
        operational, flags = clip_operational_predictions(raw)
        return PredictionBatch(row_ids, raw, operational, flags)

class RidgeAdapter(_SklearnOneHotAdapter):
    model_name = "ridge"
    scale_numerical = True

    def fit(self, train: pd.DataFrame, development: pd.DataFrame) -> FitSummary:
        summary = self._fit_grid(
            train,
            development,
            candidates=self.grid,
            estimator_factory=lambda params: Ridge(alpha=float(params["alpha"])),
        )
        self.intercept_ = float(self.pipeline_.named_steps["model"].intercept_)
        train_contributions = self.raw_contributions(train)
        self.representation_mean_ = train_contributions.mean(axis=0)
        scale = train_contributions.std(axis=0)
        self.representation_scale_ = np.where(scale == 0.0, 1.0, scale)
        return summary

    def raw_contributions(self, frame: pd.DataFrame) -> np.ndarray:
        model = self.pipeline_.named_steps["model"]
        preprocessor = self.pipeline_.named_steps["preprocessor"]
        transformed = preprocessor.transform(_x(frame, self.target))
        if hasattr(transformed, "multiply"):
            contributions = transformed.multiply(model.coef_)
            dense = contributions.toarray()
        else:
            dense = np.asarray(transformed) * np.asarray(model.coef_)
        groups = fitted_one_hot_feature_groups(preprocessor)
        result = np.zeros((len(frame), len(MODEL_FEATURES)), dtype=float)
        group_to_index = {name: index for index, name in enumerate(MODEL_FEATURES)}
        for transformed_index, group in enumerate(groups):
            result[:, group_to_index[group]] += dense[:, transformed_index]
        return result

    def representation(self, frame: pd.DataFrame) -> np.ndarray:
        raw = self.raw_contributions(frame)
        return (raw - self.representation_mean_) / self.representation_scale_


class RandomForestAdapter(_SklearnOneHotAdapter):
    model_name = "random_forest"

    def fit(self, train: pd.DataFrame, development: pd.DataFrame) -> FitSummary:
        return self._fit_grid(
            train,
            development,
            candidates=self.grid,
            estimator_factory=lambda params: RandomForestRegressor(
                n_estimators=int(params["n_estimators"]),
                min_samples_leaf=int(params["min_samples_leaf"]),
                random_state=self.seed,
                n_jobs=-1,
            ),
        )

    def representation(self, frame: pd.DataFrame) -> np.ndarray:
        preprocessor = self.pipeline_.named_steps["preprocessor"]
        model = self.pipeline_.named_steps["model"]
        return np.asarray(
            model.apply(preprocessor.transform(_x(frame, self.target))),
            dtype=np.int64,
        )


class _BoostingOneHotAdapter(_JoblibAdapterMixin, ModelAdapter):
    """Base class for boosting libraries trained on one-hot inputs."""

    package_name: str

    def __init__(
        self,
        *,
        target: str,
        seed: int = 42,
        grid: tuple[dict[str, float | int], ...] | None = None,
        max_rounds: int = 2000,
        early_stopping_rounds: int = 50,
    ):
        super().__init__(target=target, seed=seed)
        if grid is None:
            self.grid = TRADITIONAL_GRIDS[self.model_name]
        elif not grid:
            raise ValueError("grid must contain at least one candidate")
        else:
            self.grid = grid
        self.max_rounds = max_rounds
        self.early_stopping_rounds = early_stopping_rounds
        self._import_dependency()

    def _import_dependency(self):
        try:
            return import_module(self.package_name)
        except ModuleNotFoundError as exc:
            raise MissingModelDependencyError(
                f"{self.model_name} requires the installed package {self.package_name}"
            ) from exc

    def _fit_candidate(
        self,
        library,
        params,
        train_x,
        train_y,
        development_x,
        development_y,
    ):
        raise NotImplementedError

    def fit(self, train: pd.DataFrame, development: pd.DataFrame) -> FitSummary:
        train_x, train_y = _xy(train, self.target)
        development_x, development_y = _xy(development, self.target)
        started = perf_counter()
        preprocessor = build_one_hot_preprocessor(scale_numerical=False)
        transformed_train = preprocessor.fit_transform(train_x)
        transformed_development = preprocessor.transform(development_x)
        library = self._import_dependency()
        best_model = None
        best_params: dict[str, float | int] | None = None
        best_mae = float("inf")
        for params in self.grid:
            model = self._fit_candidate(
                library,
                params,
                transformed_train,
                train_y,
                transformed_development,
                development_y,
            )
            raw = np.asarray(model.predict(transformed_development), dtype=float)
            operational, _ = clip_operational_predictions(raw)
            mae = float(mean_absolute_error(development_y, operational))
            if mae < best_mae:
                best_model = model
                best_params = dict(params)
                best_mae = mae
        if best_model is None or best_params is None:
            raise RuntimeError(f"no candidates fitted for {self.model_name}")
        self.preprocessor_ = preprocessor
        self.model_ = best_model
        return FitSummary(
            model_name=self.model_name,
            target=self.target,
            selected_params=best_params,
            development_mae=best_mae,
            train_seconds=perf_counter() - started,
        )

    def predict(
        self,
        frame: pd.DataFrame,
        *,
        row_ids: tuple[str, ...],
    ) -> PredictionBatch:
        transformed = self.preprocessor_.transform(_x(frame, self.target))
        raw = np.asarray(self.model_.predict(transformed), dtype=float)
        operational, flags = clip_operational_predictions(raw)
        return PredictionBatch(row_ids, raw, operational, flags)


class LightGBMAdapter(_BoostingOneHotAdapter):
    model_name = "lightgbm"
    package_name = "lightgbm"

    def _fit_candidate(
        self,
        lightgbm,
        params: dict[str, float | int],
        train_x,
        train_y: np.ndarray,
        development_x,
        development_y: np.ndarray,
    ):
        model = lightgbm.LGBMRegressor(
            objective="regression",
            n_estimators=self.max_rounds,
            learning_rate=0.05,
            num_leaves=int(params["num_leaves"]),
            min_child_samples=int(params["min_child_samples"]),
            random_state=self.seed,
            n_jobs=-1,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
        model.fit(
            train_x,
            train_y,
            eval_set=[(development_x, development_y)],
            eval_metric="mae",
            callbacks=[
                lightgbm.early_stopping(self.early_stopping_rounds, verbose=False)
            ],
        )
        return model

    def representation(self, frame: pd.DataFrame) -> np.ndarray:
        transformed = self.preprocessor_.transform(_x(frame, self.target))
        leaves = self.model_.predict(transformed, pred_leaf=True)
        return _integer_leaf_matrix(leaves)


class XGBoostAdapter(_BoostingOneHotAdapter):
    model_name = "xgboost"
    package_name = "xgboost"

    def _fit_candidate(
        self,
        xgboost,
        params: dict[str, float | int],
        train_x,
        train_y: np.ndarray,
        development_x,
        development_y: np.ndarray,
    ):
        model = xgboost.XGBRegressor(
            objective="reg:squarederror",
            eval_metric="mae",
            n_estimators=self.max_rounds,
            learning_rate=0.05,
            max_depth=int(params["max_depth"]),
            min_child_weight=float(params["min_child_weight"]),
            subsample=0.9,
            colsample_bytree=0.9,
            tree_method="hist",
            random_state=self.seed,
            n_jobs=-1,
            early_stopping_rounds=self.early_stopping_rounds,
        )
        model.fit(
            train_x,
            train_y,
            eval_set=[(development_x, development_y)],
            verbose=False,
        )
        return model

    def representation(self, frame: pd.DataFrame) -> np.ndarray:
        transformed = self.preprocessor_.transform(_x(frame, self.target))
        return _integer_leaf_matrix(self.model_.apply(transformed))


def _integer_leaf_matrix(leaves) -> np.ndarray:
    matrix = np.asarray(leaves, dtype=np.int64)
    if matrix.ndim == 1:
        return matrix.reshape(-1, 1)
    if matrix.ndim != 2:
        raise ValueError("tree leaf representation must be two-dimensional")
    return matrix


def _catboost_features(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    features = _x(frame, target).copy()
    for feature in NUMERICAL_FEATURES:
        features[feature] = pd.to_numeric(features[feature], errors="coerce")
    for feature in (*CATEGORICAL_FEATURES, *TEXT_FEATURES):
        features[feature] = features[feature].map(_catboost_category)
    return features


def _catboost_category(value: object) -> str:
    if pd.isna(value):
        return "Unknown"
    text = str(value).strip()
    return text or "Unknown"


class CatBoostAdapter(_JoblibAdapterMixin, ModelAdapter):
    model_name = "catboost"
    package_name = "catboost"

    def __init__(
        self,
        *,
        target: str,
        seed: int = 42,
        grid: tuple[dict[str, float | int], ...] | None = None,
        max_rounds: int = 2000,
        early_stopping_rounds: int = 50,
    ):
        super().__init__(target=target, seed=seed)
        if grid is None:
            self.grid = TRADITIONAL_GRIDS[self.model_name]
        elif not grid:
            raise ValueError("grid must contain at least one candidate")
        else:
            self.grid = grid
        self.max_rounds = max_rounds
        self.early_stopping_rounds = early_stopping_rounds
        self._import_dependency()

    def _import_dependency(self):
        try:
            return import_module(self.package_name)
        except ModuleNotFoundError as exc:
            raise MissingModelDependencyError(
                f"{self.model_name} requires the installed package {self.package_name}"
            ) from exc

    def fit(self, train: pd.DataFrame, development: pd.DataFrame) -> FitSummary:
        train_x, train_y = _xy(train, self.target)
        development_x, development_y = _xy(development, self.target)
        started = perf_counter()
        catboost = self._import_dependency()
        categorical_features = [*CATEGORICAL_FEATURES, *TEXT_FEATURES]
        train_pool = catboost.Pool(
            _catboost_features(train_x, self.target),
            label=train_y,
            cat_features=categorical_features,
        )
        development_pool = catboost.Pool(
            _catboost_features(development_x, self.target),
            label=development_y,
            cat_features=categorical_features,
        )
        best_model = None
        best_params: dict[str, float | int] | None = None
        best_mae = float("inf")
        for params in self.grid:
            model = catboost.CatBoostRegressor(
                loss_function="RMSE",
                eval_metric="MAE",
                iterations=self.max_rounds,
                learning_rate=0.05,
                depth=int(params["depth"]),
                l2_leaf_reg=float(params["l2_leaf_reg"]),
                random_seed=self.seed,
                verbose=False,
                allow_writing_files=False,
            )
            model.fit(
                train_pool,
                eval_set=development_pool,
                use_best_model=True,
                early_stopping_rounds=self.early_stopping_rounds,
                verbose=False,
            )
            raw = np.asarray(model.predict(development_pool), dtype=float)
            operational, _ = clip_operational_predictions(raw)
            mae = float(mean_absolute_error(development_y, operational))
            if mae < best_mae:
                best_model = model
                best_params = dict(params)
                best_mae = mae
        if best_model is None or best_params is None:
            raise RuntimeError(f"no candidates fitted for {self.model_name}")
        self.model_ = best_model
        self.categorical_features_ = categorical_features
        return FitSummary(
            model_name=self.model_name,
            target=self.target,
            selected_params=best_params,
            development_mae=best_mae,
            train_seconds=perf_counter() - started,
        )

    def _pool(self, frame: pd.DataFrame):
        catboost = self._import_dependency()
        return catboost.Pool(
            _catboost_features(frame, self.target),
            cat_features=self.categorical_features_,
        )

    def predict(
        self,
        frame: pd.DataFrame,
        *,
        row_ids: tuple[str, ...],
    ) -> PredictionBatch:
        raw = np.asarray(self.model_.predict(self._pool(frame)), dtype=float)
        operational, flags = clip_operational_predictions(raw)
        return PredictionBatch(row_ids, raw, operational, flags)

    def representation(self, frame: pd.DataFrame) -> np.ndarray:
        leaves = self.model_.calc_leaf_indexes(self._pool(frame))
        return _integer_leaf_matrix(leaves)


def build_traditional_adapter(
    model_name: str,
    *,
    target: str,
    seed: int = 42,
    grid: tuple[dict[str, float | int], ...] | None = None,
) -> ModelAdapter:
    adapters: dict[str, type[ModelAdapter]] = {
        "ridge": RidgeAdapter,
        "random_forest": RandomForestAdapter,
        "lightgbm": LightGBMAdapter,
        "xgboost": XGBoostAdapter,
        "catboost": CatBoostAdapter,
    }
    try:
        adapter_type = adapters[model_name]
    except KeyError as error:
        raise ValueError(f"unsupported traditional model {model_name!r}") from error
    return adapter_type(target=target, seed=seed, grid=grid)
