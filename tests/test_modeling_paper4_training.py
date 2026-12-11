from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from property_energy.config import CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERICAL_FEATURES, TEXT_FEATURES
from property_energy.modeling import paper4_training as training
from property_energy.modeling.traditional import (
    CatBoostAdapter,
    LightGBMAdapter,
    RandomForestAdapter,
    RidgeAdapter,
    XGBoostAdapter,
)

SMALL_GRIDS = {
    "ridge": ({"alpha": 0.1}, {"alpha": 10.0}),
    "random_forest": ({"n_estimators": 15, "min_samples_leaf": 1}, {"n_estimators": 15, "min_samples_leaf": 3}),
    "lightgbm": ({"num_leaves": 7, "min_child_samples": 5}, {"num_leaves": 15, "min_child_samples": 10}),
    "xgboost": ({"max_depth": 2, "min_child_weight": 1}, {"max_depth": 3, "min_child_weight": 3}),
    "catboost": ({"depth": 3, "l2_leaf_reg": 3.0}, {"depth": 4, "l2_leaf_reg": 10.0}),
}
ADAPTERS = {
    "ridge": RidgeAdapter,
    "random_forest": RandomForestAdapter,
    "lightgbm": LightGBMAdapter,
    "xgboost": XGBoostAdapter,
    "catboost": CatBoostAdapter,
}
ROUNDS = 60
PATIENCE = 10


def _frame(rows: int, seed: int, prefix: str) -> tuple[pd.DataFrame, np.ndarray]:
    frame, target = training.synthetic_frame(rows, seed, prefix)
    assert tuple(frame.columns) == tuple(MODEL_FEATURES)
    assert set(CATEGORICAL_FEATURES) | set(NUMERICAL_FEATURES) | set(TEXT_FEATURES) == set(MODEL_FEATURES)
    return frame, target


@pytest.fixture(scope="module")
def data():
    fitting, fitting_y = _frame(360, 1, "f")
    development, development_y = _frame(120, 2, "d")
    evaluation, evaluation_y = _frame(90, 3, "e")
    return fitting, fitting_y, development, development_y, evaluation, evaluation_y


def _request(family: str, data, **changes) -> training.FitRequest:
    fitting, fitting_y, development, development_y, evaluation, _ = data
    arguments = dict(
        family=family,
        target="SAP",
        fitting=fitting,
        fitting_y=fitting_y,
        development=development,
        development_y=development_y,
        predict={"evaluation": evaluation},
        grid=SMALL_GRIDS[family],
        max_rounds=ROUNDS,
        early_stopping_rounds=PATIENCE,
    )
    arguments.update(changes)
    return training.FitRequest(**arguments)


def _frozen(family: str, data):
    fitting, fitting_y, development, development_y, evaluation, _ = data
    kwargs = {"target": "SAP", "grid": SMALL_GRIDS[family]}
    if family in ("lightgbm", "xgboost", "catboost"):
        kwargs.update(max_rounds=ROUNDS, early_stopping_rounds=PATIENCE)
    adapter = ADAPTERS[family](**kwargs)
    summary = adapter.fit(fitting.assign(SAP=fitting_y), development.assign(SAP=development_y))
    batch = adapter.predict(evaluation, row_ids=tuple(evaluation.index))
    return summary, batch


@pytest.mark.parametrize("family", training.FAMILY_ORDER)
@pytest.mark.parametrize("unit_weights", [False, True])
def test_unweighted_path_reproduces_frozen_adapter(family, unit_weights, data):
    summary, batch = _frozen(family, data)
    weights = np.ones(len(data[0])) if unit_weights else None
    result = training.fit_family(_request(family, data, weights=weights))
    assert result.chosen.params == summary.selected_params
    assert result.chosen.development_mae == pytest.approx(summary.development_mae, abs=1e-9)
    np.testing.assert_allclose(result.raw("evaluation"), batch.raw, rtol=0.0, atol=1e-9)


@pytest.mark.parametrize(
    ("family", "owner", "keyword"),
    [
        ("ridge", "sklearn.linear_model.Ridge", "sample_weight"),
        ("random_forest", "sklearn.ensemble.RandomForestRegressor", "sample_weight"),
        ("lightgbm", "lightgbm.LGBMRegressor", "sample_weight"),
        ("xgboost", "xgboost.XGBRegressor", "sample_weight"),
    ],
)
def test_weights_reach_the_estimator(family, owner, keyword, data, monkeypatch):
    module_name, class_name = owner.rsplit(".", 1)
    estimator = getattr(__import__(module_name, fromlist=[class_name]), class_name)
    original = estimator.fit
    captured: list[np.ndarray] = []

    def spy(self, *args, **kwargs):
        captured.append(kwargs.get(keyword))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(estimator, "fit", spy)
    weights = np.where(np.arange(len(data[0])) % 2 == 0, 1.0, 0.25)
    training.fit_family(_request(family, data, weights=weights))
    assert captured and all(np.array_equal(value, weights) for value in captured)


def test_catboost_pool_carries_weights(data):
    weights = np.where(np.arange(len(data[0])) % 2 == 0, 1.0, 0.25)
    pool = training.catboost_pool(data[0], "SAP", label=data[1], weight=weights)
    np.testing.assert_array_equal(np.asarray(pool.get_weight()), weights)


@pytest.mark.parametrize("family", training.FAMILY_ORDER)
def test_non_unit_weights_change_the_fit(family, data):
    weights = np.where(data[1] > np.median(data[1]), 1.0, 0.1)
    plain = training.fit_family(_request(family, data))
    weighted = training.fit_family(_request(family, data, weights=weights))
    assert not np.allclose(plain.raw("evaluation"), weighted.raw("evaluation"))


@pytest.mark.parametrize("family", ["ridge", "random_forest", "lightgbm", "xgboost"])
def test_encoder_on_fitting_rows_equals_the_pipeline_path(family, data):
    plain = training.fit_family(_request(family, data))
    explicit = training.fit_family(_request(family, data, preprocess_on=data[0]))
    np.testing.assert_allclose(explicit.raw("evaluation"), plain.raw("evaluation"), rtol=0.0, atol=1e-9)


@pytest.mark.parametrize("family", ["ridge", "random_forest"])
def test_reselection_equals_refit_on_other_development_rows(family, data):
    fitting, fitting_y, development, development_y, evaluation, _ = data
    subset = development.index[::3]
    subset_y = development_y[::3]
    evaluation_subset = evaluation.index[::2]
    full = training.fit_family(_request(family, data))
    reselected = training.reselect(full, subset, subset_y, {"evaluation": ("evaluation", evaluation_subset)})
    refit = training.fit_family(
        _request(
            family,
            data,
            development=development.loc[subset],
            development_y=subset_y,
            predict={"evaluation": evaluation.loc[evaluation_subset]},
        )
    )
    assert reselected.chosen.params == refit.chosen.params
    np.testing.assert_allclose(reselected.raw("evaluation"), refit.raw("evaluation"), rtol=0.0, atol=1e-9)
    assert reselected.chosen.development_mae == pytest.approx(refit.chosen.development_mae, abs=1e-12)


def test_reselection_refuses_early_stopping_families(data):
    result = training.fit_family(_request("xgboost", data))
    with pytest.raises(ValueError):
        training.reselect(result, data[2].index, data[3], {})


def test_cache_round_trip_and_key_sensitivity(tmp_path, data):
    request = _request("ridge", data)
    first, cached_first = training.cached_fit(tmp_path, request)
    second, cached_second = training.cached_fit(tmp_path, _request("ridge", data))
    assert cached_first is False and cached_second is True
    np.testing.assert_array_equal(first.raw("evaluation"), second.raw("evaluation"))
    assert second.chosen.params == first.chosen.params
    weighted = _request("ridge", data, weights=np.where(np.arange(len(data[0])) % 2 == 0, 1.0, 0.5))
    assert weighted.cache_key() != request.cache_key()
    record_path = next(tmp_path.rglob("record.json"))
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["key"] = "0" * 64
    record_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError):
        training.cached_fit(tmp_path, _request("ridge", data))


def test_request_validation(data):
    with pytest.raises(ValueError):
        _request("ridge", data, weights=np.zeros(len(data[0])))
    with pytest.raises(ValueError):
        _request("catboost", data, preprocess_on=data[0])
    with pytest.raises(ValueError):
        _request("ridge", data, fitting_y=data[1][:-1])
    with pytest.raises(ValueError):
        _request("ridge", data, device="cuda").__class__  # constructing is fine; fitting refuses
        training.fit_family(_request("ridge", data, device="cuda"))
