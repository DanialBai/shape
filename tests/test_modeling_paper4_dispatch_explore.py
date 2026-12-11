from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from property_energy.data_prep.cities import CITY_BY_SLUG
from property_energy.modeling import paper4_design as design
from property_energy.modeling import paper4_dispatch as dispatch
from property_energy.modeling import paper4_runner as runner
from property_energy.modeling import paper4_training as training

CITIES = ["E09000033_Westminster", "E08000029_Solihull"]


def _cities(monkeypatch, rows: int = 600):
    """Distinct synthetic development pools per city (ids and groups prefixed with the city)."""
    data = {}
    for number, city in enumerate(CITIES):
        features, target = training.synthetic_frame(rows, 20 + number, f"{city[:3]}r")
        ids = features.index.astype(str)
        groups = np.array([f"g{index // 4}" for index in range(rows)])
        table = pd.DataFrame({
            "split_row_id": ids,
            "role": "development",
            "fold": [int(group[1:]) % 3 for group in groups],
            "tuning": np.arange(rows) % 7 == 0,
            "building_group_key": groups,
            "T": features["PROPERTY_TYPE"].to_numpy(),
        })
        segments = pd.DataFrame({"scheme": "T", "segment": ["PRO0", "PRO1", "PRO2"], "modelled": [True, True, False],
                                 "dwellings": [int((table["T"] == level).sum()) for level in ("PRO0", "PRO1", "PRO2")]})
        outcomes = pd.DataFrame({"SAP": target, "EI": target[::-1].copy()}, index=pd.Index(ids, name="split_row_id"))
        data[city] = (table, features, outcomes, segments)
    monkeypatch.setattr(runner, "load_rows", lambda root, city, verify=True: data[city.slug][0].copy())
    monkeypatch.setattr(runner, "load_features", lambda root, city: data[city.slug][1])
    monkeypatch.setattr(runner, "read_outcomes", lambda root, stage, city, rows: data[city.slug][2].loc[rows["split_row_id"]])
    monkeypatch.setattr(runner, "load_segments", lambda root, city: data[city.slug][3])
    return data


def test_x1_subsets_are_nested_and_inside_the_fold(tmp_path, monkeypatch):
    data = _cities(monkeypatch)
    tasks = list(dispatch.size_level_tasks(tmp_path, stage="develop", city=CITIES[0], targets=["SAP"], folds=[0],
                                           families=["ridge"]))
    table = data[CITIES[0]][0]
    fitting = set(table.loc[(table["fold"] != 0) & ~table["tuning"], "split_row_id"])
    globals_ = {task.entry["variant"]: set(task.request.fitting.index) for task in tasks if task.entry["arm"] == "G"}
    assert list(globals_) == ["0.125", "0.25", "0.5"]
    assert globals_["0.125"] <= globals_["0.25"] <= globals_["0.5"] <= fitting
    for level, ids in globals_.items():
        assert abs(len(ids) - float(level) * len(fitting)) <= 8  # whole building groups of 4 rows
    arms = {(task.entry["variant"], task.entry["segment"], task.entry["arm"]) for task in tasks}
    assert ("0.25", "PRO1", "P_0.25") in arms and ("0.25", "PRO2", "P_0") not in arms
    p0 = next(task for task in tasks if task.entry["arm"] == "P_0" and task.entry["variant"] == "0.5")
    assert set(p0.request.fitting.index) <= globals_["0.5"]
    assert all(task.request.development.shape[0] > 0 for task in tasks)


def test_x3_pools_cities_within_the_cap(tmp_path, monkeypatch):
    _cities(monkeypatch)
    monkeypatch.setattr(dispatch, "X3_CITY_CAP", 300)
    pooled, features, outcomes = dispatch.city_pool(tmp_path, "develop", CITIES)
    counts = pooled.groupby("pool_city").size()
    assert set(counts.index) == set(CITIES) and (counts <= 300).all() and (counts > 280).all()
    assert pooled["building_group_key"].str.contains(r"\|").all()
    tasks = list(dispatch.city_pooling_tasks(tmp_path, stage="develop", cities=CITIES, targets=["SAP"], folds=[1],
                                             families=["xgboost"]))
    assert [task.entry["arm"] for task in tasks] == ["G"] + ["P_0", "P_0.25", "N"] * 2
    global_task = tasks[0]
    for task in tasks[1:]:
        assert task.entry["city"] == dispatch.POOLED and task.entry["scheme"] == "X3"
        own = set(pooled.loc[pooled["pool_city"].eq(task.entry["segment"]), "split_row_id"])
        assert set(task.request.development.index) <= own and set(task.request.predict["evaluation"].index) <= own
        if task.entry["arm"] == "P_0":
            assert set(task.request.fitting.index) <= own
            p0_rows = len(task.request.fitting)
        if task.entry["arm"] == "P_0.25":
            assert task.request.fitting.index.equals(global_task.request.fitting.index)
            assert task.request.weights.min() == 0.25
        if task.entry["arm"] == "N":
            assert abs(len(task.request.fitting) - p0_rows) <= 8


def test_explore_scope_needs_the_development_authorisation(monkeypatch):
    scope = dispatch.stage_scope("explore")
    assert scope["items"] == ["X1", "X3"] and scope["families"] == list(design.PRIMARY_FAMILIES)
    assert dispatch.outcome_stage("explore", scope) == "develop"
    monkeypatch.setattr(runner, "AUTHORISED_STAGES", ("preflight", "reproduce", "pilot"))
    with pytest.raises(PermissionError):
        dispatch.stage_scope("explore")


def test_explore_tasks_restrict_to_the_shard_combinations(tmp_path, monkeypatch):
    _cities(monkeypatch)
    monkeypatch.setattr(dispatch, "X3_CITY_CAP", 300)
    scope = {**dispatch.stage_scope("explore"), "cities": CITIES, "targets": ["SAP"], "folds": [0, 1], "families": ["ridge"]}
    only = {dispatch.POOLED: {("SAP", 1, "ridge")}}
    tasks = list(dispatch.stage_tasks(tmp_path, "explore", scope, only=only))
    assert tasks and {task.entry["city"] for task in tasks} == {dispatch.POOLED}
    assert {int(task.entry["fold"]) for task in tasks} == {1}
    assert CITY_BY_SLUG[CITIES[0]].slug == CITIES[0]
