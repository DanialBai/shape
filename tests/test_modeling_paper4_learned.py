from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from property_energy.modeling import paper4_design as design
from property_energy.modeling import paper4_dispatch as dispatch
from property_energy.modeling import paper4_learned as learned
from property_energy.modeling import paper4_runner as runner
from property_energy.modeling import paper4_training as training

CITIES = ["E09000033_Westminster", "E08000029_Solihull"]


def _cities(monkeypatch, rows: int = 900):
    data = {}
    for number, city in enumerate(CITIES):
        features, target = training.synthetic_frame(rows, 30 + number, f"{city[:3]}x")
        ids = features.index.astype(str)
        groups = np.array([f"g{index // 3}" for index in range(rows)])
        table = pd.DataFrame({
            "split_row_id": ids,
            "role": "development",
            "fold": [int(group[1:]) % 3 for group in groups],
            "tuning": np.arange(rows) % 6 == 0,
            "building_group_key": groups,
            "T": features["PROPERTY_TYPE"].to_numpy(),
        })
        segments = pd.DataFrame({"scheme": "T", "segment": ["PRO0"], "modelled": [True], "dwellings": [rows]})
        outcomes = pd.DataFrame({"SAP": target, "EI": 100.0 - target}, index=pd.Index(ids, name="split_row_id"))
        data[city] = (table, features, outcomes, segments)
    monkeypatch.setattr(runner, "load_rows", lambda root, city, verify=True: data[city.slug][0].copy())
    monkeypatch.setattr(runner, "load_features", lambda root, city: data[city.slug][1])
    monkeypatch.setattr(runner, "read_outcomes", lambda root, stage, city, rows: data[city.slug][2].loc[rows["split_row_id"]])
    monkeypatch.setattr(runner, "load_segments", lambda root, city: data[city.slug][3])
    monkeypatch.setattr(learned, "TREE_MIN_LEAF", 40)
    monkeypatch.setattr(design, "FOLD_MIN_FITTING", 30)
    monkeypatch.setattr(design, "FOLD_MIN_DEVELOPMENT", 5)
    return data


def test_labels_are_reproducible_and_bounded(tmp_path, monkeypatch):
    _cities(monkeypatch)
    manifest = learned.build_labels(tmp_path, cities=CITIES)
    first = (tmp_path / learned.LABELS_DIR / f"{CITIES[0]}.csv").read_bytes()
    learned.build_labels(tmp_path, cities=CITIES)
    assert (tmp_path / learned.LABELS_DIR / f"{CITIES[0]}.csv").read_bytes() == first
    labels = learned.load_labels(tmp_path, CITIES[0])
    assert {"K_f0", "K_f2", "L_SAP_f1", "L_EI_f2"} <= set(labels.columns)
    assert labels["K_f0"].str.match(r"^k[0-7]$").all() and labels["K_f0"].nunique() <= learned.CLUSTERS
    assert labels["L_SAP_f0"].str.startswith("l").all() and labels["L_SAP_f0"].nunique() <= learned.TREE_LEAVES
    assert manifest.exists()
    path = tmp_path / learned.LABELS_DIR / f"{CITIES[0]}.csv"
    path.write_bytes(first.replace(b"k1", b"k2", 1))
    with pytest.raises(ValueError):
        learned.load_labels(tmp_path, CITIES[0])


def test_x2_tasks_reuse_the_registered_global_model(tmp_path, monkeypatch):
    _cities(monkeypatch)
    learned.build_labels(tmp_path, cities=CITIES)
    tasks = list(learned.learned_tasks(tmp_path, stage="develop", city=CITIES[1], targets=["SAP"], folds=[0],
                                       families=["ridge", "xgboost"]))
    assert {task.entry["scheme"] for task in tasks} == {"K", "L"}
    assert not any(task.entry["arm"] == "G" for task in tasks)
    registered = {
        task.entry["family"]: task.cache_key()
        for task in dispatch.fold_tasks(tmp_path, stage="develop", city=CITIES[1], targets=["SAP"], folds=[0],
                                        families=["ridge", "xgboost"], schemes=[], arms_by_scheme={})
    }
    derived = [task for task in tasks if task.kind == "derived"]
    assert derived and all(task.entry["family"] == "ridge" and task.global_key == registered["ridge"] for task in derived)
    xgboost_p1 = [task for task in tasks if task.entry["family"] == "xgboost" and task.entry["arm"] == "P_1"]
    assert xgboost_p1 and all(task.kind == "fit" for task in xgboost_p1)
    for task in tasks:
        if task.entry["arm"] == "N":
            p0 = next(other for other in tasks if other.entry["arm"] == "P_0" and other.entry["segment"] == task.entry["segment"]
                      and other.entry["scheme"] == task.entry["scheme"] and other.entry["family"] == task.entry["family"])
            assert abs(len(task.request.fitting) - len(p0.request.fitting)) <= 6


def test_x2_scope_lists_its_label_files(monkeypatch):
    scope = dispatch.stage_scope("explore_x2")
    assert scope["items"] == ["X2"] and scope["families"] == list(design.FAMILIES)
    assert scope["extra_inputs"][0] == "develop/x2_segments/manifest.json" and len(scope["extra_inputs"]) == 7
