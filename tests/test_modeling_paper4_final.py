from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from property_energy.modeling import paper4_design as design
from property_energy.modeling import paper4_develop as develop
from property_energy.modeling import paper4_dispatch as dispatch
from property_energy.modeling import paper4_runner as runner
from property_energy.modeling import paper4_training as training

CITY = "E08000029_Solihull"
TIME_MODEL = {family: {"exponents": {"full": 1.0, "segment": 1.0}, "constants": {"G": 10.0, "P_0": 5.0}}
              for family in training.FAMILY_ORDER}
SCOPE = {
    "kind": "final",
    "outcome_stage": "develop",
    "cities": [CITY],
    "targets": ["SAP"],
    "folds": [dispatch.FINAL_FOLD],
    "families": ["ridge", "xgboost"],
    "schemes": ["T"],
    "arms_by_scheme": {"T": list(design.ARMS_BY_SCHEME["T"])},
}


def _synthetic(monkeypatch, development: int = 420, confirmation: int = 120):
    features, target = training.synthetic_frame(development + confirmation, 13, "q")
    ids = features.index.astype(str)
    groups = np.array([f"g{index // 3}" for index in range(len(ids))])
    roles = np.where(np.arange(len(ids)) < development, "development", "confirmation")
    rows = pd.DataFrame({
        "split_row_id": ids, "role": roles, "fold": [int(group[1:]) % 3 for group in groups],
        "tuning": np.arange(len(ids)) % 7 == 0, "building_group_key": groups, "T": features["PROPERTY_TYPE"].to_numpy(),
    })
    segments = pd.DataFrame({"scheme": "T", "segment": ["PRO0", "PRO1", "PRO2"], "modelled": [True, True, False],
                             "dwellings": [1, 1, 1]})
    outcomes = pd.DataFrame({"SAP": target}, index=pd.Index(ids, name="split_row_id"))
    reads = []

    def read(root, stage, city, rows):
        reads.append(set(rows["role"]))
        return outcomes.loc[rows["split_row_id"]]

    monkeypatch.setattr(runner, "load_rows", lambda root, city, verify=True: rows.copy())
    monkeypatch.setattr(runner, "load_features", lambda root, city: features)
    monkeypatch.setattr(runner, "load_segments", lambda root, city: segments)
    monkeypatch.setattr(runner, "read_outcomes", read)
    monkeypatch.setattr(dispatch, "input_hashes", lambda root, stage, cities, extra=(): {"fixed": "inputs"})
    return rows, reads


def test_final_fits_use_the_whole_pool_and_predict_confirmation_rows_blind(tmp_path, monkeypatch):
    rows, reads = _synthetic(monkeypatch)
    tasks = list(dispatch.final_tasks(tmp_path, stage="develop", city=CITY, targets=["SAP"], families=["ridge"],
                                      schemes=["T"], arms_by_scheme=SCOPE["arms_by_scheme"]))
    assert all(roles == {"development"} for roles in reads)  # no confirmation outcome is read
    development = rows.loc[rows["role"].eq("development")]
    confirmation = rows.loc[rows["role"].eq("confirmation")]
    global_task = tasks[0]
    assert global_task.entry["arm"] == "G" and global_task.entry["fold"] == "final"
    assert set(global_task.request.fitting.index) == set(development.loc[~development["tuning"], "split_row_id"])
    assert set(global_task.request.development.index) == set(development.loc[development["tuning"], "split_row_id"])
    assert set(global_task.request.predict["confirmation"].index) == set(confirmation["split_row_id"])
    p0 = next(task for task in tasks if task.entry["arm"] == "P_0" and task.entry["segment"] == "PRO1")
    in_segment = confirmation.loc[confirmation["T"].eq("PRO1"), "split_row_id"]
    assert set(p0.request.predict["confirmation"].index) == set(in_segment)
    derived = [task for task in tasks if task.kind == "derived"]
    assert derived and all(task.prediction == "confirmation" and task.global_key == global_task.cache_key() for task in derived)


def test_final_plan_needs_the_frozen_rule_and_assembles_derived_confirmation(tmp_path, monkeypatch):
    _synthetic(monkeypatch)
    root = tmp_path / "study"
    job_dir = root / "hpc" / "final"
    with pytest.raises(PermissionError):
        dispatch.plan_shards(root, "final", job_dir, shard_seconds=1e9, time_model=TIME_MODEL, scope=SCOPE)
    (root / "rule").mkdir(parents=True)
    (root / "rule" / "manifest.json").write_text("{}", encoding="utf-8")
    manifest = dispatch.plan_shards(root, "final", job_dir, shard_seconds=1e9, time_model=TIME_MODEL, scope=SCOPE)
    dispatch.run_shard(root, manifest, 0, cache_dir=root / "cache_hpc")
    index = pd.read_csv(develop.assemble(root, "final"), dtype=str, keep_default_na=False)
    derived = index.loc[index["derived_from"].ne("")]
    assert set(derived["family"]) == {"ridge"} and (derived["confirmation_rows"].astype(int) > 0).all()
    result = training.load_result(root / "cache_hpc", derived.iloc[0]["key"])
    assert set(result.row_ids) == {"development", "confirmation"}
    assert (index["fold"] == "final").all()
