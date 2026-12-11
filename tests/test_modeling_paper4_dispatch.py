from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from property_energy.data_prep.cities import CITY_BY_SLUG
from property_energy.modeling import paper4_dispatch as dispatch
from property_energy.modeling import paper4_runner as runner
from property_energy.modeling import paper4_training as training

SOLIHULL = CITY_BY_SLUG["E08000029_Solihull"]
TIME_MODEL = {
    family: {"exponents": {"full": 1.0, "segment": 1.0}, "constants": {"G": 10.0, "P_0": 5.0}}
    for family in training.FAMILY_ORDER
}


def _synthetic(monkeypatch, rows: int = 420):
    features, target = training.synthetic_frame(rows, 11, "r")
    ids = features.index.astype(str)
    groups = np.array([f"g{index // 3}" for index in range(rows)])
    table = pd.DataFrame({
        "split_row_id": ids,
        "role": "development",
        "fold": [int(group[1:]) % 3 for group in groups],
        "tuning": np.arange(rows) % 7 == 0,
        "building_group_key": groups,
        "T": features["PROPERTY_TYPE"].to_numpy(),
        "A": "all",
    })
    segments = pd.DataFrame({"scheme": "T", "segment": ["PRO0", "PRO1", "PRO2"], "modelled": [True, True, False],
                             "dwellings": [int((table["T"] == level).sum()) for level in ("PRO0", "PRO1", "PRO2")]})
    monkeypatch.setattr(runner, "require_reproduced", lambda root: None)
    monkeypatch.setattr(runner, "load_rows", lambda root, city, verify=True: table.copy())
    monkeypatch.setattr(runner, "load_features", lambda root, city: features)
    monkeypatch.setattr(runner, "load_segments", lambda root, city: segments)
    monkeypatch.setattr(runner, "read_outcomes",
                        lambda root, stage, city, rows: pd.DataFrame({"SAP": target}, index=pd.Index(ids, name="split_row_id")))
    monkeypatch.setattr(dispatch, "input_hashes", lambda root, stage, cities, extra=(): {"fixed": "inputs"})


SCOPE = {
    "cities": [SOLIHULL.slug],
    "targets": ["SAP"],
    "folds": [0],
    "families": ["ridge", "lightgbm"],
    "schemes": ["T"],
    "arms_by_scheme": {"T": ["G", "P_0", "P_0.1", "P_0.25", "P_0.5", "P_1", "N", "B", "E"]},
}


def test_pack_shards_balances_longest_first_and_is_deterministic():
    estimates = pd.Series({"a": 9.0, "b": 7.0, "c": 6.0, "d": 5.0, "e": 4.0, "f": 1.0})
    first = dispatch.pack_shards(estimates, shard_seconds=11.0)
    assert first.equals(dispatch.pack_shards(estimates, shard_seconds=11.0))
    assert first.nunique() == 3  # ceil(32 / 11)
    loads = estimates.groupby(first).sum()
    assert loads.max() - loads.min() <= estimates.max()
    assert list(first.index) == list(estimates.index)


def test_fold_tasks_reproduce_the_pilot_keys(tmp_path, monkeypatch):
    _synthetic(monkeypatch)
    root = tmp_path / "study"
    runner.stage_pilot(root, cities=[SOLIHULL.slug], folds=[0], schemes=["T"], families=["ridge", "lightgbm"])
    index = pd.read_csv(root / "pilot" / "arm_index.csv", dtype=str, keep_default_na=False)
    tasks = list(dispatch.stage_tasks(root, "pilot", SCOPE))
    fitted = {task.cache_key() for task in tasks if task.kind == "fit"}
    assert fitted == set(index.loc[index["derived_from"].eq(""), "key"])
    derived = [task for task in tasks if task.kind == "derived"]
    assert {task.entry["segment"] for task in derived} == {"PRO0", "PRO1"}
    assert all(task.entry["family"] == "ridge" and task.global_key in fitted for task in derived)


def test_plan_run_and_collect_round_trip(tmp_path, monkeypatch):
    _synthetic(monkeypatch)
    root, job_dir, cache = tmp_path / "study", tmp_path / "job", tmp_path / "cache_hpc"
    manifest_path = dispatch.plan_shards(root, "pilot", job_dir, shard_seconds=0.02, time_model=TIME_MODEL, scope=SCOPE)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tasks = pd.read_csv(job_dir / "tasks.csv", dtype={"key": str})
    assert manifest["tasks"] == len(tasks) == tasks["key"].nunique() and manifest["shards"] >= 2
    assert manifest["derived_tasks"] == 2
    incomplete = dispatch.collect_shards(manifest_path, cache_dir=cache)
    assert not incomplete["complete"] and len(incomplete["missing"]) == len(tasks)
    for shard in range(manifest["shards"]):
        summary = dispatch.run_shard(root, manifest_path, shard, cache_dir=cache)
        assert summary["done"] == summary["keys"] and not summary["missing"]
    report = dispatch.collect_shards(manifest_path, cache_dir=cache)
    assert report["complete"] and report["present"] == len(tasks) and report["fits_produced"] == len(tasks)
    # A second pass of a shard only reuses the cache.
    again = dispatch.run_shard(root, manifest_path, 0, cache_dir=cache)
    assert again["fitted"] == 0
    # A record from another environment is flagged.
    key = tasks["key"].iloc[0]
    record_path = cache / key[:2] / key / "record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["payload"]["versions"]["numpy"] = "0.0"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    assert dispatch.collect_shards(manifest_path, cache_dir=cache)["mismatched"] == [key]


def test_workers_refuse_another_environment_or_edited_tasks(tmp_path, monkeypatch):
    _synthetic(monkeypatch)
    root, job_dir, cache = tmp_path / "study", tmp_path / "job", tmp_path / "cache_hpc"
    manifest_path = dispatch.plan_shards(root, "pilot", job_dir, shard_seconds=1e9, time_model=TIME_MODEL, scope=SCOPE)
    versions = {**training.library_versions(), "catboost": "0.0"}
    monkeypatch.setattr(training, "library_versions", lambda: versions)
    with pytest.raises(RuntimeError, match="library versions"):
        dispatch.run_shard(root, manifest_path, 0, cache_dir=cache)
    monkeypatch.undo()
    _synthetic(monkeypatch)
    tasks = pd.read_csv(job_dir / "tasks.csv")
    tasks.loc[0, "fitting_rows"] = 1
    tasks.to_csv(job_dir / "tasks.csv", index=False)
    with pytest.raises(ValueError, match="does not match"):
        dispatch.run_shard(root, manifest_path, 0, cache_dir=cache)


def test_only_authorised_stages_are_dispatched(monkeypatch):
    assert dispatch.stage_scope("pilot")["targets"] == ["SAP"]
    assert dispatch.stage_scope("final")["folds"] == ["final"]
    for stage in ("reproduce", "unseal"):
        with pytest.raises(PermissionError):
            dispatch.stage_scope(stage)
    monkeypatch.setattr(runner, "AUTHORISED_STAGES", ("preflight", "reproduce", "pilot"))
    with pytest.raises(PermissionError):
        dispatch.stage_scope("develop")
    monkeypatch.undo()
    scope = dispatch.stage_scope("develop")
    assert len(scope["cities"]) == 6 and scope["targets"] == ["SAP", "EI"]
    assert scope["schemes"] == ["T", "A", "TA", "F"] and scope["arms_by_scheme"]["A"][-1] == "B"


def test_array_script_runs_every_shard_from_its_code_snapshot(tmp_path):
    path = dispatch.write_array_script(tmp_path / "job", cluster_code="/base/code/abc", cluster_root="/base/root",
                                       cluster_job_dir="/base/root/hpc/job", cluster_python="/env/bin/python", shards=5,
                                       concurrency=3, dependency="afterany:7")
    text = path.read_text(encoding="utf-8")
    assert "#SBATCH --array=0-4%3" in text and "#SBATCH --cpus-per-task=16" in text
    assert "#SBATCH --account=kcl" in text and "#SBATCH --constraint=zen2" in text
    assert "#SBATCH --dependency=afterany:7" in text and "cd /base/code/abc" in text
    assert "fit-shard --root /base/root --job-dir /base/root/hpc/job" in text and "\r" not in text
    manifest = {"code_sha256": {"a": "1"}, "training_code_sha256": "2"}
    assert dispatch.code_snapshot_id(manifest) == dispatch.code_snapshot_id(dict(manifest))
    assert dispatch.code_snapshot_id(manifest) != dispatch.code_snapshot_id({**manifest, "training_code_sha256": "3"})
