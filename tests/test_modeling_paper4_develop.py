from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from property_energy.data_prep.cities import CITY_BY_SLUG
from property_energy.modeling import paper4_design as design
from property_energy.modeling import paper4_develop as develop
from property_energy.modeling import paper4_dispatch as dispatch
from property_energy.modeling import paper4_runner as runner
from property_energy.modeling import paper4_training as training

CITY = "E08000029_Solihull"
TIME_MODEL = {family: {"exponents": {"full": 1.0, "segment": 1.0}, "constants": {"G": 10.0, "P_0": 5.0}}
              for family in training.FAMILY_ORDER}
SCOPE = {
    "cities": [CITY],
    "targets": ["SAP", "EI"],
    "folds": [0, 1, 2],
    "families": ["ridge", "lightgbm"],
    "schemes": ["T", "A"],
    "arms_by_scheme": {"T": list(design.ARMS_BY_SCHEME["T"]), "A": list(design.ARMS_BY_SCHEME["A"])},
}


def _synthetic(monkeypatch, rows: int = 480):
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
        "A": np.where(np.arange(rows) % 2 == 0, "old", "new"),
        "TA": "x",
        "F": "y",
    })
    segments = pd.DataFrame({
        "scheme": ["T", "T", "T", "A", "A"],
        "segment": ["PRO0", "PRO1", "PRO2", "old", "new"],
        "modelled": [True, True, False, True, True],
        "dwellings": [1, 1, 1, 1, 1],
    })
    outcomes = pd.DataFrame({"SAP": target, "EI": np.clip(110.0 - target, 1, 100)}, index=pd.Index(ids, name="split_row_id"))
    monkeypatch.setattr(runner, "load_rows", lambda root, city, verify=True: table.copy())
    monkeypatch.setattr(runner, "load_features", lambda root, city: features)
    monkeypatch.setattr(runner, "load_segments", lambda root, city: segments)
    monkeypatch.setattr(runner, "read_outcomes", lambda root, stage, city, rows: outcomes.loc[rows["split_row_id"]])
    monkeypatch.setattr(dispatch, "input_hashes", lambda root, stage, cities, extra=(): {"fixed": "inputs"})
    return table, outcomes


def _run_cluster(root):
    job_dir = root / "hpc" / "develop"
    manifest = dispatch.plan_shards(root, "develop", job_dir, shard_seconds=1e9, time_model=TIME_MODEL, scope=SCOPE)
    dispatch.run_shard(root, manifest, 0, cache_dir=root / "cache_hpc")
    return manifest


def test_assembly_derives_p1_and_refuses_missing_fits(tmp_path, monkeypatch):
    _synthetic(monkeypatch)
    root = tmp_path / "study"
    manifest = dispatch.plan_shards(root, "develop", root / "hpc" / "develop", shard_seconds=1e9, time_model=TIME_MODEL, scope=SCOPE)
    with pytest.raises(ValueError, match="not in"):
        develop.assemble(root, "develop")
    dispatch.run_shard(root, manifest, 0, cache_dir=root / "cache_hpc")
    index = pd.read_csv(develop.assemble(root, "develop"), dtype=str, keep_default_na=False)
    planned = json.loads(manifest.read_text(encoding="utf-8"))
    fitted = index.loc[index["derived_from"].eq("")]
    # Entries may share a key (here B equals G where a fold's A segments are exactly balanced).
    assert set(fitted["key"]) == set(pd.read_csv(root / "hpc" / "develop" / "tasks.csv", dtype=str)["key"])
    assert len(fitted) >= planned["tasks"]
    derived = index.loc[index["derived_from"].ne("")]
    assert len(derived) == planned["derived_tasks"]
    assert set(derived["family"]) == {"ridge"} and set(derived["arm"]) == {"P_1"}
    assert set(index.loc[index["derived_from"].eq(""), "platform"]) == {"cluster"}
    # A derived P_1 predicts the G candidate re-selected on the segment's development rows.
    entry = derived.iloc[0]
    result = training.load_result(root / "cache_hpc", entry["key"])
    global_result = training.load_result(root / "cache_hpc", entry["derived_from"])
    chosen = global_result.candidates[result.selected].predictions["evaluation"]
    positions = [list(global_result.row_ids["evaluation"]).index(row) for row in result.row_ids["evaluation"]]
    np.testing.assert_array_equal(result.raw("evaluation"), chosen[positions])


def test_development_tables_satisfy_the_identity_and_choose_w_star(tmp_path, monkeypatch):
    _synthetic(monkeypatch)
    root = tmp_path / "study"
    _run_cluster(root)
    index = pd.read_csv(develop.assemble(root, "develop"), dtype=str, keep_default_na=False)
    contexts = develop.contexts(root, cities=[CITY])
    modelled = {(CITY, scheme): develop.modelled_segments(root, CITY, scheme) for scheme in design.SCHEMES}
    assert modelled[(CITY, "T")] == ("PRO0", "PRO1") and modelled[(CITY, "TA")] == ()
    tables = develop.oof_tables(index, contexts, root / "cache_hpc")
    assert set(tables) == {(CITY, target, family) for target in ("SAP", "EI") for family in ("ridge", "lightgbm")}
    assert tables[(CITY, "SAP", "ridge")]["G"].notna().all()
    cells = develop.cell_table(tables, contexts, modelled)
    decomp = develop.decomposition(cells)
    assert decomp["identity_error"].max() < 1e-12
    curves = develop.pooling_curves(cells)
    for _, block in curves.groupby(["target", "family", "scheme", "segment"]):
        best = block["MAE"].min()
        assert block["w_star"].iloc[0] == block.loc[block["MAE"].eq(best), "w"].max()
    assert set(curves["scheme"]) == {"T", "A"}
    pooled = develop.pooled(cells)
    assert (pooled["dwellings"] > 0).all()


def test_rule_fits_and_is_evaluated_leaving_one_city_out():
    rng = np.random.default_rng(3)
    rows = []
    for city in ["a", "b", "c", "d"]:
        for family in design.PRIMARY_FAMILIES:
            for segment in range(6):
                size = rng.normal(8, 1)
                rows.append({"city": city, "family": family, "segment": str(segment), "log_n_s": size,
                             "share": rng.uniform(0.05, 0.6), "input_divergence": rng.uniform(0.5, 0.9),
                             "relative_bias": rng.uniform(0, 0.5), "net": (size - 8) + rng.normal(0, 0.5)})
    data = pd.DataFrame(rows)
    data["helps"] = (data["net"] < 0).astype(int)
    rule = develop.fit_rule(data)
    assert len(rule["coefficients"]) == len(develop.RULE_FEATURES) + len(design.PRIMARY_FAMILIES)
    assert rule["coefficients"][0] < 0  # larger segments help less often here
    scores = develop.rule_scores(rule, data)
    assert scores.shape == (len(data),) and ((scores > 0) & (scores < 1)).all()
    loco = develop.leave_one_city_out(data)
    assert set(loco["per_city_auc"]) <= {"a", "b", "c", "d"} and 0.5 < loco["pooled_auc"] <= 1.0


def test_freeze_rule_writes_once(tmp_path):
    folder = tmp_path / "develop"
    folder.mkdir()
    rng = np.random.default_rng(5)
    for target in design.TARGETS:
        frame = pd.DataFrame({
            "city": ["a"] * 16, "family": list(design.PRIMARY_FAMILIES) * 4, "log_n_s": rng.normal(8, 1, 16),
            "share": rng.uniform(0, 1, 16), "input_divergence": rng.uniform(0.5, 1, 16), "relative_bias": rng.uniform(0, 1, 16),
            "helps": [0, 1] * 8,
        })
        frame.to_csv(folder / f"rule_cells_{target}.csv", index=False)
    pd.DataFrame({"city": ["a"], "w_star": [0.25]}).to_csv(folder / "w_star.csv", index=False)
    (folder / "development_summary.json").write_text("{}", encoding="utf-8")
    manifest = json.loads(develop.freeze_rule(tmp_path).read_text(encoding="utf-8"))
    assert set(manifest["rule_cells_sha256"]) == set(design.TARGETS)
    with pytest.raises(FileExistsError):
        develop.freeze_rule(tmp_path)
    assert CITY_BY_SLUG[CITY].slug == CITY


def test_development_analysis_and_report_end_to_end(tmp_path, monkeypatch):
    _synthetic(monkeypatch)
    monkeypatch.setattr(design, "ALL_CITIES", (dispatch.CITY_BY_SLUG[CITY],))
    root = tmp_path / "study"
    _run_cluster(root)
    develop.assemble(root, "develop")
    summary = json.loads(develop.development_analysis(root, n_jobs=1).read_text(encoding="utf-8"))
    assert summary["identity_error_max"] < 1e-12
    for name in ("cells.csv", "decomposition.csv", "pooling_curves.csv", "w_star.csv", "segment_features.csv", "rule_cells_SAP.csv"):
        assert (root / "develop" / name).exists()
    features = pd.read_csv(root / "develop" / "segment_features.csv")
    assert set(features["scheme"]) == {"T", "A"} and features["input_divergence"].between(0, 1).all()
    report = develop.write_development_report(root).read_text(encoding="utf-8")
    assert "## Scheme T" in report and "verdict" in report and "## Partial pooling" in report
