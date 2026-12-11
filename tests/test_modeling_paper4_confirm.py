from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from property_energy.modeling import paper4_analysis as analysis
from property_energy.modeling import paper4_confirm as confirm
from property_energy.modeling import paper4_design as design
from property_energy.modeling import paper4_develop as develop
from property_energy.modeling import paper4_dispatch as dispatch
from property_energy.modeling import paper4_runner as runner
from property_energy.modeling import paper4_training as training

CITY = "E08000029_Solihull"
TIME_MODEL = {family: {"exponents": {"full": 1.0, "segment": 1.0}, "constants": {"G": 10.0, "P_0": 5.0}}
              for family in training.FAMILY_ORDER}


def _contexts(sizes=(40, 25)):
    contexts = {}
    rng = np.random.default_rng(1)
    for number, size in enumerate(sizes):
        groups = rng.integers(0, size // 2, size=size)
        contexts[f"city{number}"] = pd.DataFrame({"building_group_key": [f"b{g}" for g in groups]},
                                                 index=pd.Index([f"r{number}_{i}" for i in range(size)]))
    return contexts


def test_compact_counts_and_replicate_mae_match_the_pilot_bootstrap():
    contexts = _contexts()
    reference = analysis.bootstrap_counts(contexts, replicates=50)
    compact = confirm.compact_bootstrap_counts(contexts, replicates=50)
    for city in contexts:
        np.testing.assert_array_equal(reference[city], compact[city].astype(float))
    city = "city0"
    rows = contexts[city].index[:30]
    codes = analysis._group_codes(contexts[city], rows)
    errors = np.random.default_rng(2).uniform(0, 5, size=len(rows))
    expected = analysis.bootstrap_mae(contexts, reference, {"x": {city: (codes, errors)}})["x"]
    np.testing.assert_allclose(confirm.replicate_mae(compact[city], codes, errors), expected, rtol=1e-12)


def test_w_star_choice_breaks_ties_towards_the_larger_weight():
    grid = (0.0, 0.25, 1.0)
    stacked = np.array([[1.0, 0.9, 0.9], [0.5, 0.7, 0.6], [np.nan, np.nan, np.nan]])
    choice = confirm.w_star_choice(stacked, grid)
    assert choice[0] == 1.0 and choice[1] == 0.0 and np.isnan(choice[2])


def _terms(net_ridge=-0.08, high_ridge=-0.01, tree_low=-0.03, spec_high=-0.01, quant_low=0.01, gap_high=0.02):
    rows = []
    for family in design.FAMILIES:
        net = net_ridge if family == "ridge" else 0.02
        rows += [
            {"pool": "five_city", "target": "SAP", "scheme": "T", "family": family, "term": "P_0 - G", "estimate": net,
             "low": tree_low if family != "ridge" else net - 0.02, "high": high_ridge if family == "ridge" else 0.05},
            {"pool": "five_city", "target": "SAP", "scheme": "T", "family": family, "term": "specialisation",
             "estimate": -0.02, "low": -0.04, "high": spec_high},
            {"pool": "five_city", "target": "SAP", "scheme": "T", "family": family, "term": "quantity",
             "estimate": 0.03, "low": quant_low, "high": 0.05},
            {"pool": "five_city", "target": "SAP", "scheme": "T", "family": family, "term": "w_star_gap",
             "estimate": 0.0, "low": -0.01, "high": gap_high},
        ]
    return pd.DataFrame(rows)


def test_h1_to_h4_follow_the_registered_thresholds():
    met = confirm.hypotheses_h1_h4(_terms())
    assert all(met[name]["met"] for name in ("H1", "H2", "H3", "H4"))
    assert not confirm.hypotheses_h1_h4(_terms(net_ridge=-0.04))["H1"]["met"]  # point estimate not below -0.05
    assert not confirm.hypotheses_h1_h4(_terms(high_ridge=0.001))["H1"]["met"]
    assert not confirm.hypotheses_h1_h4(_terms(tree_low=-0.06))["H2"]["met"]
    assert not confirm.hypotheses_h1_h4(_terms(spec_high=0.001))["H3"]["met"]
    assert not confirm.hypotheses_h1_h4(_terms(quant_low=-0.001))["H3"]["met"]
    assert not confirm.hypotheses_h1_h4(_terms(gap_high=0.06))["H4"]["met"]


def _final_setup(tmp_path, monkeypatch):
    features, target = training.synthetic_frame(540, 13, "q")
    ids = features.index.astype(str)
    groups = np.array([f"g{index // 3}" for index in range(len(ids))])
    roles = np.where(np.arange(len(ids)) < 420, "development", "confirmation")
    rows = pd.DataFrame({"split_row_id": ids, "role": roles, "fold": [int(g[1:]) % 3 for g in groups],
                         "tuning": np.arange(len(ids)) % 7 == 0, "building_group_key": groups,
                         "T": features["PROPERTY_TYPE"].to_numpy(), "A": "all", "TA": "x", "F": "y"})
    segments = pd.DataFrame({"scheme": "T", "segment": ["PRO0", "PRO1", "PRO2"], "modelled": [True, True, False], "dwellings": 1})
    outcomes = pd.DataFrame({"SAP": target, "EI": 100 - target}, index=pd.Index(ids, name="split_row_id"))
    monkeypatch.setattr(runner, "load_rows", lambda root, city, verify=True: rows.copy())
    monkeypatch.setattr(runner, "load_features", lambda root, city: features)
    monkeypatch.setattr(runner, "load_segments", lambda root, city: segments)
    monkeypatch.setattr(runner, "read_outcomes", lambda root, stage, city, rows: outcomes.loc[rows["split_row_id"]])
    monkeypatch.setattr(dispatch, "input_hashes", lambda root, stage, cities, extra=(): {"fixed": "inputs"})
    root = tmp_path / "study"
    (root / "rule").mkdir(parents=True)
    for name in ("manifest.json", "rule.json"):
        (root / "rule" / name).write_text("{}", encoding="utf-8")
    scope = {"kind": "final", "outcome_stage": "develop", "cities": [CITY], "targets": ["SAP"], "folds": ["final"],
             "families": ["ridge"], "schemes": ["T"], "arms_by_scheme": {"T": list(design.ARMS_BY_SCHEME["T"])}}
    manifest = dispatch.plan_shards(root, "final", root / "hpc" / "final", shard_seconds=1e9, time_model=TIME_MODEL, scope=scope)
    dispatch.run_shard(root, manifest, 0, cache_dir=root / "cache_hpc")
    develop.assemble(root, "final")
    return root, rows


def test_confirmation_predictions_assemble_the_frozen_w_star(tmp_path, monkeypatch):
    root, rows = _final_setup(tmp_path, monkeypatch)
    index = develop.read_index(root, "final")
    w_star = pd.DataFrame({"city": [CITY, CITY], "target": "SAP", "family": "ridge", "scheme": "T",
                           "segment": ["PRO0", "PRO1"], "w_star": [0.25, 0.0]})
    tables = confirm.prediction_tables(root, index, root / "cache_hpc", w_star)
    table = tables[(CITY, "SAP", "ridge")]
    labels = rows.set_index("split_row_id").loc[table.index, "T"]
    assert table["G"].notna().all()
    np.testing.assert_array_equal(table.loc[labels.eq("PRO0"), "T|P_w*"], table.loc[labels.eq("PRO0"), "T|P_0.25"])
    np.testing.assert_array_equal(table.loc[labels.eq("PRO1"), "T|P_w*"], table.loc[labels.eq("PRO1"), "T|P_0"])
    assert table.loc[labels.eq("PRO2"), "T|P_w*"].isna().all()
    back = confirm.tables_from_long(confirm.long_predictions(tables))[(CITY, "SAP", "ridge")]
    pd.testing.assert_frame_equal(back.loc[table.index, table.columns], table, check_names=False)


def _freeze_inputs(root, monkeypatch):
    pd.DataFrame({"city": [CITY], "target": "SAP", "family": "ridge", "scheme": "T", "segment": "PRO0", "w_star": 0.25}).to_csv(
        root / "rule" / "w_star.csv", index=False)
    (root / "develop").mkdir(parents=True, exist_ok=True)
    for name in ("development_summary.json", "arm_index.csv", "segment_features.csv"):
        (root / "develop" / name).write_text("{}", encoding="utf-8")
    (root / "preflight").mkdir(parents=True, exist_ok=True)
    (root / "preflight" / "preflight_record.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(design, "ALL_CITIES", (dispatch.CITY_BY_SLUG[CITY],))


def test_freeze_verifies_and_unsealing_waits_for_the_author(tmp_path, monkeypatch):
    root, _ = _final_setup(tmp_path, monkeypatch)
    _freeze_inputs(root, monkeypatch)
    record = json.loads(confirm.freeze(root, n_jobs=1).read_text(encoding="utf-8"))
    assert {"develop/arm_index.csv", "develop/segment_features.csv"} <= set(record["files"])
    assert record["predictions"] > 0 and "freeze/confirmation_predictions.parquet" in record["files"]
    plan = json.loads((root / "access_plans" / "unseal.json").read_text(encoding="utf-8"))
    assert plan["cities"][CITY]["rows"] == 120 and plan["cities"][CITY]["targets"] == ["SAP", "EI"]
    with pytest.raises(FileExistsError):
        confirm.freeze(root, n_jobs=1)
    confirm.verify_freeze(root)
    with pytest.raises(PermissionError):
        confirm.stage_unseal(root)
    (root / "rule" / "w_star.csv").write_text("edited", encoding="utf-8")
    with pytest.raises(ValueError, match="does not verify"):
        confirm.verify_freeze(root)


def test_after_the_freeze_the_ledger_may_grow_only_by_the_unsealing(tmp_path, monkeypatch):
    root, _ = _final_setup(tmp_path, monkeypatch)
    _freeze_inputs(root, monkeypatch)

    def head(root_):
        events = runner.read_ledger(root_)["events"]
        return events[-1]["event_sha256"] if events else runner.ZERO_HASH

    monkeypatch.setattr(dispatch, "input_hashes", lambda root_, stage, cities, extra=(): {"fixed": "inputs", "ledger_head": head(root_)})
    runner.append_ledger_event(root, {"stage": "develop", "city_slug": CITY})
    confirm.freeze(root, n_jobs=1)
    confirm.verify_freeze(root)

    def read_once(root_, *, stage, city, rows):
        frame = pd.DataFrame({"SAP": 50.0, "EI": 50.0}, index=pd.Index(rows["split_row_id"].astype(str), name="split_row_id"))
        cache = runner._outcome_cache(root_, stage, city)
        cache.parent.mkdir(parents=True, exist_ok=True)
        frame.to_pickle(cache)
        runner.append_ledger_event(root_, {"stage": stage, "city_slug": city.slug})
        return frame

    monkeypatch.setattr(runner, "read_outcomes", read_once)
    with pytest.raises(PermissionError):
        confirm.stage_unseal(root)  # no confirmation on record yet
    with pytest.raises(ValueError):
        confirm.authorise_unseal(root, "  ")
    path = confirm.authorise_unseal(root, "确认解封")
    assert json.loads(path.read_text(encoding="utf-8"))["author_confirmation"] == "确认解封"
    assert runner.stage_authorised(root, "unseal")
    with pytest.raises(FileExistsError):
        confirm.authorise_unseal(root, "again")
    record = json.loads(confirm.stage_unseal(root).read_text(encoding="utf-8"))
    assert record["cities"][CITY]["rows"] == 120 and record["authorisation_sha256"]
    confirm.verify_freeze(root)  # the unsealing's reads extend the frozen head
    with pytest.raises(FileExistsError):
        confirm.stage_unseal(root)
    runner.append_ledger_event(root, {"stage": "develop", "city_slug": CITY})
    with pytest.raises(ValueError, match="access ledger"):
        confirm.verify_freeze(root)
