from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from property_energy.data_prep.cities import CITY_BY_SLUG
from property_energy.modeling import paper4_runner as runner

SOLIHULL = CITY_BY_SLUG["E08000029_Solihull"]


def _setup(tmp_path, monkeypatch, *, rows: int = 12):
    root = tmp_path / "study"
    (root / "preflight").mkdir(parents=True)
    rng = np.random.default_rng(0)
    workbooks = {}
    for split in ("train", "val"):
        frame = pd.DataFrame({"OTHER": range(rows), "SAP": rng.integers(20, 90, rows), "EI": rng.integers(20, 90, rows)})
        path = tmp_path / f"{split}_set.xlsx"
        frame.to_excel(path, index=False)
        workbooks[split] = (path, frame)
    registry = pd.DataFrame(
        {
            "split_row_id": [f"{split}{index}" for split in ("train", "val") for index in range(rows)],
            "split": [split for split in ("train", "val") for _ in range(rows)],
            "workbook_row": [index for _ in ("train", "val") for index in range(rows)],
        }
    )
    granted = registry.loc[registry["workbook_row"] % 3 != 0].reset_index(drop=True)
    record = {
        "outputs": {},
        "access_plan": {
            "pilot": {
                SOLIHULL.slug: {
                    "targets": ["SAP"],
                    "rows_sha256": runner.ids_sha256(sorted(granted["split_row_id"])),
                    "rows": len(granted),
                }
            },
            "reproduce": {},
        },
    }
    (root / "preflight" / "preflight_record.json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(runner, "city_workbook_path", lambda city, split: workbooks[split][0])
    return root, granted, workbooks


def test_ledger_chain_detects_edits(tmp_path):
    root = tmp_path
    runner.append_ledger_event(root, {"stage": "pilot", "city_slug": "x"})
    runner.append_ledger_event(root, {"stage": "pilot", "city_slug": "y"})
    ledger = runner.read_ledger(root)
    assert [event["sequence"] for event in ledger["events"]] == [1, 2]
    ledger["events"][0]["city_slug"] = "edited"
    with pytest.raises(ValueError):
        runner.verify_ledger(ledger)


def test_loader_reads_only_granted_rows_and_targets(tmp_path, monkeypatch):
    root, granted, workbooks = _setup(tmp_path, monkeypatch)
    outcomes = runner.read_outcomes(root, stage="pilot", city=SOLIHULL, rows=granted)
    assert list(outcomes.columns) == ["SAP"]
    for split, (_, frame) in workbooks.items():
        block = granted.loc[granted["split"].eq(split)]
        expected = frame.loc[block["workbook_row"], "SAP"].to_numpy(dtype=float)
        np.testing.assert_array_equal(outcomes.loc[block["split_row_id"], "SAP"].to_numpy(), expected)
    events = runner.read_ledger(root)["events"]
    assert [(event["stage"], event["split"], event["targets"]) for event in events] == [
        ("pilot", "train", ["SAP"]),
        ("pilot", "val", ["SAP"]),
    ]
    again = runner.read_outcomes(root, stage="pilot", city=SOLIHULL, rows=granted)
    pd.testing.assert_frame_equal(again, outcomes)
    assert len(runner.read_ledger(root)["events"]) == 2


def test_loader_refuses_other_rows_stages_and_tampered_cache(tmp_path, monkeypatch):
    root, granted, _ = _setup(tmp_path, monkeypatch)
    with pytest.raises(PermissionError):
        runner.read_outcomes(root, stage="pilot", city=SOLIHULL, rows=granted.iloc[1:])
    with pytest.raises(PermissionError):
        runner.read_outcomes(root, stage="develop", city=SOLIHULL, rows=granted)
    with pytest.raises(PermissionError):
        runner.read_outcomes(root, stage="reproduce", city=SOLIHULL, rows=granted)
    with pytest.raises(PermissionError):
        runner.read_outcomes(root, stage="pilot", city=CITY_BY_SLUG["E08000025_Birmingham"], rows=granted)
    outcomes = runner.read_outcomes(root, stage="pilot", city=SOLIHULL, rows=granted)
    tampered = outcomes.copy()
    tampered.iloc[0, 0] += 1.0
    tampered.to_pickle(runner._outcome_cache(root, "pilot", SOLIHULL))
    with pytest.raises(ValueError):
        runner.read_outcomes(root, stage="pilot", city=SOLIHULL, rows=granted)


def test_development_access_plan_is_written_once_and_tied_to_the_preflight(tmp_path, monkeypatch):
    root = tmp_path / "study"
    (root / "preflight").mkdir(parents=True)
    record = {"outputs": {}, "access_plan": {"pilot": {}, "reproduce": {}}}
    (root / "preflight" / "preflight_record.json").write_text(json.dumps(record), encoding="utf-8")
    rows = pd.DataFrame({"split_row_id": ["a", "b", "c", "d"], "role": ["development", "confirmation", "development", "reserve"]})
    monkeypatch.setattr(runner, "load_rows", lambda root, city, verify=True: rows.copy())
    path = runner.write_access_plan(root, "develop")
    plan = json.loads(path.read_text(encoding="utf-8"))
    assert len(plan["cities"]) == 6
    grant = runner.stage_access_plan(root, "develop", SOLIHULL)
    assert grant == {"targets": ["SAP", "EI"], "rows_sha256": runner.ids_sha256(["a", "c"]), "rows": 2}
    with pytest.raises(FileExistsError):
        runner.write_access_plan(root, "develop")
    assert runner.stage_access_plan(root, "final", SOLIHULL) is None
    # The grant is void once the preflight record changes, and the loader then refuses to read.
    (root / "preflight" / "preflight_record.json").write_text(json.dumps({**record, "note": "edited"}), encoding="utf-8")
    with pytest.raises(ValueError):
        runner.stage_access_plan(root, "develop", SOLIHULL)
    with pytest.raises(ValueError):
        runner.read_outcomes(root, stage="develop", city=SOLIHULL, rows=rows.iloc[[0, 2]])
    # Stages the gate decision has not yet opened stay closed.
    for stage in ("final", "unseal"):
        with pytest.raises(PermissionError):
            runner.read_outcomes(root, stage=stage, city=SOLIHULL, rows=rows.iloc[[0, 2]])


def test_develop_read_reads_every_development_pool_once(tmp_path, monkeypatch):
    root = tmp_path / "study"
    (root / "preflight").mkdir(parents=True)
    (root / "preflight" / "preflight_record.json").write_text(json.dumps({"outputs": {}, "access_plan": {}}), encoding="utf-8")
    rows = pd.DataFrame({"split_row_id": ["a", "b", "c"], "role": ["development", "confirmation", "development"]})
    calls = []

    def fake_read(root, stage, city, rows):
        calls.append((stage, city.slug, tuple(rows["split_row_id"])))
        frame = pd.DataFrame({"SAP": [50.0] * len(rows), "EI": [60.0] * len(rows)}, index=pd.Index(rows["split_row_id"]))
        path = runner._outcome_cache(root, stage, city)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_pickle(path)
        return frame

    monkeypatch.setattr(runner, "require_reproduced", lambda root: None)
    monkeypatch.setattr(runner, "load_rows", lambda root, city, verify=True: rows.copy())
    monkeypatch.setattr(runner, "read_outcomes", fake_read)
    record = json.loads(runner.stage_develop_read(root).read_text(encoding="utf-8"))
    assert len(calls) == 6 and {call[0] for call in calls} == {"develop"}
    assert all(call[2] == ("a", "c") for call in calls)
    assert all(city["targets"] == ["SAP", "EI"] and city["rows"] == 2 for city in record["cities"].values())
    assert (root / "access_plans" / "develop.json").exists()


def test_later_stages_are_not_yet_implemented():
    for stage in runner.LATER_STAGES:
        with pytest.raises(NotImplementedError):
            runner.refuse_later_stage(stage)
    assert "develop" in runner.AUTHORISED_STAGES


def test_unsealing_is_authorised_only_by_the_recorded_confirmation(tmp_path):
    assert "unseal" not in runner.AUTHORISED_STAGES
    assert runner.stage_authorised(tmp_path, "develop")
    assert not runner.stage_authorised(tmp_path, "unseal")
    with pytest.raises(PermissionError):
        runner.read_outcomes(tmp_path, stage="unseal", city=CITY_BY_SLUG["E09000033_Westminster"],
                             rows=pd.DataFrame({"split_row_id": ["a"]}))
    (tmp_path / runner.ACCESS_PLANS_DIR).mkdir()
    (tmp_path / runner.ACCESS_PLANS_DIR / runner.UNSEAL_AUTHORISATION).write_text("{}", encoding="utf-8")
    assert runner.stage_authorised(tmp_path, "unseal")
    assert not runner.stage_authorised(tmp_path, "evaluate")


def test_checked_detects_changed_files(tmp_path):
    data = tmp_path / "data.csv"
    data.write_text("a,b\n1,2\n", encoding="utf-8")
    digest = runner.sha256_file(data)
    (tmp_path / "checksums.sha256").write_text(f"{digest}  data.csv\n", encoding="utf-8")
    assert runner.checked(data, tmp_path / "checksums.sha256") == digest
    data.write_text("a,b\n1,3\n", encoding="utf-8")
    with pytest.raises(ValueError):
        runner.checked(data, tmp_path / "checksums.sha256")


def test_pilot_requires_reproduction(tmp_path):
    with pytest.raises(PermissionError):
        runner.stage_pilot(tmp_path)


def _synthetic_pilot(tmp_path, monkeypatch, rows: int = 420):
    from property_energy.modeling import paper4_training as training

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
    root = tmp_path / "study"
    runner.stage_pilot(root, cities=[SOLIHULL.slug], folds=[0], schemes=["T"], families=["ridge"])
    return root


def test_refit_and_device_repeat_leave_the_arm_index_unchanged(tmp_path, monkeypatch):
    root = _synthetic_pilot(tmp_path, monkeypatch)
    index_path = root / "pilot" / "arm_index.csv"
    index = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    # G, B and, per modelled segment, P_0, P_0.1, P_0.25, P_0.5, N, E fits and the derived P_1.
    assert len(index) == 2 + 2 * 7
    assert index.loc[index["arm"].eq("P_1"), "derived_from"].ne("").all()
    before = index_path.read_bytes()
    entry = (SOLIHULL.slug, "SAP", "0", "ridge", "T", "PRO1", "P_0.25")
    runner.stage_pilot(root, cities=[SOLIHULL.slug], folds=[0], families=["ridge"], schemes=["T"], arms=["P_0.25"], refit=entry)
    assert json.loads((root / "pilot" / "determinism.json").read_text(encoding="utf-8"))["identical"] is True
    runner.stage_pilot(root, cities=[SOLIHULL.slug], folds=[0], families=["ridge"], schemes=["T"], arms=["P_0.25"],
                       refit=entry, refit_device="cpu")
    record = json.loads((root / "pilot" / "device_arm.json").read_text(encoding="utf-8"))
    assert record["entry"]["segment"] == "PRO1" and "family" not in record["entry"]
    result = record["families"]["ridge"]
    assert result["identical"] is True and result["params_equal_to_cached"] is True
    assert result["refit_identical_to_cached"] is True
    assert result["max_abs_gap_to_cached"] == 0.0
    assert index_path.read_bytes() == before
    with pytest.raises(ValueError):
        runner.stage_pilot(root, cities=[SOLIHULL.slug], folds=[0], families=["ridge"], schemes=["T"], arms=["P_0.25"],
                           refit=(SOLIHULL.slug, "SAP", "0", "ridge", "T", "PRO2", "P_0.25"))
    with pytest.raises(ValueError):
        runner.stage_pilot(root, cities=[SOLIHULL.slug], folds=[1], families=["ridge"], schemes=["T"], arms=["P_0.25"],
                           refit=(SOLIHULL.slug, "SAP", "1", "ridge", "T", "PRO1", "P_0.25"))
    assert index_path.read_bytes() == before
