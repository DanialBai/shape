import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from property_energy.external_validation.fitting import FAMILIES
from property_energy.external_validation.prepare import ID, QUALITY_FIELDS, digest, write_json, write_once, write_table
from property_energy.national_validation import evaluation
from property_energy.national_validation.evaluation import COLUMNS, analysis_sets, evaluate, freeze, unseal


REPO = Path(__file__).resolve().parents[1]
LOCAL_TYPED, LOCAL_PLAIN, SMALL, READ = "E07000001", "E07000002", "E06000053", "E08000035"


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "study"
    adapter = digest(REPO / "src/property_energy/modeling/paper4_training.py")
    spec = {LOCAL_TYPED: (True, "Flat", "1,000-3,999"), LOCAL_PLAIN: (True, "", "4,000-7,999"),
            SMALL: (False, "", "below 1,000"), READ: (True, "Flat+House", "8,000 and above")}
    forecasts, maps, ratings = [], [], []
    for authority, (local, types, size) in spec.items():
        row_id = np.arange(1, 41)
        later = np.where(row_id > 32, 40.0, 70.0)  # The eight low-rated dwellings carry the highest row numbers.
        table = pd.DataFrame({"authority": authority, "row_id": row_id})
        for family in FAMILIES:
            table[f"{family}_global"] = later if local else np.nan
            table[f"{family}_separate"] = later if local else np.nan
            table[f"{family}_partial"] = later if local else np.nan
            table[f"{family}_shared"] = 100.0 - later
        forecasts.append(table)
        ids = [f"{authority}-{n}" for n in row_id]
        maps.append(pd.DataFrame({"authority": authority, "row_id": row_id, "followup_id": ids,
                                  "group": [f"g{n // 2}" for n in row_id], "form": np.where(row_id % 2, "Flat", "House"),
                                  "tenure_class": "Private rented", "carry_sap": 60.0, "regime": "before_2025_06_15"}))
        for cid, score in zip(ids, later):
            record = dict.fromkeys(QUALITY_FIELDS, "1")
            record.update({ID: cid, "lodgement_datetime": "2024-03-01", "current_energy_efficiency": str(int(score)),
                           "environment_impact_current": "60", "total_floor_area": "80"})
            ratings.append(record)
    ratings[0]["current_energy_efficiency"] = "150"  # An invalid follow-up leaves the evaluation.
    ratings.append({**ratings[1], ID: "unregistered", "current_energy_efficiency": "12"})
    exports = root / "exports"
    write_table(exports / "forecasts.parquet", pd.concat(forecasts, ignore_index=True)[["authority", "row_id", *COLUMNS]])
    write_table(exports / "test_map.parquet", pd.concat(maps, ignore_index=True))
    write_once(exports / "authorities.csv", pd.DataFrame([
        {"authority": a, "label": a.lower(), "region": "E12000001", "country": "England", "local_model": local,
         "modelled_types": types, "size_class": size} for a, (local, types, size) in spec.items()
    ]).to_csv(index=False, lineterminator="\n").encode())
    write_json(exports / "model_selection.json", {"cells": [], "rule": [], "jobs": [{"training_sha256": adapter}],
                                                  "shared": {f: {"training_sha256": adapter} for f in FAMILIES}})
    write_json(exports / "manifest.json", {name: digest(exports / name) for name in evaluation.EXPORTS})
    sealed = root / "sealed" / "2024.parquet.gpg"
    sealed.parent.mkdir(parents=True)
    pd.DataFrame(ratings).astype("string").to_parquet(sealed, index=False)
    write_json(root / "sealed_manifest.json", {"sealed/2024.parquet.gpg": digest(sealed)})
    return root


def test_analysis_sets_follow_the_registration():
    table = pd.DataFrame({"authority": [LOCAL_TYPED, LOCAL_PLAIN, SMALL, READ], "local_model": [True, True, False, True],
                          "modelled_types": ["Flat", "", "", "Flat+House"],
                          "size_class": ["1,000-3,999", "4,000-7,999", "below 1,000", "8,000 and above"]})
    sets = analysis_sets(table)
    assert sets["N1"] == [LOCAL_TYPED, LOCAL_PLAIN] and sets["N2"] == sets["N3"] == [LOCAL_TYPED]
    assert sets["no_local_model"] == [SMALL] and sets["previously_read"] == sets["previously_read N2"] == [READ]
    assert sets["local 4,000-7,999"] == [LOCAL_PLAIN] and sets["previously_read N3"] == []


def test_freeze_then_one_time_unsealing_and_evaluation(tmp_path: Path):
    root = _root(tmp_path)
    with pytest.raises(FileNotFoundError):
        unseal(root, Path.read_bytes)
    frozen = freeze(root, REPO)
    assert freeze(root, REPO) == frozen and frozen["test_dwellings"] == 160
    calls = []

    def decrypt(path: Path) -> bytes:
        calls.append(path.name)
        return path.read_bytes()

    outcomes = unseal(root, decrypt)
    assert calls == ["2024.parquet.gpg"] and len(outcomes) == 160 and int(outcomes["eligible"].sum()) == 159
    assert "unregistered" not in json.dumps(json.loads((root / "test_access.json").read_text()))
    assert 12.0 not in set(outcomes["later_sap"])

    def no_second_read(path: Path) -> bytes:
        raise AssertionError("Repeated access to the sealed ratings")

    pd.testing.assert_frame_equal(unseal(root, no_second_read), outcomes)
    summary = evaluate(root, draws=40)
    n1, n2, n3 = (summary["hypotheses"][name] for name in ("N1", "N2", "N3"))
    assert (n1["authorities"], n1["nominations"], n1["found_a"], n1["found_b"]) == (2, 7, 7, 0)
    assert n1["met"] is True and n1["found_lo"] > 0
    assert (n2["authorities"], n2["found_difference"], n2["met"]) == (1, 0, True)
    assert n2["margin_hits"] == pytest.approx(0.03)
    assert (n3["authorities"], n3["found_difference"], n3["met"]) == (1, -3, False)
    contrasts = pd.read_csv(root / "results" / "contrasts.csv")
    small = contrasts.query("set == 'no_local_model' and contrast == 'shared_vs_register' and family == 'catboost' "
                            "and capacity_percent == 10 and sap_below == 55").iloc[0]
    assert (small["authorities"], small["found_a"]) == (1, 0)
    assert set(contrasts.query("set == 'no_local_model'")["contrast"]) == {"shared_vs_register"}
    assert "previously_read N1" in set(contrasts["set"])
    strata = pd.read_csv(root / "results" / "strata.csv")
    line = strata.query("set == 'primary' and model == 'catboost_global' and capacity_percent == 10 and "
                        "sap_below == 55 and stratum == 'all'").iloc[0]
    assert (line["dwellings"], line["low_total"], line["nominated"], line["found"], line["missed"]) == (79, 16, 7, 7, 9)
    accuracy = pd.read_csv(root / "results" / "accuracy.csv").query("set == 'N1'").set_index("model")
    assert accuracy.loc["catboost_global", "mae"] == 0 and accuracy.loc["carry_sap", "mae"] > 0
    per_authority = pd.read_csv(root / "results" / "authority_differences.csv").set_index("authority")
    assert np.isnan(per_authority.loc[SMALL, "N1_difference"]) and per_authority.loc[LOCAL_PLAIN, "N1_difference"] == 4
    assert not per_authority["reported"].any()


def test_report_reproduces_the_primary_counts_from_the_frozen_forecasts(tmp_path: Path):
    spec = importlib.util.spec_from_file_location("report_paper4_national", REPO / "scripts" / "report_paper4_national.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    root = _root(tmp_path)
    frozen = freeze(root, REPO)
    unseal(root, Path.read_bytes)
    summary = evaluate(root, draws=20)
    rows = report.cohort(root)
    assert len(rows) == summary["eligible_test_dwellings"] == 159
    chosen = report.nominated(rows.loc[rows["authority"].eq(LOCAL_PLAIN)], "catboost_shared", 10)
    assert int(chosen.sum()) == 4 and set(rows.loc[chosen.index[chosen], "row_id"]) == {1, 2, 3, 4}
    checks = report.reproduce(rows, frozen["analysis_sets"], summary["hypotheses"])
    assert [(c["hypothesis"], c["found_a"], c["found_b"]) for c in checks] == [("N1", 7, 0), ("N2", 3, 3), ("N3", 0, 3)]
    changed = json.loads(json.dumps(summary["hypotheses"]))
    changed["N3"]["found_a"] += 1
    with pytest.raises(ValueError, match="do not reproduce"):
        report.reproduce(rows, frozen["analysis_sets"], changed)
    ranking = report.rule_ranking(rows, {"rule": [
        {"city": LOCAL_TYPED, "family": "catboost", "segment": "Flat", "rule_probability": 0.7, "weight": 0.5},
        {"city": "E07000099", "family": "catboost", "segment": "Flat", "rule_probability": 0.2, "weight": 1.0}]})
    assert len(ranking) == 1 and ranking.loc[0, "separate_minus_global_mae"] == 0
    assert ranking.loc[0, "test_dwellings"] == 19


def test_unsealing_refuses_changed_forecasts_and_interrupted_reads(tmp_path: Path):
    root = _root(tmp_path)
    freeze(root, REPO)
    (root / "private").mkdir()
    (root / "private" / "test_access_started.json").write_text("{}")
    with pytest.raises(FileExistsError):
        unseal(root, Path.read_bytes)
    (root / "private" / "test_access_started.json").unlink()
    path = root / "exports" / "forecasts.parquet"
    table = pd.read_parquet(path)
    table.loc[0, "ridge_shared"] += 1
    path.unlink()
    table.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="changed before access"):
        unseal(root, Path.read_bytes)
    with pytest.raises(ValueError, match="incomplete"):
        freeze(root, REPO)
