import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from property_energy.external_validation import evaluation, fitting
from property_energy.external_validation.prepare import QUALITY_FIELDS, digest, write_json, write_table
from property_energy.modeling import paper4_training as training


def test_cluster_reranking_and_tie_break():
    pred = pd.DataFrame({"carry_sap": np.ones(20), "catboost_global": np.arange(20)[::-1]},
                        index=np.arange(1, 21))
    df = pd.DataFrame({"form": ["Flat"] * 20, "regime": ["before"] * 20,
                       "group": np.repeat(np.arange(10), 2), "later_sap": [50, 50] + [67] * 18}, index=pred.index)
    _, screens, paired, _ = evaluation.evaluate_city("synthetic", df, pred, draws=10)
    t = pd.DataFrame(screens).query("capacity_percent == 10 and stratum == 'all'").set_index("model")
    assert t.loc["carry_sap", ["nominated", "found", "missed"]].tolist() == [2, 2, 0]
    assert t.loc["catboost_global", ["nominated", "found", "missed"]].tolist() == [2, 0, 2]
    assert any(r["found_difference"] == -2 for r in paired)
    assert evaluation.selections(np.array([0, 1, 2]), np.array([5, 7, 8]), 10).tolist() == [2, 0, 0]


def test_cluster_fit_assembly_respects_out_of_fold_ids_with_fallback(tmp_path, monkeypatch):
    def fake_fit(cache, req):
        # Use two candidates so the exact per-type re-selection path is exercised.
        rowsets = {"development": req.development, **req.predict}
        val = float(np.average(req.fitting_y, weights=req.weights))
        candidates = []
        for shift in (0., 0.25):
            estimates = {k: np.full(len(v), val + shift) for k, v in rowsets.items()}
            mae = float(np.abs(estimates["development"] - req.development_y).mean())
            candidates.append(training.CandidateFit({"shift": shift}, mae, None, estimates))
        chosen = int(np.argmin([c.development_mae for c in candidates]))
        return training.FitResult(req.family, "SAP", candidates, chosen, 0.1, "cpu",
                                  {k: tuple(map(str, v.index)) for k, v in rowsets.items()}), False

    monkeypatch.setattr(training, "cached_fit", fake_fit)
    monkeypatch.setattr(training, "library_versions", lambda: {"mock": "1"})
    for city in fitting.CITIES:
        folder = tmp_path / "inputs" / city
        frame, y = training.synthetic_frame(63, 5, "row")
        frame.insert(0, "row_id", np.arange(63))
        frame["PROPERTY_TYPE"] = np.resize(["Flat", "House", "Bungalow"], 63)
        dev, held = frame.iloc[:54].copy(), frame.iloc[54:].copy()
        dev["later_sap"] = y[:54]
        ids = dev.row_id.to_numpy()
        parts = {}
        for fold in range(3):
            outer = (ids // 3) % 3 == fold
            tune = (ids // 9) % 2 == 0
            parts[str(fold)] = {"fit": ids[~outer & ~tune].tolist(), "tune": ids[~outer & tune].tolist(),
                                "predict": ids[outer].tolist()}
        parts["final"] = {"fit": ids[:36].tolist(), "tune": ids[36:].tolist(), "predict": held.row_id.tolist()}
        write_table(folder / "development.parquet", dev)
        write_table(folder / "confirmation.parquet", held)
        write_json(folder / "partitions.json", {"authority": city, "segments": ["Flat", "House"], "stages": parts})
        write_json(folder / "manifest.json", {"city": city, "files": {
            k: digest(folder / k) for k in ("development.parquet", "confirmation.parquet", "partitions.json")}})
    for task in range(len(fitting.TASKS)):
        fitting.run_task(tmp_path, task)
    fitting.assemble(tmp_path)
    final = pd.read_parquet(tmp_path / "exports" / f"{fitting.CITIES[0]}_forecasts.parquet")
    bungalow = final.row_id % 3 == 2
    assert len(final) == 9
    assert np.array_equal(final.loc[bungalow, "random_forest_global"], final.loc[bungalow, "random_forest_partial"])
    selection = json.loads((tmp_path / "exports" / "model_selection.json").read_text())
    assert len(selection["cells"]) == 16
    assert len(selection["jobs"]) == 32


def test_confirmation_projects_only_frozen_ids_and_reuses_quality_cache(tmp_path, monkeypatch):
    city = fitting.CITIES[0]
    src = tmp_path / "raw.csv"
    records = []
    for cid, date, score in (("old", "2018-01-01", 45), ("good", "2024-01-01", 51),
                             ("bad", "2026-01-01", 109), ("held_outside_study", "2026-10-05", 60)):
        record = dict.fromkeys(QUALITY_FIELDS, 1)
        record.update(certificate_number=cid, lodgement_datetime=date, current_energy_efficiency=score,
                      environment_impact_current=60, total_floor_area=83)
        records.append(record)
    pd.DataFrame(records).to_csv(src, index=False)
    monkeypatch.setitem(evaluation.SOURCE_SHA, city, digest(src))
    private = tmp_path / "private" / city
    write_table(private / "eligible.parquet", pd.DataFrame({
        "role": ["test", "test"], "row_id": [1, 2], "followup_id": ["good", "bad"]}))
    write_json(tmp_path / "exports" / "example.json", {"forecast": 52.})
    frozen = {"local_maps": {city: digest(private / "eligible.parquet")},
              "evaluation_code_sha256": digest(Path(evaluation.__file__)),
              "forecasts": {"example.json": digest(tmp_path / "exports" / "example.json")}}
    write_json(tmp_path / "freeze.json", frozen)
    first = evaluation.read_test_once(src, city, tmp_path, frozen)
    assert first["eligible"].tolist() == [True, False]
    assert first.loc[1, "later_sap"] == 51
    assert np.isnan(first.loc[2, "later_sap"])
    def fail_if_read_again(*args, **kwargs):
        raise AssertionError("Repeated raw future rating access")
    monkeypatch.setattr(evaluation, "select_quality", fail_if_read_again)
    assert first.equals(evaluation.read_test_once(src, city, tmp_path, frozen))
    (tmp_path / "exports" / "example.json").write_text("changed forecast")
    with pytest.raises(ValueError, match="changed before access"):
        evaluation.read_test_once(src, city, tmp_path, frozen)
