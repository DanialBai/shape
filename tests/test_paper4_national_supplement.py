import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from property_energy.external_validation.prepare import digest, write_json, write_once, write_table
from property_energy.modeling import paper4_training as training
from property_energy.national_validation import supplement

CODES = {"E06000001": "R1", "E06000002": "R1", "E06000003": "R1", "E07000001": "R2", "E07000002": "R2",
         "W06000001": "R2"}
SMALL = "W06000001"


def _fake_fit(request):
    rowsets = {"development": request.development, **request.predict}
    value = float(np.mean(request.fitting_y))
    candidates = []
    for shift in (0.0, 0.25):
        estimates = {name: np.full(len(rows), value + shift) for name, rows in rowsets.items()}
        mae = float(np.abs(estimates["development"] - request.development_y).mean())
        candidates.append(training.CandidateFit({"shift": shift}, mae, None, estimates))
    chosen = int(np.argmin([candidate.development_mae for candidate in candidates]))
    return training.FitResult(request.family, "SAP", candidates, chosen, 0.1, "cpu",
                              {name: tuple(map(str, rows.index)) for name, rows in rowsets.items()})


def _authority(national: Path, authority: str, seed: int, rows: int = 63) -> None:
    folder = national / "inputs" / authority
    frame, y = training.synthetic_frame(rows, seed, "row")
    frame.insert(0, "row_id", np.arange(rows) + 1000 * seed)
    held_rows = rows // 7
    dev, held = frame.iloc[:-held_rows].copy(), frame.iloc[-held_rows:].copy()
    dev["later_sap"] = y[:-held_rows] + seed
    ids = dev.row_id.to_numpy()
    cut = 2 * len(ids) // 3
    write_table(folder / "development.parquet", dev)
    write_table(folder / "confirmation.parquet", held)
    write_json(folder / "partitions.json", {"authority": authority, "local_model": authority != SMALL, "segments": [],
                                            "stages": {"final": {"fit": ids[:cut].tolist(), "tune": ids[cut:].tolist(),
                                                                 "predict": held.row_id.tolist()}}})
    write_json(folder / "manifest.json", {"city": authority, "files": {
        name: digest(folder / name) for name in ("development.parquet", "confirmation.parquet", "partitions.json")}})
    eligible = pd.DataFrame({"row_id": frame.row_id, "group": [f"g{number // 3}" for number in range(rows)]})
    write_table(national / "private" / authority / "eligible.parquet", eligible)


def _namespace(national: Path) -> Path:
    lines = []
    for seed, (authority, region) in enumerate(CODES.items(), start=1):
        _authority(national, authority, seed)
        lines.append({"authority": authority, "label": authority.lower(), "region": region, "country": "England",
                      "local_model": authority != SMALL, "size_class": "below 1,000", "pool_dwellings": 54})
    write_once(national / "exports" / "authorities.csv", pd.DataFrame(lines).to_csv(index=False).encode())
    return national


def _registered_local(national: Path, authority: str, fit_function) -> None:
    """Write the local forecasts as the registered fit made them: the authority's own frames only."""
    dev = pd.read_parquet(national / "inputs" / authority / "development.parquet").set_index("row_id")
    held = pd.read_parquet(national / "inputs" / authority / "confirmation.parquet").set_index("row_id")
    final = json.loads((national / "inputs" / authority / "partitions.json").read_text())["stages"]["final"]
    fields = supplement.FIELDS
    table = pd.DataFrame({"row_id": held.index})
    for family in supplement.FAMILIES:
        request = training.FitRequest(family, "SAP", dev.loc[final["fit"], fields], dev.loc[final["fit"], "later_sap"].to_numpy(),
                                      dev.loc[final["tune"], fields], dev.loc[final["tune"], "later_sap"].to_numpy(),
                                      {"predict": held.loc[final["predict"], fields]})
        table[f"{family}_global"] = fit_function(request).operational("predict")
    write_table(national / "assembled" / authority / "forecasts.parquet", table)


def test_folds_are_balanced_and_depend_on_the_codes_only():
    codes = [f"E{number:08d}" for number in range(318)]
    folds = supplement.fold_table(codes)
    sizes = pd.Series(folds).value_counts()
    assert set(sizes.index) == set(range(10)) and set(sizes) == {31, 32}
    assert supplement.fold_table(reversed(codes)) == folds
    assert supplement.fold_table(codes[:100]) != {code: folds[code] for code in codes[:100]}


def test_pools_are_nested_prefixes_of_whole_building_groups():
    rng = np.random.default_rng(3)
    groups = pd.DataFrame({"authority": np.repeat(["A", "B", "C"], 40), "group": [f"g{n}" for n in range(120)],
                           "homes": rng.integers(1, 6, size=120)})
    order = supplement.pool_order(groups, 1)
    assert sorted(order["group"]) == sorted(groups["group"]) and list(order["key"]) == sorted(order["key"])
    small, large = supplement.prefix(order, 50), supplement.prefix(order, 120)
    assert small["homes"].sum() >= 50 > small["homes"].iloc[:-1].sum()
    assert list(large["group"])[: len(small)] == list(small["group"])
    assert list(supplement.pool_order(groups, 2)["group"]) != list(order["group"])
    assert len(supplement.prefix(order, order["homes"].sum())) == len(order)
    for target in (0, order["homes"].sum() + 1):
        with pytest.raises(ValueError, match="outside"):
            supplement.prefix(order, target)
    frame = groups.loc[groups.index.repeat(groups["homes"]), ["authority", "group"]].reset_index(drop=True)
    inside = supplement.members(frame, small)
    assert inside.sum() == small["homes"].sum()
    assert set(frame.loc[inside, "group"]) == set(small["group"])
    assert [supplement.replicates(size) for size in supplement.SIZES] == [5] * 6 + [3] * 3 + [1] * 2
    assert len(supplement.POOLS) == 41


def test_stock_distance_and_donor_rules():
    profile = pd.DataFrame({"flat": [90, 80, 10, 10, 0, 50], "house": [10, 20, 90, 90, 100, 50]}, index=list("ABCDEF"))
    distance = supplement.stock_distance(profile)
    assert np.allclose(distance.to_numpy(), distance.to_numpy().T) and np.allclose(np.diag(distance), 0)
    assert distance.at["A", "B"] == pytest.approx(0.1) and distance.at["A", "E"] == pytest.approx(0.9)
    catalogue = pd.DataFrame({"authority": list("ABCDEF"), "region": ["N", "N", "N", "S", "S", "S"],
                              "local_model": [True, True, True, True, False, True],
                              "pool_rows": [500, 900, 900, 300, 50, 700]})
    donors = supplement.donor_table(catalogue, distance).set_index("authority")
    # Ties go to the smaller code; an authority is never its own donor; E has no local model and is no donor.
    assert donors["nearest_stock"].to_dict() == {"A": "B", "B": "A", "C": "D", "D": "C", "E": "C", "F": "B"}
    assert donors["largest_in_region"].to_dict() == {"A": "B", "B": "C", "C": "B", "D": "F", "E": "F", "F": "D"}
    assert donors["largest_overall"].to_dict() == {"A": "B", "B": "C", "C": "B", "D": "B", "E": "B", "F": "B"}
    assert donors.at["E", "stock_distance"] == pytest.approx(0.1) and donors.at["C", "stock_distance"] == pytest.approx(0)


def test_donor_rules_need_another_donor_in_the_region():
    profile = pd.DataFrame({"flat": [1, 1], "house": [1, 1]}, index=list("AB"))
    catalogue = pd.DataFrame({"authority": list("AB"), "region": ["N", "S"], "local_model": [True, True],
                              "pool_rows": [5, 9]})
    with pytest.raises(ValueError):
        supplement.donor_table(catalogue, supplement.stock_distance(profile))


def test_tables_fits_and_export_on_a_small_namespace(tmp_path: Path, monkeypatch):
    national, root = _namespace(tmp_path / "national"), tmp_path / "supplement"
    monkeypatch.setattr(supplement, "FOLDS", 2)
    monkeypatch.setattr(supplement, "SIZES", (30, 60))
    monkeypatch.setattr(supplement, "POOLS", ((30, 1), (30, 2), (60, 1)))
    monkeypatch.setattr(supplement, "DONOR_BATCH", 2)
    monkeypatch.setattr(training, "fit_family", _fake_fit)
    monkeypatch.setattr(training, "library_versions", lambda: {"mock": "1"})
    for authority in CODES:
        if authority != SMALL:
            _registered_local(national, authority, _fake_fit)
    before = {path: digest(path) for path in national.rglob("*") if path.is_file()}

    manifest = supplement.build_tables(national, root)
    assert (manifest["authorities"], manifest["donors"], manifest["pools"]) == (6, 5, 3)
    assert supplement.build_tables(national, root) == manifest
    frames = supplement.checked_frames(national, root)
    assert [len(frames[name]) for name in supplement.FRAMES] == [216, 108, 54]
    table = supplement.read_table(root, "authorities.csv").set_index("authority")
    assert table["pool_rows"].eq(54).all() and table["local_model"].sum() == 5 and set(table["fold"]) == {0, 1}
    development = pd.concat([frames["fit"], frames["tune"]])
    assert table["development_low"].to_dict() == development.loc[development["later_sap"] < 55].groupby("authority").size() \
        .reindex(table.index, fill_value=0).to_dict()
    donors = supplement.read_table(root, "donors.csv").set_index("authority")
    assert not donors.index.to_series().eq(donors["nearest_stock"]).any() and SMALL not in set(donors.iloc[:, [0, 2, 3]].to_numpy().ravel())
    tasks = json.loads((root / "tables" / "donor_tasks.json").read_text())["tasks"]
    assert sorted(code for batch in tasks for code in batch) == sorted(code for code in CODES if code != SMALL)
    pools = supplement.read_table(root, "pools.csv")
    assert pools["fit_rows"].ge(pools["size"]).all() and pools["fit_rows"].lt(pools["size"] + 3).all()
    assert pools["tune_rows"].ge(pools["size"] / 2).all()

    for family in supplement.FAMILIES:
        for fold in range(2):
            receipt = supplement.run_pooled_without(root, family, fold, frames)
            inside = set(table.index[table["fold"].eq(fold)])
            forecast = pd.read_parquet(root / "runs" / "pooled_without" / family / f"fold_{fold}" / "predictions.parquet")
            assert set(forecast["authority"]) == inside and receipt["authorities_fitted"] == 6 - len(inside)
            outside = frames["fit"].loc[~frames["fit"]["authority"].isin(inside), "later_sap"]
            assert forecast["forecast"].round(6).isin([round(outside.mean(), 6), round(outside.mean() + 0.25, 6)]).all()
            assert supplement.run_pooled_without(root, family, fold, frames) == receipt
        for size, replicate in supplement.POOLS:
            receipt = supplement.run_pool(root, family, size, replicate, frames)
            assert receipt["predict_rows"] == 54 and size <= receipt["fit_rows"] < size + 3
        for region in ("R1", "R2"):
            receipt = supplement.run_regional(root, family, region, frames)
            assert receipt["authorities_fitted"] == list(CODES.values()).count(region)
        with pytest.raises(ValueError, match="Unknown region"):
            supplement.run_regional(root, family, "R9", frames)
        with pytest.raises(ValueError, match="Unregistered pool"):
            supplement.run_pool(root, family, 500, 1, frames)
    for task in range(len(tasks)):
        for receipt in supplement.run_donor_batch(national, root, task, frames):
            assert receipt["own_max_abs_difference"] <= 1e-9 and receipt["predict_rows"] == 54
    with pytest.raises(ValueError, match="no local model"):
        supplement.run_donor(national, root, "ridge", SMALL, frames["predict"])

    exported = supplement.export(national, root)
    forecasts = pd.read_parquet(root / "exports" / "forecasts.parquet")
    assert len(forecasts) == 54 and forecasts.notna().all().all()
    assert list(forecasts.columns) == ["authority", "row_id", *(
        f"{family}_{arm}" for family in supplement.FAMILIES
        for arm in ("pooled_without", "regional", "pool_30_1", "pool_30_2", "pool_60_1"))]
    index = json.loads((root / "exports" / "donor_index.json").read_text())
    matrix = np.load(root / "exports" / "donor_ridge.npy")
    assert matrix.shape == (5, 54) and matrix.dtype == np.float32 and index["donors"] == sorted(c for c in CODES if c != SMALL)
    stored = pd.read_parquet(national / "assembled" / "E06000002" / "forecasts.parquet")["ridge_global"]
    assert np.allclose(matrix[index["donors"].index("E06000002")], stored.iloc[0], atol=1e-5)
    receipts = json.loads((root / "exports" / "receipts.json").read_text())["fits"]
    assert len(receipts) == exported["fits"] == 2 * (2 + 3 + 2 + 5)
    assert set(exported["files"]) >= {"forecasts.parquet", "donor_catboost.npy", "donor_ridge.npy", "tables/donors.csv"}
    assert {path: digest(path) for path in national.rglob("*") if path.is_file()} == before


def test_a_fold_never_fits_on_its_own_authorities_and_frames_are_checked(tmp_path: Path, monkeypatch):
    national, root = _namespace(tmp_path / "national"), tmp_path / "supplement"
    monkeypatch.setattr(supplement, "FOLDS", 2)
    monkeypatch.setattr(supplement, "SIZES", (30,))
    monkeypatch.setattr(supplement, "POOLS", ((30, 1),))
    seen = {}

    def spy(request):
        seen["fit"], seen["predict"] = set(request.fitting.index), set(request.predict["predict"].index)
        return _fake_fit(request)

    monkeypatch.setattr(training, "fit_family", spy)
    monkeypatch.setattr(training, "library_versions", lambda: {"mock": "1"})
    supplement.build_tables(national, root)
    frames = supplement.checked_frames(national, root)
    supplement.run_pooled_without(root, "ridge", 0, frames)
    fitted = {key.split(":")[0] for key in seen["fit"]}
    forecast = {key.split(":")[0] for key in seen["predict"]}
    assert fitted and forecast and not fitted & forecast and fitted | forecast == set(CODES)
    with pytest.raises(ValueError, match="Row leakage"):
        supplement._fit("ridge", frames["fit"], frames["tune"], frames["fit"].iloc[:3])
    shifted = {name: frame.iloc[1:] for name, frame in frames.items()}
    monkeypatch.setattr(supplement, "national_frames", lambda path: shifted)
    with pytest.raises(ValueError, match="differ from those of the tables"):
        supplement.checked_frames(national, root)


def test_real_ridge_reproduces_the_registered_local_forecasts(tmp_path: Path, monkeypatch):
    national, root = _namespace(tmp_path / "national"), tmp_path / "supplement"
    monkeypatch.setattr(supplement, "FOLDS", 2)
    monkeypatch.setattr(supplement, "SIZES", (30,))
    monkeypatch.setattr(supplement, "POOLS", ((30, 1),))
    supplement.build_tables(national, root)
    frames = supplement.checked_frames(national, root)
    fields = supplement.FIELDS
    for authority in ("E06000001", "E07000001"):
        dev = pd.read_parquet(national / "inputs" / authority / "development.parquet").set_index("row_id")
        held = pd.read_parquet(national / "inputs" / authority / "confirmation.parquet").set_index("row_id")
        final = json.loads((national / "inputs" / authority / "partitions.json").read_text())["stages"]["final"]
        request = training.FitRequest("ridge", "SAP", dev.loc[final["fit"], fields], dev.loc[final["fit"], "later_sap"].to_numpy(),
                                      dev.loc[final["tune"], fields], dev.loc[final["tune"], "later_sap"].to_numpy(),
                                      {"predict": held.loc[final["predict"], fields]})
        forecast = training.fit_family(request).operational("predict")
        write_table(national / "assembled" / authority / "forecasts.parquet",
                    pd.DataFrame({"row_id": held.index, "ridge_global": forecast}))
    receipt = supplement.run_donor(national, root, "ridge", "E06000001", frames["predict"])
    assert receipt["own_max_abs_difference"] <= 1e-9 and receipt["own_rows"] == 9 and receipt["candidate_count"] == 3
    stored = np.frombuffer((root / "runs" / "donor" / "ridge" / "E06000001.f32").read_bytes(), dtype="<f4")
    assert stored.shape == (54,) and np.isfinite(stored).all() and stored.std() > 0
    path = national / "assembled" / "E07000001" / "forecasts.parquet"
    wrong = pd.read_parquet(path).assign(ridge_global=lambda table: table["ridge_global"] + 0.01)
    path.unlink()
    write_table(path, wrong)
    with pytest.raises(ValueError, match="not reproduced"):
        supplement.run_donor(national, root, "ridge", "E07000001", frames["predict"])
    assert not (root / "runs" / "donor" / "ridge" / "E07000001.f32").exists()
    pooled = supplement.run_pooled_without(root, "ridge", 1, frames)
    assert pooled["selected_params"]["alpha"] in (0.1, 1.0, 10.0) and pooled["predict_rows"] > 0
