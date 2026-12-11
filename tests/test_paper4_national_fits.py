import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from property_energy.external_validation import fitting as two_city
from property_energy.external_validation.prepare import digest, write_json, write_table
from property_energy.modeling import paper4_training as training
from property_energy.national_validation import fitting as national
from property_energy.national_validation.pairs import run_authority
from property_energy.national_validation.prepare import prepare_authority, read_ratings
from property_energy.national_validation.split import META_COLUMNS, RATING_COLUMNS, split_member


AUTHORITY = "E08000035"
SEALED_SCORE = "97"


def _certificate(building: int, unit: int, year: int, score: str, **updates) -> dict:
    row = dict.fromkeys(sorted(set(META_COLUMNS) | set(RATING_COLUMNS)), "example")
    date = f"{year}-05-03"
    row.update(certificate_number=f"b{building}-u{unit}-{year}", address1=f"Flat {unit}",
               address2=f"{building} Sample Road", address3="", address=f"Flat {unit}, {building} Sample Road",
               postcode=f"XX{building} 1XX", uprn=f"{building}{unit}", inspection_date=date, lodgement_datetime=date,
               local_authority=AUTHORITY, report_type="2", property_type="Flat", tenure="rental (private)",
               local_authority_label="Leeds", region="E12000003", country="England",
               current_energy_efficiency=score, environment_impact_current="55", total_floor_area="62",
               number_habitable_rooms="3", number_heated_rooms="3", photo_supply="0", heating_cost_current="500",
               heating_cost_potential="400", hot_water_cost_current="100", hot_water_cost_potential="90",
               lighting_cost_current="60", lighting_cost_potential="50")
    return {**row, **updates}


def _study(tmp_path: Path) -> Path:
    members: dict[int, list[dict]] = {2018: [], 2022: [], 2025: []}
    for building in range(1, 41):
        for unit in (1, 2):
            members[2018].append(_certificate(building, unit, 2018, str(30 + unit)))
            members[2022].append(_certificate(building, unit, 2022, str(50 + unit)))
            members[2025].append(_certificate(building, unit, 2025, SEALED_SCORE))
    members[2018][0]["total_floor_area"] = "5"  # An invalid earlier record removes its development pair.
    archive = tmp_path / "national.zip"
    with ZipFile(archive, "w") as out:
        for year, records in members.items():
            out.writestr(f"certificates-{year}.csv", pd.DataFrame(records).to_csv(index=False))
    root = tmp_path / "study"
    for year in members:
        split_member(archive, f"certificates-{year}.csv", root, lambda payload, target: target.write_bytes(b"sealed"))
    run_authority(root, AUTHORITY, [AUTHORITY])
    return root


def test_preparation_reads_earlier_ratings_only(tmp_path: Path):
    root = _study(tmp_path)
    summary = prepare_authority(root, AUTHORITY, [AUTHORITY])
    assert summary["future_ratings_read"] == 0 and summary["local_model"] is False
    assert summary["modelled_types"] == [] and summary["size_class"] == "below 1,000"
    assert summary["historical_exclusions"] == 1 and summary["test"]["dwellings"] > 0
    dev = pd.read_parquet(root / "inputs" / AUTHORITY / "development.parquet").set_index("row_id")
    held = pd.read_parquet(root / "inputs" / AUTHORITY / "confirmation.parquet").set_index("row_id")
    eligible = pd.read_parquet(root / "private" / AUTHORITY / "eligible.parquet").set_index("row_id")
    parts = json.loads((root / "inputs" / AUTHORITY / "partitions.json").read_text())
    assert "later_sap" not in held and set(dev["later_sap"]) == {51.0, 52.0}
    assert len(dev) == summary["pool"]["dwellings"] and len(dev) + len(held) == len(eligible)
    assert set(eligible.loc[dev.index, "carry_sap"]) == {31.0, 32.0}
    assert set(eligible.loc[held.index, "carry_sap"]) == {51.0, 52.0}
    assert set(eligible["tenure_class"]) == {"Private rented"} and set(eligible["regime"]) == {"before_2025_06_15"}
    final = parts["stages"]["final"]
    assert set(final["predict"]) == set(held.index) and set(final["fit"]) | set(final["tune"]) == set(dev.index)
    assert not set(dev.index) & set(held.index)
    assert not set(eligible.loc[dev.index, "group"]) & set(eligible.loc[held.index, "group"])
    for fold in "012":
        stage = parts["stages"][fold]
        assert set(stage["fit"]) | set(stage["tune"]) | set(stage["predict"]) == set(dev.index)
    for path in (*root.joinpath("inputs").rglob("*.parquet"), *root.joinpath("private").rglob("*.parquet"),
                 *root.joinpath("earlier").rglob("*.parquet")):
        table = pd.read_parquet(path)
        numbers = table.select_dtypes("number").to_numpy(dtype=float)
        assert not (numbers == float(SEALED_SCORE)).any() and SEALED_SCORE not in set(table.astype("string").stack())
    assert prepare_authority(root, AUTHORITY, [AUTHORITY]) == summary
    followups = set(eligible.loc[held.index, "followup_id"])
    with pytest.raises(ValueError, match="missing or duplicated"):
        read_ratings(root / "earlier", [AUTHORITY], followups, start=None)
    with pytest.raises(ValueError, match="sealing date"):
        read_ratings(root / "earlier", [AUTHORITY], followups, start=None, end="2026-10-01")


def test_preparation_stops_when_the_inventory_changed(tmp_path: Path):
    root = _study(tmp_path)
    path = root / "preflight" / "authorities" / f"{AUTHORITY}.json"
    recorded = json.loads(path.read_text())
    recorded["pairs"]["periods"]["development"]["reassessed"] += 1
    path.write_text(json.dumps(recorded))
    with pytest.raises(ValueError, match="could not be reproduced"):
        prepare_authority(root, AUTHORITY, [AUTHORITY])


def _fake_fit(cache, req):
    rowsets = {"development": req.development, **req.predict}
    value = float(np.average(req.fitting_y, weights=req.weights))
    candidates = []
    for shift in (0.0, 0.25):
        estimates = {k: np.full(len(v), value + shift) for k, v in rowsets.items()}
        mae = float(np.abs(estimates["development"] - req.development_y).mean())
        candidates.append(training.CandidateFit({"shift": shift}, mae, None, estimates))
    chosen = int(np.argmin([c.development_mae for c in candidates]))
    return training.FitResult(req.family, "SAP", candidates, chosen, 0.1, "cpu",
                              {k: tuple(map(str, v.index)) for k, v in rowsets.items()}), False


def _inputs(root: Path, authority: str, *, local: bool, segments: list[str]) -> None:
    folder = root / "inputs" / authority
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
    write_json(folder / "partitions.json", {"authority": authority, "local_model": local, "segments": segments,
                                            "stages": parts})
    write_json(folder / "manifest.json", {"city": authority, "files": {
        k: digest(folder / k) for k in ("development.parquet", "confirmation.parquet", "partitions.json")}})
    eligible = pd.DataFrame({"row_id": frame.row_id, "historical_id": [f"h{n}" for n in frame.row_id],
                             "followup_id": [f"f{n}" for n in frame.row_id],
                             "group": [f"g{n // 3}" for n in frame.row_id],
                             "role": ["train"] * 36 + ["validation"] * 18 + ["test"] * 9,
                             "form": frame.PROPERTY_TYPE, "tenure_class": "Unknown", "carry_sap": 50.0,
                             "regime": "before_2025_06_15"})
    write_table(root / "private" / authority / "eligible.parquet", eligible)
    write_json(root / "preparation" / f"{authority}.json", {
        "authority": authority, "local_model": local, "modelled_types": segments, "size_class": "below 1,000",
        "pool": {"dwellings": 54, "buildings": 18}, "test": {"dwellings": 9, "buildings": 3},
        "eligible_map_sha256": digest(root / "private" / authority / "eligible.parquet")})
    write_json(root / "preflight" / "authorities" / f"{authority}.json", {
        "scope": {"label": authority.lower(), "region": "E12000003", "country": "England"}})


def test_national_fits_match_the_two_authority_fits_and_export(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(training, "cached_fit", _fake_fit)
    monkeypatch.setattr(training, "library_versions", lambda: {"mock": "1"})
    reference, root = tmp_path / "reference", tmp_path / "national"
    for city in two_city.CITIES:
        _inputs(reference, city, local=True, segments=["Flat", "House"])
    shutil.copytree(reference / "inputs", root / "inputs")
    for name in ("private", "preparation", "preflight"):
        shutil.copytree(reference / name, root / name)
    for task in range(len(two_city.TASKS)):
        two_city.run_task(reference, task)
    two_city.assemble(reference)

    monkeypatch.setattr(national, "_rule", lambda path: {"mock": True})
    monkeypatch.setattr("property_energy.modeling.paper4_analysis.input_divergence", lambda *a, **k: 0.6)
    monkeypatch.setattr("property_energy.modeling.paper4_develop.rule_scores",
                        lambda rule, data: np.full(len(data), 0.5))
    city = two_city.CITIES[0]
    national.fit_authority(root, city)
    for family in two_city.FAMILIES:
        for stage in two_city.STAGES:
            name = Path("runs") / city / family / stage / "predictions.parquet"
            pd.testing.assert_frame_equal(pd.read_parquet(root / name), pd.read_parquet(reference / name))
    local = pd.read_parquet(root / "assembled" / city / "forecasts.parquet")
    pd.testing.assert_frame_equal(local, pd.read_parquet(reference / "exports" / f"{city}_forecasts.parquet"))
    selection = json.loads((root / "assembled" / city / "selection.json").read_text())
    expected = [c for c in json.loads((reference / "exports" / "model_selection.json").read_text())["cells"]
                if c["city"] == city]
    assert selection["cells"] == expected and len(selection["rule"]) == 8 and len(selection["jobs"]) == 16
    assert {row["rule_probability"] for row in selection["rule"]} == {0.5}

    plain, small = two_city.CITIES[1], "E06000053"
    write_json(root / "inputs" / plain / "replaced.json", {})
    shutil.rmtree(root / "inputs" / plain)
    _inputs(tmp_path / "plain", plain, local=True, segments=[])
    _inputs(tmp_path / "small", small, local=False, segments=[])
    for source, name in ((tmp_path / "plain", plain), (tmp_path / "small", small)):
        for part in ("inputs", "private"):
            shutil.copytree(source / part / name, root / part / name, dirs_exist_ok=True)
        for part in ("preparation", "preflight/authorities"):
            shutil.copy(source / part / f"{name}.json", root / part / f"{name}.json")
    national.fit_authority(root, plain)
    assert not (root / "runs" / plain / "ridge" / "0").exists()
    with pytest.raises(ValueError, match="no local model"):
        national.fit_authority(root, small)
    for family in two_city.FAMILIES:
        receipt = national.run_shared(root, family)
        assert (receipt["fit_rows"], receipt["tune_rows"], receipt["predict_rows"]) == (108, 54, 27)
    manifest = national.export(root)
    forecasts = pd.read_parquet(root / "exports" / "forecasts.parquet").set_index(["authority", "row_id"])
    assert len(forecasts) == 27 and forecasts.filter(like="_shared").notna().all().all()
    assert forecasts.loc[small].filter(regex="_(global|separate|partial)$").isna().all().all()
    assert forecasts.loc[[city, plain]].notna().all().all()
    same = forecasts.loc[plain]
    assert np.array_equal(same["catboost_global"], same["catboost_partial"])
    pd.testing.assert_frame_equal(forecasts.loc[city][list(local.columns[1:])].reset_index(), local,
                                  check_names=False)
    test_map = pd.read_parquet(root / "exports" / "test_map.parquet")
    assert len(test_map) == 27 and set(test_map.columns) >= {"followup_id", "group", "carry_sap", "tenure_class"}
    table = pd.read_csv(root / "exports" / "authorities.csv", keep_default_na=False)
    assert table.set_index("authority").loc[small, "local_model"] == False  # noqa: E712
    assert manifest["forecasts.parquet"] == digest(root / "exports" / "forecasts.parquet")
