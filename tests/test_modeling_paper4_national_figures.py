"""Tests of the Paper 4 national presentation layer on a small synthetic national study."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from property_energy.modeling import paper4_figures as base
from property_energy.modeling import paper4_national_figures as national
from property_energy.national_validation import ledger

FAMILIES = national.FAMILIES
CARRY = national.CARRY
# code: label, region, country, local model, modelled types, size class, pool, final test dwellings, low 55, low 69, read
AUTHORITIES = {
    "E06000001": ("Alpha", "E12000001", "England", True, "House", "1,000-3,999", 1500, 400, 40, 160, False),
    "E06000002": ("Beta", "E12000002", "England", True, "", "1,000-3,999", 3000, 300, 30, 120, False),
    "E07000003": ("Gamma", "E12000003", "England", True, "Flat+House", "4,000-7,999", 5000, 900, 60, 300, False),
    "E08000004": ("Delta", "E12000004", "England", True, "House", "8,000 and above", 9000, 1500, 90, 500, False),
    "W06000005": ("Epsilon", "W99999999", "Wales", False, "", "below 1,000", 500, 150, 20, 70, False),
    "E09000033": ("Zeta", "E12000007", "England", True, "Flat", "8,000 and above", 12000, 2000, 80, 700, True),
}
P1, P2, P3, P4, P5, R1 = AUTHORITIES
SETS = {"primary": [P1, P2, P3, P4, P5], "N1": [P1, P2, P3, P4], "N2": [P1, P3, P4], "N3": [P1, P2],
        "local 4,000-7,999": [P3], "local 8,000 and above": [P4], "no_local_model": [P5], "previously_read": [R1],
        "previously_read N1": [R1], "previously_read N2": [R1], "previously_read N3": []}
PAIRS = {"N1": ("global", CARRY), "N2": ("partial", "global"), "N3": ("shared", "global"),
         "separate_vs_global": ("separate", "global"), "shared_vs_register": ("shared", CARRY),
         "weights_vs_register": ("partial", CARRY)}
RATE = {CARRY: 0.20, "global": 0.24, "separate": 0.23, "partial": 0.24, "shared": 0.27}
MAE = {CARRY: 8.6, "global": 5.1, "separate": 5.12, "partial": 5.1, "shared": 4.8}


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _nominated(code: str, capacity: int) -> int:
    return AUTHORITIES[code][7] * capacity // 100


def _found(code: str, strategy: str, family: str, capacity: int, threshold: int) -> int:
    rate = RATE[strategy] + (0.0 if strategy == CARRY else 0.005 * FAMILIES.index(family))
    return int(_nominated(code, capacity) * rate * (2 if threshold == 69 else 1))


def _low(code: str, threshold: int) -> int:
    return AUTHORITIES[code][8 if threshold == 55 else 9]


def _contrasts() -> pd.DataFrame:
    rows = []
    for name, members in SETS.items():
        if not members:
            continue
        for contrast, (arm, reference) in PAIRS.items():
            if name == "no_local_model" and contrast != "shared_vs_register":
                continue
            for family in FAMILIES:
                for capacity in national.CAPACITIES:
                    for threshold in national.THRESHOLDS:
                        found_a = sum(_found(code, arm, family, capacity, threshold) for code in members)
                        found_b = sum(_found(code, reference, family, capacity, threshold) for code in members)
                        nominations = sum(_nominated(code, capacity) for code in members)
                        difference = found_a - found_b
                        rows.append({
                            "set": name, "family": family, "contrast": contrast, "arm": arm, "reference": reference,
                            "capacity_percent": capacity, "sap_below": threshold, "authorities": len(members),
                            "dwellings": sum(AUTHORITIES[code][7] for code in members), "nominations": nominations,
                            "low_total": sum(_low(code, threshold) for code in members), "found_a": found_a,
                            "found_b": found_b, "found_difference": difference, "found_lo": difference - 5.0,
                            "found_hi": difference + 5.0, "difference_per_100_nominations": 100.0 * difference / nominations,
                            "mae_a": MAE[arm], "mae_b": MAE[reference], "mae_difference": MAE[arm] - MAE[reference],
                            "mae_lo": MAE[arm] - MAE[reference] - 0.01, "mae_hi": MAE[arm] - MAE[reference] + 0.01})
    return pd.DataFrame(rows)


def _accuracy() -> pd.DataFrame:
    rows = [{"set": "N1", "model": CARRY, "authorities": 4, "n": 3100, "mae": MAE[CARRY], "rmse": 12.4, "r2": -0.99}]
    for family in FAMILIES:
        for strategy in ("global", "separate", "partial", "shared"):
            rows.append({"set": "N1", "model": f"{family}_{strategy}", "authorities": 4, "n": 3100,
                         "mae": MAE[strategy] + 0.01 * FAMILIES.index(family), "rmse": 7.4, "r2": 0.3})
    return pd.DataFrame(rows)


LEVELS = {"housing_type": ["House", "Flat", "Bungalow", "Maisonette", "Other"],
          "tenure": ["Owner-occupied", "Private rented", "Social rented", "Unknown"],
          "lodgement_period": ["before_2025_06_15", "from_2025_06_15"], "country": ["England", "Wales"],
          "region": [*[f"E1200000{number}" for number in range(1, 10)], "W99999999"]}


def _strata() -> pd.DataFrame:
    rows = []

    def add(name, model, threshold, stratum, level, dwellings, low, found):
        rows.append({"set": name, "model": model, "capacity_percent": 10, "sap_below": threshold, "stratum": stratum,
                     "level": level, "dwellings": dwellings, "low_total": low, "nominated": dwellings // 10, "found": found,
                     "missed": low - found})

    for name in ("primary", "previously_read"):
        members = SETS[name]
        for threshold in national.THRESHOLDS:
            add(name, CARRY, threshold, "all", "All", sum(AUTHORITIES[code][7] for code in members),
                sum(_low(code, threshold) for code in members), 10)
        classes: dict[str, int] = {}
        for code in members:
            classes[AUTHORITIES[code][5]] = classes.get(AUTHORITIES[code][5], 0) + AUTHORITIES[code][7]
        for level, dwellings in classes.items():
            add(name, CARRY, 55, "size_class", level, dwellings, 50, 20)
            if level != "below 1,000":
                add(name, "catboost_global", 55, "size_class", level, dwellings, 50, 24)
            add(name, "catboost_shared", 55, "size_class", level, dwellings, 50, 27)
    for stratum, levels in LEVELS.items():
        for number, level in enumerate(levels):
            dwellings = 58 if level == "Other" else 1000 + 100 * number
            low = 26 if level == "Other" else 100 + 10 * number
            add("primary", CARRY, 55, stratum, level, dwellings, low, 20 + number)
            add("primary", "catboost_global", 55, stratum, level, dwellings - 1, low - 1, 22 + number)
            add("primary", "catboost_shared", 55, stratum, level, dwellings, low, 25 + number)
    return pd.DataFrame(rows)


def _screening() -> pd.DataFrame:
    rows = []
    for code, values in AUTHORITIES.items():
        models = [(CARRY, CARRY, FAMILIES[0])]
        for family in FAMILIES:
            models.append((f"{family}_shared", "shared", family))
            if values[3]:
                models += [(f"{family}_{strategy}", strategy, family) for strategy in ("global", "separate", "partial")]
        for model, strategy, family in models:
            for capacity in national.CAPACITIES:
                for threshold in national.THRESHOLDS:
                    rows.append({"authority": code, "model": model, "capacity_percent": capacity, "sap_below": threshold,
                                 "dwellings": values[7], "low_total": _low(code, threshold),
                                 "nominated": _nominated(code, capacity),
                                 "found": _found(code, strategy, family, capacity, threshold)})
    return pd.DataFrame(rows)


def _differences() -> pd.DataFrame:
    rows = []
    for code, values in AUTHORITIES.items():
        def difference(arm, reference):
            return _found(code, arm, "catboost", 10, 55) - _found(code, reference, "catboost", 10, 55)

        row = {"authority": code, "label": values[0], "previously_read": values[10], "size_class": values[5],
               "dwellings": values[7], "nominations": _nominated(code, 10), "low_total": values[8],
               "reported": values[7] >= 200}
        for name, (arm, reference) in national.CONTRASTS.items():
            have = values[3] and (name != "N2" or bool(values[4]))
            value = float(difference(arm, reference)) if have else ""
            row.update({f"{name}_difference": value, f"{name}_lo": value - 3 if have else "",
                        f"{name}_hi": value + 3 if have else ""})
        rows.append(row)
    return pd.DataFrame(rows)


def _authorities() -> pd.DataFrame:
    return pd.DataFrame([{"authority": code, "label": v[0], "region": v[1], "country": v[2], "local_model": v[3],
                          "modelled_types": v[4], "size_class": v[5], "pool_dwellings": v[6], "pool_buildings": v[6] - 10,
                          "test_dwellings": v[7] + 1, "test_buildings": v[7] - 5, "eligible_map_sha256": "0" * 64}
                         for code, v in AUTHORITIES.items()])


def _selection() -> dict:
    parameters = {"ridge": ({"alpha": 10.0}, None, 5.236, 146.6),
                  "random_forest": ({"min_samples_leaf": 5, "n_estimators": 300}, None, 5.061, 74440.7),
                  "xgboost": ({"max_depth": 6, "min_child_weight": 5}, 1999, 5.031, 101805.8),
                  "catboost": ({"depth": 8, "l2_leaf_reg": 3.0}, 1999, 4.999, 3772.0)}
    shared = {family: {"fit_rows": 20000, "tune_rows": 4000, "predict_rows": 5256, "selected_params": values[0],
                       "best_iteration": values[1], "validation_mae": values[2], "seconds": values[3]}
              for family, values in parameters.items()}
    local = [code for code, values in AUTHORITIES.items() if values[3]]
    jobs = [{"city": code, "family": family, "stage": stage} for code in local for family in FAMILIES
            for stage in ("final", "0", "1", "2")]
    cells, weights = [], (0.0, 0.1, 0.25, 0.5, 1.0)
    for family in FAMILIES:
        number = 0
        for code in local:
            for segment in filter(None, AUTHORITIES[code][4].split("+")):
                cells.append({"city": code, "family": family, "segment": segment, "weight": weights[number % 5]})
                number += 1
    return {"shared": shared, "jobs": jobs, "cells": cells}


def _ranking(selection: dict) -> pd.DataFrame:
    rows = []
    for number, cell in enumerate(selection["cells"]):
        rows.append({"authority": cell["city"], "family": cell["family"], "segment": cell["segment"],
                     "rule_probability": 0.1 + 0.04 * ((number * 7) % 20), "chosen_weight": cell["weight"],
                     "test_dwellings": 300 + number, "separate_minus_global_mae": (-1) ** number * 0.01 * (1 + number % 3)})
    return pd.DataFrame(rows)


def _record() -> str:
    return "\n".join([
        "# Execution record", "",
        "Slurm array 1 fitted 5 authorities in 80 jobs: 20 per family, 20 final fits and 60 fold fits, on 16 cores.",
        "Housing-type weights were chosen in 5 authority-type cells per family (3 House, 2 Flat). CatBoost chose the "
        "weights 0, 0.1, 0.25, 0.5 and 1 in 1, 1, 1, 1 and 1 cells.", "",
        "| Family | Slurm job | Selected setting | Validation MAE | Fit time |", "|---|---|---|---:|---:|",
        "| CatBoost | 1 | depth 8, L2 3.0, round 2,000 | 4.999 | 1 h 03 min |",
        "| XGBoost | 2 | depth 6, minimum child weight 5, round 2,000 | 5.031 | 28 h 17 min |",
        "| Random Forest | 3 | leaf size 5, 300 trees | 5.061 | 20 h 41 min |",
        "| Ridge | 4 | alpha 10 | 5.236 | 2 min |", "",
        "The jobs after the go decision used 6 core-hours: preparation 1, local fits 2, shared fits 1, the timing "
        "diagnostic 1 and the export 0.5. The split and the pair inventories before it used 37.", ""])


def _report(frames: dict) -> str:
    authorities = frames["authorities"].set_index("authority")
    lines = ["# Report", "", f"## {national.SAMPLE_HEADING}", "", "| set | a | b | c | d | e | f | g | h |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for number, name in enumerate(national.SET_ORDER):
        members = SETS[name]
        lines.append("| {} | {} | {:,} | {:,} | {:,} | {:,} | 1 | 1% | 1% |".format(
            name, len(members), int(authorities.loc[members, "pool_dwellings"].sum()),
            int(authorities.loc[members, "test_dwellings"].sum()), sum(AUTHORITIES[code][7] for code in members),
            1000 + number))
    total, check = national.REPORT_TOTAL_HOURS, national.REPORT_CHECK_HOURS
    lines += ["", "## cost", "", f"{total[0]} 6 {total[1]}: 1, 2, 1, 1, 0.5, {check} 0.6", ""]
    return "\n".join(lines)


def make_study(tmp_path: Path) -> dict:
    """A consistent synthetic study folder, execution record and boundary file; returns their paths."""
    root, record = tmp_path / "study", tmp_path / "2026-11-21-paper4-national-execution.md"
    for folder in ("results", "exports", "report", "private"):
        (root / folder).mkdir(parents=True)
    (root / "private" / "test_quality.parquet").write_bytes(b"never opened")
    frames = {"contrasts": _contrasts(), "accuracy": _accuracy(), "strata": _strata(), "screening": _screening(),
              "differences": _differences(), "authorities": _authorities()}
    names = {"contrasts": "contrasts.csv", "accuracy": "accuracy.csv", "strata": "strata.csv",
             "screening": "screening_by_authority.csv", "differences": "authority_differences.csv"}
    for key, name in names.items():
        frames[key].to_csv(root / "results" / name, index=False, lineterminator="\n")
    frames["authorities"].to_csv(root / "exports" / "authorities.csv", index=False, lineterminator="\n")
    selection = _selection()
    (root / "exports" / "model_selection.json").write_text(json.dumps(selection), encoding="utf-8")
    record.write_text(_record(), encoding="utf-8")
    sealed = {"sealed/2023.parquet.gpg": "1" * 64}
    (root / "sealed_manifest.json").write_text(json.dumps(sealed), encoding="utf-8")
    freeze = {"analysis_sets": SETS, "previously_read": [R1], "frozen_at_utc": "2026-11-22T18:26:09.535467+00:00",
              "exports": {name: _sha(root / "exports" / name) for name in ("authorities.csv", "model_selection.json")},
              "protocols": {record.name: _sha(record)}, "sealed": sealed}
    (root / "freeze.json").write_text(json.dumps(freeze), encoding="utf-8")
    access = {"freeze_sha256": _sha(root / "freeze.json"), "accepted": 5250, "rows_requested": 5256,
              "read_completed_utc": "2026-11-22T18:38:35.530486+00:00"}
    (root / "test_access.json").write_text(json.dumps(access), encoding="utf-8")
    contrasts, hypotheses = frames["contrasts"], {}
    for name in national.CONTRASTS:
        row = national.pick(contrasts, name, name)
        hypotheses[name] = {key: (value.item() if hasattr(value, "item") else value) for key, value in row.items()}
        hypotheses[name]["met"] = name != "N2"
        if name == "N2":
            hypotheses[name]["margin_hits"] = 0.01 * hypotheses[name]["nominations"]
    summary = {"files": {name: _sha(root / "results" / name) for name in names.values()},
               "freeze_sha256": access["freeze_sha256"], "hypotheses": hypotheses}
    (root / "results" / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    ranking = _ranking(selection)
    ranking.to_csv(root / "report" / "rule_ranking.csv", index=False, lineterminator="\n")
    (root / "national_report_zh.md").write_text(_report(frames), encoding="utf-8")
    helped = ranking["separate_minus_global_mae"].lt(0)
    manifest = {"summary_sha256": _sha(root / "results" / "summary.json"), "freeze_sha256": access["freeze_sha256"],
                "files": {"rule_ranking.csv": _sha(root / "report" / "rule_ranking.csv"),
                          "national_report_zh.md": _sha(root / "national_report_zh.md")},
                "rule_cells": len(ranking), "rule_cells_helped": int(helped.sum()),
                "rule_auc_descriptive": float(roc_auc_score(helped, ranking["rule_probability"]))}
    (root / "report" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "preparation_summary.json").write_text(json.dumps({"E06000001": {}}), encoding="utf-8")
    path = root / "ledger.json"
    ledger.append(path, "intake", {"bytes": 1000, "certificate_members": 19})
    ledger.append(path, "preparation_and_fits_submitted", {"summary_sha256": _sha(root / "preparation_summary.json"),
                                                           "historical_ratings_read": 30000,
                                                           "development_ratings_read": 24000})
    ledger.append(path, "timing_diagnostic", {"diagnostic_core_seconds": 3600})
    ledger.append(path, "fits_completed_and_exported", {
        "preparation_core_seconds": 3600, "local_fits": {"authorities": 5, "core_seconds": 7200, "fit_jobs": 80},
        "shared_core_seconds": {family: 900 for family in FAMILIES}, "export": {"core_seconds": 1800}})
    ledger.append(path, "freeze", {"test_dwellings": 5256})
    ledger.append(path, "unsealing_completed", {"rows_requested": 5256, "accepted": 5250})
    ledger.append(path, "evaluation", {"verdicts": {"N1": True, "N2": False, "N3": True}})
    ledger.append(path, "report", {})
    return {"root": root, "record": record, "repository": tmp_path}


def make_boundaries(output: Path) -> None:
    features = []
    for number, (code, values) in enumerate(AUTHORITIES.items()):
        x, y = 150_000.0 + 60_000.0 * number, 100_000.0 + 70_000.0 * number
        square = [[x, y], [x + 40_000, y], [x + 40_000, y + 40_000], [x, y + 40_000], [x, y]]
        hole = [[x + 10_000, y + 10_000], [x + 10_000, y + 20_000], [x + 20_000, y + 20_000], [x + 20_000, y + 10_000],
                [x + 10_000, y + 10_000]]
        island = [[x + 45_000, y], [x + 50_000, y], [x + 50_000, y + 5_000], [x + 45_000, y + 5_000], [x + 45_000, y]]
        geometry = ({"type": "MultiPolygon", "coordinates": [[square, hole], [island]]} if number == 0
                    else {"type": "Polygon", "coordinates": [square]})
        features.append({"type": "Feature", "properties": {"LAD25CD": code, "LAD25NM": values[0]}, "geometry": geometry})
    path = output / national.BOUNDARIES
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")
    (output / national.BOUNDARY_PROVENANCE).write_text(json.dumps({
        "use": "drawn only", "files": [{"sha256": _sha(path), "dataset": "synthetic squares"}]}), encoding="utf-8")


def load(study: dict) -> dict:
    return national.load_inputs(study["repository"], national=study["root"], record=study["record"])


@pytest.fixture()
def study(tmp_path: Path) -> dict:
    return make_study(tmp_path)


def test_formatting_helpers():
    assert national.signed_whole(1281) == "${+}1{,}281$" and national.signed_whole(-28) == "$-28$"
    assert national.signed_whole(258.975) == "${+}259$" and national.signed_whole(0) == "$0$"
    assert national.interval(-82, 20) == "$-82$ to ${+}20$"
    assert national.interval(-0.389, 0.012, 3) == "$-0.389$ to ${+}0.012$"
    assert national.duration(3772.0) == "1 h 03 min" and national.duration(101805.8) == "28 h 17 min"
    assert national.duration(146.6) == "2 min"
    assert [national.share_class(value) for value in (0.01, 0.03, 0.049, 0.075, 0.2)] == [0, 1, 1, 3, 4]


def test_load_inputs_checks_every_stored_hash(study: dict):
    data = load(study)
    assert set(f"results/{name}" for name in national.RESULT_FILES) <= set(data["hashes"])
    assert len(data["ledger"]) == 8 and len(data["contrasts"]) > 0
    root = study["root"]
    original = (root / "results" / "contrasts.csv").read_bytes()
    (root / "results" / "contrasts.csv").write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="differs from the evaluation summary"):
        load(study)
    (root / "results" / "contrasts.csv").write_bytes(original)
    text = study["record"].read_text(encoding="utf-8")
    study["record"].write_text(text + "later note\n", encoding="utf-8")
    with pytest.raises(ValueError, match="execution record differs"):
        load(study)
    study["record"].write_text(text, encoding="utf-8")
    ranking = (root / "report" / "rule_ranking.csv").read_bytes()
    (root / "report" / "rule_ranking.csv").write_bytes(ranking.replace(b"House", b"Flat", 1))
    with pytest.raises(ValueError, match="rule_ranking.csv differs from the report manifest"):
        load(study)
    (root / "report" / "rule_ranking.csv").write_bytes(ranking)
    (root / "preparation_summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="preparation summary differs from the ledger"):
        load(study)


def test_check_primary_reproduces_the_registered_rows(study: dict):
    data = load(study)
    rows = national.check_primary(data, None)
    assert [row["hypothesis"] for row in rows] == ["N1", "N2", "N3"]
    n1 = national.pick(data["contrasts"], "N1", "N1")
    assert rows[0]["difference"] == n1["found_a"] - n1["found_b"] and rows[0]["low"] == rows[0]["difference"] - 5
    expected = {row["hypothesis"]: {key: row[key] for key in ("found_a", "found_b", "difference", "low", "high")}
                for row in rows}
    assert national.check_primary(data, expected) == rows
    with pytest.raises(ValueError, match="not the reported one"):
        national.check_primary(data)  # the synthetic rows are not the national ones
    data["summary"]["hypotheses"]["N3"]["found_a"] += 1
    with pytest.raises(ValueError, match="differs between the summary and the contrast table"):
        national.check_primary(data, None)


def test_frames_are_arithmetic_on_the_stored_tables(study: dict):
    data = load(study)
    sets = national.sets_frame(data).set_index("set")
    assert sets.loc["primary", ["authorities", "development_dwellings", "test_candidates", "test_dwellings"]].tolist() \
        == [5, 19000, 3255, 3250]
    assert sets.loc["N3", "test_dwellings"] == 700 and sets.loc["N3", "later_below_55"] == 70
    assert sets.loc["previously_read", "building_groups"] == 1005 and sets.loc["no_local_model", "authorities"] == 1
    assert sets.loc["N2", "share_below_69"] == pytest.approx(960 / 2800)

    arms = national.arms_frame(data)
    assert len(arms) == 4 * 5 and arms.loc[arms["strategy"].eq(CARRY), "found"].nunique() == 1
    catboost = arms.loc[arms["family"].eq("catboost")].set_index("strategy")
    assert catboost.loc["shared", "found"] == sum(_found(code, "shared", "catboost", 10, 55) for code in SETS["N1"])
    assert catboost.loc["shared", "recall"] == pytest.approx(catboost.loc["shared", "found"] / 220)
    assert catboost.loc["global", "mae"] == pytest.approx(5.13)

    contrasts = national.contrast_frame(data)
    assert len(contrasts) == 3 * 4 * 3 * 2
    row = contrasts.loc[contrasts["contrast"].eq("N3") & contrasts["family"].eq("ridge") & contrasts["capacity_percent"].eq(20)
                        & contrasts["sap_below"].eq(69)].iloc[0]
    assert row["authorities"] == 2 and row["nominations"] == 140
    assert row["per_100_low"] == pytest.approx(100 * (row["difference"] - 5) / 140)

    sizes = national.size_frame(data)
    assert sizes["label"].tolist() == ["1,000-3,999", "4,000-7,999", "8,000 and above", "All three classes", "below 1,000",
                                       "1,000 and above"]
    assert sizes.loc[4, "authorities"] == 1 and sizes.loc[4, "comparison"] == "shared_vs_register"

    strata = national.strata_frame(data)
    assert len(strata) == sum(len(levels) for levels in LEVELS.values()) + 4
    small = strata.loc[strata["level"].eq("below 1,000")].iloc[0]
    assert np.isnan(small["found_global"]) and small["found_shared"] == 27
    house = strata.loc[strata["level"].eq("House")].iloc[0]
    assert house["recall_global"] == pytest.approx(22 / 99) and house["recall_earlier"] == pytest.approx(20 / 100)

    distribution = national.authority_distribution(data).set_index("contrast")
    assert distribution["authorities"].tolist() == [4, 3, 2]  # reported primary authorities in each set
    assert distribution.loc["N1", "positive"] == 4 and distribution.loc["N1", "interval_above_zero"] == 2

    previous = national.previous_frame(data)
    assert previous["contrast"].tolist() == ["N1", "N2", "N3", "shared_vs_register"] and previous["authorities"].eq(1).all()

    rule = national.rule_frame(data).set_index("family")
    ranking = data["ranking"]
    assert rule.loc["all", "cells"] == len(ranking) == 20
    part = ranking.loc[ranking["family"].eq("xgboost")]
    assert rule.loc["xgboost", "auc"] == pytest.approx(roc_auc_score(part["separate_minus_global_mae"].lt(0),
                                                                    part["rule_probability"]))
    data["manifest"]["rule_cells_helped"] += 1
    with pytest.raises(ValueError, match="rule ranking differs from the report manifest"):
        national.rule_frame(data)


def test_fits_summary_agrees_with_the_execution_record(study: dict):
    data = load(study)
    summary = national.fits_summary(data)
    assert summary["local"] == {"authorities": 5, "jobs": 80, "jobs_per_family": 20, "final_fits": 20, "fold_fits": 60,
                                "cells_per_family": 5, "cells_by_type": {"Flat": 2, "House": 3},
                                "weights": {family: {0.0: 1, 0.1: 1, 0.25: 1, 0.5: 1, 1.0: 1} for family in FAMILIES}}
    shared = {row["family"]: row for row in summary["shared"]}
    assert shared["catboost"]["selected_round"] == 2000 and shared["ridge"]["selected_round"] is None
    assert shared["xgboost"]["setting"] == "depth 6, minimum child weight 5" and shared["random_forest"]["fit_time"] == "20 h 41 min"
    assert summary["core_hours"] == {"Preparation": 1.0, "Local fits": 2.0, "Shared fits": 1.0, "Timing check": 1.0,
                                     "Export": 0.5, "Check before the read": 0.6}
    assert summary["core_hours_before_decision"] == 37.0
    assert {"local fit counts", "housing-type cells", "CatBoost weights", "core-hours by stage",
            "report total of core-hours", "shared catboost"} <= set(summary["record_statements_checked"])
    for old, new, message in (("in 80 jobs", "in 81 jobs", "local fit counts"), ("| 4.999 |", "| 4.998 |", "shared catboost"),
                              ("shared fits 1,", "shared fits 2,", "core-hours by stage")):
        changed = dict(data, record=data["record"].replace(old, new))
        with pytest.raises(ValueError, match=message):
            national.fits_summary(changed)
    total = national.REPORT_TOTAL_HOURS
    changed = dict(data, report=data["report"].replace(f"{total[0]} 6 {total[1]}", f"{total[0]} 9 {total[1]}"))
    with pytest.raises(ValueError, match="another total of core-hours"):
        national.fits_summary(changed)


def test_tables_state_the_stored_values(study: dict):
    data = load(study)
    tables = national.build_tables(data)
    assert set(tables) == {national.MAIN_TABLE, *national.SI_TABLES} and len(national.SI_TABLES) == 10
    main = tables[national.MAIN_TABLE]
    assert main.startswith("\\begin{tabular}{@{}lccc@{}}") and "\\begin{table}" not in main
    assert "  & N1 & N2 & N3 \\\\" in main and "First strategy & Local model & Type weights & Shared model" in main
    assert "Second strategy & Earlier rating & Local model & Local model" in main
    hypotheses = data["summary"]["hypotheses"]
    assert f"Homes found, first strategy & {hypotheses['N1']['found_a']} & " in main
    assert "interval within $\\pm$3" in main and "Result & met & not met & met" in main
    labels = {"national_sets.tex": "sets", "national_arms.tex": "arms", "national_contrasts.tex": "contrasts",
              "national_size.tex": "size", "national_strata.tex": "strata", "national_authorities.tex": "authorities",
              "national_previous.tex": "previous", "national_rule.tex": "rule", "national_fits.tex": "fits",
              "national_record.tex": "record"}
    for name, label in labels.items():
        assert tables[name].count(f"\\label{{tab:si-national-{label}}}") == 1
        assert "frozen" not in tables[name].lower() and "unseal" not in tables[name].lower()
    assert "Primary set & 5 & 19,000 & 3,255 & 3,250 & 1,000 & 240 & 7.4 & 35.4 \\\\" in tables["national_sets.tex"]
    assert "5,250 of 5,256 over all 6 authorities" in tables["national_sets.tex"]
    body = [line for line in tables["national_contrasts.tex"].splitlines() if " to " in line and line.count("&") == 8]
    assert len(body) == 72 and tables["national_contrasts.tex"].count("\\multicolumn{9}{@{}l}{N") == 3
    assert "\\quad Below 1,000 & 150 & 50 & 20 & 40.0 & -- & -- & 27 & 54.0 \\\\" in tables["national_strata.tex"]
    assert "\\quad Yorkshire and The Humber" in tables["national_strata.tex"]
    assert "N3: Shared model $-$ local model & 2 &" in tables["national_authorities.tex"]
    assert "The 1 authorities" in tables["national_previous.tex"]
    assert "All four families & 20 &" in tables["national_rule.tex"]
    fits = tables["national_fits.tex"]
    assert "CatBoost & depth 8, L2 3.0 & 2,000 & 4.999 & 1 h 03 min \\\\" in fits and "Ridge & alpha 10 & -- & 5.236" in fits
    assert "Core-hours & 1.0 & 2.0 & 1.0 & 1.0 & 0.5 & 0.6 & 6 \\\\" in fits and "before it used 37." in fits
    record = tables["national_record.tex"]
    assert record.count("2026-") >= 8 and "5,256 certificates requested and 5,250 passed" in record
    assert "N1, N3 met" in record and "fixed at 2026-11-22 18:26:09 UTC" in record


def test_boundaries_keep_holes_and_take_the_largest_part(tmp_path: Path):
    make_boundaries(tmp_path)
    areas = national.read_boundaries(tmp_path / national.BOUNDARIES)
    assert set(areas) == set(AUTHORITIES)
    first = areas[P1]
    assert len(first["path"].vertices) == 15 and list(first["path"].codes).count(1) == 3  # square, hole and island
    assert first["centroid"] == pytest.approx((170_000.0, 120_000.0)) and first["bounds"][2] == pytest.approx(200_000.0)
    with pytest.raises(ValueError, match="no value for the drawn authorities"):
        fig, axis = plt.subplots()
        try:
            national.draw_map(axis, areas, {P1: "#000000"})
        finally:
            plt.close(fig)


def test_figures_plot_the_stored_values(study: dict, tmp_path: Path):
    data = load(study)
    make_boundaries(tmp_path / "out")
    areas = national.read_boundaries(tmp_path / "out" / national.BOUNDARIES)
    with mpl.rc_context(base.STYLE):
        fig, cohort = national.figure_cohort(data, areas)
        texts = {text.get_text() for text in fig.findobj(mpl.text.Text)}
        plt.close(fig)
        fig, screening = national.figure_screening(data)
        plt.close(fig)
        fig, shared = national.figure_shared_local(data)
        labels = {text.get_text() for text in fig.findobj(mpl.text.Text)}
        plt.close(fig)
    assert {"Homes in the development pool", "Test homes later rated E–G (%)", "31,000 homes", "5,250 homes",
            "Authorities and test homes", "Test homes (000s)", "Fewer than 200 test homes"} <= texts
    assert not any("wellings" in text for text in texts | labels)
    maps = cohort.loc[cohort["panel"].eq("a,b")].set_index("authority")
    assert len(maps) == 6 and maps.loc[P3, "share_below_55"] == pytest.approx(60 / 900)
    assert maps.loc[P3, "share_class"] == "5–7.5" and maps.loc[P5, "share_class"] == "fewer than 200 test homes"
    classes = cohort.loc[cohort["panel"].eq("d") & cohort["quantity"].eq("test_dwellings")].set_index("size_class")
    assert classes.loc["8,000 and above", ["primary", "read_in_earlier_studies"]].tolist() == [1500.0, 2000.0]
    assert cohort.loc[cohort["panel"].eq("c"), "dwellings"].tolist() == [31000.0, 5250.0]

    assert screening["panel"].value_counts().to_dict() == {"c": 18, "b": 12, "a": 5}
    found = screening.loc[screening["panel"].eq("a")].set_index("strategy")["homes_found"]
    assert found["Shared model"] == sum(_found(code, "shared", "catboost", 10, 55) for code in SETS["N1"])
    stored = national.pick(data["contrasts"], "N2", "N2", "xgboost")
    drawn = screening.loc[screening["panel"].eq("b") & screening["comparison"].eq("N2") & screening["family"].eq("xgboost")]
    assert drawn["per_100_nominations"].iloc[0] == pytest.approx(stored["difference_per_100_nominations"])
    assert drawn["high"].iloc[0] == pytest.approx(100 * stored["found_hi"] / stored["nominations"])

    points = shared.loc[shared["panel"].eq("a") & shared["kind"].eq("authority")].set_index("authority")
    assert set(points.index) == {P1, P2, P3, P4, R1} and bool(points.loc[R1, "previously_read"])
    assert points.loc[P4, "per_100_nominations"] == pytest.approx(
        100 * (_found(P4, "shared", "catboost", 10, 55) - _found(P4, "global", "catboost", 10, 55)) / 150)
    estimates = shared.loc[shared["panel"].eq("a") & shared["kind"].eq("class estimate")]
    assert estimates["size_class"].tolist() == ["1,000-3,999", "4,000-7,999", "8,000 and above"]
    groups = shared.loc[shared["panel"].eq("b")]
    assert len(groups) == 19 and "Other" not in set(groups["level"]) and "Homes in the authority's development pool" in labels
    assert groups.set_index("level").loc["North East", "recall_shared_model"] == pytest.approx(100 * 25 / 100)


def test_build_writes_previews_and_publishes_the_tables(study: dict, tmp_path: Path):
    output, writing = tmp_path / "out", tmp_path / "Writing"
    make_boundaries(output)
    arguments = {"writing": writing, "expected": None, "national": study["root"], "record": study["record"]}
    ledger_before = _sha(study["root"] / "ledger.json")
    with pytest.raises(ValueError, match="not the reported one"):
        national.build(study["repository"], output, national=study["root"], record=study["record"])
    manifest = json.loads(national.build(study["repository"], output, **arguments).read_text(encoding="utf-8"))
    assert manifest["later_ratings_opened"] is False and _sha(study["root"] / "ledger.json") == ledger_before
    assert [row["hypothesis"] for row in manifest["primary_rows_reproduced"]] == ["N1", "N2", "N3"]
    for name in national.FIGURES.values():
        assert {f"{name}.pdf", f"{name}.svg", f"{name}.png", f"sources/{name}.csv"} <= set(manifest["outputs"])
        assert manifest["verification"][name]["vector_artwork"] and manifest["verification"][name]["text_inside"]
    paper = writing / "paper4"
    assert not (writing / "figures").exists()
    assert _sha(paper / "tables" / national.MAIN_TABLE) == manifest["outputs"][f"tables/{national.MAIN_TABLE}"]
    for name in national.SI_TABLES:
        assert _sha(paper / "si_tables" / name) == manifest["outputs"][f"tables/{name}"]
        assert b"\r\n" in (paper / "si_tables" / name).read_bytes()
    for name, source in national.SUPPLEMENTARY_DATA.items():
        assert (paper / "supplementary_data" / name).read_bytes() == (study["root"] / source).read_bytes()
    assert len(manifest["published"]) == 1 + len(national.SI_TABLES) + len(national.SUPPLEMENTARY_DATA)
    national.build(study["repository"], output, **arguments)  # a rebuild replaces its own drafts
    (paper / "si_tables" / "national_rule.tex").write_text("edited by hand", encoding="utf-8")
    with pytest.raises(FileExistsError):
        national.build(study["repository"], output, **arguments)
