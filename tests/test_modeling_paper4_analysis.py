from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from property_energy.modeling import paper4_analysis as analysis
from property_energy.modeling import paper4_training as training


def test_metrics_known_values():
    y = np.array([10.0, 20.0, 30.0, 40.0])
    prediction = np.array([12.0, 20.0, 24.0, 40.0])
    result = analysis.metrics(y, prediction)
    assert result["MAE"] == pytest.approx(2.0)
    assert result["RMSE"] == pytest.approx(np.sqrt((4 + 36) / 4))
    assert result["serious_error_rate"] == pytest.approx(0.25)
    assert result["R2"] == pytest.approx(1 - 40 / 500)


def _cells(values: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"city": "c", "family": "f", "scheme": "T", "segment": "Flat", "arm": arm, "MAE": mae, "dwellings": 10}
         for arm, mae in values.items()]
    )


def test_decomposition_identity_and_terms():
    cells = _cells({"G": 3.0, "P_0": 3.4, "P_1": 2.9, "N": 3.6, "B": 3.1, "E": 3.35})
    terms = analysis.decomposition(cells).iloc[0]
    assert terms["net"] == pytest.approx(0.4)
    assert terms["tuning"] == pytest.approx(-0.1)
    assert terms["quantity"] == pytest.approx(0.7)
    assert terms["specialisation"] == pytest.approx(-0.2)
    assert terms["identity_error"] < 1e-12
    assert terms["loss_share"] == pytest.approx(0.1)
    assert terms["encoding"] == pytest.approx(0.05)


def test_pooling_curve_chooses_lowest_mae_with_ties_to_larger_weight():
    cells = _cells({"P_0": 3.0, "P_0.1": 2.8, "P_0.25": 2.7, "P_0.5": 2.7, "P_1": 2.9})
    curve = analysis.pooling_curves(cells)
    assert set(curve["w_star"]) == {0.5}
    assert len(curve) == 5


def test_bootstrap_mae_with_unit_counts_equals_full_sample():
    contexts = {"c": pd.DataFrame({"building_group_key": ["g0", "g0", "g1", "g2"]})}
    counts = {"c": np.ones((3, 3))}
    codes = np.array([0, 0, 1, 2])
    errors = np.array([1.0, 3.0, 2.0, 6.0])
    result = analysis.bootstrap_mae(contexts, counts, {"q": {"c": (codes, errors)}})["q"]
    np.testing.assert_allclose(result, np.full(3, errors.mean()))
    counts = {"c": np.array([[2.0, 0.0, 1.0]])}
    result = analysis.bootstrap_mae(contexts, counts, {"q": {"c": (codes, errors)}})["q"]
    assert result[0] == pytest.approx((2 * 4.0 + 6.0) / (2 * 2 + 1))


def test_bootstrap_counts_are_reproducible_and_resample_groups():
    contexts = {"a": pd.DataFrame({"building_group_key": [f"g{i}" for i in range(50)]}),
                "b": pd.DataFrame({"building_group_key": [f"h{i % 20}" for i in range(40)]})}
    first = analysis.bootstrap_counts(contexts, replicates=20)
    second = analysis.bootstrap_counts(contexts, replicates=20)
    for city in contexts:
        np.testing.assert_array_equal(first[city], second[city])
    assert first["a"].shape == (20, 50) and first["b"].shape == (20, 20)
    assert (first["a"].sum(axis=1) == 50).all() and (first["b"].sum(axis=1) == 20).all()


def test_input_divergence_is_label_free_and_separates_informative_segments():
    features, _ = training.synthetic_frame(800, 5, "x")
    groups = pd.Series([f"g{i}" for i in range(800)], index=features.index)
    informative = np.where(features["BUILT_FORM"].eq("BUI0"), "seg", "other")
    random_labels = np.where(np.random.default_rng(1).random(800) < 0.3, "seg", "other")
    high = analysis.input_divergence(features, informative, groups, city_code="E09000033", scheme="T", segment="seg")
    low = analysis.input_divergence(features, random_labels, groups, city_code="E09000033", scheme="T", segment="seg")
    assert high > 0.95
    assert 0.35 < low < 0.65


def _power_law_fits() -> pd.DataFrame:
    records = []
    for rows in (50_000, 16_000):
        records.append({"family": "catboost", "arm": "G", "rows": rows, "seconds": 100.0 * (rows / 50_000) ** 0.5})
        records.append({"family": "catboost", "arm": "P_0.25", "rows": rows, "seconds": 140.0 * (rows / 50_000) ** 0.5})
    for rows in (2_000, 10_000, 40_000):
        records.append({"family": "catboost", "arm": "P_0", "rows": rows, "seconds": 20.0 * (rows / 50_000) ** 0.3})
        records.append({"family": "catboost", "arm": "N", "rows": rows, "seconds": 30.0 * (rows / 50_000) ** 0.3})
    return pd.DataFrame(records)


def test_fit_time_model_recovers_constants_and_exponents():
    model = analysis.fit_time_model(_power_law_fits())["catboost"]
    assert model["exponents"]["full"] == pytest.approx(0.5)
    assert model["exponents"]["segment"] == pytest.approx(0.3)
    assert model["constants"]["G"] == pytest.approx(100.0)
    assert model["constants"]["P_0.25"] == pytest.approx(140.0)
    assert model["constants"]["N"] == pytest.approx(30.0)
    full = {"catboost": model}
    assert analysis.predict_seconds(full, "catboost", "P_0", 5_000) == pytest.approx(20.0 * 0.1**0.3)
    # An arm the pilot did not run takes its class's G or P_0 constant.
    assert analysis.predict_seconds(full, "catboost", "P_0.1", 25_000) == pytest.approx(100.0 * 0.5**0.5)
    assert analysis.predict_seconds(full, "catboost", "E", 50_000) == pytest.approx(20.0)


def test_fit_time_constant_is_the_arithmetic_mean_of_normalised_seconds():
    fits = pd.DataFrame([{"family": "xgboost", "arm": "P_0.1", "rows": 50_000, "seconds": seconds} for seconds in (90.0, 4.0, 5.0)])
    model = analysis.fit_time_model(fits)
    assert model["xgboost"]["constants"]["P_0.1"] == pytest.approx(33.0)
    assert analysis.predict_seconds(model, "xgboost", "P_0.1", 50_000) * 3 == pytest.approx(99.0)


def test_fit_time_model_is_linear_without_size_variation():
    fits = pd.DataFrame([{"family": "ridge", "arm": "G", "rows": 50_000, "seconds": 2.0},
                         {"family": "ridge", "arm": "G", "rows": 50_500, "seconds": 2.2},
                         {"family": "ridge", "arm": "P_0", "rows": 4_000, "seconds": 0.4}])
    model = analysis.fit_time_model(fits)["ridge"]
    assert model["exponents"] == {"full": 1.0, "segment": 1.0}
    assert analysis.fit_time_model(_power_law_fits(), fixed_exponent=1.0)["catboost"]["exponents"] == {"full": 1.0, "segment": 1.0}


SEGMENTS = {"T": {"a": 600, "b": 300}, "A": {"x": 480}, "TA": {"ax": 240}, "F": {"f": 360}}


@pytest.mark.parametrize(("family", "per_stage"), [("ridge", 22), ("catboost", 25), ("lightgbm", 27)])
def test_registered_fits_follow_the_registered_arms(family, per_stage):
    fits = pd.DataFrame(analysis.registered_fits(1_200, SEGMENTS, family))
    assert fits.groupby("stage").size().to_dict() == {"development": per_stage, "final": per_stage}
    assert set(fits.loc[fits["stage"].eq("development"), "repeats"]) == {6}
    assert set(fits.loc[fits["stage"].eq("final"), "repeats"]) == {2}
    development = fits.loc[fits["stage"].eq("development")]
    full_rows = 0.85 * 1_200 * 2 / 3
    assert development.loc[development["arm"].isin(["G", "B", "P_0.1", "P_0.25", "P_0.5", "P_1"]), "rows"].eq(full_rows).all()
    segment_rows = development.loc[development["item"].eq("T:P_0"), "rows"].sort_values().to_numpy()
    np.testing.assert_allclose(segment_rows, [0.85 * 300 * 2 / 3, 0.85 * 600 * 2 / 3])
    assert ("T:E" in set(fits["item"])) == (family in ("ridge", "random_forest", "lightgbm", "xgboost"))
    assert ("TA:P_1" in set(fits["item"])) == (family in ("lightgbm", "xgboost", "catboost"))


def test_exploratory_scopes():
    assert {fit["item"] for fit in analysis.exploratory_fits(1_200, SEGMENTS["T"], "lightgbm")} == {"X2"}
    ridge = analysis.exploratory_fits(1_200, SEGMENTS["T"], "ridge")
    assert sum(fit["item"] == "X1" for fit in ridge) == 3 * (1 + 2 * 2)
    assert sum(fit["item"] == "X2" for fit in ridge) == 2 * 8 * 2
    assert sum(fit["item"] == "X2" for fit in analysis.exploratory_fits(1_200, SEGMENTS["T"], "catboost")) == 2 * 8 * 3
    assert analysis.city_pooling_fits({"a": 87_902, "b": 10_000}, "lightgbm") == []
    pooled = analysis.city_pooling_fits({"a": 87_902, "b": 10_000}, "ridge")
    assert len(pooled) == 1 + 2 * 3
    assert pooled[0]["rows"] == pytest.approx(0.85 * 2 / 3 * 30_000)


def test_scale_down_follows_the_registered_order():
    items = {"G": 10.0, "X3": 1.0, "X2": 5.0, "X1": 2.0, "A:P_0.25": 2.0, "TA:P_1": 1.0, "TA:N": 0.5}
    assert analysis.scale_down(items) == (["X3"], pytest.approx(20.5))
    items["G"] = 30.0
    dropped, remaining = analysis.scale_down(items)
    assert dropped == ["X3", "X2", "X1", "A P_0.25", "TA P_1 and N"]
    assert remaining == pytest.approx(30.0)
    assert analysis.scale_down({"G": 5.0}) == ([], 5.0)


LOG = [
    "2026-11-14T20:00:00Z [pilot] E09000033_Westminster fold 0 catboost */* G: 100.0 s on 49520 rows",
    "2026-11-14T20:10:00Z [pilot] E09000033_Westminster fold 0 catboost A/2003 or later P_1: 300.0 s on 49520 rows",
    "2026-11-14T20:20:00Z [pilot] E09000033_Westminster fold 0 catboost A/1900–1929 N: 50.5 s on 12101 rows",
    "2026-11-14T20:30:00Z [pilot] stopped deliberately after 3 new fits",
    "2026-11-14T20:40:00Z [pilot] E09000033_Westminster fold 0 catboost */* G: 90.0 s on 49520 rows",
]


def test_fit_log_times_parse_segments_with_spaces_and_keep_the_last_line():
    times = analysis.fit_log_times(LOG)
    assert len(times) == 3
    row = times.loc[times["segment"].eq("2003 or later")].iloc[0]
    assert (row["scheme"], row["arm"], row["fold"]) == ("A", "P_1", "0")
    assert row["start"] == pd.Timestamp("2026-11-14T20:05:00Z")
    g = times.loc[times["arm"].eq("G")].iloc[0]
    assert g["end"] == pd.Timestamp("2026-11-14T20:40:00Z")


def test_measured_fits_respect_the_timing_basis():
    index = pd.DataFrame([
        {"city": "E09000033_Westminster", "fold": "0", "family": "catboost", "scheme": "*", "segment": "*", "arm": "G",
         "fitting_rows": "49520", "seconds": "90.0", "derived_from": ""},
        {"city": "E09000033_Westminster", "fold": "0", "family": "catboost", "scheme": "A", "segment": "2003 or later",
         "arm": "P_1", "fitting_rows": "49520", "seconds": "300.0", "derived_from": ""},
        {"city": "E09000033_Westminster", "fold": "0", "family": "ridge", "scheme": "T", "segment": "Flat", "arm": "P_1",
         "fitting_rows": "49520", "seconds": "0.0", "derived_from": "abc"},
    ])
    assert len(analysis.measured_fits(index)) == 2
    kept = analysis.measured_fits(index, log_times=analysis.fit_log_times(LOG), started_from="2026-11-14T20:06:00Z")
    assert kept[["arm", "seconds"]].values.tolist() == [["G", 90.0]]
    with pytest.raises(ValueError):
        analysis.measured_fits(index, started_from="2026-11-14T20:06:00Z")


def test_gpu_ratios_use_identical_repeats_only():
    assert analysis.gpu_ratios(None) is None
    record = {"families": {"xgboost": {"identical": True, "gpu_to_cpu_seconds": 0.4},
                           "catboost": {"identical": False, "gpu_to_cpu_seconds": 0.3}}}
    assert analysis.gpu_ratios(record) == {"xgboost": 0.4}


def test_input_divergence_blinds_the_scheme_field():
    features, _ = training.synthetic_frame(800, 6, "y")
    groups = pd.Series([f"g{i}" for i in range(800)], index=features.index)
    labels = np.where(features["PROPERTY_TYPE"].eq("PRO0"), "seg", "other")
    blinded = analysis.input_divergence(features, labels, groups, city_code="E09000033", scheme="T", segment="seg")
    assert blinded < 0.7


def test_segment_sizes_count_dwellings_groups_and_shared_groups(monkeypatch):
    monkeypatch.setattr(analysis, "_modelled", lambda root, city, scheme: ("Flat", "House") if scheme == "T" else ("old",))
    context = pd.DataFrame(
        {
            "building_group_key": ["g1", "g1", "g2", "g3", "g3", "g4"],
            "T": ["Flat", "Maisonette", "Flat", "House", "House", "Flat"],
            "A": ["old", "old", "old", "new", "new", "old"],
        },
        index=pd.Index([f"r{i}" for i in range(6)], name="split_row_id"),
    )
    sizes = analysis.segment_sizes("root", {"c": context}).set_index(["scheme", "segment"])
    flat, maisonette = sizes.loc[("T", "Flat")], sizes.loc[("T", "Maisonette")]
    assert (flat["dwellings"], flat["building_groups"], flat["shared_groups"], bool(flat["modelled"])) == (3, 3, 1, True)
    assert (maisonette["dwellings"], maisonette["shared_groups"], bool(maisonette["modelled"])) == (1, 1, False)
    assert sizes.loc[("T", "House"), "shared_groups"] == 0
    assert sizes.loc[("A", "old"), "share"] == pytest.approx(4 / 6)


def test_device_conditions_need_all_three():
    device_arm = {"families": {"xgboost": {"identical": True}, "catboost": {"identical": False}}}
    met = analysis.device_conditions({"passed": True}, device_arm, {"gpu_condition_met": True})
    assert met["all_hold"] == {"xgboost": True, "catboost": False}
    short = analysis.device_conditions({"passed": True}, device_arm, {"gpu_condition_met": False})
    assert short["all_hold"] == {"xgboost": False, "catboost": False}
    unchecked = analysis.device_conditions({"passed": True}, None, {"gpu_condition_met": True})
    assert unchecked["gpu_repeats_identical"] == {"xgboost": False, "catboost": False}


def test_point_estimates_use_the_pooled_full_sample():
    per_city = {"a": (np.array([0, 1]), np.array([1.0, 3.0])), "b": (np.array([0]), np.array([5.0]))}
    assert analysis._pooled_mae(per_city) == pytest.approx(3.0)
    terms = analysis._difference_terms({"G": 3.0, "P_0": 3.4, "P_1": 2.9, "N": 3.6, "E": 3.35})
    assert terms["P_0 - G"] == pytest.approx(0.4)
    assert terms["tuning"] + terms["quantity"] + terms["specialisation"] == pytest.approx(terms["P_0 - G"])
    assert terms["encoding"] == pytest.approx(0.05)
    assert set(analysis._difference_terms({"G": 1.0, "P_0": 2.0})) == {"P_0 - G"}


def test_fold_time_ratios_compare_fold_zero_with_later_folds():
    rows = []
    for family, slowdown in (("catboost", 3.0), ("ridge", 1.0)):
        for fold in ("0", "1", "2"):
            factor = slowdown if fold == "0" else (1.0 if fold == "1" else 2.0)
            for scheme, segment, arm, seconds in (("*", "*", "G", 10.0), ("T", "Flat", "P_0", 4.0)):
                rows.append({"city": "E09000033_Westminster", "fold": fold, "family": family, "scheme": scheme,
                             "segment": segment, "arm": arm, "seconds": str(seconds * factor), "fitting_rows": "100",
                             "derived_from": ""})
    rows.append({**rows[0], "city": "E08000029_Solihull", "seconds": "999"})
    ratios = analysis.fold_time_ratios(pd.DataFrame(rows)).set_index("family")
    assert ratios.loc["catboost", "entries"] == 2
    assert ratios.loc["catboost", "median"] == pytest.approx(2.0)
    assert ratios.loc["ridge", "maximum"] == pytest.approx(1 / 1.5)


def test_run_summary_counts_fits_and_hashes_inputs(tmp_path):
    from property_energy.modeling import paper4_runner as runner

    root = tmp_path
    for folder in ("preflight", "pilot", "logs"):
        (root / folder).mkdir()
    (root / "preflight" / "preflight_record.json").write_text("{}", encoding="utf-8")
    index = pd.DataFrame({
        "city": ["E08000029_Solihull"] * 3, "fold": ["0"] * 3, "family": ["ridge"] * 3, "scheme": ["*", "T", "T"],
        "segment": ["*", "Flat", "Flat"], "arm": ["G", "P_0", "P_1"], "key": ["k1", "k2", "k3"],
        "seconds": ["2.0", "1.0", "0.0"], "device": ["cpu"] * 3, "derived_from": ["", "", "k1"],
    })
    index.to_csv(root / "pilot" / "arm_index.csv", index=False)
    (root / "logs" / "pilot.log").write_text(
        "2026-11-14T10:00:02Z [pilot] E08000029_Solihull fold 0 ridge */* G: 2.0 s on 100 rows\n"
        "2026-11-14T10:00:05Z [pilot] E08000029_Solihull fold 0 ridge T/Flat P_0: 1.0 s on 50 rows\n",
        encoding="utf-8",
    )
    runner.append_ledger_event(root, {"stage": "pilot", "city_slug": "E08000029_Solihull", "split": "train",
                                      "targets": ["SAP"], "rows": 10})
    summary = analysis.run_summary(root, index)
    assert (summary["fits"], summary["derived_entries"], summary["entries"]) == (2, 1, 3)
    assert summary["fit_hours"] == pytest.approx(3 / 3600)
    assert (summary["first_fit_start_utc"], summary["last_fit_end_utc"]) == ("2026-11-14T10:00:00Z", "2026-11-14T10:00:05Z")
    assert summary["ledger_head_sha256"] == runner.read_ledger(root)["events"][-1]["event_sha256"]
    assert set(analysis.CODE_FILES) <= set(summary["hashes"])
