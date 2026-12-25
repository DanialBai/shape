import numpy as np
import pandas as pd
import pytest

from property_energy.national_validation import evaluation as registered
from property_energy.national_validation import supplement_engine as engine
from property_energy.national_validation import supplement_part_a as part_a


def _part(seed: int, homes: int = 140, arms=("carry_sap", "catboost_global", "catboost_partial", "catboost_shared")) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    later = np.clip(rng.normal(62, 12, homes).round(), 1, 100)
    part = pd.DataFrame({"later_sap": later, "group": [f"g{number // 2}" for number in rng.permutation(homes)]},
                        index=pd.Index(np.arange(homes) * 3 + 7, name="row_id"))
    for position, name in enumerate(arms):
        noise = rng.normal(0, 6 + 2 * position, homes)
        part[name] = np.round(later + noise) if name == "carry_sap" else later + noise
    return part


def test_engine_repeats_the_registered_evaluation():
    part = _part(1)
    arms = list(part.columns[2:])
    mine = engine.evaluate_authority("E06000001", part, arms, tenths=(50, 100, 200), thresholds=(55, 69), draws=40)
    theirs = registered.evaluate_authority("E06000001", part, part[arms], draws=40)
    assert theirs["arms"] == arms and mine["n"] == theirs["n"]
    assert np.array_equal(mine["found"], theirs["point"]) and np.array_equal(mine["found_draws"], theirs["found"])
    assert np.array_equal(mine["quota_draws"], theirs["nominated"]) and np.array_equal(mine["places"], theirs["nominations"])
    assert np.array_equal(mine["weight"], theirs["weight_draw"]) and np.array_equal(mine["low"], theirs["low"])
    assert np.allclose(mine["abs_error"], theirs["abs_error"]) and np.allclose(mine["error_draws"], theirs["error_draw"])
    assert np.array_equal(engine.multiplicities("E06000001", np.array([0, 0, 1, 2, 2, 2]), 5),
                          engine.multiplicities("E06000001", np.array([0, 0, 1, 2, 2, 2]), 9)[:5])
    assert not np.array_equal(engine.multiplicities("E06000001", np.arange(30), 3), engine.multiplicities("E06000002", np.arange(30), 3))
    with pytest.raises(ValueError, match="sorted"):
        engine.evaluate_authority("E06000001", part.iloc[::-1], arms, draws=2)
    with pytest.raises(ValueError, match="missing"):
        engine.evaluate_authority("E06000001", part.assign(catboost_shared=np.nan), arms, draws=2)


def test_pooled_contrasts_and_masks():
    parts = {f"E0600000{number}": _part(number) for number in (1, 2, 3)}
    rows = pd.concat([part.reset_index().assign(authority=code) for code, part in parts.items()], ignore_index=True)
    rows["flats"] = rows["row_id"] % 2 == 0
    arms = ["carry_sap", "catboost_global", "catboost_shared"]
    results = engine.evaluate(rows, arms, parts, tenths=(100,), thresholds=(55,), draws=60, masks={"flats": "flats"})
    pooled = engine.combine(results, parts)
    line = engine.contrast(pooled, "catboost_shared", "catboost_global", k=0, t=0)
    y = rows["later_sap"]
    assert line["homes"] == len(rows) and line["low_total"] == int((y < 55).sum()) and line["authorities"] == 3
    assert line["mae_first"] == pytest.approx((rows["catboost_shared"] - y).abs().mean())
    assert line["mae_difference"] == pytest.approx(line["mae_first"] - line["mae_second"])
    assert line["found_lo"] <= line["found_difference"] <= line["found_hi"] or line["found_lo"] <= line["found_hi"]
    assert line["coverage_first"] == pytest.approx(100 * line["found_first"] / line["low_total"])
    flats = sum(results[code]["masks"]["flats"]["n"] for code in parts)
    assert flats == rows["flats"].sum()
    error = sum(results[code]["masks"]["flats"]["abs_error"] for code in parts)
    assert error[1] == pytest.approx((rows.loc[rows["flats"], "catboost_global"] - y[rows["flats"]]).abs().sum())
    with pytest.raises(ValueError, match="no test home"):
        engine.evaluate(rows, arms, [*parts, "E06000009"], draws=2)
    assert np.isnan(engine.ratio(np.array([1.0, 2.0]), np.array([0.0, 4.0]))[0])


def test_between_authority_spread():
    rng = np.random.default_rng(5)
    truth = rng.normal(-0.3, 0.2, 400)
    variances = np.full(400, 0.05 ** 2)
    observed = truth + rng.normal(0, 0.05, 400)
    spread = engine.between_authority_sd(observed, variances)
    assert spread["tau"] == pytest.approx(0.2, abs=0.03) and spread["mean"] == pytest.approx(-0.3, abs=0.03)
    assert 3 < spread["share_above_zero_percent"] < 12
    same = engine.between_authority_sd(np.full(10, -0.2), np.full(10, 0.01))
    assert same["tau"] == 0 and same["share_above_zero_percent"] == 0


def test_capacity_curve_matches_the_engine_and_finds_equal_coverage():
    part = _part(4, homes=230)
    names = ["carry_sap", "catboost_global", "catboost_shared"]
    curve = part_a.curve_authority("E06000004", part, names, tenths=(50, 73, 100, 200), draws=30)
    exact = engine.evaluate_authority("E06000004", part, names, tenths=(50, 73, 100, 200), thresholds=(55,), draws=30)
    assert np.array_equal(curve["found"], exact["found"][:, :, 0]) and np.array_equal(curve["found_draws"], exact["found_draws"][:, :, :, 0])
    assert np.array_equal(curve["quota_draws"], exact["quota_draws"]) and np.array_equal(curve["low_draws"], exact["low_draws"][:, 0])
    assert part_a.smallest_capacity(np.array([10.0, 20.0, 30.0]), 20.0) == 1
    assert part_a.smallest_capacity(np.array([10.0, 20.0, 30.0]), 31.0) is None
    tenths = np.asarray(part_a.CURVE_TENTHS)
    draws = 4
    rise = lambda slope: np.round(slope * tenths).astype(np.int64)  # noqa: E731
    curves = {"names": ["better", "worse"], "low": 1000, "found": np.stack([rise(3.0), rise(2.0)]),
              "found_draws": np.stack([np.stack([rise(3.0), rise(2.0)])] * draws), "low_draws": np.full(draws, 1000),
              "places": tenths * 10, "quota_draws": np.stack([tenths * 10] * draws)}
    table = part_a.equal_coverage(curves, "better", ["worse"]).set_index(["list", "reaches_the_coverage_of"])
    assert table.at[("worse", "better"), "capacity_percent"] == 15.0
    assert table.at[("worse", "better"), "places_difference_percent"] == pytest.approx(50.0)
    assert table.at[("better", "worse"), "capacity_percent"] == pytest.approx(6.7)
    assert table.at[("better", "worse"), "capacity_lo"] == table.at[("better", "worse"), "capacity_hi"] == pytest.approx(6.7)


def test_classes():
    values = pd.Series([1000, 1499, 1500, 12000, 99999])
    assert list(part_a.classify(values, part_a.POOL_CLASSES)) == ["1,000-1,499", "1,000-1,499", "1,500-1,999",
                                                                  "12,000 and above", "12,000 and above"]
    with pytest.raises(ValueError, match="below the first class"):
        part_a.classify(pd.Series([999]), part_a.POOL_CLASSES)
    labels, record = part_a.quintile_classes(pd.Series(np.arange(1, 101)))
    assert [line["authorities"] for line in record] == [20, 20, 20, 20, 20] and labels.iloc[0] == "1-20"
    assert sum(line["authorities"] for line in part_a.quintile_classes(pd.Series([3] * 30 + [9] * 5))[1]) == 35


def test_part_a_tables_on_a_small_study():
    rng = np.random.default_rng(11)
    codes = [f"E0600{number:04d}" for number in range(1, 13)]
    parts, catalogue, preparation, classes = [], [], {}, []
    for number, code in enumerate(codes):
        part = _part(20 + number, homes=120, arms=("carry_sap", "catboost_global", "catboost_partial", "catboost_shared",
                                                    "ridge_global", "ridge_partial", "ridge_shared"))
        part = part.reset_index().assign(authority=code, form=rng.choice(["House", "Flat", "Bungalow"], 120, p=[0.6, 0.3, 0.1]))
        parts.append(part)
        catalogue.append({"authority": code, "label": code.lower(), "region": "E12000001" if number % 2 else "W99999999",
                          "local_model": True, "size_class": part_a.SIZE_CLASSES[number % 3],
                          "pool_dwellings": 1000 + 1200 * number, "development_low": 5 + 7 * number})
        preparation[code] = {"pool": {"dwellings": 100}, "pool_by_type": {"House": {"dwellings": 62}, "Flat": {"dwellings": 35},
                                                                             "Bungalow": {"dwellings": 3}}}
        classes.append({"authority": code, "flag": "Urban" if number % 3 else "Rural", "category": "Urban"})
    rows, catalogue = pd.concat(parts, ignore_index=True), pd.DataFrame(catalogue)
    selection = {"jobs": [{"stage": "final", "family": family, "fits": [
        {"segment": "Global", "derived": False, "seconds": 2.0}, {"segment": "House", "derived": False, "seconds": 9.0}]}
        for family in ("catboost", "ridge") for _ in codes] + [{"stage": "0", "family": "catboost", "fits": [
            {"segment": "Global", "derived": False, "seconds": 50.0}]}],
        "shared": {family: {"seconds": 12.0, "fit_rows": 900, "validation_mae": 5.0} for family in ("catboost", "ridge")}}
    sets = {"N1": codes[:10]}
    out = part_a.run(rows, catalogue, preparation, selection, pd.DataFrame(classes), sets, draws=25)
    table = out["a1_authorities"]
    assert len(table) == 12 and table["reported_separately"].sum() == 2
    summary = out["a1_summary"].set_index(["set", "family"])
    line = summary.loc[("307 authorities", "catboost")]
    assert line["authorities"] == 10 and line["shared_mae_lower"] + line["local_mae_lower"] == 10
    assert line["shared_list_covers_more"] + line["lists_equal"] + line["local_list_covers_more"] == 10
    classes_table = out["a1_classes"]
    whole = classes_table.loc[classes_table["classification"].eq("all") & classes_table["family"].eq("catboost")].iloc[0]
    main = rows.loc[rows["authority"].isin(codes[:10])]
    assert whole["homes"] == len(main) and whole["later_low"] == int((main["later_sap"] < 55).sum())
    assert whole["mae_shared"] == pytest.approx((main["catboost_shared"] - main["later_sap"]).abs().mean())
    assert whole["mae_earlier"] == pytest.approx((main["carry_sap"] - main["later_sap"]).abs().mean())
    by_pool = classes_table.loc[classes_table["classification"].eq("development pool") & classes_table["family"].eq("ridge")]
    assert by_pool["authorities"].sum() == 10 and by_pool["homes"].sum() == len(main)
    assert set(classes_table.loc[classes_table["classification"].eq("region"), "class"]) == {"North East", "Wales"}
    shares = out["a2_housing_type_share"]
    assert shares.loc[shares["family"].eq("catboost"), "homes"].sum() == len(main)
    assert set(shares.loc[shares["homes"].gt(0), "share_of_pool_with_the_type"]) == {"below 5%", "30-60%", "60% and above"}
    examples = out["a2_target_examples"]
    for kind in examples["classification"].unique():
        part = examples.loc[examples["classification"].eq(kind) & examples["family"].eq("catboost")]
        assert part["authorities"].sum() == 10 and part["later_low"].sum() == whole["later_low"]
    rarity = out["a2_target_rarity"].set_index(["family", "capacity_percent", "sap_below"])
    assert rarity.loc[("catboost", 10.0, 69), "later_below_threshold"] > rarity.loc[("catboost", 10.0, 55), "later_below_threshold"]
    cost = out["a3_fit_time"].set_index("family")
    assert cost.at["catboost", "local_fits"] == 12 and cost.at["catboost", "local_seconds_total"] == 24.0
    assert cost.at["ridge", "shared_over_local_total"] == pytest.approx(0.5)
    curve = out["a3_capacity_curve"].set_index("capacity_percent")
    assert curve.at[10.0, "listed_low_catboost_shared"] == round(whole["coverage_shared"] * whole["later_low"] / 100)
    assert curve["coverage_carry_sap"].is_monotonic_increasing and len(curve) == 151
    assert len(out["a3_equal_coverage"]) == 8
    mixed = out["a4_mixed_forecasts"].set_index(["set", "family", "weight_on_local"])
    assert mixed.loc[("All 307", "catboost", 0.0), "mae_minus_shared"] == 0
    assert mixed.loc[("All 307", "catboost", 1.0), "mae"] == pytest.approx(whole["mae_local"])
    assert mixed.groupby(level=[0, 1])["lowest_mae_of_the_set"].sum().ge(1).all()
    assert engine.reproduce.__doc__
