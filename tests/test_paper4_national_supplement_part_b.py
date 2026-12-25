import numpy as np
import pandas as pd
import pytest

from property_energy.national_validation import supplement_part_b as part_b

LOCAL = [f"E0600{number:04d}" for number in range(1, 8)]
SMALL = "E06009999"
POOLS = pd.DataFrame({"size": [500, 500, 1000, 1000, 2000], "replicate": [1, 2, 1, 2, 1]})
FULL = 20000


def _study(seed: int = 3):
    rng = np.random.default_rng(seed)
    parts = []
    for number, code in enumerate([*LOCAL, SMALL]):
        homes = 90 + 10 * number
        later = np.clip(rng.normal(60, 12, homes).round(), 1, 100)
        part = pd.DataFrame({"authority": code, "row_id": np.arange(homes) * 2 + 5, "later_sap": later,
                             "group": [f"g{value // 2}" for value in rng.permutation(homes)],
                             "carry_sap": np.round(later + rng.normal(0, 9, homes))})
        for family, noise in (("catboost", 5.0), ("ridge", 6.0)):
            part[f"{family}_global"] = np.nan if code == SMALL else later + rng.normal(0, noise + 0.5, homes)
            part[f"{family}_shared"] = later + rng.normal(0, noise, homes)
        parts.append(part)
    rows = pd.concat(parts, ignore_index=True)
    extra = pd.DataFrame({"authority": LOCAL[0], "row_id": [9001, 9003]})  # test candidates that failed the quality checks
    forecasts = pd.concat([rows[["authority", "row_id"]], extra], ignore_index=True).sample(frac=1, random_state=1).reset_index(drop=True)
    truth = forecasts.merge(rows[["authority", "row_id", "later_sap"]], how="left")["later_sap"].fillna(60).to_numpy()
    for family, noise in (("catboost", 5.2), ("ridge", 6.2)):
        forecasts[f"{family}_pooled_without"] = truth + rng.normal(0, noise, len(forecasts))
        forecasts[f"{family}_regional"] = truth + rng.normal(0, noise + 0.3, len(forecasts))
        for size, replicate in zip(POOLS["size"], POOLS["replicate"]):
            forecasts[part_b.pool_arm(family, size, replicate)] = truth + rng.normal(0, noise + 4000 / size, len(forecasts))
    matrices = {family: (truth[None, :] + rng.normal(0, 7, (len(LOCAL), len(forecasts)))).astype(np.float32)
                for family in part_b.FAMILIES}
    catalogue = pd.DataFrame({"authority": [*LOCAL, SMALL], "label": [code.lower() for code in [*LOCAL, SMALL]],
                              "region": ["E12000001"] * 4 + ["W99999999"] * 4, "local_model": [True] * 7 + [False],
                              "pool_dwellings": [1100, 1400, 2100, 2600, 3300, 3800, 4100, 600],
                              "pool_rows": [1100, 1400, 2100, 2600, 3300, 3800, 4100, 600],
                              "fit_rows": [900, 1150, 1700, 2100, 2700, 3100, 3400, 500],
                              "development_low": [40, 55, 70, 90, 130, 150, 170, 20]})
    rules = pd.DataFrame({"authority": [*LOCAL, SMALL],
                          "nearest_stock": [LOCAL[1], LOCAL[0], LOCAL[3], LOCAL[2], LOCAL[5], LOCAL[4], LOCAL[5], LOCAL[6]],
                          "largest_in_region": [LOCAL[3], LOCAL[3], LOCAL[3], LOCAL[2], LOCAL[6], LOCAL[6], LOCAL[5], LOCAL[6]],
                          "largest_overall": [LOCAL[6]] * 6 + [LOCAL[5], LOCAL[6]]})
    profile = pd.DataFrame({"authority": [*LOCAL, SMALL], "Flat|a": rng.integers(10, 90, 8), "House|a": rng.integers(10, 90, 8)})
    tables = {"authorities": catalogue, "donors": rules, "pools": POOLS, "stock_profile": profile}
    return rows, forecasts, matrices, tables, {"N1": LOCAL[:5]}


def test_crossing_and_bracket():
    logs = np.log2(np.array([1.0, 2.0, 4.0]))
    point, status = part_b.crossing(logs, np.array([5.0, 4.0, 3.0]), 3.5)
    assert (point, status) == (pytest.approx(1.5), "interpolated")
    assert part_b.crossing(logs, np.array([5.0, 4.0, 3.0]), 6.0) == (0.0, "at most the smallest pool")
    assert part_b.crossing(logs, np.array([5.0, 4.0, 3.0]), 2.0) == (np.inf, "above the national pool")
    assert part_b.crossing(logs, np.array([5.0, 3.0, 4.0]), 3.0)[0] == pytest.approx(1.0)
    assert part_b.bracket(logs, 0.5) == (0, 1, pytest.approx(0.5))
    assert part_b.bracket(logs, 0.0) == (0, 1, pytest.approx(0.0))
    assert part_b.bracket(logs, 2.0) == (1, 2, pytest.approx(1.0))
    assert part_b.bracket(logs, 1.0)[2] in (pytest.approx(1.0), pytest.approx(0.0))
    with pytest.raises(ValueError, match="outside"):
        part_b.bracket(logs, 2.5)


def test_donor_forecasts_follow_the_rules_and_never_use_the_own_model():
    rows, forecasts, matrices, tables, _ = _study()
    joined, places = part_b.attach(rows, forecasts)
    assert len(joined) == len(rows) and list(joined["row_id"]) == list(rows["row_id"])
    assert (forecasts.loc[places, "row_id"].to_numpy() == rows["row_id"].to_numpy()).all()
    with_donors = part_b.donor_arms(joined, places, matrices, LOCAL, tables["donors"])
    rules = tables["donors"].set_index("authority")
    for authority in (LOCAL[2], SMALL):
        mask = (with_donors["authority"] == authority).to_numpy()
        donor = LOCAL.index(rules.at[authority, "largest_in_region"])
        assert np.allclose(with_donors.loc[mask, "ridge_donor_region"], matrices["ridge"][donor, places[mask]])
    broken = tables["donors"].copy()
    broken.loc[0, "nearest_stock"] = LOCAL[0]
    with pytest.raises(ValueError, match="no donor of the target"):
        part_b.donor_arms(joined, places, matrices, LOCAL, broken)
    with pytest.raises(ValueError, match="every eligible test home"):
        part_b.attach(rows, forecasts.iloc[5:])


def test_donor_statistics_equal_a_direct_calculation():
    rows, forecasts, matrices, tables, sets = _study()
    joined, places = part_b.attach(rows, forecasts)
    distance = part_b.total_variation(tables["stock_profile"].set_index("authority"))
    pairs, targets = part_b.donor_statistics(joined, places, matrices["catboost"], LOCAL, tables["authorities"], distance,
                                             tables["donors"], "catboost")
    assert len(pairs) == 7 * 6 + 7 and len(targets) == 8 and not (pairs["authority"] == pairs["donor"]).any()
    target, donor = LOCAL[1], LOCAL[4]
    part = joined.loc[joined["authority"] == target].sort_values("row_id")
    forecast = matrices["catboost"][LOCAL.index(donor), places[(joined["authority"] == target).to_numpy()]].astype(float)
    forecast = pd.Series(forecast, index=joined.index[joined["authority"] == target]).loc[part.index].to_numpy()
    line = pairs.loc[pairs["authority"].eq(target) & pairs["donor"].eq(donor)].iloc[0]
    assert line["mae"] == pytest.approx(np.abs(forecast - part["later_sap"]).mean())
    order = np.lexsort((part["row_id"].to_numpy(), forecast))[: len(part) * 100 // 1000]
    assert line["listed_low"] == int((part["later_sap"].to_numpy()[order] < 55).sum())
    own = float((part["catboost_global"] - part["later_sap"]).abs().mean())
    assert line["transfer_loss"] == pytest.approx(line["mae"] - own)
    summary = targets.set_index("authority")
    others = pairs.loc[pairs["authority"].eq(target)]
    assert summary.at[target, "mae_donors_mean"] == pytest.approx(others["mae"].mean())
    assert summary.at[target, "mae_best_donor"] == pytest.approx(others["mae"].min())
    assert summary.at[target, "donors_with_lower_mae_than_local"] == int((others["mae"] < own).sum())
    assert np.isnan(summary.at[SMALL, "mae_local"]) and summary.at[SMALL, "donors"] == 7
    relation = part_b.transfer_relation(pairs, targets, sets["N1"])
    assert relation.iloc[0]["pairs"] == 5 * 6 and -1 <= relation.iloc[0]["spearman_stock_distance"] <= 1


def test_statements_follow_their_criteria():
    base = {"set": "main", "family": "catboost", "capacity_percent": 10.0, "sap_below": 55, "authorities": 307, "places": 1000,
            "found_first": 500, "found_second": 480, "found_difference": 20, "coverage_first": 50.0, "coverage_second": 48.0,
            "mae_first": 5.0, "mae_second": 5.1, "mae_difference": -0.1, "mae_lo": -0.2, "mae_hi": -0.05, "first": "a", "second": "b"}
    lines = [{**base, "contrast": "S1", "found_lo": 3.0, "found_hi": 40.0},
             {**base, "contrast": "S2", "found_lo": -9.0, "found_hi": 10.0},
             {**base, "contrast": "S3", "found_lo": -60.0, "found_hi": -1.0}]
    result = part_b.verdicts(pd.DataFrame(lines), "main")
    assert [result[name]["supported"] for name in ("S1", "S2", "S3")] == [True, True, True] and result["S2"]["margin"] == 10.0
    lines[0]["found_lo"], lines[1]["found_hi"], lines[2]["found_hi"] = 0.0, 10.5, 0.0
    result = part_b.verdicts(pd.DataFrame(lines), "main")
    assert [result[name]["supported"] for name in ("S1", "S2", "S3")] == [False, False, False]


def test_part_b_tables_on_a_small_study():
    rows, forecasts, matrices, tables, sets = _study()
    out = part_b.run(rows, forecasts, matrices, LOCAL, tables, sets, FULL, draws=20)
    contrasts = out["b_contrasts"]
    assert set(contrasts["set"]) == {"307 authorities", "eight reported separately", "three without a local model"}
    small = contrasts.loc[contrasts["set"].eq("three without a local model")]
    assert not small["first"].str.endswith("_global").any() and not small["second"].str.endswith("_global").any()
    assert set(out["_summary"]["statements"]) == {"S1", "S2", "S3"}
    main = rows.loc[rows["authority"].isin(sets["N1"])]
    s1 = contrasts.loc[contrasts["set"].eq("307 authorities") & contrasts["family"].eq("catboost") & contrasts["contrast"].eq("S1")
                       & contrasts["capacity_percent"].eq(10.0) & contrasts["sap_below"].eq(55)].iloc[0]
    assert s1["homes"] == len(main) and s1["mae_second"] == pytest.approx((main["catboost_global"] - main["later_sap"]).abs().mean())
    curve = out["b_pool_curve"]
    assert len(curve) == 2 * 4 and list(curve.loc[curve["family"].eq("ridge"), "pool_homes"]) == [500, 1000, 2000, FULL]
    last = curve.loc[curve["family"].eq("catboost") & curve["pool_homes"].eq(FULL)].iloc[0]
    assert last["mae"] == pytest.approx((main["catboost_shared"] - main["later_sap"]).abs().mean()) and last["replicates"] == 1
    assert curve.loc[curve["pool_homes"].eq(500), "replicates"].eq(2).all()
    assert (curve["mae_lowest_replicate"] <= curve["mae"] + 1e-12).all() and (curve["mae"] <= curve["mae_highest_replicate"] + 1e-12).all()
    authorities = out["b_pool_authorities"]
    assert len(authorities) == 2 * 7
    assert np.allclose(authorities["specialisation"] + authorities["quantity"], authorities["local_minus_shared"])
    assert authorities["exchange_rate"].gt(0).all() and set(authorities["break_even_status"]) <= {
        "interpolated", "at most the smallest pool", "above the national pool"}
    decomposition = out["b_decomposition"]
    assert np.allclose(decomposition["specialisation"] + decomposition["quantity"], decomposition["local_minus_shared"])
    whole = decomposition.loc[decomposition["classification"].eq("all") & decomposition["family"].eq("catboost")].iloc[0]
    assert whole["authorities"] == 5 and whole["specialisation_lo"] <= whole["specialisation_hi"]
    regional = out["b_regional"]
    assert set(regional["region"]) == {"North East", "Wales"} and regional["authorities"].sum() == 2 * 5
    assert {"mae_minus_shared", "mae_minus_local", "mae_minus_equal_size", "listed_low_minus_equal_size_hi"} <= set(regional.columns)
    assert len(out["b_pool_break_even"]) == 4 and out["b_pool_break_even"]["local_fitting_homes_total"].eq(900 + 1150 + 1700 + 2100 + 2700).all()
    shares = out["b_pool_share_of_authorities"]
    assert shares["pool_mae_lower_than_local_percent"].between(0, 100).all() and len(shares) == 2 * 4
    donors = out["b_donor_summary"]
    assert {"own model", "all donors, mean", "best donor in hindsight", "donor rule: nearest"} <= set(donors["donor"])
