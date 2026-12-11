from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from property_energy.modeling import paper4_analysis as analysis
from property_energy.modeling import paper4_confirm as confirm
from property_energy.modeling import paper4_confirm_report as report
from property_energy.modeling import paper4_design as design
from property_energy.modeling import paper4_develop as develop

POOL = {"pair": ("cityA", "cityB")}
LABELS = np.array(["Flat"] * 40 + ["House"] * 14 + ["Other"] * 6, dtype=object)


def _synthetic(seed: int = 0):
    """Two cities of 60 dwellings in 20 building groups: Flat (40) and House (14) are modelled, Other (6) is not."""
    rng = np.random.default_rng(seed)
    contexts, tables = {}, {}
    for city in POOL["pair"]:
        index = pd.Index([f"{city}_{number}" for number in range(60)], name="split_row_id")
        context = pd.DataFrame({"building_group_key": [f"g{number // 3}" for number in range(60)], "T": LABELS,
                                "SAP": rng.uniform(20, 90, 60), "EI": rng.uniform(20, 90, 60)}, index=index)
        contexts[city] = context
        for family in ("catboost", "xgboost"):
            for target in design.TARGETS:
                y = context[target].to_numpy()
                p_0 = y + rng.normal(0, 3, 60)
                p_0[LABELS == "Other"] = np.nan
                tables[(city, target, family)] = pd.DataFrame(
                    {"G": y + rng.normal(0, 3, 60), "T|B": y + rng.normal(0, 3, 60), "T|P_0": p_0}, index=index)
    modelled = {(city, "T"): ("Flat", "House") for city in contexts}
    return contexts, tables, modelled


def _errors(contexts, tables, city, target, family, column, rows):
    context = contexts[city]
    y = context.loc[rows, target]
    return analysis._group_codes(context, rows), (tables[(city, target, family)].loc[rows, column] - y).abs().to_numpy()


def test_small_segment_loss_share_pools_only_segments_under_the_threshold():
    contexts, tables, modelled = _synthetic()
    counts = analysis.bootstrap_counts(contexts, replicates=50)
    shares = {("cityA", "T", "Flat"): 0.6, ("cityA", "T", "House"): 0.10,
              ("cityB", "T", "Flat"): 0.6, ("cityB", "T", "House"): 0.15}  # 0.15 is not below the threshold
    frame = report.small_segment_loss_share(tables, contexts, modelled, counts, POOL, shares, schemes=("T",))
    assert set(frame["family"]) == {"catboost", "xgboost"} and set(frame["target"]) == set(design.TARGETS)
    row = frame.loc[frame["target"].eq("SAP") & frame["family"].eq("catboost")].iloc[0]
    assert (row["cities"], row["segments"], row["dwellings"]) == (1, 1, 14)
    rows = contexts["cityA"].index[contexts["cityA"]["T"].eq("House")]
    quantities = {"B": {"cityA": _errors(contexts, tables, "cityA", "SAP", "catboost", "T|B", rows)},
                  "G": {"cityA": _errors(contexts, tables, "cityA", "SAP", "catboost", "G", rows)}}
    expected = quantities["B"]["cityA"][1].mean() - quantities["G"]["cityA"][1].mean()
    assert row["estimate"] == pytest.approx(expected, abs=1e-12)
    replicates = analysis.bootstrap_mae(contexts, counts, quantities)
    low, high = analysis.interval(replicates["B"] - replicates["G"])
    assert (row["low"], row["high"]) == pytest.approx((low, high), abs=1e-12)


def test_family_net_difference_uses_the_same_dwellings_and_resampled_groups():
    contexts, tables, modelled = _synthetic(1)
    counts = analysis.bootstrap_counts(contexts, replicates=50)
    frame = report.family_net_difference(tables, contexts, modelled, counts, POOL, schemes=("T",))
    assert len(frame) == len(design.TARGETS)
    row = frame.loc[frame["target"].eq("EI")].iloc[0]
    nets, replicate_nets = {}, {}
    for family in ("catboost", "xgboost"):
        quantities = {"G": {}, "P_0": {}}
        for city, context in contexts.items():
            rows = context.index[context["T"].isin(["Flat", "House"])]
            quantities["G"][city] = _errors(contexts, tables, city, "EI", family, "G", rows)
            quantities["P_0"][city] = _errors(contexts, tables, city, "EI", family, "T|P_0", rows)
        point = {arm: analysis._pooled_mae(per_city) for arm, per_city in quantities.items()}
        replicates = analysis.bootstrap_mae(contexts, counts, quantities)
        nets[family] = point["P_0"] - point["G"]
        replicate_nets[family] = replicates["P_0"] - replicates["G"]
    assert row["estimate"] == pytest.approx(nets["catboost"] - nets["xgboost"], abs=1e-12)
    assert (row["first_net"], row["second_net"]) == pytest.approx((nets["catboost"], nets["xgboost"]), abs=1e-12)
    low, high = analysis.interval(replicate_nets["catboost"] - replicate_nets["xgboost"])
    assert (row["low"], row["high"]) == pytest.approx((low, high), abs=1e-12)
    assert row["dwellings"] == 108


def test_pooled_accuracy_covers_modelled_and_all_dwellings_with_the_fallback():
    contexts, tables, modelled = _synthetic(2)
    frame = report.pooled_accuracy(tables, contexts, modelled, POOL, schemes=("T",))

    def pick(population, arm):
        return frame.loc[frame["population"].eq(population) & frame["arm"].eq(arm) & frame["target"].eq("SAP")
                         & frame["family"].eq("xgboost")].iloc[0]

    modelled_p0, all_p0 = pick("modelled", "P_0"), pick("all", "P_0")
    assert (modelled_p0["dwellings"], all_p0["dwellings"]) == (108, 120)
    assert all_p0["fallback_share"] == pytest.approx(12 / 120) and modelled_p0["fallback_share"] == 0.0
    y = np.concatenate([contexts[city]["SAP"].to_numpy() for city in POOL["pair"]])
    values = np.concatenate([tables[(city, "SAP", "xgboost")]["T|P_0"].fillna(tables[(city, "SAP", "xgboost")]["G"]).to_numpy()
                             for city in POOL["pair"]])
    expected = analysis.metrics(y, values)
    for name in ("MAE", "RMSE", "R2", "serious_error_rate"):
        assert all_p0[name] == pytest.approx(expected[name], abs=1e-12)
    assert all_p0["building_groups"] == 40  # the same group key in two cities counts twice
    only_one_city = {key: value for key, value in tables.items() if key[0] == "cityA"}
    assert report.pooled_accuracy(only_one_city, contexts, modelled, POOL, schemes=("T",)).empty


def test_h5_cells_pair_the_frozen_w_star_with_segment_size():
    w_star = pd.DataFrame({"city": ["c1", "c1", "c2", "c2", "c1"], "target": ["SAP"] * 4 + ["EI"],
                           "family": ["ridge"] * 5, "scheme": ["T", "A", "T", "TA", "T"],
                           "segment": ["Flat", "old", "Flat", "x", "Flat"], "w_star": [0.1, 1.0, 0.25, 0.5, 0.0]})
    features = pd.DataFrame({"city": ["c1", "c1", "c2"], "scheme": ["T", "A", "T"], "segment": ["Flat", "old", "Flat"],
                             "n_s": [100.0, 10.0, 50.0], "log_n_s": np.log([100.0, 10.0, 50.0])})
    cells = report.h5_cells(w_star, features, target="SAP")
    assert len(cells) == 3  # TA is not a curve scheme, and the EI row belongs to the other target
    assert report.h5_point_correlations(cells)["ridge"] == pytest.approx(-1.0)


def test_h6_cells_score_each_cell_with_the_frozen_rule():
    contexts, tables, modelled = _synthetic(3)
    features = pd.DataFrame([{"city": city, "target": "SAP", "family": family, "scheme": "T", "segment": segment,
                              "relative_bias": 0.1, "n_s": float(size), "log_n_s": math.log(size), "share": size / 54,
                              "input_divergence": 0.8}
                             for city in contexts for family in ("catboost", "xgboost")
                             for segment, size in (("Flat", 40), ("House", 14))])
    rule = {"features": list(develop.RULE_FEATURES), "families": list(design.PRIMARY_FAMILIES), "mean": [0.0] * 4,
            "scale": [1.0] * 4, "coefficients": [-1.0] + [0.0] * 7, "intercept": 0.0}
    frame = report.h6_cells(tables, contexts, modelled, rule, features, target="SAP", cities=POOL["pair"])
    assert len(frame) == 8 and set(frame["scheme"]) == {"T"} and set(frame["target"]) == {"SAP"}
    row = frame.loc[frame["city"].eq("cityA") & frame["family"].eq("xgboost") & frame["segment"].eq("House")].iloc[0]
    rows = contexts["cityA"].index[contexts["cityA"]["T"].eq("House")]
    expected = (_errors(contexts, tables, "cityA", "SAP", "xgboost", "T|P_0", rows)[1].mean()
                - _errors(contexts, tables, "cityA", "SAP", "xgboost", "G", rows)[1].mean())
    assert row["net"] == pytest.approx(expected, abs=1e-12) and row["helps"] == int(expected < 0)
    assert row["score"] == pytest.approx(1 / 15)  # logistic of −log 14


def _hypotheses():
    block = {
        "H1": {"met": True, "ridge": {"estimate": -0.12, "high": -0.09}},
        "H2": {"met": False, "families": {"random_forest": {"estimate": -0.01, "low": -0.06},
                                          "xgboost": {"estimate": 0.01, "low": -0.02},
                                          "catboost": {"estimate": 0.02, "low": 0.01}}},
        "H3": {"met": True, "specialisation": {family: {"estimate": -0.1, "high": -0.05} for family in design.PRIMARY_FAMILIES},
               "quantity": {family: {"estimate": 0.1, "low": 0.05} for family in design.TREE_FAMILIES}},
        "H4": {"met": True, "families": {family: {"estimate": 0.0, "high": 0.01} for family in design.PRIMARY_FAMILIES}},
        "H5": {"met": False, "families": {family: {"spearman": -0.2, "upper_97_5": 0.1 if family == "xgboost" else -0.01,
                                                   "cells": 51, "met": family != "xgboost"}
                                          for family in design.PRIMARY_FAMILIES}},
        "H6": {"auc": 0.88, "low_2_5": 0.8, "cells": 392, "helps_share": 0.48, "met": True},
    }
    return {"created_at_utc": "2026-11-16T09:47:52Z", "delta": 0.05, "primary": block, "secondary_EI": block,
            "westminster": "descriptive"}


def test_verdict_rows_apply_the_registered_criterion_per_family():
    rows = report.verdict_rows(_hypotheses()["primary"], 0.05)
    assert {row[1]: row[-1] for row in rows if row[0] == "H2"} == {"Random Forest": "not met", "XGBoost": "met",
                                                                    "CatBoost": "met"}
    assert [row[1] for row in rows if row[0] == "H4"] == ["Ridge", "Random Forest", "XGBoost", "CatBoost"]
    h5 = {row[1]: row[-1] for row in rows if row[0] == "H5"}
    assert h5["XGBoost"] == "not met" and h5["Ridge"] == "met"
    assert [row[0] for row in rows].count("H3") == len(design.PRIMARY_FAMILIES) + len(design.TREE_FAMILIES)


def test_render_report_states_verdicts_intervals_and_labels():
    terms = pd.DataFrame([{"pool": pool, "target": target, "family": family, "scheme": "T", "term": term,
                           "estimate": 0.01, "low": -0.01, "high": 0.03, "dwellings": 100}
                          for pool in report.POOLS for target in design.TARGETS for family in design.FAMILIES
                          for term in ("P_0 - G", "tuning", "quantity", "specialisation", "B - G")])
    empty = pd.DataFrame()
    text = report.render_report(created="now", provenance={"lines": ["freeze verifies"], "disclosures": ["previously read"],
                                                            "files": {"a.csv": "a table"}},
                                checks={"lines": ["terms reproduced"]}, hypotheses=_hypotheses(), terms=terms, accuracy=empty,
                                small=empty, pair=empty, h5_frames={}, h6_frames={}, segments=empty, sets=empty,
                                development=empty, cells=empty)
    assert "Verdicts: H1 met; H2 not met; H3 met; H4 met; H5 not met; H6 met." in text
    assert "Westminster test partition (previously read; descriptive)" in text
    assert "+0.010 (-0.010, +0.030)" in text and "- terms reproduced" in text and "- `a.csv`: a table" in text
    assert "| Target | Family | B − G |" in text and "| P_w* − G |" not in text  # arms without values are left out


def test_reproduce_terms_rejects_any_difference():
    stored = pd.DataFrame([{"pool": "five_city", "target": "SAP", "family": "ridge", "scheme": "T", "term": "P_0 - G",
                            "estimate": -0.1, "low": -0.2, "high": 0.0, "dwellings": 10}])
    assert report.reproduce_terms(stored.copy(), stored) == {"rows": 1, "max_abs_difference": 0.0}
    with pytest.raises(ValueError, match="differ"):
        report.reproduce_terms(stored.assign(high=1e-9), stored)
    with pytest.raises(ValueError, match="rows"):
        report.reproduce_terms(stored.assign(term="tuning"), stored)


def test_the_report_waits_for_the_evaluation(tmp_path, monkeypatch):
    monkeypatch.setattr(confirm, "verify_freeze", lambda root: {"frozen_at_utc": "2026-11-16T06:11:42Z"})
    with pytest.raises(FileNotFoundError, match="follows the evaluation"):
        report.write_confirmation_report(tmp_path)
