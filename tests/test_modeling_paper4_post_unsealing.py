from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from property_energy.modeling import paper4_analysis as analysis
from property_energy.modeling import paper4_confirm as confirm
from property_energy.modeling import paper4_design as design
from property_energy.modeling import paper4_develop as develop
from property_energy.modeling import paper4_post_unsealing as post

CITIES = ("cityA", "cityB")
FAMILIES = ("xgboost", "catboost")


def _synthetic(seed: int = 0):
    """Two cities with Flat (40) and House (20) segments; P_0 helps on flats and hurts on houses."""
    rng = np.random.default_rng(seed)
    labels = np.array(["Flat"] * 40 + ["House"] * 20, dtype=object)
    contexts, tables = {}, {}
    for city in CITIES:
        index = pd.Index([f"{city}_{n}" for n in range(60)], name="split_row_id")
        context = pd.DataFrame({"building_group_key": [f"g{n // 3}" for n in range(60)], "T": labels,
                                "SAP": rng.uniform(20, 90, 60)}, index=index)
        contexts[city] = context
        y = context["SAP"].to_numpy()
        for family in FAMILIES:
            noise = rng.normal(0, 2, 60)
            p0 = np.where(labels == "Flat", y + 0.5 * noise, y + 3 * noise)
            tables[(city, "SAP", family)] = pd.DataFrame({"G": y + noise, "T|P_0": p0}, index=index)
    modelled = {(city, "T"): ("Flat", "House") for city in CITIES}
    features = pd.DataFrame([{"city": city, "target": "SAP", "family": family, "scheme": "T", "segment": segment,
                              "relative_bias": 0.1 + 0.01 * k, "n_s": float(size), "log_n_s": math.log(size),
                              "share": size / 60, "input_divergence": 0.8}
                             for k, (city, family) in enumerate((c, f) for c in CITIES for f in FAMILIES)
                             for segment, size in (("Flat", 40), ("House", 20))])
    rule = {"features": list(develop.RULE_FEATURES), "families": list(design.PRIMARY_FAMILIES), "mean": [0.0] * 4,
            "scale": [1.0] * 4, "coefficients": [1.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.2, -0.2], "intercept": -4.0}
    return contexts, tables, modelled, features, rule


def test_auc_summary_drops_single_class_replicates():
    helps = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.35, 0.8])
    replicate_helps = np.array([[0, 0, 1, 1], [1, 1, 1, 1], [1, 0, 0, 1]])
    summary = post.auc_summary(helps, scores, replicate_helps)
    assert summary["auc"] == pytest.approx(0.75)
    assert (summary["replicates_defined"], summary["replicates_dropped"]) == (2, 1)
    assert summary["low"] == pytest.approx(0.5 + 0.025 * 0.25) and summary["high"] == pytest.approx(0.5 + 0.975 * 0.25)
    assert math.isnan(post.auc_summary(np.ones(3, dtype=int), np.arange(3.0), np.ones((2, 3), dtype=int))["auc"])


def test_pooled_rule_cells_reproduce_the_registered_h6():
    contexts, tables, modelled, features, rule = _synthetic()
    counts = analysis.bootstrap_counts(contexts, replicates=60)
    data, replicate_nets = post.rule_cells(tables, contexts, modelled, counts, rule, features, target="SAP", cities=CITIES)
    assert replicate_nets.shape == (60, len(data)) and len(data) == 8
    summary = post.within_family_auc(data, replicate_nets, target="SAP")
    registered = confirm.h6(tables, contexts, modelled, counts, rule, features, target="SAP", cities=CITIES)
    differences = post.check_pooled(summary, registered)
    assert max(differences.values()) == 0.0
    assert list(summary["family"]) == [post.POOLED, "xgboost", "catboost"]
    for family in FAMILIES:
        row = summary.loc[summary["family"].eq(family)].iloc[0]
        block = data.loc[data["family"].eq(family)]
        assert row["cells"] == len(block) and row["helped"] == int(block["helps"].sum())


def test_check_pooled_rejects_a_different_result():
    summary = pd.DataFrame([{"family": post.POOLED, "cells": 4, "auc": 0.8, "low": 0.6, "helped_share": 0.5}])
    assert post.check_pooled(summary, {"cells": 4, "auc": 0.8, "low_2_5": 0.6, "helps_share": 0.5})["auc"] == 0.0
    with pytest.raises(ValueError, match="does not reproduce"):
        post.check_pooled(summary, {"cells": 4, "auc": 0.81, "low_2_5": 0.6, "helps_share": 0.5})
    with pytest.raises(ValueError, match="does not reproduce"):
        post.check_pooled(summary, {"cells": 5, "auc": 0.8, "low_2_5": 0.6, "helps_share": 0.5})


def test_the_analysis_follows_the_evaluation(tmp_path, monkeypatch):
    monkeypatch.setattr(confirm, "verify_freeze", lambda root: {"frozen_at_utc": "2026-11-16T06:11:42Z"})
    with pytest.raises(FileNotFoundError, match="follows the unsealing"):
        post.write_within_family_auc(tmp_path)
