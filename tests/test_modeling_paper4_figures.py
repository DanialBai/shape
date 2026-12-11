from __future__ import annotations

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from property_energy.modeling import paper4_figures as figures


def test_weighted_net_pools_by_dwellings():
    rows = pd.DataFrame({"target": ["SAP"] * 3, "family": ["ridge"] * 3, "level": [0.5] * 3,
                         "net": [0.1, -0.2, 0.4], "dwellings": [10, 30, 60]})
    pooled = figures.weighted_net(rows, ["target", "family", "level"], ["net"])
    assert pooled.loc[0, "net"] == pytest.approx((0.1 * 10 - 0.2 * 30 + 0.4 * 60) / 100)
    assert pooled.loc[0, "dwellings"] == 100


def test_composition_adds_the_rows_outside_modelled_segments():
    features = pd.DataFrame([
        {"city": city, "target": target, "family": "ridge", "scheme": "T", "segment": segment, "share": share}
        for city in figures.CITY_ORDER for target in ("SAP", "EI")
        for segment, share in (("Flat", 0.5), ("House", 0.45))])
    wide = figures.composition(features, "T", figures.T_ORDER)
    assert list(wide.index) == list(figures.CITY_ORDER)
    assert wide.loc[figures.WESTMINSTER, "outside"] == pytest.approx(0.05)
    assert wide.loc[figures.WESTMINSTER, "Bungalow"] == 0.0
    with pytest.raises(ValueError, match="unexpected"):
        figures.composition(features.assign(segment="Castle"), "T", figures.T_ORDER)


def test_report_table_reads_rows_under_a_heading():
    report = "\n".join(["# R", "", "## X1, data size (exploratory)", "", "| Target | Family | Share | P_0 − G |",
                        "| --- | --- | --- | --- |", "| SAP | ridge | 0.125 | -0.041 |", "", "## Next", "| a | b |"])
    assert figures.report_table(report, "X1, data size") == [["SAP", "ridge", "0.125", "-0.041"]]


def test_roc_points_reproduce_the_auc():
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"score": rng.uniform(size=200), "helps": rng.integers(0, 2, size=200)})
    _, _, area = figures.roc_points(frame)
    assert area == pytest.approx(roc_auc_score(frame["helps"], frame["score"]), abs=1e-12)


def test_repel_keeps_order_and_gap():
    placed = figures.repel([0.021, 0.017, 0.035, -0.11], gap=0.01)
    order = np.argsort([0.021, 0.017, 0.035, -0.11])
    assert np.all(np.diff(np.asarray(placed)[order]) >= 0.01 - 1e-12)


def _hypotheses(h2_low=-0.02):
    families = ("ridge", "random_forest", "xgboost", "catboost")
    block = {
        "H1": {"met": True, "ridge": {"estimate": -0.12, "high": -0.09}},
        "H2": {"met": h2_low > -0.05, "families": {f: {"estimate": 0.01, "low": h2_low}
                                                   for f in ("random_forest", "xgboost", "catboost")}},
        "H3": {"met": True, "specialisation": {f: {"estimate": -0.1, "high": -0.05} for f in families},
               "quantity": {f: {"estimate": 0.1, "low": 0.05} for f in ("random_forest", "xgboost", "catboost")}},
        "H4": {"met": True, "families": {f: {"estimate": 0.0, "high": 0.01} for f in families}},
        "H5": {"met": False, "families": {f: {"spearman": -0.2, "upper_97_5": 0.1, "cells": 51, "met": False}
                                          for f in families}},
        "H6": {"auc": 0.88, "low_2_5": 0.8, "cells": 392, "helps_share": 0.48, "met": True},
    }
    return {"delta": 0.05, "primary": block, "secondary_EI": block}


def test_table2_states_each_family_and_checks_the_stored_verdicts():
    text = figures.table2(_hypotheses())
    assert "H5 & Ridge" in text and "not met" in text and "$0.880$" in text and "${+}0.880$" not in text
    rows = figures.hypothesis_rows(_hypotheses())
    assert sum(row["hypothesis"] == "H3" for row in rows) == 7
    broken = _hypotheses()
    broken["primary"]["H2"]["met"] = False
    with pytest.raises(ValueError, match="disagree"):
        figures.hypothesis_rows(broken)


def test_portrait_table2_drops_the_criteria_and_keeps_every_value():
    wide = figures.table2(_hypotheses())
    narrow = figures.table2(_hypotheses(), criterion=False)
    assert "Criterion" in wide and "Criterion" not in narrow and "lower $> -\\delta$" not in narrow
    assert narrow.splitlines()[0] == "\\begin{tabular}{@{}lllrrlrrl@{}}"
    body = [line for line in narrow.splitlines() if line.startswith("  H") or line.startswith("   &")]
    assert len(body) == len(figures.hypothesis_rows(_hypotheses()))
    assert all(line.count("&") == 8 for line in body)
    assert "rule AUC" in narrow and "$\\rho(w^*, \\log n_s)$" in narrow
    def values(text):
        cells = [cell.strip().rstrip("\\").strip() for line in text.splitlines() for cell in line.split("&")]
        return [cell for cell in cells if re.fullmatch(r"\$(\{\+\})?-?\d+\.\d{3}\$", cell)]

    assert values(wide) and values(narrow) == values(wide)


def _figure3_inputs(shift=0.0):
    terms, cells = [], []
    for target in ("SAP", "EI"):
        for number, family in enumerate(figures.FAMILY_ORDER):
            nets = {city: 0.01 * (k - 2) + 0.005 * number for k, city in enumerate(figures.FIVE)}
            sizes = {city: 1000 + 100 * k for k, city in enumerate(figures.FIVE)}
            pooled = sum(nets[c] * sizes[c] for c in figures.FIVE) / sum(sizes.values())
            terms.append({"pool": "five_city", "target": target, "family": family, "scheme": "T", "term": "P_0 - G",
                          "estimate": pooled + shift, "low": pooled - 0.02, "high": pooled + 0.02})
            for city in (*figures.FIVE, figures.WESTMINSTER):
                net = nets.get(city, 0.01)
                size = sizes.get(city, 1500)
                cells += [{"city": city, "target": target, "family": family, "scheme": "T", "segment": "__modelled__",
                           "arm": "G", "MAE": 3.0, "dwellings": size},
                          {"city": city, "target": target, "family": family, "scheme": "T", "segment": "__modelled__",
                           "arm": "P_0", "MAE": 3.0 + net, "dwellings": size}]
    return pd.DataFrame(terms), pd.DataFrame(cells)


def test_figure3_plots_stored_values_and_checks_the_city_pooling():
    terms, cells = _figure3_inputs()
    fig, plotted = figures.figure3(terms, cells)
    plt.close(fig)
    estimates = plotted.loc[plotted["kind"].eq("five-city estimate"), "value"].to_numpy()
    assert np.allclose(sorted(estimates), sorted(terms["estimate"]))
    assert (plotted["kind"] == figures.WESTMINSTER + " (previously read)").sum() == 10
    terms, cells = _figure3_inputs(shift=0.001)
    with pytest.raises(ValueError, match="pool to the stored estimate"):
        figures.figure3(terms, cells)


def test_term_requires_one_stored_row():
    terms, _ = _figure3_inputs()
    with pytest.raises(ValueError, match="no unique stored term"):
        figures.term(terms, "five_city", "SAP", "ridge", "A", "P_0 - G")
