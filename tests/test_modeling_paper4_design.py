from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from property_energy.modeling import paper4_design as design


def _registry(group_sizes: list[int], *, split: str = "train", prefix: str = "G") -> pd.DataFrame:
    rows = []
    for index, size in enumerate(group_sizes):
        for member in range(size):
            rows.append(
                {
                    "split_row_id": f"{prefix}{index}-{member}",
                    "split": split,
                    "building_group_key": f"BUILDING:{prefix}{index}",
                }
            )
    return pd.DataFrame(rows)


def test_registered_digests_are_fixed():
    assert (
        design.study_digest("E09000033", "fold", "BUILDING:e6e09fa0ab7118efdda5")
        == "574e271c9435028f1fba68a26f1a211bec997961ebe440cfb0481317f9475459"
    )
    assert (
        design.study_digest("E08000029", "confirmation", "BUILDING:68ca8a957cc83f3cb9dc")
        == "cb3422334abacc03c40ff697c4407e83fe171c542c951903e9c34e2a800b06d1"
    )
    assert design.fold_of("E09000033", "BUILDING:e6e09fa0ab7118efdda5") == 1
    assert design.tuning_flag("E09000033", "BUILDING:e6e09fa0ab7118efdda5") is False


def test_fold_and_tuning_shares_match_registration():
    keys = [f"BUILDING:{index}" for index in range(100_000)]
    folds = np.array([design.fold_of("E06000023", key) for key in keys])
    flags = np.array([design.tuning_flag("E06000023", key) for key in keys])
    for fold in range(design.FOLDS):
        assert abs((folds == fold).mean() - 1 / 3) < 0.01
    assert abs(flags.mean() - 0.15) < 0.01


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (" Flat ", "Flat"),
        ("House", "House"),
        (None, design.UNKNOWN),
        (np.nan, design.UNKNOWN),
        ("", design.UNKNOWN),
    ],
)
def test_property_type_segment(value, expected):
    assert design.property_type_segment(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("England and Wales: before 1900", "Before 1900"),
        ("England and Wales: 1930-1949", "1930–1949"),
        ("England and Wales: 1996-2002", "1976–2002"),
        ("England and Wales: 2012 onwards", "2003 or later"),
        ("2016", "2003 or later"),
        ("1899", "Before 1900"),
        (" 1965 ", "1950–1975"),
        ("NO DATA!", design.UNKNOWN),
        ("INVALID!", design.UNKNOWN),
        (np.nan, design.UNKNOWN),
    ],
)
def test_period_segment(value, expected):
    assert design.period_segment(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2016", design.YEAR_RECORDED),
        (" 2019 ", design.YEAR_RECORDED),
        ("England and Wales: 1930-1949", design.NOT_YEAR_RECORDED),
        ("NO DATA!", design.NOT_YEAR_RECORDED),
        (np.nan, design.NOT_YEAR_RECORDED),
    ],
)
def test_format_segment(value, expected):
    assert design.format_segment(value) == expected


def test_segment_frame_combines_type_and_period():
    descriptors = pd.DataFrame(
        {
            "PROPERTY_TYPE": ["Flat", "House", None, "Flat"],
            "CONSTRUCTION_AGE_BAND": ["2016", "NO DATA!", "England and Wales: before 1900", "England and Wales: 1930-1949"],
        }
    )
    segments = design.segment_frame(descriptors)
    assert segments["TA"].tolist() == ["Flat|2003 or later", design.UNKNOWN, design.UNKNOWN, "Flat|1930–1949"]
    assert segments["F"].tolist() == [design.YEAR_RECORDED] + [design.NOT_YEAR_RECORDED] * 3


def test_segment_table_threshold_edges():
    segments = ["A"] * 2_000 + ["B"] * 1_999 + ["C"] * 2_000 + [design.UNKNOWN] * 3_000
    groups = (
        [f"a{index % 300}" for index in range(2_000)]
        + [f"b{index}" for index in range(1_999)]
        + [f"c{index % 299}" for index in range(2_000)]
        + [f"u{index}" for index in range(3_000)]
    )
    table = design.segment_table(pd.Series(segments), pd.Series(groups)).set_index("segment")
    assert bool(table.loc["A", "modelled"]) is True
    assert bool(table.loc["B", "modelled"]) is False
    assert bool(table.loc["C", "modelled"]) is False
    assert bool(table.loc[design.UNKNOWN, "modelled"]) is False
    assert design.modelled_segments(table.reset_index()) == ("A",)


def test_closest_greedy_matches_reused_wp5_rule_and_is_deterministic():
    rng = np.random.default_rng(3)
    registry = _registry(list(rng.integers(1, 8, size=2_000)))
    first = design.closest_greedy_groups(registry, city_code="E06000023", purpose="confirmation", target_rows=1_500)
    second = design.closest_greedy_groups(registry, city_code="E06000023", purpose="confirmation", target_rows=1_500)
    assert first == second
    ordered = design.ordered_groups(registry, city_code="E06000023", purpose="confirmation")
    expected = design.nested_closest_greedy(ordered, {1: 1_500})[1]
    assert first == expected
    chosen_rows = int(registry["building_group_key"].isin(first).sum())
    assert abs(chosen_rows - 1_500) <= 7


def test_allocation_is_disjoint_capped_and_group_complete(monkeypatch):
    monkeypatch.setattr(design, "DEVELOPMENT_CAP", 9_000)
    monkeypatch.setattr(design, "CONFIRMATION_MAX", 1_000)
    rng = np.random.default_rng(11)
    pool = _registry(list(rng.integers(1, 6, size=6_000)))
    confirmation, development = design.allocate_external(pool, city_code="E08000029")
    assert abs(len(confirmation) - 1_000) <= 5
    assert abs(len(development) - 9_000) <= 5
    assert set(confirmation["building_group_key"]).isdisjoint(set(development["building_group_key"]))
    for frame in (confirmation, development):
        chosen = set(frame["building_group_key"])
        complete = pool.loc[pool["building_group_key"].isin(chosen)]
        assert len(complete) == len(frame)


def test_confirmation_target_rule():
    assert design.confirmation_target(104_450) == 10_000
    assert design.confirmation_target(32_626) == 4_893


def test_never_read_pool_excludes_groups_and_rejects_test_rows():
    registry = pd.concat([_registry([2, 3], split="train"), _registry([1], split="val", prefix="V")])
    pool = design.never_read_pool(registry, ["BUILDING:G0"])
    assert set(pool["building_group_key"]) == {"BUILDING:G1", "BUILDING:V0"}
    with pytest.raises(ValueError):
        design.never_read_pool(_registry([1], split="test"), [])


def test_assign_folds_keeps_groups_together():
    registry = _registry([3, 2, 4, 1, 5])
    assigned = design.assign_folds(registry, city_code="E09000033")
    per_group = assigned.groupby("building_group_key").agg(folds=("fold", "nunique"), flags=("tuning", "nunique"))
    assert (per_group["folds"] == 1).all() and (per_group["flags"] == 1).all()


def test_fold_roles_partition_rows():
    rows = pd.DataFrame({"fold": [0, 1, 2, 0, 1, 2], "tuning": [False, True, False, True, False, False]})
    roles = design.fold_roles(rows, 0)
    stacked = np.vstack([roles["fitting"], roles["development"], roles["evaluation"]]).astype(int)
    assert (stacked.sum(axis=0) == 1).all()
    assert roles["evaluation"].tolist() == [True, False, False, True, False, False]
    final = design.fold_roles(rows, None)
    assert not final["evaluation"].any()
    assert (final["fitting"] ^ final["development"]).all()


def test_balanced_weights_have_mean_one_and_equal_segment_totals():
    segments = np.array(["Flat"] * 80 + ["House"] * 15 + ["Bungalow"] * 5, dtype=object)
    weights = design.balanced_weights(segments, ["Flat", "House"])
    assert weights.mean() == pytest.approx(1.0)
    totals = pd.Series(weights).groupby(np.where(segments == "Bungalow", design.FALLBACK, segments)).sum()
    assert totals.max() - totals.min() < 1e-9


def test_pooling_weights():
    segments = np.array(["Flat", "House", "Flat"], dtype=object)
    assert design.pooling_weights(segments, "Flat", 0.25).tolist() == [1.0, 0.25, 1.0]
