import numpy as np
import pandas as pd
import pytest

from property_energy.national_validation import list_turnover
from property_energy.national_validation.evaluation import CAPACITIES, evaluate_authority


def synthetic(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    later = rng.integers(20, 95, size=n).astype(float)
    part = pd.DataFrame({"later_sap": later, "group": rng.integers(0, n // 2, size=n)},
                        index=pd.RangeIndex(n, name="row_id"))
    # Rounded forecasts create ties, which the registered row order has to break.
    for arm, noise in (("earlier", 12), ("local", 8), ("weights", 8.5), ("separate", 9), ("shared", 6)):
        part[list_turnover.ARMS[arm]] = np.round(later + rng.normal(0, noise, size=n))
    return part


def test_lists_and_replicates_equal_the_frozen_evaluation():
    part = synthetic(310, 4)
    columns = list(list_turnover.ARMS.values())
    frozen = evaluate_authority("E06000001", part, part[columns], draws=30)
    chosen = list_turnover.lists(part)
    low = frozen["low_mask"]
    for arm, column in list_turnover.ARMS.items():
        j = frozen["arms"].index(column)
        assert (chosen[arm] == frozen["chosen"][j]).all()
    for b, (multiplicity, selected) in enumerate(list_turnover.replicates("E06000001", part, 30)):
        assert multiplicity.sum() == frozen["weight_draw"][b]
        for arm, column in list_turnover.ARMS.items():
            j = frozen["arms"].index(column)
            assert (selected[arm].sum(axis=1) == frozen["nominated"][b]).all()
            found = np.einsum("ci,it->ct", selected[arm], low.astype(int))
            assert (found == frozen["found"][b, j]).all()


def test_changed_places_are_symmetric_and_bounded():
    part = synthetic(260, 7)
    result = list_turnover.evaluate_authority("W06000023", part, draws=25)
    chosen = list_turnover.lists(part)
    assert list(result["nominations"]) == [260 * capacity // 100 for capacity in CAPACITIES]
    for (a, b), changed in result["changed"].items():
        assert (changed == (chosen[b] & ~chosen[a]).sum(axis=1)).all()
        assert (changed >= 0).all() and (changed <= result["nominations"]).all()
        draws = result["changed_draws"][(a, b)]
        assert (draws >= 0).all() and (draws <= result["nominated_draws"]).all()
    same = part.copy()
    same[list_turnover.ARMS["weights"]] = same[list_turnover.ARMS["local"]]
    identical = list_turnover.evaluate_authority("W06000023", same, draws=5)
    assert not identical["changed"][("weights", "local")].any()
    assert not identical["changed_draws"][("weights", "local")].any()


def test_table_sums_the_authorities_of_each_set_and_names_the_label():
    results = {name: list_turnover.evaluate_authority(name, synthetic(n, seed), draws=20)
               for name, n, seed in (("E06000001", 300, 1), ("E08000038", 260, 2), ("W06000023", 240, 3))}
    sets = {"N1": sorted(results), "N2": ["E06000001", "E08000038"], "N3": ["W06000023"]}
    table = list_turnover.turnover_table(results, sets)
    assert len(table) == len(list_turnover.COMPARISONS) * len(CAPACITIES)
    line = table.loc[table["first"].eq("shared") & table["second"].eq("local") & table["set"].eq("N1")
                     & table["capacity_percent"].eq(10)].iloc[0]
    assert line["places"] == 30 + 26 + 24 and line["authorities"] == 3
    assert line["changed_places"] == sum(int(r["changed"][("shared", "local")][1]) for r in results.values())
    assert line["shared_places"] + line["changed_places"] == line["places"]
    assert line["changed_percent"] == pytest.approx(100 * line["changed_places"] / line["places"])
    assert line["changed_percent_lo"] <= line["changed_percent_hi"]
    small = table.loc[table["set"].eq("N3") & table["capacity_percent"].eq(10)].iloc[0]
    assert small["places"] == 24 and small["authorities"] == 1
    labels = {"E06000001": "Hartlepool", "E08000038": "Barnsley", "W06000023": "Powys"}
    per_authority = list_turnover.authority_table(results, labels)
    assert per_authority["places"].sum() == line["places"]
    assert per_authority["shared_vs_local_changed"].sum() == line["changed_places"]


def test_fragment_requires_the_registered_sets_and_carries_the_label():
    results = {name: list_turnover.evaluate_authority(name, synthetic(n, seed), draws=10)
               for name, n, seed in (("E06000001", 300, 1), ("W06000023", 240, 3))}
    table = list_turnover.turnover_table(results, {"N1": sorted(results), "N2": sorted(results), "N3": sorted(results)})
    with pytest.raises(ValueError, match="Unexpected number of authorities"):
        list_turnover.table_tex(table)
    table["authorities"] = table["set"].map({"N1": 307, "N2": 158, "N3": 181})
    text = list_turnover.table_tex(table)
    assert r"\label{tab:si-national-turnover}" in text and "after the later ratings had been read" in text
    assert text.count("and local model") == 4 and "homes found" not in text.lower()
