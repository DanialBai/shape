import numpy as np
import pandas as pd
import pytest

from property_energy.national_validation import urban_rural
from property_energy.national_validation.evaluation import evaluate_authority


def lookup() -> pd.DataFrame:
    return pd.DataFrame([
        {"LAD24CD": "E06000001", "LAD24NM": "Hartlepool", "RUC21CD": "UUN",
         "RUC21NM": "Urban: Majority nearer to a major town or city", "Urban_rural_flag": "Urban"},
        {"LAD24CD": "E08000016", "LAD24NM": "Barnsley", "RUC21CD": "UIN",
         "RUC21NM": "Intermediate urban: Majority nearer to a major town or city", "Urban_rural_flag": "Urban"},
        {"LAD24CD": "W06000023", "LAD24NM": "Powys", "RUC21CD": "RMF",
         "RUC21NM": "Majority rural: Majority further from a major town or city", "Urban_rural_flag": "Rural"},
    ])


def authorities() -> pd.DataFrame:
    return pd.DataFrame({"authority": ["E06000001", "E08000038", "W06000023"],
                         "label": ["Hartlepool", "Barnsley", "Powys"]})


def test_classes_join_by_code_and_follow_recoded_districts():
    assigned = urban_rural.classes(lookup(), authorities()).set_index("authority")
    assert assigned.loc["E08000038", "classification_code"] == "E08000016"
    assert list(assigned["flag"]) == ["Urban", "Urban", "Rural"]
    assert list(assigned["category"]) == ["Urban", "Intermediate urban", "Majority rural"]


def test_classes_stop_on_a_missing_district_or_another_name():
    with pytest.raises(ValueError, match="No rural urban class"):
        urban_rural.classes(lookup().iloc[:2], authorities())
    renamed = authorities().replace({"Barnsley": "Sheffield"})
    with pytest.raises(ValueError, match="Recoded district"):
        urban_rural.classes(lookup(), renamed)


def synthetic(authority: str, n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    later = rng.integers(20, 95, size=n).astype(float)
    part = pd.DataFrame({"later_sap": later, "group": rng.integers(0, n // 2, size=n),
                         urban_rural.ARMS["earlier"]: later + rng.normal(0, 12, size=n),
                         urban_rural.ARMS["local"]: later + rng.normal(0, 8, size=n),
                         urban_rural.ARMS["shared"]: later + rng.normal(0, 6, size=n)},
                        index=pd.RangeIndex(n, name="row_id"))
    return evaluate_authority(authority, part, part[list(urban_rural.ARMS.values())], draws=40)


def test_class_table_sums_the_authorities_of_each_class():
    results = {"E06000001": synthetic("E06000001", 300, 1), "E08000038": synthetic("E08000038", 260, 2),
               "W06000023": synthetic("W06000023", 240, 3)}
    assigned = urban_rural.classes(lookup(), authorities())
    table = urban_rural.class_table(results, assigned).set_index(["grouping", "level"])
    assert list(table.index) == [("all", "All"), ("flag", "Urban"), ("flag", "Rural"), ("category", "Urban"),
                                 ("category", "Intermediate urban"), ("category", "Majority rural")]
    counts = ["authorities", "dwellings", "nominations", "low_total", "found_earlier", "found_local", "found_shared",
              "shared_vs_local_difference"]
    assert (table.loc[("flag", "Urban"), counts] + table.loc[("flag", "Rural"), counts]
            == table.loc[("all", "All"), counts]).all()
    rural = results["W06000023"]
    assert table.loc[("flag", "Rural"), "dwellings"] == rural["n"] == 240
    assert table.loc[("flag", "Rural"), "nominations"] == 24
    shared = rural["arms"].index(urban_rural.ARMS["shared"])
    assert table.loc[("flag", "Rural"), "found_shared"] == rural["point"][shared, 1, 0]
    line = table.loc[("flag", "Urban")]
    assert line["shared_vs_earlier_lo"] <= line["shared_vs_earlier_hi"]
    assert line["recall_shared"] == pytest.approx(100 * line["found_shared"] / line["low_total"])


def test_table_fragment_names_every_class_and_the_label():
    results = {"E06000001": synthetic("E06000001", 300, 1), "E08000038": synthetic("E08000038", 260, 2),
               "W06000023": synthetic("W06000023", 240, 3)}
    text = urban_rural.table_tex(urban_rural.class_table(results, urban_rural.classes(lookup(), authorities())))
    assert r"\label{tab:si-national-urban}" in text and "after the later ratings had been read" in text
    assert text.count("All authorities") == 2 and text.count("Majority rural") == 2
    assert text.count(r"\begin{tabular}") == 2
