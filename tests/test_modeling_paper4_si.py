from __future__ import annotations

import pandas as pd
import pytest

from property_energy.modeling import paper4_si as si


def test_scientific_formats_gaps_by_size():
    assert si.scientific(0.0) == "$0$"
    assert si.scientific(1.4210854715202004e-14) == "$1.4\\times10^{-14}$"
    assert si.scientific(0.10138179449722173) == "$0.101$"
    assert si.scientific(21.57379150390625) == "$21.6$"


def test_tabular_and_longtable_structure():
    text = si.tabular("@{}lr@{}", ["A", "B"], [["x", 1], ["y", 2], ["z", 3]], caption="Cap.", label="tab:si-x",
                      group_rule=[0, 2], tabcolsep="3pt", header_extra=["& \\multicolumn{1}{c}{B} \\\\"])
    lines = text.splitlines()
    assert lines[0] == "\\begin{table}[!htbp]" and "\\label{tab:si-x}" in text and "\\setlength{\\tabcolsep}{3pt}" in text
    assert lines.index("    \\addlinespace") == lines.index("    z & 3 \\\\") - 1 and text.count("\\addlinespace") == 1
    assert text.index("\\multicolumn{1}{c}{B}") < text.index("A & B")
    long = si.longtable("@{}lr@{}", ["A", "B"], [["x", 1]], caption="Long.", label="tab:si-long")
    assert long.count("A & B \\\\") == 2 and "\\endfirsthead" in long and "\\endhead" in long and "(continued)" in long


def _terms():
    rows = []
    for pool in ("five_city", "westminster"):
        for target in ("SAP", "EI"):
            for family in si.FAMILY_ORDER:
                for term in ("P_0 - G", "P_1 - G", "tuning", "quantity", "specialisation", "B - G", "encoding"):
                    if term == "encoding" and family == "catboost":
                        continue
                    value = -0.1 if family == "ridge" else 0.02
                    rows.append({"pool": pool, "target": target, "family": family, "scheme": "T", "term": term,
                                 "estimate": value, "low": value - 0.01, "high": value + 0.01, "dwellings": 100})
    return pd.DataFrame(rows)


def test_term_table_lists_each_term_once_and_skips_the_tuning_duplicate():
    text = si.table_terms(_terms(), "T")
    assert "$P_1-G$ equals the tuning term" in text
    body = [line for line in text.splitlines() if line.startswith(("SAP &", "EI &"))]
    # 2 targets x (4 families x 6 terms + CatBoost 5 terms), P_1 - G dropped
    assert len(body) == 2 * (4 * 6 + 5)
    assert sum("encoding" in line for line in body) == 2 * 4
    ridge = next(line for line in body if line.startswith("SAP & Ridge & $P_0-G$"))
    assert ridge.count("$-0.100$") == 2 and "$-0.110$" in ridge and "$-0.090$" in ridge


def test_w_star_counts_respect_each_scheme_grid():
    w_star = pd.DataFrame({"target": ["SAP"] * 4, "scheme": ["T", "T", "A", "A"], "family": ["ridge"] * 4,
                           "w_star": [0.0, 0.1, 0.25, 0.25], "city": ["c"] * 4, "segment": ["a", "b", "c", "d"]})
    text = si.table_w_star(w_star)
    lines = [line.strip() for line in text.splitlines()]
    assert "SAP & T & Ridge & 1 & 1 & 0 & 0 & 0 \\\\" in lines
    assert "SAP & A & Ridge & 0 & -- & 2 & -- & 0 \\\\" in lines


def test_development_terms_add_to_the_net():
    pooled = pd.DataFrame([{"target": "SAP", "family": "ridge", "scheme": "T", "arm": arm, "dwellings": 10, "MAE": mae}
                           for arm, mae in (("G", 4.0), ("P_0", 3.9), ("P_1", 4.01), ("N", 4.08))])
    terms = si.development_terms(pooled).loc[("SAP", "ridge", "T")]
    assert terms["net"] == pytest.approx(-0.1)
    assert terms["tuning"] + terms["quantity"] + terms["specialisation"] == pytest.approx(terms["net"])


def test_aux_labels_and_cross_references(tmp_path):
    build = tmp_path / "build"
    build.mkdir()
    (build / "main.aux").write_text("\\newlabel{fig:net}{{3}{7}{Net}{figure.caption.3}{}}\n"
                                    "\\newlabel{sub@fig:net}{{a}{7}{}{}{}}\n\\newlabel{eq:rule}{{5}{4}{}{equation.2.5}{}}\n",
                                    encoding="utf-8")
    (build / "supplementary_information.aux").write_text(
        "\\newlabel{tab:si-pools}{{S2}{3}{Pools}{table.caption.4}{}}\n\\newlabel{sec:si-data}{{S1}{1}{Data}{section.1}{}}\n"
        "\\newlabel{LT@x}{{1}{2}}\n", encoding="utf-8")
    assert si.aux_labels(build / "main.aux") == {"fig:net": "3", "eq:rule": "5"}
    path = si.write_cross_references(tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "\\csname PFourSItab:si-pools\\endcsname{S2}" in text and "\\csname PFourMainfig:net\\endcsname{3}" in text
    assert "LT@x" not in text and "sub@" not in text and b"\r\n" in path.read_bytes()


def test_publish_replaces_only_this_builders_previous_draft(tmp_path):
    source = tmp_path / "new.tex"
    source.write_text("new", encoding="utf-8")
    destination = tmp_path / "out" / "table.tex"
    destination.parent.mkdir()
    destination.write_text("old draft", encoding="utf-8")
    old_digest = si.sha256_file(destination)
    with pytest.raises(FileExistsError):
        si._publish(source, destination)
    assert si._publish(source, destination, previous=old_digest) == si.sha256_file(source)
    assert destination.read_text(encoding="utf-8") == "new"
