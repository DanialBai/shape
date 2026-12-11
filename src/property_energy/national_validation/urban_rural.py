"""National screening results by the rural urban class of the authority.

Computed after the unsealing (specification of 2026-12-07), descriptively and without a criterion. The
module imports the frozen evaluation unchanged: it reuses its per-authority counts and its paired
resamples of whole building groups, and sums them over the authorities of a class. It reads the frozen
forecasts and the stored cache of later ratings; it decrypts nothing and opens no model.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from property_energy.external_validation.prepare import digest
from property_energy.national_validation.evaluation import (CAPACITIES, CARRY, PRIMARY, THRESHOLDS, _contrast,
                                                            evaluate_authority, read_json)

# The study's 2025 codes of Barnsley and Sheffield take the class of the 2024 districts of the same name.
RECODED = {"E08000038": "E08000016", "E08000039": "E08000019"}
ARMS = {"earlier": CARRY, "local": f"{PRIMARY['family']}_global", "shared": f"{PRIMARY['family']}_shared"}
PAIRS = {"local_vs_earlier": ("local", "earlier"), "shared_vs_local": ("shared", "local"),
         "shared_vs_earlier": ("shared", "earlier")}
STORED = {"local_vs_earlier": "N1", "shared_vs_local": "N3", "shared_vs_earlier": "shared_vs_register"}
FLAGS = ("Urban", "Rural")
CATEGORIES = ("Urban", "Intermediate urban", "Intermediate rural", "Majority rural")
ANALYSIS_SET = "N1"


def lookup_frame(path: Path) -> pd.DataFrame:
    """Rows of the stored ONS response."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return pd.DataFrame([feature["attributes"] for feature in payload["features"]])


def classes(lookup: pd.DataFrame, authorities: pd.DataFrame) -> pd.DataFrame:
    """Rural urban class of every study authority, joined by code."""
    table = lookup.set_index("LAD24CD")
    if table.index.duplicated().any():
        raise ValueError("A district occurs twice in the classification")
    lines = []
    for authority, label in zip(authorities["authority"], authorities["label"]):
        code = RECODED.get(authority, authority)
        if code not in table.index:
            raise ValueError(f"No rural urban class for {authority} ({label})")
        row = table.loc[code]
        if authority in RECODED and row["LAD24NM"] != label:
            raise ValueError(f"Recoded district {authority} is {label}, the classification has {row['LAD24NM']}")
        category = row["RUC21NM"].split(":")[0].strip()
        if row["Urban_rural_flag"] not in FLAGS or category not in CATEGORIES:
            raise ValueError(f"Unexpected class for {authority}: {row['RUC21NM']}")
        lines.append({"authority": authority, "label": label, "classification_code": code,
                      "flag": row["Urban_rural_flag"], "category": category, "ruc21_code": row["RUC21CD"],
                      "ruc21_name": row["RUC21NM"]})
    return pd.DataFrame(lines)


def load_rows(root: Path) -> pd.DataFrame:
    """Eligible test homes with their frozen forecasts, after the hash checks of the evaluation."""
    frozen = read_json(root / "freeze.json")
    receipt = read_json(root / "test_access.json")
    cache = root / "private" / "test_quality.parquet"
    if digest(cache) != receipt["cache_sha256"] or receipt["freeze_sha256"] != digest(root / "freeze.json") or \
            any(digest(root / "exports" / name) != checksum for name, checksum in frozen["exports"].items()):
        raise ValueError("Outcomes or forecasts differ from the freeze")
    keys = ["authority", "row_id"]
    rows = pd.read_parquet(root / "exports" / "test_map.parquet").merge(pd.read_parquet(cache), on=keys,
                                                                       validate="one_to_one")
    forecasts = pd.read_parquet(root / "exports" / "forecasts.parquet", columns=[*keys, ARMS["local"], ARMS["shared"]])
    return rows.loc[rows["eligible"]].merge(forecasts, on=keys, validate="one_to_one")


def evaluate_members(rows: pd.DataFrame, members: Sequence[str], draws: int) -> dict[str, dict]:
    """Counts and registered paired resamples of each authority for the three strategies."""
    results = {}
    wanted = set(members)
    for authority, part in rows.loc[rows["authority"].isin(wanted)].groupby("authority", sort=True):
        part = part.set_index("row_id").sort_index()
        results[authority] = evaluate_authority(authority, part, part[list(ARMS.values())], draws=draws)
    if set(results) != wanted:
        raise ValueError("An authority of the analysis set has no test home")
    return results


def summarise(results: Mapping[str, dict], members: Sequence[str]) -> dict:
    """One line of the class table: counts, recall and the three differences with their intervals."""
    c, t = CAPACITIES.index(PRIMARY["capacity"]), THRESHOLDS.index(PRIMARY["threshold"])
    use = [results[authority] for authority in members]
    line: dict = {"authorities": len(use)}
    for name, (a, b) in PAIRS.items():
        row = _contrast(use, ARMS[a], ARMS[b], c, t)
        line.update({"dwellings": row["dwellings"], "nominations": row["nominations"], "low_total": row["low_total"],
                     f"found_{a}": row["found_a"], f"found_{b}": row["found_b"],
                     f"{name}_difference": row["found_difference"], f"{name}_lo": row["found_lo"],
                     f"{name}_hi": row["found_hi"], f"{name}_per_100": row["difference_per_100_nominations"]})
    for arm in ARMS:
        line[f"recall_{arm}"] = 100 * line[f"found_{arm}"] / line["low_total"] if line["low_total"] else np.nan
    return line


def class_table(results: Mapping[str, dict], assigned: pd.DataFrame) -> pd.DataFrame:
    """Lines for all authorities of the analysis set, the two flags and the four district categories."""
    assigned = assigned.loc[assigned["authority"].isin(results)]
    groups = [("all", "All", sorted(assigned["authority"]))]
    groups += [("flag", level, sorted(assigned.loc[assigned["flag"].eq(level), "authority"])) for level in FLAGS]
    groups += [("category", level, sorted(assigned.loc[assigned["category"].eq(level), "authority"]))
               for level in CATEGORIES]
    return pd.DataFrame([{"grouping": grouping, "level": level, **summarise(results, members)}
                         for grouping, level, members in groups if members])


def reproduce(table: pd.DataFrame, results: Mapping[str, dict], root: Path, *, intervals: bool) -> list[dict]:
    """Stop unless the stored national contrasts and every authority's stored counts are reproduced."""
    line = table.loc[table["grouping"].eq("all")].iloc[0]
    stored = pd.read_csv(root / "results" / "contrasts.csv")
    stored = stored.loc[stored["set"].eq(ANALYSIS_SET) & stored["family"].eq(PRIMARY["family"])
                        & stored["capacity_percent"].eq(PRIMARY["capacity"]) & stored["sap_below"].eq(PRIMARY["threshold"])]
    checks = []
    for name, (a, b) in PAIRS.items():
        row = stored.loc[stored["contrast"].eq(STORED[name])].iloc[0]
        same = (line[f"found_{a}"], line[f"found_{b}"], line["authorities"], line["dwellings"], line["nominations"],
                line["low_total"]) == (row["found_a"], row["found_b"], row["authorities"], row["dwellings"],
                                       row["nominations"], row["low_total"])
        if intervals:
            same = same and bool(np.isclose([line[f"{name}_lo"], line[f"{name}_hi"]],
                                            [row["found_lo"], row["found_hi"]], rtol=0, atol=1e-9).all())
        if not same:
            raise ValueError(f"{name}: the stored national contrast is not reproduced")
        checks.append({"contrast": name, "found_first": int(row["found_a"]), "found_second": int(row["found_b"]),
                       "interval_checked": intervals, "reproduced": True})
    c, t = CAPACITIES.index(PRIMARY["capacity"]), THRESHOLDS.index(PRIMARY["threshold"])
    screening = pd.read_csv(root / "results" / "screening_by_authority.csv")
    screening = screening.loc[screening["capacity_percent"].eq(PRIMARY["capacity"])
                              & screening["sap_below"].eq(PRIMARY["threshold"])].set_index(["authority", "model"])["found"]
    for authority, result in results.items():
        for arm in ARMS.values():
            if int(result["point"][result["arms"].index(arm), c, t]) != int(screening[(authority, arm)]):
                raise ValueError(f"{authority}: the stored count of {arm} is not reproduced")
    checks.append({"authority_counts": len(results) * len(ARMS), "reproduced": True})
    return checks


def _whole(value: float) -> str:
    return f"{int(round(float(value))):,}"


def _signed(value: float) -> str:
    number = int(round(float(value)))
    text = f"{abs(number):,}".replace(",", "{,}")
    return f"${{+}}{text}$" if number > 0 else (f"$-{text}$" if number < 0 else "0")


def _difference(line: pd.Series, name: str) -> str:
    return f"{_signed(line[f'{name}_difference'])} ({_signed(line[f'{name}_lo'])} to {_signed(line[f'{name}_hi'])})"


LEVEL_TEX = {"All": "All authorities", "Urban": "Urban", "Rural": "Rural", "Intermediate urban": "Intermediate urban",
             "Intermediate rural": "Intermediate rural", "Majority rural": "Majority rural"}
HEADINGS = {"flag": "Urban or rural", "category": "District category"}


def table_tex(table: pd.DataFrame) -> str:
    """Supplementary table fragment of the class results."""
    def block(cells) -> list[str]:
        out, previous = [], None
        for _, line in table.iterrows():
            if line["grouping"] != previous and line["grouping"] in HEADINGS:
                out += [r"    \addlinespace", rf"    \multicolumn{{{cells(None)}}}{{@{{}}l}}{{{HEADINGS[line['grouping']]}}} \\"]
            previous = line["grouping"]
            indent = r"\quad " if line["grouping"] in HEADINGS else ""
            out.append(f"    {indent}{LEVEL_TEX[line['level']]} & " + " & ".join(cells(line)) + r" \\")
        return out

    def counts(line):
        if line is None:
            return 10
        return [_whole(line["authorities"]), _whole(line["dwellings"]), _whole(line["low_total"]),
                _whole(line["found_earlier"]), f"{line['recall_earlier']:.1f}", _whole(line["found_local"]),
                f"{line['recall_local']:.1f}", _whole(line["found_shared"]), f"{line['recall_shared']:.1f}"]

    def differences(line):
        if line is None:
            return 5
        return [_whole(line["nominations"]), _difference(line, "local_vs_earlier"), _difference(line, "shared_vs_local"),
                _difference(line, "shared_vs_earlier")]

    head = [
        r"\begin{table}[!htbp]",
        r"  \centering",
        r"  \caption{Homes found by the rural urban class of the authority, for CatBoost at 10\% capacity and a later "
        r"SAP below 55, in the 307 authorities with a local model. Classes are those of the 2021 Rural Urban "
        r"Classification of local authority districts. The upper part gives the later E--G dwellings found by each "
        r"strategy with the recall in per cent, and the lower part the differences in homes found with 95\% intervals "
        r"from the paired resamples of the national test. The table was computed after the later ratings had been read "
        r"and carries no registered verdict.}",
        r"  \label{tab:si-national-urban}",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{4.5pt}",
        r"  \begin{tabular}{@{}lrrrrrrrrr@{}}",
        r"    \toprule",
        r"    & & Test & Later & \multicolumn{2}{c}{Earlier rating} & \multicolumn{2}{c}{Local model} & "
        r"\multicolumn{2}{c}{Shared model} \\",
        r"    \cmidrule(lr){5-6} \cmidrule(lr){7-8} \cmidrule(l){9-10}",
        r"    Class & Auth. & dwellings & below 55 & Found & Recall & Found & Recall & Found & Recall \\",
        r"    \midrule",
    ]
    middle = [
        r"    \bottomrule",
        r"  \end{tabular}",
        "",
        r"  \vspace{6pt}",
        r"  \begin{tabular}{@{}lrlll@{}}",
        r"    \toprule",
        r"    Class & Nomin. & Local $-$ earlier rating & Shared $-$ local & Shared $-$ earlier rating \\",
        r"    \midrule",
    ]
    tail = [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join([*head, *block(counts), *middle, *block(differences), *tail]) + "\n"
