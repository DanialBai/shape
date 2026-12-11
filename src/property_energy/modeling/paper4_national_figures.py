"""Paper 4 national reassessment screening: figure previews and table fragments.

Presentation of the national study evaluated on 2026-11-22 (author's instruction of 2026-11-23:
the national result becomes the manuscript's main line). Every value drawn or tabulated is read
from a stored aggregate of ``outputs/paper4_national_20261121/`` or is plain arithmetic on one:

- ``results/*.csv`` are checked against the hashes in ``results/summary.json``;
- the freeze, the report manifest, the exported authority table and selection record, the
  encrypted-file manifest and the execution record are checked against each other;
- the three registered primary rows are reproduced before anything is written.

Nothing here opens ``private/`` (the later ratings), decrypts a file, appends a ledger event or
writes inside the study folder. The ONS boundary file is drawn only: it is joined by authority code
to authority-level aggregates for display, and it is no model input and filters nothing.

Strategies are identified by position and marker shape; colour is a secondary channel. The earlier
rating is neutral grey, the local model blue and the shared model orange (dataviz reference palette,
validated with all pairs); the two maps use validated one-hue ordinal ramps.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib as mpl

mpl.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from matplotlib.ticker import MaxNLocator, NullLocator  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from property_energy.data_prep.reporting import sha256_file  # noqa: E402
from property_energy.modeling import paper4_figures as base  # noqa: E402
from property_energy.modeling import paper4_si as si  # noqa: E402
from property_energy.national_validation import ledger as national_ledger  # noqa: E402

NATIONAL_DIR = Path("outputs/paper4_national_20261121")
DEFAULT_OUTPUT = Path("outputs/figures/paper4_national_previews_20261123")
EXECUTION_RECORD = Path("docs/superpowers/specs/2026-11-21-paper4-national-execution.md")
BOUNDARIES = Path("external/local_authority_districts.geojson")
BOUNDARY_PROVENANCE = Path("external/boundaries_provenance.json")

RESULT_FILES: tuple[str, ...] = ("accuracy.csv", "authority_differences.csv", "contrasts.csv",
                                 "screening_by_authority.csv", "strata.csv")
FAMILIES: tuple[str, ...] = ("ridge", "random_forest", "xgboost", "catboost")
FAMILY_LABELS: dict[str, str] = {family: base.MODEL_LABELS[family] for family in FAMILIES}
PRIMARY_FAMILY = "catboost"
CAPACITY = 10
THRESHOLD = 55
CAPACITIES: tuple[int, ...] = (5, 10, 20)
THRESHOLDS: tuple[int, ...] = (55, 69)
MIN_REPORTED = 200
CARRY = "carry_sap"

STRATEGY_ORDER: tuple[str, ...] = (CARRY, "global", "separate", "partial", "shared")
STRATEGY_LABELS: dict[str, str] = {CARRY: "Earlier rating", "global": "Local model", "separate": "Separate by type",
                                   "partial": "Type weights", "shared": "Shared model"}
STRATEGY_COLORS: dict[str, str] = {CARRY: "#6B7480", "global": "#2a78d6", "separate": "#1baf7a", "partial": "#1baf7a",
                                   "shared": "#eb6834"}
STRATEGY_MARKERS: dict[str, str] = {CARRY: "D", "global": "s", "shared": "o"}
CONTRASTS: dict[str, tuple[str, str]] = {"N1": ("global", CARRY), "N2": ("partial", "global"), "N3": ("shared", "global")}
CONTRAST_TEXT: dict[str, str] = {"N1": "Local model − earlier rating", "N2": "Type weights − local model",
                                 "N3": "Shared model − local model", "shared_vs_register": "Shared model − earlier rating"}
SET_ORDER: tuple[str, ...] = ("primary", "N1", "N2", "N3", "no_local_model", "previously_read")
SET_LABELS: dict[str, str] = {
    "primary": "Primary set", "N1": "N1: local model", "N2": "N2: an eligible housing type",
    "N3": "N3: pool of 1,000--3,999", "no_local_model": "Shared model only",
    "previously_read": "Read in earlier studies",
}
SIZE_CLASSES: tuple[str, ...] = ("below 1,000", "1,000-3,999", "4,000-7,999", "8,000 and above")
SIZE_LABELS: dict[str, str] = {"below 1,000": "Below 1,000", "1,000-3,999": "1,000–3,999", "4,000-7,999": "4,000–7,999",
                               "8,000 and above": "8,000 and above"}
SIZE_COLORS: dict[str, str] = dict(zip(SIZE_CLASSES, ("#86b6ef", "#3987e5", "#1c5cab", "#0d366b")))
SHARE_EDGES: tuple[float, ...] = (0.03, 0.05, 0.075, 0.10)
SHARE_LABELS: tuple[str, ...] = ("<3", "3–5", "5–7.5", "7.5–10", "≥10")
SHARE_COLORS: tuple[str, ...] = ("#f0a57c", "#e8763f", "#c9521c", "#963a12", "#5f240a")
REGIONS: dict[str, str] = {
    "E12000001": "North East", "E12000002": "North West", "E12000003": "Yorkshire and The Humber",
    "E12000004": "East Midlands", "E12000005": "West Midlands", "E12000006": "East of England",
    "E12000007": "London", "E12000008": "South East", "E12000009": "South West", "W99999999": "Wales",
}
LEVEL_LABELS: dict[str, str] = {**REGIONS, "before_2025_06_15": "Before 15 June 2025", "from_2025_06_15": "From 15 June 2025",
                                **SIZE_LABELS}
STRATUM_LABELS: dict[str, str] = {"housing_type": "Housing type", "tenure": "Tenure of the earlier certificate",
                                  "lodgement_period": "Reassessment lodged", "size_class": "Development pool",
                                  "country": "Country", "region": "Region"}
PRIMARY_EXPECTED: dict[str, dict[str, int]] = {
    "N1": {"found_a": 8170, "found_b": 7618, "difference": 552, "low": 425, "high": 701},
    "N2": {"found_a": 5532, "found_b": 5560, "difference": -28, "low": -82, "high": 20},
    "N3": {"found_a": 3714, "found_b": 3393, "difference": 321, "low": 259, "high": 393},
}
NUMBER = r"(\d+(?:,\d{3})*(?:\.\d+)?)"
NUMBER_WORDS: dict[int, str] = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
                                10: "ten"}
SAMPLE_HEADING = "样本"  # the heading of the sample table in the stored report
REPORT_CHECK_HOURS = "解封前核对"  # the report's label of the check before the read
REPORT_TOTAL_HOURS = ("共用", "核时")  # the words around the report's total of core-hours
SUPPLEMENTARY_DATA: dict[str, str] = {
    "national_contrasts.csv": "results/contrasts.csv",
    "national_accuracy.csv": "results/accuracy.csv",
    "national_strata.csv": "results/strata.csv",
    "national_screening_by_authority.csv": "results/screening_by_authority.csv",
    "national_authority_differences.csv": "results/authority_differences.csv",
    "national_authorities.csv": "exports/authorities.csv",
    "national_rule_ranking.csv": "report/rule_ranking.csv",
}
SI_TABLES: tuple[str, ...] = ("national_sets.tex", "national_arms.tex", "national_contrasts.tex", "national_size.tex",
                              "national_strata.tex", "national_authorities.tex", "national_previous.tex",
                              "national_rule.tex", "national_fits.tex", "national_record.tex")
MAIN_TABLE = "national_hypotheses.tex"

INK, SOFT, AXIS, BAND, EDGE = base.INK, base.SOFT, base.AXIS, base.BAND, base.EDGE
NEUTRAL = "#8A95A3"
SMALL = "#D9D8D2"
PERIOD_LIGHT = "#D9DEE5"
PERIOD_DARK = base.ROLE_COLORS["development"]


# ---------------------------------------------------------------------------
# Inputs, hash-checked
# ---------------------------------------------------------------------------


def _json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_inputs(repository: Path, *, national: Path = NATIONAL_DIR, record: Path = EXECUTION_RECORD) -> dict[str, Any]:
    """Every national input, after checking the stored hashes that tie them together; stops on any difference."""
    repository = Path(repository)
    root = national if Path(national).is_absolute() else repository / national
    record = record if Path(record).is_absolute() else repository / record
    results = root / "results"
    summary = _json(results / "summary.json")
    freeze = _json(root / "freeze.json")
    access = _json(root / "test_access.json")
    manifest = _json(root / "report" / "manifest.json")
    hashes: dict[str, str] = {}
    for name in RESULT_FILES:
        digest = sha256_file(results / name)
        if digest != summary["files"].get(name):
            raise ValueError(f"results/{name} differs from the evaluation summary")
        hashes[f"results/{name}"] = digest
    hashes["results/summary.json"] = sha256_file(results / "summary.json")
    hashes["freeze.json"] = sha256_file(root / "freeze.json")
    if hashes["freeze.json"] != summary["freeze_sha256"] or access["freeze_sha256"] != summary["freeze_sha256"]:
        raise ValueError("the forecast record differs from the one the evaluation used")
    if manifest["summary_sha256"] != hashes["results/summary.json"] or manifest["freeze_sha256"] != summary["freeze_sha256"]:
        raise ValueError("the report manifest belongs to another evaluation")
    for name in ("rule_ranking.csv", "national_report_zh.md"):
        path = root / "report" / name if name.endswith(".csv") else root / name
        digest = sha256_file(path)
        if digest != manifest["files"][name]:
            raise ValueError(f"{name} differs from the report manifest")
        hashes[path.relative_to(root).as_posix()] = digest
    hashes["report/manifest.json"] = sha256_file(root / "report" / "manifest.json")
    for name in ("authorities.csv", "model_selection.json"):
        digest = sha256_file(root / "exports" / name)
        if digest != freeze["exports"][name]:
            raise ValueError(f"exports/{name} differs from the forecast record")
        hashes[f"exports/{name}"] = digest
    hashes["sealed_manifest.json"] = sha256_file(root / "sealed_manifest.json")
    if _json(root / "sealed_manifest.json") != freeze["sealed"]:
        raise ValueError("the encrypted-file manifest differs from the forecast record")
    record_digest = sha256_file(record)
    if record_digest != freeze["protocols"][record.name]:
        raise ValueError("the execution record differs from the forecast record")
    hashes[record.name] = record_digest
    events = national_ledger.read(root / "ledger.json")
    hashes["ledger.json"] = sha256_file(root / "ledger.json")
    hashes["test_access.json"] = sha256_file(root / "test_access.json")
    hashes["preparation_summary.json"] = sha256_file(root / "preparation_summary.json")
    prepared = next((event for event in events if event["kind"] == "preparation_and_fits_submitted"), None)
    if prepared is None or prepared["payload"]["summary_sha256"] != hashes["preparation_summary.json"]:
        raise ValueError("the preparation summary differs from the ledger")
    return {
        "root": root,
        "hashes": hashes,
        "summary": summary,
        "freeze": freeze,
        "access": access,
        "manifest": manifest,
        "contrasts": pd.read_csv(results / "contrasts.csv"),
        "accuracy": pd.read_csv(results / "accuracy.csv"),
        "strata": pd.read_csv(results / "strata.csv", keep_default_na=False),
        "differences": pd.read_csv(results / "authority_differences.csv", keep_default_na=False),
        "screening": pd.read_csv(results / "screening_by_authority.csv"),
        "authorities": pd.read_csv(root / "exports" / "authorities.csv", keep_default_na=False),
        "selection": _json(root / "exports" / "model_selection.json"),
        "ranking": pd.read_csv(root / "report" / "rule_ranking.csv"),
        "ledger": events,
        "record": record.read_text(encoding="utf-8"),
        "report": (root / "national_report_zh.md").read_text(encoding="utf-8"),
    }


def pick(contrasts: pd.DataFrame, name: str, contrast: str, family: str = PRIMARY_FAMILY, capacity: int = CAPACITY,
         threshold: int = THRESHOLD) -> pd.Series:
    """The one stored row of a contrast in an analysis set."""
    match = contrasts.loc[contrasts["set"].eq(name) & contrasts["contrast"].eq(contrast) & contrasts["family"].eq(family)
                          & contrasts["capacity_percent"].eq(capacity) & contrasts["sap_below"].eq(threshold)]
    if len(match) != 1:
        raise ValueError(f"contrast {name}/{contrast}/{family}/{capacity}/{threshold} is not unique")
    return match.iloc[0]


def check_primary(data: Mapping[str, Any], expected: Mapping[str, Mapping[str, int]] | None = PRIMARY_EXPECTED) -> list[dict]:
    """The three registered rows agree between the summary and the contrast table, and with ``expected`` when given."""
    rows = []
    for name, (arm, reference) in CONTRASTS.items():
        stored = data["summary"]["hypotheses"][name]
        row = pick(data["contrasts"], name, name)
        if (row["arm"], row["reference"]) != (arm, reference) or (stored["arm"], stored["reference"]) != (arm, reference):
            raise ValueError(f"{name}: unexpected strategies")
        for key in ("authorities", "nominations", "found_a", "found_b", "found_difference", "found_lo", "found_hi"):
            if not np.isclose(float(row[key]), float(stored[key]), rtol=0, atol=1e-9):
                raise ValueError(f"{name}: {key} differs between the summary and the contrast table")
        if int(row["found_a"]) - int(row["found_b"]) != int(row["found_difference"]):
            raise ValueError(f"{name}: the difference is not the difference of the two counts")
        line = {"hypothesis": name, "found_a": int(row["found_a"]), "found_b": int(row["found_b"]),
                "difference": int(row["found_difference"]), "low": int(round(float(row["found_lo"]))),
                "high": int(round(float(row["found_hi"]))), "met": bool(stored["met"])}
        if expected is not None and {key: line[key] for key in expected[name]} != dict(expected[name]):
            raise ValueError(f"{name}: the stored primary row is not the reported one")
        rows.append(line)
    return rows


# ---------------------------------------------------------------------------
# Derived frames (arithmetic on stored aggregates only)
# ---------------------------------------------------------------------------


def set_members(data: Mapping[str, Any], name: str) -> list[str]:
    return list(data["freeze"]["analysis_sets"][name])


def report_building_groups(report: str) -> list[list[int]]:
    """Authorities, development dwellings, candidates, final dwellings and building groups of the report's six sets."""
    rows = base.report_table(report, SAMPLE_HEADING)
    if len(rows) != len(SET_ORDER):
        raise ValueError("the stored report's sample table does not list the six analysis sets")
    return [[int(cell.replace(",", "")) for cell in row[1:6]] for row in rows]


def sets_frame(data: Mapping[str, Any]) -> pd.DataFrame:
    """The analysis sets: authority counts and dwellings from the stored tables, building groups from the report."""
    authorities = data["authorities"].set_index("authority")
    strata, contrasts = data["strata"], data["contrasts"]
    reported = report_building_groups(data["report"])
    lines = []
    for number, name in enumerate(SET_ORDER):
        members = set_members(data, name)
        if name in ("primary", "previously_read"):
            block = strata.loc[strata["set"].eq(name) & strata["stratum"].eq("all") & strata["model"].eq(CARRY)
                               & strata["capacity_percent"].eq(CAPACITY)].set_index("sap_below")
            final, low = int(block.loc[THRESHOLD, "dwellings"]), {t: int(block.loc[t, "low_total"]) for t in THRESHOLDS}
        else:
            contrast = "shared_vs_register" if name == "no_local_model" else name
            picked = {t: pick(contrasts, name, contrast, threshold=t) for t in THRESHOLDS}
            final, low = int(picked[THRESHOLD]["dwellings"]), {t: int(picked[t]["low_total"]) for t in THRESHOLDS}
        line = {"set": name, "authorities": len(members),
                "development_dwellings": int(authorities.loc[members, "pool_dwellings"].sum()),
                "test_candidates": int(authorities.loc[members, "test_dwellings"].sum()),
                "test_dwellings": final, "building_groups": reported[number][4],
                "later_below_55": low[55], "share_below_55": low[55] / final, "share_below_69": low[69] / final}
        if [line["authorities"], line["development_dwellings"], line["test_candidates"], line["test_dwellings"]] \
                != reported[number][:4]:
            raise ValueError(f"{name}: the stored tables and the stored report give different set sizes")
        lines.append(line)
    return pd.DataFrame(lines)


def arms_frame(data: Mapping[str, Any]) -> pd.DataFrame:
    """Homes found and accuracy of every family and strategy over the N1 set at the primary capacity and threshold."""
    contrasts = data["contrasts"]
    scores = data["accuracy"].loc[data["accuracy"]["set"].eq("N1")].set_index("model")
    lines = []
    for family in FAMILIES:
        first = pick(contrasts, "N1", "N1", family)
        found = {CARRY: int(first["found_b"]), "global": int(first["found_a"]),
                 "separate": int(pick(contrasts, "N1", "separate_vs_global", family)["found_a"]),
                 "partial": int(pick(contrasts, "N1", "weights_vs_register", family)["found_a"]),
                 "shared": int(pick(contrasts, "N1", "shared_vs_register", family)["found_a"])}
        for strategy in STRATEGY_ORDER:
            model = CARRY if strategy == CARRY else f"{family}_{strategy}"
            lines.append({"family": family, "strategy": strategy, "authorities": int(first["authorities"]),
                          "dwellings": int(first["dwellings"]), "nominations": int(first["nominations"]),
                          "low_total": int(first["low_total"]), "found": found[strategy],
                          "recall": found[strategy] / int(first["low_total"]),
                          "hit_share": found[strategy] / int(first["nominations"]),
                          "mae": float(scores.loc[model, "mae"]), "rmse": float(scores.loc[model, "rmse"]),
                          "r2": float(scores.loc[model, "r2"])})
    frame = pd.DataFrame(lines)
    carried = frame.loc[frame["strategy"].eq(CARRY), ["found", "mae", "rmse", "r2"]].drop_duplicates()
    if len(carried) != 1:
        raise ValueError("the earlier rating must give one result whatever the family")
    return frame


def contrast_frame(data: Mapping[str, Any]) -> pd.DataFrame:
    """N1–N3 in their own sets for every family, capacity and threshold, with differences per 100 nominations."""
    lines = []
    for name in CONTRASTS:
        for family in FAMILIES:
            for threshold in THRESHOLDS:
                for capacity in CAPACITIES:
                    row = pick(data["contrasts"], name, name, family, capacity, threshold)
                    scale = 100.0 / float(row["nominations"])
                    per_100 = float(row["found_difference"]) * scale
                    if not np.isclose(per_100, float(row["difference_per_100_nominations"]), rtol=0, atol=1e-9):
                        raise ValueError(f"{name}: the stored difference per 100 nominations does not reproduce")
                    lines.append({"contrast": name, "family": family, "sap_below": threshold, "capacity_percent": capacity,
                                  "authorities": int(row["authorities"]), "nominations": int(row["nominations"]),
                                  "found_a": int(row["found_a"]), "found_b": int(row["found_b"]),
                                  "difference": int(row["found_difference"]), "low": float(row["found_lo"]),
                                  "high": float(row["found_hi"]), "per_100": per_100,
                                  "per_100_low": float(row["found_lo"]) * scale,
                                  "per_100_high": float(row["found_hi"]) * scale})
    return pd.DataFrame(lines)


def size_frame(data: Mapping[str, Any]) -> pd.DataFrame:
    """Shared minus local by development-pool class and overall; shared minus the earlier rating where registered."""
    lines = []
    plan = [("N3", "N3", "1,000-3,999"), ("local 4,000-7,999", "N3", "4,000-7,999"),
            ("local 8,000 and above", "N3", "8,000 and above"), ("N1", "N3", "All three classes"),
            ("no_local_model", "shared_vs_register", "below 1,000"), ("N1", "shared_vs_register", "1,000 and above")]
    for name, contrast, label in plan:
        row = pick(data["contrasts"], name, contrast)
        scale = 100.0 / float(row["nominations"])
        lines.append({"comparison": contrast, "set": name, "label": label, "authorities": int(row["authorities"]),
                      "nominations": int(row["nominations"]), "found_a": int(row["found_a"]), "found_b": int(row["found_b"]),
                      "difference": int(row["found_difference"]), "low": float(row["found_lo"]),
                      "high": float(row["found_hi"]), "per_100": float(row["found_difference"]) * scale,
                      "per_100_low": float(row["found_lo"]) * scale, "per_100_high": float(row["found_hi"]) * scale,
                      "mae_a": float(row["mae_a"]), "mae_b": float(row["mae_b"]),
                      "mae_difference": float(row["mae_difference"]), "mae_low": float(row["mae_lo"]),
                      "mae_high": float(row["mae_hi"])})
    return pd.DataFrame(lines)


def strata_frame(data: Mapping[str, Any], *, name: str = "primary") -> pd.DataFrame:
    """Homes found and recall by stratum under the earlier rating, the local model and the shared model."""
    strata = data["strata"]
    use = strata.loc[strata["set"].eq(name) & strata["capacity_percent"].eq(CAPACITY) & strata["sap_below"].eq(THRESHOLD)]
    lines = []
    for stratum in STRATUM_LABELS:
        block = use.loc[use["stratum"].eq(stratum)]
        levels = block.loc[block["model"].eq(CARRY)].sort_values("dwellings", ascending=False, kind="stable")["level"]
        for level in levels:
            rows = block.loc[block["level"].eq(level)].set_index("model")
            line = {"stratum": stratum, "level": level, "dwellings": int(rows.loc[CARRY, "dwellings"]),
                    "low_total": int(rows.loc[CARRY, "low_total"])}
            for strategy, model in ((CARRY, CARRY), ("global", f"{PRIMARY_FAMILY}_global"),
                                    ("shared", f"{PRIMARY_FAMILY}_shared")):
                key = "earlier" if strategy == CARRY else strategy
                if model in rows.index:
                    line[f"found_{key}"] = int(rows.loc[model, "found"])
                    line[f"recall_{key}"] = int(rows.loc[model, "found"]) / int(rows.loc[model, "low_total"])
                else:
                    line[f"found_{key}"], line[f"recall_{key}"] = np.nan, np.nan
            lines.append(line)
    return pd.DataFrame(lines)


def authority_distribution(data: Mapping[str, Any]) -> pd.DataFrame:
    """Distribution over reported primary authorities of each per-authority difference (as in the stored report)."""
    differences = data["differences"]
    shown = differences.loc[~differences["previously_read"].astype(str).str.lower().eq("true")
                            & differences["reported"].astype(str).str.lower().eq("true")]
    lines = []
    for name in CONTRASTS:
        values = pd.to_numeric(shown[f"{name}_difference"], errors="coerce")
        low = pd.to_numeric(shown[f"{name}_lo"], errors="coerce")
        high = pd.to_numeric(shown[f"{name}_hi"], errors="coerce")
        have = values.notna()
        if name in ("N2", "N3"):
            have &= shown["authority"].isin(set_members(data, name))
        kept = values[have]
        lines.append({"contrast": name, "authorities": int(have.sum()), "lower_quartile": float(kept.quantile(0.25)),
                      "median": float(kept.median()), "upper_quartile": float(kept.quantile(0.75)),
                      "minimum": float(kept.min()), "maximum": float(kept.max()), "positive": int((kept > 0).sum()),
                      "zero": int((kept == 0).sum()), "negative": int((kept < 0).sum()),
                      "interval_above_zero": int((low[have] > 0).sum()), "interval_below_zero": int((high[have] < 0).sum())})
    return pd.DataFrame(lines)


def previous_frame(data: Mapping[str, Any]) -> pd.DataFrame:
    """The four contrasts of the authorities whose later ratings earlier studies had read."""
    lines = []
    for name, contrast in (("previously_read N1", "N1"), ("previously_read N2", "N2"), ("previously_read", "N3"),
                           ("previously_read", "shared_vs_register")):
        row = pick(data["contrasts"], name, contrast)
        lines.append({"contrast": contrast, "authorities": int(row["authorities"]), "nominations": int(row["nominations"]),
                      "found_a": int(row["found_a"]), "found_b": int(row["found_b"]),
                      "difference": int(row["found_difference"]), "low": float(row["found_lo"]),
                      "high": float(row["found_hi"]), "mae_difference": float(row["mae_difference"]),
                      "mae_low": float(row["mae_lo"]), "mae_high": float(row["mae_hi"])})
    return pd.DataFrame(lines)


def rule_frame(data: Mapping[str, Any]) -> pd.DataFrame:
    """Ranking of the six-authority rule over the national cells, overall and by family; checked against the report."""
    ranking = data["ranking"]

    def line(label: str, part: pd.DataFrame) -> dict[str, Any]:
        helped = part["separate_minus_global_mae"].lt(0)
        score = float(roc_auc_score(helped, part["rule_probability"])) if helped.nunique() > 1 else float("nan")
        return {"family": label, "cells": len(part), "separate_more_accurate": int(helped.sum()),
                "share": float(helped.mean()), "auc": score}

    lines = [line("all", ranking)] + [line(family, ranking.loc[ranking["family"].eq(family)]) for family in FAMILIES]
    frame = pd.DataFrame(lines)
    manifest = data["manifest"]
    overall = frame.iloc[0]
    if int(overall["cells"]) != manifest["rule_cells"] or int(overall["separate_more_accurate"]) != manifest["rule_cells_helped"] \
            or not np.isclose(overall["auc"], manifest["rule_auc_descriptive"], rtol=0, atol=1e-12):
        raise ValueError("the rule ranking differs from the report manifest")
    return frame


def duration(seconds: float) -> str:
    minutes = int(round(float(seconds) / 60.0))
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


def _setting(family: str, parameters: Mapping[str, Any]) -> str:
    if family == "catboost":
        return f"depth {parameters['depth']}, L2 {float(parameters['l2_leaf_reg']):.1f}"
    if family == "xgboost":
        return f"depth {parameters['max_depth']}, minimum child weight {parameters['min_child_weight']}"
    if family == "random_forest":
        return f"leaf size {parameters['min_samples_leaf']}, {parameters['n_estimators']} trees"
    return f"alpha {float(parameters['alpha']):g}"


def fits_summary(data: Mapping[str, Any]) -> dict[str, Any]:
    """Shared fits, local fit counts, chosen weights and core-hours, from the selection record and the ledger.

    The execution record written before the forecasts were fixed states the same quantities; every statement found
    there is compared with the computed value.
    """
    selection, record = data["selection"], data["record"]
    shared = []
    for family in FAMILIES:
        receipt = selection["shared"][family]
        boosted = receipt["best_iteration"] is not None
        shared.append({"family": family, "fit_rows": int(receipt["fit_rows"]), "tune_rows": int(receipt["tune_rows"]),
                       "forecasts": int(receipt["predict_rows"]), "setting": _setting(family, receipt["selected_params"]),
                       "selected_round": int(receipt["best_iteration"]) + 1 if boosted else None,
                       "validation_mae": float(receipt["validation_mae"]), "seconds": float(receipt["seconds"]),
                       "fit_time": duration(receipt["seconds"])})
    jobs = pd.DataFrame([{"city": job["city"], "family": job["family"], "stage": job["stage"]} for job in selection["jobs"]])
    cells = pd.DataFrame(selection["cells"])
    per_family = jobs.groupby("family").size()
    cell_counts = cells.groupby(["family", "segment"]).size().unstack(fill_value=0)
    weights = cells.groupby(["family", "weight"]).size().unstack(fill_value=0)
    if per_family.nunique() != 1 or cell_counts.drop_duplicates().shape[0] != 1:
        raise ValueError("the families must have the same fit jobs and housing-type cells")
    local = {"authorities": int(jobs["city"].nunique()), "jobs": len(jobs), "jobs_per_family": int(per_family.iloc[0]),
             "final_fits": int(jobs["stage"].eq("final").sum()), "fold_fits": int(jobs["stage"].ne("final").sum()),
             "cells_per_family": int(cell_counts.iloc[0].sum()),
             "cells_by_type": {segment: int(cell_counts.iloc[0][segment]) for segment in cell_counts.columns},
             "weights": {family: {float(weight): int(weights.loc[family, weight]) for weight in weights.columns}
                         for family in FAMILIES}}
    by_kind = {event["kind"]: event["payload"] for event in data["ledger"]}
    done, timing = by_kind["fits_completed_and_exported"], by_kind["timing_diagnostic"]
    if done["local_fits"]["fit_jobs"] != local["jobs"] or done["local_fits"]["authorities"] != local["authorities"]:
        raise ValueError("the ledger and the selection record count different local fits")
    seconds = {"Preparation": done["preparation_core_seconds"], "Local fits": done["local_fits"]["core_seconds"],
               "Shared fits": sum(done["shared_core_seconds"].values()), "Timing check": timing["diagnostic_core_seconds"],
               "Export": done["export"]["core_seconds"]}
    hours = {stage: value / 3600.0 for stage, value in seconds.items()}
    before = re.search(rf"before it used {NUMBER}", record)
    checks: list[str] = []

    def stated(pattern: str, values: Sequence[Any], what: str) -> None:
        found = re.search(pattern, record)
        if found is None:
            return
        got = [group.replace(",", "") for group in found.groups()]
        if got != [str(value) for value in values]:
            raise ValueError(f"the execution record states other {what}: {got} against {list(values)}")
        checks.append(what)

    stated(rf"fitted {NUMBER} authorities in {NUMBER} jobs: {NUMBER} per family, {NUMBER} final fits and {NUMBER} fold fits",
           [local["authorities"], local["jobs"], local["jobs_per_family"], local["final_fits"], local["fold_fits"]],
           "local fit counts")
    stated(rf"in {NUMBER} authority-type cells per family \({NUMBER} House, {NUMBER} Flat\)",
           [local["cells_per_family"], local["cells_by_type"].get("House", 0), local["cells_by_type"].get("Flat", 0)],
           "housing-type cells")
    stated(rf"CatBoost chose the weights 0, 0\.1, 0\.25, 0\.5 and 1 in {NUMBER}, {NUMBER}, {NUMBER}, {NUMBER} and {NUMBER} cells",
           [local["weights"]["catboost"].get(weight, 0) for weight in (0.0, 0.1, 0.25, 0.5, 1.0)], "CatBoost weights")
    stated(rf"core-hours: preparation {NUMBER}, local fits {NUMBER}, shared fits {NUMBER}, "
           rf"the timing diagnostic {NUMBER} and the export {NUMBER}",
           [f"{hours['Preparation']:.0f}", f"{hours['Local fits']:.0f}", f"{hours['Shared fits']:.0f}",
            f"{hours['Timing check']:.0f}", f"{hours['Export']:.1f}"], "core-hours by stage")
    # The check made between fixing the forecasts and reading the later ratings is costed only in the stored report.
    checked = re.search(rf"{REPORT_CHECK_HOURS} {NUMBER}", data["report"])
    if checked is not None:
        hours["Check before the read"] = float(checked.group(1).replace(",", ""))
    total = re.search(rf"{REPORT_TOTAL_HOURS[0]} {NUMBER} {REPORT_TOTAL_HOURS[1]}", data["report"])
    if total is not None:
        if total.group(1).replace(",", "") != f"{sum(hours.values()):.0f}":
            raise ValueError("the stored report states another total of core-hours")
        checks.append("report total of core-hours")
    for row in shared:
        line = next((text for text in record.splitlines() if text.startswith(f"| {FAMILY_LABELS[row['family']]} |")
                     and "min |" in text), None)
        if line is None:
            continue
        if f"{row['validation_mae']:.3f}" not in line or row["fit_time"] not in line or row["setting"] not in line:
            raise ValueError(f"the execution record states another shared {row['family']} fit")
        checks.append(f"shared {row['family']}")
    return {"shared": shared, "local": local, "core_hours": hours, "core_hours_total": sum(hours.values()),
            "core_hours_before_decision": float(before.group(1).replace(",", "")) if before else None,
            "record_statements_checked": checks}


def authority_frame(data: Mapping[str, Any]) -> pd.DataFrame:
    """One row per authority: pool, final test dwellings, later low-rated share and the shared-minus-local difference."""
    screening = data["screening"]
    one = screening.loc[screening["capacity_percent"].eq(CAPACITY) & screening["sap_below"].eq(THRESHOLD)]
    carried = one.loc[one["model"].eq(CARRY)].set_index("authority")
    found = one.pivot(index="authority", columns="model", values="found")
    frame = data["authorities"].set_index("authority")[["label", "region", "country", "local_model", "size_class",
                                                        "pool_dwellings"]].copy()
    frame["previously_read"] = frame.index.isin(data["freeze"]["previously_read"])
    frame["test_dwellings"] = carried["dwellings"].reindex(frame.index)
    frame["later_below_55"] = carried["low_total"].reindex(frame.index)
    frame["nominations"] = carried["nominated"].reindex(frame.index)
    frame["share_below_55"] = frame["later_below_55"] / frame["test_dwellings"]
    frame["reported"] = frame["test_dwellings"].ge(MIN_REPORTED)
    for strategy in ("global", "shared"):
        column = f"{PRIMARY_FAMILY}_{strategy}"
        frame[f"found_{strategy}"] = found[column].reindex(frame.index) if column in found else np.nan
    frame["found_earlier"] = found[CARRY].reindex(frame.index)
    frame["shared_minus_local"] = frame["found_shared"] - frame["found_global"]
    frame["shared_minus_local_per_100"] = 100.0 * frame["shared_minus_local"] / frame["nominations"]
    if frame["test_dwellings"].isna().any():
        raise ValueError("an authority has no screening row")
    stored = data["differences"].set_index("authority")
    stored_n3 = pd.to_numeric(stored["N3_difference"], errors="coerce").reindex(frame.index)
    both = stored_n3.notna() & frame["shared_minus_local"].notna()
    if not np.array_equal(stored_n3[both].to_numpy(), frame.loc[both, "shared_minus_local"].to_numpy()):
        raise ValueError("per-authority differences do not reproduce the stored ones")
    return frame.reset_index()


def class_frame(data: Mapping[str, Any]) -> pd.DataFrame:
    """Authorities and final test dwellings per development-pool class, primary and previously read apart."""
    frame = authority_frame(data)
    grouped = frame.groupby(["size_class", "previously_read"]).agg(authorities=("authority", "size"),
                                                                   test_dwellings=("test_dwellings", "sum")).reset_index()
    strata = data["strata"]
    for row in grouped.itertuples(index=False):
        name = "previously_read" if row.previously_read else "primary"
        stored = strata.loc[strata["set"].eq(name) & strata["stratum"].eq("size_class") & strata["level"].eq(row.size_class)
                            & strata["model"].eq(CARRY) & strata["capacity_percent"].eq(CAPACITY)
                            & strata["sap_below"].eq(THRESHOLD), "dwellings"]
        if len(stored) != 1 or int(stored.iloc[0]) != int(row.test_dwellings):
            raise ValueError(f"{name}, {row.size_class}: dwellings differ from the stored stratum")
    return grouped


# ---------------------------------------------------------------------------
# LaTeX tables
# ---------------------------------------------------------------------------


def whole(value: float) -> str:
    return f"{int(round(float(value))):,}"


def signed_whole(value: float) -> str:
    number = int(round(float(value)))
    body = f"{abs(number):,}".replace(",", "{,}")
    return f"${{+}}{body}$" if number > 0 else (f"$-{body}$" if number < 0 else "$0$")


def signed_decimal(value: float, digits: int = 2) -> str:
    return si.signed(float(value), digits)


def interval(low: float, high: float, digits: int | None = None) -> str:
    if digits is None:
        return f"{signed_whole(low)} to {signed_whole(high)}"
    return f"{signed_decimal(low, digits)} to {signed_decimal(high, digits)}"


def percent(value: float, digits: int = 1) -> str:
    return "--" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{100 * float(value):.{digits}f}"


def contrast_tex(name: str) -> str:
    return CONTRAST_TEXT[name].replace(" − ", " $-$ ")


def table_hypotheses(data: Mapping[str, Any]) -> str:
    """Main-text table of the three registered hypotheses, one column each (tabular only).

    Ten quantities for three hypotheses do not fit the text width as columns at a readable size, so the hypotheses
    are the columns and the quantities the rows.
    """
    hypotheses = data["summary"]["hypotheses"]
    names = list(CONTRASTS)

    def line(label: str, cells: Sequence[Any]) -> str:
        return "  " + " & ".join([label, *(str(cell) for cell in cells)]) + " \\\\"

    def each(key: str, style=whole) -> list[str]:
        return [style(hypotheses[name][key]) for name in names]

    criteria = [f"interval within $\\pm${whole(hypotheses[name]['margin_hits'])}" if name == "N2" else "interval above 0"
                for name in names]
    lines = ["\\begin{tabular}{@{}l" + "c" * len(names) + "@{}}", "  \\toprule", line("", names), "  \\midrule",
             line("First strategy", [STRATEGY_LABELS[hypotheses[name]["arm"]] for name in names]),
             line("Second strategy", [STRATEGY_LABELS[hypotheses[name]["reference"]] for name in names]),
             line("Authorities", each("authorities")), line("Nominations", each("nominations")),
             line("Homes found, first strategy", each("found_a")), line("Homes found, second strategy", each("found_b")),
             line("Difference (first $-$ second)", each("found_difference", signed_whole)),
             line("95\\% interval", [interval(hypotheses[name]["found_lo"], hypotheses[name]["found_hi"]) for name in names]),
             line("Difference per 100 nominations", each("difference_per_100_nominations", signed_decimal)),
             "  \\addlinespace", line("Criterion", criteria),
             line("Result", ["met" if hypotheses[name]["met"] else "not met" for name in names]),
             "  \\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def table_sets(data: Mapping[str, Any]) -> str:
    frame = sets_frame(data)
    rows = [[SET_LABELS[row.set], row.authorities, whole(row.development_dwellings), whole(row.test_candidates),
             whole(row.test_dwellings), whole(row.building_groups), whole(row.later_below_55), percent(row.share_below_55),
             percent(row.share_below_69)] for row in frame.itertuples(index=False)]
    access = data["access"]
    caption = ("Analysis sets of the national study. Development dwellings are the cleaned development pools; test "
               "candidates are the paired dwellings whose later certificate was requested, and final test dwellings those "
               f"whose later certificate passed the quality checks ({whole(access['accepted'])} of "
               f"{whole(access['rows_requested'])} over all {len(data['authorities'])} authorities). Building groups and the "
               "last three columns refer to the final test dwellings; a later SAP below 55 is a rating of E to G and "
               "below 69 a rating below C. The sets N1 to N3 are subsets of the primary set.")
    return si.tabular("@{}lrrrrrrrr@{}", ["Set", "Auth.", "dwellings", "candidates", "dwellings", "groups", "below 55",
                                          "(\\%)", "(\\%)"], rows, caption=caption, label="tab:si-national-sets",
                      size="\\footnotesize", tabcolsep="3pt", group_rule=[1, 4],
                      header_extra=["& & Development & Test & Final test & Building & Later & Below 55 & Below 69 \\\\"])


def table_arms(data: Mapping[str, Any]) -> str:
    frame = arms_frame(data)
    first = frame.iloc[0]
    rows, groups = [], []
    carried = frame.loc[frame["strategy"].eq(CARRY)].iloc[0]
    rows.append(["--", STRATEGY_LABELS[CARRY], whole(carried["found"]), percent(carried["hit_share"]), percent(carried["recall"]),
                 f"{carried['mae']:.3f}", f"{carried['rmse']:.3f}", si.signed(carried["r2"])])
    for family in FAMILIES:
        groups.append(len(rows))
        for strategy in STRATEGY_ORDER[1:]:
            row = frame.loc[frame["family"].eq(family) & frame["strategy"].eq(strategy)].iloc[0]
            rows.append([FAMILY_LABELS[family] if strategy == "global" else "", STRATEGY_LABELS[strategy], whole(row["found"]),
                         percent(row["hit_share"]), percent(row["recall"]), f"{row['mae']:.3f}", f"{row['rmse']:.3f}",
                         si.signed(row["r2"])])
    caption = (f"Screening and accuracy of every strategy over the {int(first['authorities'])} authorities with a local "
               f"model ({whole(first['dwellings'])} test dwellings, {whole(first['low_total'])} later rated E to G). Homes "
               f"found are the later E--G dwellings among the {whole(first['nominations'])} nominations at 10\\% capacity; "
               "the share is homes found per nomination and the recall homes found per later E--G dwelling. MAE and RMSE "
               "are in SAP points over all test dwellings. Separate by type fits each eligible housing type alone, and "
               "type weights uses the borrowing weight chosen for each eligible type; other types take the local model.")
    return si.tabular("@{}llrrrrrr@{}", ["Family", "Strategy", "Homes found", "Share (\\%)", "Recall (\\%)", "MAE", "RMSE",
                                         "$R^2$"], rows, caption=caption, label="tab:si-national-arms", size="\\footnotesize",
                      group_rule=groups)


def table_contrasts(data: Mapping[str, Any]) -> str:
    frame = contrast_frame(data)
    sizes = {name: int(frame.loc[frame["contrast"].eq(name), "authorities"].iloc[0]) for name in CONTRASTS}
    rows, groups = [], []
    for name in CONTRASTS:
        groups.append(len(rows))
        rows.append([f"\\multicolumn{{9}}{{@{{}}l}}{{{name}: {contrast_tex(name)} ({sizes[name]} authorities)}}"])
        for family in FAMILIES:
            if family != FAMILIES[0]:
                groups.append(len(rows))
            block = frame.loc[frame["contrast"].eq(name) & frame["family"].eq(family)]
            for number, row in enumerate(block.itertuples(index=False)):
                rows.append([FAMILY_LABELS[family] if number == 0 else "", row.sap_below, row.capacity_percent,
                             whole(row.nominations), whole(row.found_a), whole(row.found_b), signed_whole(row.difference),
                             interval(row.low, row.high), signed_decimal(row.per_100)])
    caption = ("The three registered comparisons for the four families at every capacity and for both thresholds of the "
               "later SAP, each over its own set of authorities. Homes found are given for the first and the second "
               "strategy of the comparison; intervals are 95\\% percentile intervals from 1,000 paired building-group "
               "resamples. The registered verdicts concern CatBoost at 10\\% capacity and a later SAP below 55.")
    return si.longtable("@{}lrrrrrrlr@{}", ["Family", "below", "(\\%)", "Nominations", "first", "second", "Difference",
                                            "95\\% interval", "nominations"], rows, caption=caption,
                        label="tab:si-national-contrasts", group_rule=groups, tabcolsep="5pt",
                        header_extra=["& SAP & Capacity & & \\multicolumn{2}{c}{Homes found} & & & Per 100 \\\\"])


def table_size(data: Mapping[str, Any]) -> str:
    frame = size_frame(data)
    rows, groups = [], []
    for comparison in ("N3", "shared_vs_register"):
        groups.append(len(rows))
        rows.append([f"\\multicolumn{{9}}{{@{{}}l}}{{{contrast_tex(comparison)}}}"])
        for row in frame.loc[frame["comparison"].eq(comparison)].itertuples(index=False):
            label = SIZE_LABELS.get(row.label, row.label).replace("–", "--")
            rows.append([label, row.authorities, whole(row.nominations), whole(row.found_a), whole(row.found_b),
                         f"{signed_whole(row.difference)} ({interval(row.low, row.high)})", f"{row.mae_a:.3f}",
                         f"{row.mae_b:.3f}", f"{si.signed(row.mae_difference)} ({interval(row.mae_low, row.mae_high, 3)})"])
    caption = ("The shared model against the local model by the size of the authority's development pool, and against "
               "the earlier rating, for CatBoost at 10\\% capacity and a later SAP below 55. Homes found and MAE (SAP "
               "points) are given for the first and the second strategy of each comparison, with the difference and its "
               "95\\% interval. Only the class of 1,000--3,999 dwellings carries a registered verdict (N3). The three "
               "authorities with a development pool below 1,000 dwellings have no local model.")
    return si.tabular("@{}lrrrrlrrl@{}", ["Development pool", "Auth.", "Nomin.", "First", "Second", "Difference (95\\% interval)",
                                          "First", "Second", "Difference (95\\% interval)"], rows, caption=caption,
                      label="tab:si-national-size", size="\\scriptsize", tabcolsep="3pt", group_rule=groups,
                      header_extra=["& & & \\multicolumn{3}{c}{Homes found} & \\multicolumn{3}{c}{MAE} \\\\",
                                    "\\cmidrule(lr){4-6} \\cmidrule(l){7-9}"])


def level_tex(level: str) -> str:
    return si.tex_escape(LEVEL_LABELS.get(level, level)).replace("–", "--")


def table_strata(data: Mapping[str, Any]) -> str:
    frame = strata_frame(data)
    rows, groups = [], []
    for stratum, label in STRATUM_LABELS.items():
        groups.append(len(rows))
        rows.append([f"\\multicolumn{{9}}{{@{{}}l}}{{{label}}}"])
        for row in frame.loc[frame["stratum"].eq(stratum)].itertuples(index=False):
            cells = [f"\\quad {level_tex(row.level)}", whole(row.dwellings), whole(row.low_total)]
            for key in ("earlier", "global", "shared"):
                found, recall = getattr(row, f"found_{key}"), getattr(row, f"recall_{key}")
                cells += ["--", "--"] if np.isnan(found) else [whole(found), percent(recall)]
            rows.append(cells)
    caption = ("Homes found by stratum in the primary set, for CatBoost at 10\\% capacity and a later SAP below 55. "
               "Nominations are allocated within each authority over all its test dwellings, and the table counts the "
               "later E--G dwellings found in each stratum, with the recall in per cent of the stratum's later E--G "
               "dwellings. The local model's columns leave out the three authorities without a local model. Housing type "
               "and tenure are those of the earlier certificate; assessments lodged from 15 June 2025 use RdSAP~10.")
    return si.tabular("@{}lrrrrrrrr@{}", ["Stratum and level", "dwellings", "below 55", "Found", "Recall", "Found", "Recall",
                                          "Found", "Recall"], rows, caption=caption, label="tab:si-national-strata",
                      size="\\footnotesize", tabcolsep="5pt", group_rule=groups,
                      header_extra=["& Test & Later & \\multicolumn{2}{c}{Earlier rating} & \\multicolumn{2}{c}{Local model} "
                                    "& \\multicolumn{2}{c}{Shared model} \\\\",
                                    "\\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(l){8-9}"])


def table_authorities(data: Mapping[str, Any]) -> str:
    frame = authority_distribution(data)
    rows = [[f"{row.contrast}: {contrast_tex(row.contrast)}", row.authorities, signed_whole(row.lower_quartile),
             signed_whole(row.median), signed_whole(row.upper_quartile), signed_whole(row.minimum), signed_whole(row.maximum),
             row.positive, row.zero, row.negative, row.interval_above_zero, row.interval_below_zero]
            for row in frame.itertuples(index=False)]
    caption = ("Distribution over authorities of the per-authority difference in homes found (CatBoost, 10\\% capacity, "
               f"later SAP below 55), for the primary authorities with at least {MIN_REPORTED} test dwellings. Q1 and Q3 are "
               "the lower and upper quartiles. The next three columns count the authorities whose difference is positive, "
               "zero or negative, and the last two those whose own 95\\% interval lies wholly above or below zero.")
    return si.tabular("@{}lrrrrrrrrrrr@{}", ["Comparison", "Auth.", "Q1", "Median", "Q3", "Min.", "Max.", "$>0$",
                                             "$=0$", "$<0$", "$>0$", "$<0$"], rows, caption=caption,
                      label="tab:si-national-authorities", size="\\footnotesize", tabcolsep="3.5pt",
                      header_extra=["& & \\multicolumn{5}{c}{Difference in homes found} & \\multicolumn{3}{c}{Difference} "
                                    "& \\multicolumn{2}{c}{Interval wholly} \\\\",
                                    "\\cmidrule(lr){3-7} \\cmidrule(lr){8-10} \\cmidrule(l){11-12}"])


def table_previous(data: Mapping[str, Any]) -> str:
    frame = previous_frame(data)
    if frame["authorities"].nunique() != 1 or frame["nominations"].nunique() != 1:
        raise ValueError("the four comparisons of the previously read authorities must share one set")
    rows = [[contrast_tex(row.contrast), whole(row.found_a), whole(row.found_b),
             f"{signed_whole(row.difference)} ({interval(row.low, row.high)})",
             f"{si.signed(row.mae_difference)} ({interval(row.mae_low, row.mae_high, 3)})"]
            for row in frame.itertuples(index=False)]
    count = int(frame["authorities"].iloc[0])
    caption = (f"The {NUMBER_WORDS.get(count, count)} authorities whose later ratings earlier studies had read "
               "(Westminster, Bristol, Manchester, Liverpool, Birmingham, Solihull, Leeds and Brighton and Hove), for "
               f"CatBoost at 10\\% capacity ({whole(frame['nominations'].iloc[0])} nominations) and a later SAP below 55. "
               "They are reported apart and enter no primary estimate. Homes found are given for the first and the second "
               "strategy, with the difference and its 95\\% interval; the last column is the difference in MAE (SAP "
               "points) with its 95\\% interval.")
    return si.tabular("@{}lrrll@{}", ["Comparison", "First", "Second", "Difference (95\\% interval)",
                                      "Difference in MAE (95\\% interval)"], rows, caption=caption,
                      label="tab:si-national-previous", size="\\footnotesize",
                      header_extra=["& \\multicolumn{3}{c}{Homes found} & \\\\", "\\cmidrule(lr){2-4}"])


def table_rule(data: Mapping[str, Any]) -> str:
    frame = rule_frame(data)
    rows = [["All four families" if row.family == "all" else FAMILY_LABELS[row.family], whole(row.cells),
             whole(row.separate_more_accurate), percent(row.share), f"{row.auc:.3f}"] for row in frame.itertuples(index=False)]
    caption = ("Ranking by the six-authority decision rule of the national housing-type cells: every authority, eligible "
               "housing type (House or Flat) and family. A cell counts as favouring separation when the separate fit has "
               "the lower MAE on the test dwellings of that type. The rule scored each cell before the later ratings were "
               "read; the ranking is descriptive and was computed after they were read.")
    return si.tabular("@{}lrrrr@{}", ["Family", "Cells", "Separate fit more accurate", "Share (\\%)", "AUC"], rows,
                      caption=caption, label="tab:si-national-rule", group_rule=[1])


def table_fits(data: Mapping[str, Any]) -> str:
    summary = fits_summary(data)
    local, shared = summary["local"], summary["shared"]
    weights = sorted({weight for family in FAMILIES for weight in local["weights"][family]})
    types = ", ".join(f"{count} {segment}" for segment, count in sorted(local["cells_by_type"].items(), reverse=True))
    before = summary["core_hours_before_decision"]
    caption = (f"Fits of the national study. Each shared model was fitted once on {whole(shared[0]['fit_rows'])} dwellings of "
               f"all authorities, tuned on {whole(shared[0]['tune_rows'])} and applied to {whole(shared[0]['forecasts'])} test "
               "candidates, on 16 cores. The boosted shared models selected the last of the 2,000 registered rounds. Local "
               f"fits covered {local['authorities']} authorities in {whole(local['jobs'])} fit jobs "
               f"({whole(local['jobs_per_family'])} per family; {whole(local['final_fits'])} final fits and "
               f"{whole(local['fold_fits'])} fold fits), and a borrowing weight was chosen in {local['cells_per_family']} "
               f"authority--type cells per family ({types}). Core-hours are those of the cluster jobs after the decision to "
               "proceed" + (f"; the split of the archive and the pairing before it used {before:g}." if before is not None
                            else "."))
    lines = ["\\begin{table}[!htbp]", "  \\centering", f"  \\caption{{{caption}}}", "  \\label{tab:si-national-fits}",
             "  \\footnotesize", "  \\begin{tabular}{@{}llrrr@{}}", "    \\toprule",
             "    Shared model & Selected setting & Selected round & Validation MAE & Fit time \\\\", "    \\midrule"]
    for row in shared:
        selected = whole(row["selected_round"]) if row["selected_round"] is not None else "--"
        lines.append(f"    {FAMILY_LABELS[row['family']]} & {row['setting']} & {selected} & {row['validation_mae']:.3f} "
                     f"& {row['fit_time']} \\\\")
    lines += ["    \\bottomrule", "  \\end{tabular}", "", "  \\vspace{1.5ex}",
              "  \\begin{tabular}{@{}l*{" + str(len(weights)) + "}{>{\\raggedleft\\arraybackslash}p{1.25cm}}@{}}",
              "    \\toprule",
              f"    & \\multicolumn{{{len(weights)}}}{{c}}{{Cells by chosen weight on other housing types}} \\\\",
              f"    \\cmidrule(l){{2-{len(weights) + 1}}}",
              "    Local model & " + " & ".join(f"{weight:g}" for weight in weights) + " \\\\", "    \\midrule"]
    for family in FAMILIES:
        lines.append(f"    {FAMILY_LABELS[family]} & "
                     + " & ".join(str(local["weights"][family].get(weight, 0)) for weight in weights) + " \\\\")
    stages = list(summary["core_hours"].items())
    lines += ["    \\bottomrule", "  \\end{tabular}", "", "  \\vspace{1.5ex}",
              "  \\begin{tabular}{@{}l" + "r" * (len(stages) + 1) + "@{}}", "    \\toprule",
              "    & " + " & ".join(stage for stage, _ in stages) + " & Total \\\\", "    \\midrule",
              "    Core-hours & " + " & ".join(f"{value:,.0f}" if value >= 10 else f"{value:.1f}" for _, value in stages)
              + f" & {summary['core_hours_total']:,.0f} \\\\", "    \\bottomrule", "  \\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def _stamp(text: str, seconds: bool = False) -> str:
    moment = datetime.fromisoformat(text).astimezone(timezone.utc)
    return moment.strftime("%Y-%m-%d %H:%M:%S" if seconds else "%Y-%m-%d %H:%M")


def record_rows(events: Sequence[Mapping[str, Any]]) -> list[list[str]]:
    """One line per ledger event, worded from its stored payload."""
    def describe(event: Mapping[str, Any]) -> str:
        kind, payload = event["kind"], event["payload"]
        if kind == "intake":
            return (f"Register archive recorded ({whole(payload['bytes'])} bytes, {payload['certificate_members']} yearly "
                    "certificate files) and copied to the cluster; no rating read")
        if kind == "approval":
            return "Registration approved by the authors, every default unchanged"
        if kind == "key_pair":
            return "Encryption key pair created; the private key stays off the cluster"
        if kind == "split_submitted":
            return "Split of the archive submitted, with ratings lodged from 1 October 2023 written only as ciphertext"
        if kind == "split_verified":
            return (f"Split verified: {whole(payload['certificate_rows'])} certificates, {whole(payload['sealed_later_rows'])} "
                    f"of them later certificates held only as ciphertext, {payload['authority_codes']} authority codes")
        if kind == "archive_sealed":
            return "Cluster copy of the archive replaced by its ciphertext"
        if kind == "pairs_submitted":
            return f"Pairing of earlier and later certificates submitted for {payload['array_tasks']} authorities"
        if kind == "preflight_reported":
            return f"Pairs, roles and analysis sets counted for {payload['authorities']} authorities and reported; no rating read"
        if kind == "go_decision":
            return "Decision to proceed recorded after the report of the counts"
        if kind == "preparation_and_fits_submitted":
            return (f"Earlier certificates of {whole(payload['historical_ratings_read'])} pairs and the follow-up ratings of "
                    f"{whole(payload['development_ratings_read'])} development pairs read and cleaned; fits submitted")
        if kind == "timing_diagnostic":
            return "Timing check of the shared XGBoost and Random Forest fits; no forecast or registered output written"
        if kind == "fits_completed_and_exported":
            return (f"Fits complete ({whole(payload['local_fits']['fit_jobs'])} local fit jobs and four shared models) and "
                    "forecasts exported")
        if kind == "freeze":
            return (f"Forecasts of {whole(payload['test_dwellings'])} test dwellings, the analysis sets, the code and the "
                    "protocol recorded with their SHA-256 hashes")
        if kind == "followup_presence_check":
            return (f"Check from certificate numbers and lodgement dates that each of the {whole(payload['test_followups'])} "
                    "follow-up certificates occurs once among the later certificates; decryption call tested on a random file")
        if kind == "unsealing_started":
            return "Decryption of the later ratings started"
        if kind == "unsealing_completed":
            return (f"Later ratings read once: {whole(payload['rows_requested'])} certificates requested and "
                    f"{whole(payload['accepted'])} passed the quality checks")
        if kind == "evaluation":
            met = [name for name, value in payload["verdicts"].items() if value]
            return "Evaluation written; " + (", ".join(met) + " met" if met else "no hypothesis met")
        if kind == "report":
            return "Report written after its code reproduced the primary counts; descriptive ranking of the rule computed"
        raise ValueError(f"unknown ledger event {kind}")

    return [[str(event["index"]), _stamp(event["utc"]), describe(event)] for event in events]


def table_record(data: Mapping[str, Any]) -> str:
    rows = record_rows(data["ledger"])
    fixed, read = _stamp(data["freeze"]["frozen_at_utc"], True), _stamp(data["access"]["read_completed_utc"], True)
    caption = (f"Record of the national study: the {len(rows)} entries of its hash-chained ledger, in order. The forecasts "
               f"were fixed at {fixed} UTC and the read of the later ratings was complete at {read} UTC. Times are UTC; "
               "entries written together share a time.")
    return si.longtable("@{}rlp{0.74\\textwidth}@{}", ["Entry", "Time (UTC)", "Record"], rows, caption=caption,
                        label="tab:si-national-record")


def build_tables(data: Mapping[str, Any]) -> dict[str, str]:
    """Every fragment by file name: the main-text table and the ten SI tables."""
    tables = {
        MAIN_TABLE: table_hypotheses(data),
        "national_sets.tex": table_sets(data),
        "national_arms.tex": table_arms(data),
        "national_contrasts.tex": table_contrasts(data),
        "national_size.tex": table_size(data),
        "national_strata.tex": table_strata(data),
        "national_authorities.tex": table_authorities(data),
        "national_previous.tex": table_previous(data),
        "national_rule.tex": table_rule(data),
        "national_fits.tex": table_fits(data),
        "national_record.tex": table_record(data),
    }
    if set(tables) != {MAIN_TABLE, *SI_TABLES}:
        raise ValueError("the table list and the builders disagree")
    return tables


# ---------------------------------------------------------------------------
# Boundaries (drawn only)
# ---------------------------------------------------------------------------


def _ring_area_centroid(ring: np.ndarray) -> tuple[float, float, float]:
    x, y = ring[:-1, 0], ring[:-1, 1]
    x1, y1 = ring[1:, 0], ring[1:, 1]
    cross = x * y1 - x1 * y
    area = cross.sum() / 2.0
    if area == 0:
        return 0.0, float(x.mean()), float(y.mean())
    return abs(area), float(((x + x1) * cross).sum() / (6.0 * area)), float(((y + y1) * cross).sum() / (6.0 * area))


def read_boundaries(path: Path) -> dict[str, dict[str, Any]]:
    """Paths, centroids of the largest part and bounds of each authority, keyed by its code."""
    collection = _json(path)
    areas: dict[str, dict[str, Any]] = {}
    for feature in collection["features"]:
        code = next(value for key, value in feature["properties"].items() if key.startswith("LAD") and key.endswith("CD"))
        geometry = feature["geometry"]
        polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
        vertices, codes, best = [], [], (0.0, 0.0, 0.0)
        for polygon in polygons:
            for number, ring in enumerate(polygon):
                points = np.asarray(ring, dtype=float)[:, :2]
                vertices.append(points)
                codes += [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 2) + [MplPath.CLOSEPOLY]
                if number == 0:
                    best = max(best, _ring_area_centroid(points))
        stacked = np.concatenate(vertices)
        areas[code] = {"path": MplPath(stacked, codes), "centroid": (best[1], best[2]),
                       "bounds": (stacked[:, 0].min(), stacked[:, 1].min(), stacked[:, 0].max(), stacked[:, 1].max())}
    return areas


def draw_map(axis, areas: Mapping[str, Mapping[str, Any]], colors: Mapping[str, str], *, linewidth: float = 0.15) -> None:
    codes = sorted(areas)
    missing = [code for code in codes if code not in colors]
    if missing:
        raise ValueError(f"no value for the drawn authorities {missing[:5]}")
    collection = PatchCollection([PathPatch(areas[code]["path"]) for code in codes], facecolors=[colors[code] for code in codes],
                                 edgecolors="white", linewidths=linewidth, zorder=2)
    axis.add_collection(collection)
    axis.set_aspect("equal")
    axis.set_axis_off()


def share_class(value: float) -> int:
    return int(np.searchsorted(SHARE_EDGES, value, side="right"))


# ---------------------------------------------------------------------------
# Figure A: the national cohort
# ---------------------------------------------------------------------------

MAP_X = (80_000.0, 660_000.0)
MAP_Y = (0.0, 665_000.0)


def _maps(fig, left: float, bottom: float, height: float, areas, colors, rings: Sequence[str]) -> None:
    width = height * (MAP_X[1] - MAP_X[0]) / (MAP_Y[1] - MAP_Y[0])
    axis = base.axes_mm(fig, left, bottom, width, height)
    draw_map(axis, areas, colors)
    axis.set_xlim(*MAP_X)
    axis.set_ylim(*MAP_Y)
    london = [code for code in areas if code.startswith("E09")]
    if london:
        bounds = np.array([areas[code]["bounds"] for code in london])
        x0, y0, x1, y1 = bounds[:, 0].min(), bounds[:, 1].min(), bounds[:, 2].max(), bounds[:, 3].max()
        pad = 0.04 * (x1 - x0)
        x0, x1, y0, y1 = x0 - pad, x1 + pad, y0 - pad, y1 + pad
        axis.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="none", edgecolor=INK, lw=0.5, zorder=5))
        inset_width = 23.0
        inset_height = inset_width * (y1 - y0) / (x1 - x0)
        inset = base.axes_mm(fig, left + 0.8, bottom + height - inset_height - 4.2, inset_width, inset_height)
        draw_map(inset, areas, colors, linewidth=0.3)
        inset.set_xlim(x0, x1)
        inset.set_ylim(y0, y1)
        inset.add_patch(Rectangle((0, 0), 1, 1, transform=inset.transAxes, facecolor="none", edgecolor=INK, lw=0.5,
                                  zorder=6, clip_on=False))
        base.text_mm(fig, left + 0.8, bottom + height - 3.2, "London", fontsize=6.6, color=SOFT, va="baseline")
        for code in rings:
            if code in london:
                inset.scatter(*areas[code]["centroid"], s=20, facecolor="none", edgecolor=INK, linewidths=0.9, zorder=7)
    for code in rings:
        axis.scatter(*areas[code]["centroid"], s=15, facecolor="none", edgecolor=INK, linewidths=0.8, zorder=7)


def _swatches(fig, x: float, y: float, entries: Sequence[tuple[str, str]], *, gap: float = 2.2) -> float:
    """A row of colour swatches with labels, in millimetres; returns the x after the last label."""
    renderer = fig.canvas.get_renderer()
    w, h = fig.get_size_inches() * 25.4
    for color, label in entries:
        fig.add_artist(Rectangle((x / w, (y - 0.3) / h), 3.0 / w, 2.2 / h, facecolor=color, edgecolor="none",
                                 transform=fig.transFigure))
        text = base.text_mm(fig, x + 3.8, y, label, fontsize=6.6, va="baseline")
        x += 3.8 + text.get_window_extent(renderer).width / fig.dpi * 25.4 + gap
    return x


def figure_cohort(data: Mapping[str, Any], areas: Mapping[str, Mapping[str, Any]]):
    frame = authority_frame(data).set_index("authority")
    classes = class_frame(data)
    if set(areas) != set(frame.index):
        raise ValueError("the boundary codes differ from the study's authorities")
    fig = base.new_figure(137)
    fig.canvas.draw()
    rings = list(frame.index[frame["previously_read"]])
    map_bottom, map_height = 51.0, 79.0
    lefts = (5.0, 86.0)
    size_colors = {code: SIZE_COLORS[row.size_class] for code, row in frame.iterrows()}
    share_colors = {code: (SHARE_COLORS[share_class(row.share_below_55)] if row.reported else SMALL)
                    for code, row in frame.iterrows()}
    _maps(fig, lefts[0], map_bottom, map_height, areas, size_colors, rings)
    _maps(fig, lefts[1], map_bottom, map_height, areas, share_colors, [])
    base.panel(fig, lefts[0], 132.6, "a", "Homes in the development pool")
    base.panel(fig, lefts[1], 132.6, "b", "Test homes later rated E–G (%)")
    _swatches(fig, lefts[0], 46.2, [(SIZE_COLORS[name], SIZE_LABELS[name].replace("Below ", "<").replace(" and above", "+"))
                                    for name in SIZE_CLASSES])
    w, h = fig.get_size_inches() * 25.4
    fig.add_artist(Line2D([(lefts[0] + 1.5) / w], [(42.2 + 0.9) / h], marker="o", markersize=4.2, markerfacecolor="none",
                          markeredgecolor=INK, markeredgewidth=0.8, lw=0, transform=fig.transFigure))
    base.text_mm(fig, lefts[0] + 3.8, 42.2, f"Later ratings read in earlier studies ({len(rings)} authorities)", fontsize=6.6,
                 va="baseline")
    _swatches(fig, lefts[1], 46.2, list(zip(SHARE_COLORS, SHARE_LABELS)))
    _swatches(fig, lefts[1], 42.2, [(SMALL, f"Fewer than {MIN_REPORTED} test homes")])

    # c: the two windows
    base.panel(fig, 5.0, 33.2, "c", "Certificate pairs")
    timeline = base.axes_mm(fig, 24.0, 9.5, 56.0, 17.5)
    development = int(data["authorities"]["pool_dwellings"].sum())
    test = int(data["access"]["accepted"])
    periods = [("Development", 2020.75, 2023.75, development), ("Test", 2023.75, 2026.75, test)]
    for row, (label, forecast, end, count) in zip((1.0, 0.0), periods):
        timeline.barh(row, forecast - 2008.0, left=2008.0, height=0.52, color=PERIOD_LIGHT, lw=0, zorder=2)
        timeline.barh(row, end - forecast, left=forecast, height=0.52, color=PERIOD_DARK, lw=0, zorder=2)
        timeline.text(2008.35, row, f"{count:,} homes", fontsize=6.8, va="center", ha="left", zorder=3)
    timeline.set_xlim(2008.0, 2027.0)
    timeline.set_ylim(-0.55, 1.55)
    timeline.set_yticks([1.0, 0.0], ["Development", "Test"], fontsize=7)
    ticks = [2008.0, 2012.0, 2016.0, 2020.75, 2023.75, 2026.75]
    timeline.set_xticks(ticks, ["2008", "2012", "2016", "Oct\n2020", "Oct\n2023", "Sep\n2026"])
    timeline.tick_params(axis="y", length=0)
    timeline.spines["left"].set_visible(False)
    handles = [Patch(facecolor=PERIOD_LIGHT, edgecolor="none", label="Earlier certificate lodged"),
               Patch(facecolor=PERIOD_DARK, edgecolor="none", label="Reassessment lodged")]
    timeline.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False, handlelength=1.2,
                    handletextpad=0.4, columnspacing=1.2, fontsize=6.6, borderaxespad=0.2)

    # d: authorities and final test dwellings per class
    base.panel(fig, 86.0, 33.2, "d", "Authorities and test homes")
    rows = np.arange(len(SIZE_CLASSES))[::-1].astype(float)
    plotted: list[dict[str, Any]] = []
    panels = (("authorities", 106.0, 20.0, "Authorities", 1.0), ("test_dwellings", 131.0, 23.0, "Test homes (000s)", 1e-3))
    for column, left, width, label, scale in panels:
        axis = base.axes_mm(fig, left, 9.5, width, 17.5)
        longest = 0.0
        for row, name in zip(rows, SIZE_CLASSES):
            block = classes.loc[classes["size_class"].eq(name)].set_index("previously_read")
            primary = float(block.loc[False, column]) * scale if False in block.index else 0.0
            earlier = float(block.loc[True, column]) * scale if True in block.index else 0.0
            axis.barh(row, primary, height=0.58, color=SIZE_COLORS[name], lw=0, zorder=2)
            if earlier:
                axis.barh(row, earlier, left=primary, height=0.58, facecolor="white", edgecolor=SIZE_COLORS[name], lw=0.7,
                          hatch="////", zorder=2)
            text = f"{primary:,.0f}" if column == "authorities" else f"{primary:,.1f}"
            if earlier:
                text += f" + {earlier:,.0f}" if column == "authorities" else f" + {earlier:,.1f}"
            longest = max(longest, primary + earlier)
            axis.text(primary + earlier, row, " " + text, fontsize=6.6, va="center", ha="left", zorder=3)
            plotted.append({"panel": "d", "quantity": column, "size_class": name, "primary": primary / scale,
                            "read_in_earlier_studies": earlier / scale})
        axis.set_xlim(0, longest * 1.9)
        axis.set_ylim(-0.6, len(SIZE_CLASSES) - 0.4)
        axis.set_yticks(rows, [SIZE_LABELS[name] for name in SIZE_CLASSES] if column == "authorities" else [""] * len(rows),
                        fontsize=7)
        axis.tick_params(axis="y", length=0)
        axis.spines["left"].set_visible(False)
        axis.set_xlabel(label, labelpad=1.5)
        limit = axis.get_xlim()[1]
        axis.set_xticks([tick for tick in MaxNLocator(3).tick_values(0, limit) if 0 <= tick <= limit])
        base.grid(axis, "x")
    handles = [Patch(facecolor=SIZE_COLORS["4,000-7,999"], edgecolor="none", label="Primary set"),
               Patch(facecolor="white", edgecolor=SIZE_COLORS["4,000-7,999"], hatch="////", lw=0.7,
                     label="Read in earlier studies")]
    fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(157.0 / w, 28.2 / h), ncol=2, frameon=False,
               handlelength=1.3, handletextpad=0.4, columnspacing=1.0, fontsize=6.6, borderaxespad=0)

    source = frame.reset_index()[["authority", "label", "size_class", "previously_read", "pool_dwellings", "test_dwellings",
                                  "later_below_55", "share_below_55", "reported"]].copy()
    source["share_class"] = [SHARE_LABELS[share_class(value)] if shown else f"fewer than {MIN_REPORTED} test homes"
                             for value, shown in zip(source["share_below_55"], source["reported"])]
    source.insert(0, "panel", "a,b")
    windows = pd.DataFrame([{"panel": "c", "window": label.lower(), "earlier_certificate_before": "2020-10-01"
                             if label == "Development" else "2023-10-01",
                             "reassessment_from": "2020-10-01" if label == "Development" else "2023-10-01",
                             "reassessment_to": "2023-09-30" if label == "Development" else "2026-09-30",
                             "dwellings": count} for label, _, _, count in periods])
    return fig, pd.concat([source, windows, pd.DataFrame(plotted)], ignore_index=True)


# ---------------------------------------------------------------------------
# Figure B: screening results
# ---------------------------------------------------------------------------


def _groups(axis, names: Sequence[str], rows_per_group: int, labels: Sequence[str]) -> dict[str, np.ndarray]:
    """Row positions of stacked groups with a header line each; returns the positions by group."""
    positions, y = {}, 0.0
    for name, label in zip(names, labels):
        axis.text(0.0, y, label, transform=axis.get_yaxis_transform(), fontsize=6.8, va="center", ha="left", color=INK,
                  fontweight="bold", zorder=5, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
        positions[name] = y - 1.0 - np.arange(rows_per_group)
        y -= rows_per_group + 1.6
    axis.set_ylim(y + 0.9, 0.7)
    return positions


def figure_screening(data: Mapping[str, Any]):
    arms = arms_frame(data)
    contrasts = contrast_frame(data)
    primary = arms.loc[arms["family"].eq(PRIMARY_FAMILY)].set_index("strategy")
    fig = base.new_figure(110)
    plotted: list[dict[str, Any]] = []

    # a: homes found by strategy
    top = base.axes_mm(fig, 33.0, 79.0, 118.0, 22.0)
    rows = np.arange(len(STRATEGY_ORDER))[::-1].astype(float)
    for row, strategy in zip(rows, STRATEGY_ORDER):
        value = int(primary.loc[strategy, "found"])
        hatch = "////" if strategy == "partial" else None
        top.barh(row, value, height=0.62, facecolor=STRATEGY_COLORS[strategy] if hatch is None else "white",
                 edgecolor=STRATEGY_COLORS[strategy], lw=0.7 if hatch else 0, hatch=hatch, zorder=2)
        top.text(value, row, f"  {value:,}  ({100 * primary.loc[strategy, 'recall']:.1f}%)", fontsize=7, va="center",
                 ha="left", zorder=3)
        plotted.append({"panel": "a", "strategy": STRATEGY_LABELS[strategy], "family": PRIMARY_FAMILY,
                        "homes_found": value, "recall": float(primary.loc[strategy, "recall"]),
                        "later_low_rated": int(primary.loc[strategy, "low_total"]),
                        "nominations": int(primary.loc[strategy, "nominations"])})
    top.set_xlim(0, 11_800)
    top.set_ylim(-0.6, len(STRATEGY_ORDER) - 0.4)
    top.set_yticks(rows, [STRATEGY_LABELS[strategy] for strategy in STRATEGY_ORDER])
    top.set_xticks(np.arange(0, 10_001, 2_000), [f"{tick:,}" for tick in np.arange(0, 10_001, 2_000)])
    top.tick_params(axis="y", length=0)
    top.spines["left"].set_visible(False)
    base.grid(top, "x")
    first = primary.iloc[0]
    top.set_xlabel(f"Later E–G homes found among {int(first['nominations']):,} nominations "
                   f"(of {int(first['low_total']):,}; recall in brackets)", labelpad=1.5)
    base.panel(fig, 5.0, 104.2, "a", f"CatBoost, 10% capacity, {int(first['authorities'])} authorities")

    headers = [f"{name}  {CONTRAST_TEXT[name]}" for name in CONTRASTS]
    # b: the three comparisons by family
    left = base.axes_mm(fig, 33.0, 13.5, 47.0, 49.5)
    positions = _groups(left, list(CONTRASTS), len(FAMILIES), headers)
    base.zero_line(left)
    block = contrasts.loc[contrasts["capacity_percent"].eq(CAPACITY) & contrasts["sap_below"].eq(THRESHOLD)]
    ticks, labels = [], []
    for name in CONTRASTS:
        if name == "N2":
            left.add_patch(Rectangle((-1.0, positions[name][-1] - 0.5), 2.0, len(FAMILIES), facecolor=BAND, edgecolor="none",
                                     zorder=0))
        for y, family in zip(positions[name], FAMILIES):
            row = block.loc[block["contrast"].eq(name) & block["family"].eq(family)].iloc[0]
            main = family == PRIMARY_FAMILY
            left.plot([row["per_100_low"], row["per_100_high"]], [y, y], color=INK, lw=1.4 if main else 0.9,
                      solid_capstyle="butt", zorder=3)
            base.family_marker(left, [row["per_100"]], [y], family, size=30 if main else 22)
            ticks.append(y)
            labels.append(FAMILY_LABELS[family])
            plotted.append({"panel": "b", "comparison": name, "family": family, "capacity_percent": CAPACITY,
                            "sap_below": THRESHOLD, "per_100_nominations": float(row["per_100"]),
                            "low": float(row["per_100_low"]), "high": float(row["per_100_high"]),
                            "nominations": int(row["nominations"]), "authorities": int(row["authorities"])})
    left.set_yticks(ticks, labels)
    for tick, label in zip(left.get_yticklabels(), labels):
        tick.set_fontweight("bold" if label == FAMILY_LABELS[PRIMARY_FAMILY] else "normal")
    left.set_xlim(-1.3, 4.7)
    left.set_xticks([-1, 0, 1, 2, 3, 4], [base.minus(f"{tick}") for tick in (-1, 0, 1, 2, 3, 4)])
    left.tick_params(axis="y", length=0)
    left.spines["left"].set_visible(False)
    base.grid(left, "x")
    left.set_xlabel("Difference in homes found per 100 nominations", labelpad=1.5)
    base.panel(fig, 5.0, 67.0, "b", "Four families, 10% capacity, later SAP below 55")

    # c: capacities and thresholds, CatBoost
    right = base.axes_mm(fig, 98.0, 13.5, 57.0, 49.5)
    positions = _groups(right, list(CONTRASTS), len(CAPACITIES), list(CONTRASTS))
    base.zero_line(right)
    block = contrasts.loc[contrasts["family"].eq(PRIMARY_FAMILY)]
    ticks, labels = [], []
    for name in CONTRASTS:
        if name == "N2":
            right.add_patch(Rectangle((-1.0, positions[name][-1] - 0.5), 2.0, len(CAPACITIES), facecolor=BAND,
                                      edgecolor="none", zorder=0))
        for y, capacity in zip(positions[name], CAPACITIES):
            for threshold, shift in zip(THRESHOLDS, (0.17, -0.17)):
                row = block.loc[block["contrast"].eq(name) & block["capacity_percent"].eq(capacity)
                                & block["sap_below"].eq(threshold)].iloc[0]
                filled = threshold == THRESHOLD
                right.plot([row["per_100_low"], row["per_100_high"]], [y + shift, y + shift], color=INK, lw=0.9,
                           solid_capstyle="butt", zorder=3)
                right.scatter([row["per_100"]], [y + shift], s=22, marker=base.MARKERS[PRIMARY_FAMILY],
                              facecolor=base.MODEL_COLORS[PRIMARY_FAMILY] if filled else "white",
                              edgecolor=EDGE if filled else base.MODEL_COLORS[PRIMARY_FAMILY], linewidths=0.7 if filled else 1.1,
                              zorder=4)
                plotted.append({"panel": "c", "comparison": name, "family": PRIMARY_FAMILY, "capacity_percent": capacity,
                                "sap_below": threshold, "per_100_nominations": float(row["per_100"]),
                                "low": float(row["per_100_low"]), "high": float(row["per_100_high"]),
                                "nominations": int(row["nominations"]), "authorities": int(row["authorities"])})
            ticks.append(y)
            labels.append(f"{capacity}%")
    right.set_yticks(ticks, labels)
    right.set_xlim(-1.3, 7.2)
    right.set_xticks([-1, 0, 1, 2, 3, 4, 5, 6, 7], [base.minus(f"{tick}") for tick in (-1, 0, 1, 2, 3, 4, 5, 6, 7)])
    right.tick_params(axis="y", length=0)
    right.spines["left"].set_visible(False)
    base.grid(right, "x")
    right.set_xlabel("Difference in homes found per 100 nominations", labelpad=1.5)
    base.panel(fig, 88.0, 67.0, "c", "CatBoost by capacity and rating threshold")
    handles = [Line2D([0], [0], color=INK, lw=0.9, marker=base.MARKERS[PRIMARY_FAMILY], markersize=4.6,
                      markerfacecolor=base.MODEL_COLORS[PRIMARY_FAMILY], markeredgecolor=EDGE, label="Later SAP below 55 (E–G)"),
               Line2D([0], [0], color=INK, lw=0.9, marker=base.MARKERS[PRIMARY_FAMILY], markersize=4.6, markerfacecolor="white",
                      markeredgecolor=base.MODEL_COLORS[PRIMARY_FAMILY], markeredgewidth=1.1, label="Below 69 (below C)"),
               Patch(facecolor=BAND, edgecolor="none", label="N2 margin, ±1")]
    w, h = fig.get_size_inches() * 25.4
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.2 / h), ncol=3, frameon=False, handlelength=1.6,
               handletextpad=0.4, columnspacing=1.4, fontsize=6.6, borderaxespad=0)
    return fig, pd.DataFrame(plotted)


# ---------------------------------------------------------------------------
# Figure C: the shared model across authorities and groups
# ---------------------------------------------------------------------------

STRATA_PANEL: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("housing_type", "Housing type", ("House", "Flat", "Bungalow", "Maisonette")),
    ("tenure", "Tenure, earlier certificate", ("Owner-occupied", "Private rented", "Social rented", "Unknown")),
    ("country", "Country", ("England", "Wales")),
    ("region", "English region", ("E12000001", "E12000002", "E12000003", "E12000004", "E12000005", "E12000006",
                                  "E12000007", "E12000008", "E12000009")),
)


def figure_shared_local(data: Mapping[str, Any]):
    frame = authority_frame(data)
    sizes = size_frame(data)
    strata = strata_frame(data)
    fig = base.new_figure(128)
    plotted: list[dict[str, Any]] = []

    # a: per-authority difference against the development pool
    scatter = base.axes_mm(fig, 14.0, 13.5, 66.0, 101.0)
    shown = frame.loc[frame["local_model"] & frame["reported"] & frame["shared_minus_local_per_100"].notna()]
    upper = float(shown["pool_dwellings"].max()) * 1.12
    for boundary in (4_000, 8_000):
        scatter.axvline(boundary, color=AXIS, lw=0.6, ls=(0, (3, 2)), zorder=1)
    base.zero_line(scatter, "h")
    primary = shown.loc[~shown["previously_read"]]
    earlier = shown.loc[shown["previously_read"]]
    scatter.scatter(primary["pool_dwellings"], primary["shared_minus_local_per_100"], s=9, color=NEUTRAL, alpha=0.75,
                    linewidths=0, zorder=2)
    scatter.scatter(earlier["pool_dwellings"], earlier["shared_minus_local_per_100"], s=24, facecolor="white", edgecolor=INK,
                    linewidths=0.9, zorder=5)
    edges = {"1,000-3,999": (1_000.0, 4_000.0), "4,000-7,999": (4_000.0, 8_000.0), "8,000 and above": (8_000.0, upper)}
    for row in sizes.loc[sizes["comparison"].eq("N3") & sizes["label"].isin(edges)].itertuples(index=False):
        x0, x1 = edges[row.label]
        scatter.add_patch(Rectangle((x0, row.per_100_low), x1 - x0, row.per_100_high - row.per_100_low,
                                    facecolor=STRATEGY_COLORS["shared"], alpha=0.28, edgecolor="none", zorder=3))
        scatter.plot([x0, x1], [row.per_100, row.per_100], color=STRATEGY_COLORS["shared"], lw=1.6, solid_capstyle="butt",
                     zorder=4)
        middle = float(np.sqrt(x0 * x1))
        scatter.text(middle, 19.0, f"{SIZE_LABELS[row.label]}\nn = {row.authorities}\n{base.signed(row.per_100, 2)}",
                     fontsize=6.6, ha="center", va="top", linespacing=1.25, zorder=6,
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
        plotted.append({"panel": "a", "kind": "class estimate", "size_class": row.label, "authorities": row.authorities,
                        "per_100_nominations": row.per_100, "low": row.per_100_low, "high": row.per_100_high})
    for row in shown.itertuples(index=False):
        plotted.append({"panel": "a", "kind": "authority", "authority": row.authority, "label": row.label,
                        "size_class": row.size_class, "previously_read": bool(row.previously_read),
                        "pool_dwellings": int(row.pool_dwellings), "nominations": int(row.nominations),
                        "found_shared": int(row.found_shared), "found_local": int(row.found_global),
                        "per_100_nominations": float(row.shared_minus_local_per_100)})
    scatter.set_xscale("log")
    scatter.set_xlim(1_000 / 1.06, upper)
    scatter.set_ylim(-12.5, 19.6)
    scatter.set_xticks([1_000, 2_000, 4_000, 8_000, 16_000], ["1,000", "2,000", "4,000", "8,000", "16,000"])
    scatter.xaxis.set_minor_locator(NullLocator())
    scatter.set_yticks(np.arange(-12, 13, 4), [base.minus(f"{tick}") for tick in np.arange(-12, 13, 4)])
    base.grid(scatter, "y")
    scatter.set_xlabel("Homes in the authority's development pool", labelpad=1.5)
    scatter.set_ylabel("Shared − local model, homes found per 100 nominations", labelpad=2)
    handles = [Line2D([0], [0], lw=0, marker="o", markersize=3.4, markerfacecolor=NEUTRAL, markeredgecolor="none",
                      label="Authority"),
               Line2D([0], [0], lw=0, marker="o", markersize=4.6, markerfacecolor="white", markeredgecolor=INK,
                      markeredgewidth=0.9, label="Read in earlier studies"),
               Line2D([0], [0], color=STRATEGY_COLORS["shared"], lw=1.6, label="Class estimate, 95% interval")]
    scatter.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.92, edgecolor="none", handlelength=1.4,
                   handletextpad=0.4, fontsize=6.6, borderpad=0.3, labelspacing=0.3)
    base.panel(fig, 3.0, 121.5, "a", "CatBoost, 10% capacity, later SAP below 55")

    # b: recall by stratum
    recall = base.axes_mm(fig, 121.0, 13.5, 35.0, 101.0)
    y, ticks, labels = 0.0, [], []
    for stratum, header, levels in STRATA_PANEL:
        recall.text(-0.92, y, header, transform=recall.get_yaxis_transform(), fontsize=6.8, fontweight="bold", va="center",
                    ha="left")
        for level in levels:
            y -= 1.0
            row = strata.loc[strata["stratum"].eq(stratum) & strata["level"].eq(level)].iloc[0]
            if int(row["dwellings"]) < MIN_REPORTED:
                raise ValueError(f"{level}: fewer than {MIN_REPORTED} test dwellings")
            values = {key: 100 * float(row[f"recall_{key}"]) for key in ("earlier", "global", "shared")}
            recall.plot([min(values.values()), max(values.values())], [y, y], color=AXIS, lw=0.8, zorder=2)
            for key, strategy in (("earlier", CARRY), ("global", "global"), ("shared", "shared")):
                recall.scatter([values[key]], [y], s=30 if key == "earlier" else 17, marker=STRATEGY_MARKERS[strategy],
                               color=STRATEGY_COLORS[strategy], edgecolor="white", linewidths=0.5,
                               zorder=4 if key != "earlier" else 3)
            ticks.append(y)
            labels.append(LEVEL_LABELS.get(level, level))
            plotted.append({"panel": "b", "stratum": stratum, "level": LEVEL_LABELS.get(level, level),
                            "test_dwellings": int(row["dwellings"]), "later_low_rated": int(row["low_total"]),
                            "recall_earlier_rating": values["earlier"], "recall_local_model": values["global"],
                            "recall_shared_model": values["shared"]})
        y -= 1.7
    recall.set_ylim(y + 1.0, 0.8)
    recall.set_yticks(ticks, labels, fontsize=6.9)
    recall.set_xlim(25, 66)
    recall.set_xticks([30, 40, 50, 60])
    recall.tick_params(axis="y", length=0)
    recall.spines["left"].set_visible(False)
    base.grid(recall, "x")
    recall.set_xlabel("Later E–G homes found (%)", labelpad=1.5)
    handles = [Line2D([0], [0], lw=0, marker=STRATEGY_MARKERS[strategy], markersize=4.6,
                      markerfacecolor=STRATEGY_COLORS[strategy], markeredgecolor="white", markeredgewidth=0.5,
                      label=STRATEGY_LABELS[strategy]) for strategy in (CARRY, "global", "shared")]
    w, h = fig.get_size_inches() * 25.4
    fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(157.0 / w, 116.2 / h), ncol=3, frameon=False,
               handlelength=1.0, handletextpad=0.2, columnspacing=1.0, fontsize=6.6, borderaxespad=0)
    base.panel(fig, 88.0, 121.5, "b", "Recall by group, primary set")
    return fig, pd.DataFrame(plotted)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

FIGURES: dict[str, str] = {"cohort": "paper4_national_cohort_v1", "screening": "paper4_national_screening_v1",
                           "shared_local": "paper4_shared_local_v1"}


def _publish(source: Path, destination: Path, previous: str | None = None) -> str:
    """Copy byte-identically; an existing file is replaced only if it is this builder's previous draft."""
    digest = sha256_file(source)
    if destination.exists() and sha256_file(destination) not in (digest, previous):
        raise FileExistsError(f"{destination} exists with other content")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    if sha256_file(destination) != digest:
        raise ValueError(f"{destination} is not byte-identical to {source.name}")
    return digest


def build(repository: Path, output: Path = DEFAULT_OUTPUT, *, writing: Path | None = None,
          expected: Mapping[str, Mapping[str, int]] | None = PRIMARY_EXPECTED, national: Path = NATIONAL_DIR,
          record: Path = EXECUTION_RECORD) -> Path:
    """Write the three figure previews, the table fragments, their sources and a manifest.

    With ``writing``, the table fragments and the aggregate tables behind them are copied byte-identically to
    ``Writing/paper4``; the figures stay previews.
    """
    repository = Path(repository)
    output = output if Path(output).is_absolute() else repository / output
    data = load_inputs(repository, national=national, record=record)
    root = data["root"]
    ledger_before = sha256_file(root / "ledger.json")
    primary = check_primary(data, expected)
    boundary = output / BOUNDARIES
    provenance = _json(output / BOUNDARY_PROVENANCE)
    boundary_digest = sha256_file(boundary)
    if boundary_digest != provenance["files"][0]["sha256"]:
        raise ValueError("the boundary file differs from its provenance record")
    areas = read_boundaries(boundary)
    previous_manifest = output / "manifest.json"
    previous = _json(previous_manifest).get("published", {}) if previous_manifest.exists() else {}
    (output / "sources").mkdir(parents=True, exist_ok=True)
    (output / "tables").mkdir(parents=True, exist_ok=True)
    (output / "supplementary_data").mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    verification: dict[str, Any] = {}
    builders = {"cohort": lambda: figure_cohort(data, areas), "screening": lambda: figure_screening(data),
                "shared_local": lambda: figure_shared_local(data)}
    for key, draw in builders.items():
        name = FIGURES[key]
        with mpl.rc_context(base.STYLE):
            fig, plotted = draw()
            verification[name] = base.export(fig, output / name)
        plotted.to_csv(output / "sources" / f"{name}.csv", index=False, lineterminator="\n")
        for extension in ("pdf", "svg", "png"):
            outputs[f"{name}.{extension}"] = sha256_file(output / f"{name}.{extension}")
        outputs[f"sources/{name}.csv"] = sha256_file(output / "sources" / f"{name}.csv")
    frames = {"national_sets.csv": sets_frame(data), "national_arms.csv": arms_frame(data),
              "national_contrasts.csv": contrast_frame(data), "national_size.csv": size_frame(data),
              "national_strata.csv": strata_frame(data), "national_authorities.csv": authority_distribution(data),
              "national_previous.csv": previous_frame(data), "national_rule.csv": rule_frame(data)}
    for name, frame in frames.items():
        frame.to_csv(output / "sources" / name, index=False, lineterminator="\n")
        outputs[f"sources/{name}"] = sha256_file(output / "sources" / name)
    for name, text in build_tables(data).items():
        (output / "tables" / name).write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
        outputs[f"tables/{name}"] = sha256_file(output / "tables" / name)
    for name, source in SUPPLEMENTARY_DATA.items():
        shutil.copyfile(root / source, output / "supplementary_data" / name)
        outputs[f"supplementary_data/{name}"] = sha256_file(output / "supplementary_data" / name)
        if outputs[f"supplementary_data/{name}"] != data["hashes"][source]:
            raise ValueError(f"supplementary data {name} differs from its checked source")
    if sha256_file(root / "ledger.json") != ledger_before:
        raise RuntimeError("the ledger changed while building")
    published: dict[str, str] = {}
    if writing is not None:
        paper = Path(writing) / "paper4"
        targets = {f"tables/{MAIN_TABLE}": paper / "tables" / MAIN_TABLE}
        targets.update({f"tables/{name}": paper / "si_tables" / name for name in SI_TABLES})
        targets.update({f"supplementary_data/{name}": paper / "supplementary_data" / name for name in SUPPLEMENTARY_DATA})
        for source, destination in targets.items():
            key = f"Writing/paper4/{destination.relative_to(paper).as_posix()}"
            published[key] = _publish(output / source, destination, previous.get(key))
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "request": "author, 2026-11-23: 采用重排方案和新标题；目标期刊改为这个推荐的顺序；不再补仿真。请执行相应的调整和修改",
        "status": "figures are previews for the author and are not published to Writing/figures; table fragments and "
                  "aggregate tables are copied to Writing/paper4 when listed under published",
        "code_sha256": {"paper4_national_figures": sha256_file(Path(__file__).resolve()),
                        "paper4_figures": sha256_file(Path(base.__file__).resolve()),
                        "paper4_si": sha256_file(Path(si.__file__).resolve())},
        "inputs": {name: digest for name, digest in sorted(data["hashes"].items())},
        "boundaries": {"file": BOUNDARIES.as_posix(), "sha256": boundary_digest, "dataset": provenance["files"][0]["dataset"],
                       "use": provenance["use"]},
        "primary_rows_reproduced": primary,
        "record_statements_checked": fits_summary(data)["record_statements_checked"],
        "later_ratings_opened": False,
        "ledger_sha256": ledger_before,
        "outputs": dict(sorted(outputs.items())),
        "published": published,
        "verification": verification,
    }
    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
