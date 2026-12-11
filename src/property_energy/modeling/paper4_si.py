"""Paper 4: Supplementary Information tables, EI figure previews and Supplementary Data.

Every table is a LaTeX fragment generated from stored study outputs, which are hash-checked
against the confirmation report's manifest, the preview manifest, the post-unsealing manifest,
the freeze record and the unsealing access plan. No outcome is read and no model is opened.

Outputs go under ``outputs/paper4_si_20261116/``. They are published byte-identically to
``../Writing/paper4/si_tables/`` (tables) and ``../Writing/paper4/supplementary_data/`` (CSV).
The EI versions of Figures 5 and 6 are previews under
``outputs/figures/paper4_si_previews_20261116/``.
"""

from __future__ import annotations

import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

from property_energy import config
from property_energy.data_prep.reporting import sha256_file
from property_energy.modeling import paper4_figures as figures
from property_energy.modeling import protocol

STUDY_DIR = Path("outputs/paper4_segment_pooling_20261114")
SI_OUTPUT = Path("outputs/paper4_si_20261116")
FIGURE_OUTPUT = Path("outputs/figures/paper4_si_previews_20261116")
PREVIEW_DIR = Path("outputs/figures/paper4_previews_20261116")
TOLERANCE = 1e-12

CITY_ORDER = figures.CITY_ORDER
FIVE = figures.FIVE
WESTMINSTER = figures.WESTMINSTER
FAMILY_ORDER = figures.FAMILY_ORDER
PRIMARY = figures.PRIMARY
LABELS = dict(figures.MODEL_LABELS)
SCHEMES = ("T", "A", "TA", "F")
TARGETS = ("SAP", "EI")
GRIDS = {"T": (0.0, 0.1, 0.25, 0.5, 1.0), "A": (0.0, 0.25, 1.0)}
SUPPLEMENTARY_DATA = {
    "pooled_terms.csv": "evaluate/pooled_terms.csv",
    "cells.csv": "evaluate/cells.csv",
    "decomposition.csv": "evaluate/decomposition.csv",
    "pooled_accuracy.csv": "confirmation_report/pooled_accuracy.csv",
    "segment_cells.csv": "confirmation_report/segment_cells.csv",
    "h5_cells.csv": "confirmation_report/h5_cells.csv",
    "h6_cells.csv": "confirmation_report/h6_cells.csv",
    "within_family_auc.csv": "post_unsealing/within_family_auc.csv",
}
TERM_NAMES = {
    "P_0 - G": "$P_0-G$ (net)",
    "tuning": "tuning ($P_1-G$)",
    "quantity": "quantity ($N-P_1$)",
    "specialisation": "specialisation ($P_0-N$)",
    "P_0.1 - G": "$P_{0.1}-G$",
    "P_0.25 - G": "$P_{0.25}-G$",
    "P_0.5 - G": "$P_{0.5}-G$",
    "N - G": "$N-G$",
    "P_w* - G": "$P_{w^*}-G$",
    "w_star_gap": "$P_{w^*}$ gap",
    "B - G": "$B-G$ (loss share)",
    "E - G": "$E-G$",
    "encoding": "encoding ($P_0-E$)",
}
FIELD_NAMES = {
    "CONSTRUCTION_AGE_BAND": "construction age band", "PROPERTY_TYPE": "property type", "BUILT_FORM": "built form",
    "ENERGY_TARIFF": "energy tariff", "MAIN_FUEL": "main fuel", "TOTAL_FLOOR_AREA": "total floor area (m$^2$)",
    "NUMBER_HABITABLE_ROOMS": "habitable rooms", "NUMBER_HEATED_ROOMS": "heated rooms",
    "PHOTO_SUPPLY": "photovoltaic supply (share of the roof area)", "WALLS_DESCRIPTION": "walls",
    "WINDOWS_DESCRIPTION": "windows", "FLOOR_DESCRIPTION": "floor", "ROOF_DESCRIPTION": "roof",
    "MAINHEAT_DESCRIPTION": "main heating", "MAINHEATCONT_DESCRIPTION": "main heating controls",
    "HOTWATER_DESCRIPTION": "hot water", "LIGHTING_DESCRIPTION": "lighting",
}
SEGMENT_NAMES = {"year_recorded": "year recorded", "not_year_recorded": "age band recorded"}


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def city(slug: str) -> str:
    return slug.split("_", 1)[1]


def signed(value: float, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--"
    return figures._tex_number(float(value), digits)


def plain(value: float, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--"
    return f"${float(value):.{digits}f}$"


def percent(value: float, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--"
    return f"{100 * float(value):.{digits}f}"


def scientific(value: float) -> str:
    """Rating-point gaps: plain decimals from 0.001 up, powers of ten below."""
    value = float(value)
    if value == 0:
        return "$0$"
    if abs(value) >= 10:
        return f"${value:.1f}$"
    if abs(value) >= 0.001:
        return f"${value:.3f}$"
    exponent = int(math.floor(math.log10(abs(value))))
    return f"${value / 10 ** exponent:.1f}\\times10^{{{exponent}}}$"


def thousands(value: float) -> str:
    return f"{int(round(float(value))):,}"


def segment_name(segment: str) -> str:
    name = SEGMENT_NAMES.get(segment, segment)
    return name.replace("|", " / ").replace("_", "\\_")


def tex_escape(text: str) -> str:
    return text.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def tabular(spec: str, header: Sequence[str], rows: Iterable[Sequence[Any]], *, caption: str, label: str,
            size: str = "\\small", group_rule: Sequence[int] = (), header_extra: Sequence[str] = (),
            tabcolsep: str | None = None) -> str:
    """A float table with booktabs rules; ``group_rule`` adds \\addlinespace before the listed row indexes."""
    spacing = [f"  \\setlength{{\\tabcolsep}}{{{tabcolsep}}}"] if tabcolsep else []
    lines = ["\\begin{table}[!htbp]", "  \\centering", f"  \\caption{{{caption}}}", f"  \\label{{{label}}}", f"  {size}",
             *spacing, f"  \\begin{{tabular}}{{{spec}}}", "    \\toprule", *(f"    {line}" for line in header_extra),
             "    " + " & ".join(header) + " \\\\", "    \\midrule"]
    for number, row in enumerate(rows):
        if number in group_rule and number:
            lines.append("    \\addlinespace")
        lines.append("    " + " & ".join(str(cell) for cell in row) + " \\\\")
    lines += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def longtable(spec: str, header: Sequence[str], rows: Iterable[Sequence[Any]], *, caption: str, label: str,
              size: str = "\\footnotesize", group_rule: Sequence[int] = (), columns: int | None = None,
              header_extra: Sequence[str] = (), tabcolsep: str = "4pt") -> str:
    """A longtable with a repeated header; ``header_extra`` lines precede the column header."""
    width = columns or len(header)
    head = ["\\toprule", *header_extra, " & ".join(header) + " \\\\", "\\midrule"]
    lines = ["\\begingroup", size, f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}", f"\\begin{{longtable}}{{{spec}}}",
             f"\\caption{{{caption}}}\\label{{{label}}}\\\\", *head, "\\endfirsthead",
             f"\\multicolumn{{{width}}}{{@{{}}l}}{{Table \\thetable{{}} (continued)}}\\\\", *head, "\\endhead",
             "\\bottomrule", "\\endlastfoot"]
    for number, row in enumerate(rows):
        if number in group_rule and number:
            lines.append("\\addlinespace")
        lines.append(" & ".join(str(cell) for cell in row) + " \\\\")
    lines += ["\\end{longtable}", "\\endgroup"]
    return "\n".join(lines) + "\n"


def _group_starts(keys: Sequence[Any]) -> list[int]:
    return [number for number, key in enumerate(keys) if number == 0 or key != keys[number - 1]]


# ---------------------------------------------------------------------------
# Inputs, hash-checked
# ---------------------------------------------------------------------------


def _check(path: Path, expected: str | None, name: str) -> str:
    digest = sha256_file(path)
    if expected is not None and digest != expected:
        raise ValueError(f"{name} differs from its recorded hash")
    return digest


def load_inputs(repository: Path) -> dict[str, Any]:
    """Every SI input, with hashes checked wherever a manifest records one."""
    from property_energy.modeling import paper4_runner as runner

    repository = Path(repository)
    study = repository / STUDY_DIR
    report = json.loads((study / "confirmation_report" / "manifest.json").read_text(encoding="utf-8"))
    preview = json.loads((repository / PREVIEW_DIR / "manifest.json").read_text(encoding="utf-8"))
    post = json.loads((study / "post_unsealing" / "manifest.json").read_text(encoding="utf-8"))
    freeze = json.loads((study / "freeze" / "freeze.json").read_text(encoding="utf-8"))
    plan = json.loads((study / "access_plans" / "unseal.json").read_text(encoding="utf-8"))
    hashes: dict[str, str] = {}
    prefix = STUDY_DIR.as_posix() + "/"
    preview_inputs = {key[len(prefix):] if key.startswith(prefix) else key: value
                      for key, value in preview.get("inputs", {}).items()}

    def known(name: str) -> str | None:
        if name in report["inputs"]:
            return report["inputs"][name]
        if name.startswith("confirmation_report/") and name.split("/", 1)[1] in report["outputs"]:
            return report["outputs"][name.split("/", 1)[1]]
        if name in preview_inputs:
            return preview_inputs[name]
        if name.startswith("post_unsealing/") and name.split("/", 1)[1] in post["outputs"]:
            return post["outputs"][name.split("/", 1)[1]]
        if name in freeze["files"]:
            return freeze["files"][name]
        if name == "preflight/preflight_record.json":
            return plan["preflight_record_sha256"]
        return None

    files = {
        "terms": "evaluate/pooled_terms.csv", "cells": "evaluate/cells.csv", "hypotheses": "evaluate/hypotheses.json",
        "decomposition": "evaluate/decomposition.csv",
        "accuracy": "confirmation_report/pooled_accuracy.csv", "segments": "confirmation_report/segment_cells.csv",
        "small": "confirmation_report/small_segment_loss_share.csv", "pair": "confirmation_report/family_net_difference.csv",
        "sets": "confirmation_report/confirmation_sets.csv", "development": "confirmation_report/development_comparison.csv",
        "h5": "confirmation_report/h5_cells.csv", "h6": "confirmation_report/h6_cells.csv",
        "within": "post_unsealing/within_family_auc.csv", "features": "freeze/confirmation_features.csv",
        "rule": "rule/rule.json", "rule_manifest": "rule/manifest.json", "w_star": "rule/w_star.csv",
        "development_summary": "develop/development_summary.json", "development_pooled": "develop/pooled_modelled.csv",
        "development_read": "develop/read_record.json", "x1": "explore/x1_data_size.csv",
        "x2": "explore/x2_learned_segments.csv", "x3": "explore/x3_city_pooling.csv",
        "preflight": "preflight/preflight_record.json", "pilot": "pilot/pilot_summary.json",
        "pilot_intervals": "pilot/bootstrap_intervals.csv", "reproduce": "reproduce/record.json",
        "comparison": "hpc_check/comparison.json", "authorisation": "access_plans/unseal_authorisation.json",
        "read_record": "unseal/read_record.json", "freeze": "freeze/freeze.json",
        "report_manifest": "confirmation_report/manifest.json", "post_manifest": "post_unsealing/manifest.json",
        **{f"collect_{stage}": f"hpc/{stage}/collect.json" for stage in ("develop", "explore", "explore_x2", "final")},
    }
    data: dict[str, Any] = {}
    for key, name in files.items():
        path = study / name
        hashes[name] = _check(path, known(name), name)
        if name.endswith(".csv"):
            data[key] = pd.read_csv(path, dtype={"segment": str} if key in ("cells", "segments", "h5", "h6", "features",
                                                                            "w_star") else None)
        else:
            data[key] = json.loads(path.read_text(encoding="utf-8"))
    ledger = runner.read_ledger(study)
    data["ledger"] = ledger["events"]
    hashes["access_ledger.json"] = sha256_file(study / "access_ledger.json")
    data["hashes"] = hashes
    return data


# ---------------------------------------------------------------------------
# S1 Data and roles
# ---------------------------------------------------------------------------


ROLES = (
    ("Westminster training and validation partitions", "fitting, tuning and calibration in the companion studies",
     "development pool"),
    ("Westminster test partition", "final evaluation and band diagnostics of the companion studies",
     "secondary confirmation set"),
    ("Test partitions of the five other cities", "transfer and recalibration evaluation of the companion studies",
     "not used"),
    ("Groups of the recalibration-budget manifest", "recalibration labels of the companion studies", "not used"),
    ("Groups of the companion repair study's confirmation and directed sets", "confirmation and directed labels",
     "not used"),
    ("Other training and validation groups of the five cities", "none", "development pool or confirmation set"),
)


def table_roles() -> str:
    return tabular("@{}p{0.33\\textwidth}p{0.36\\textwidth}p{0.22\\textwidth}@{}",
                   ["Rows", "Earlier use of their ratings", "Role in this study"], ROLES,
                   caption="Earlier use of each partition's ratings and its role in this study. Every rating entered the "
                           "validity checks and the band-balanced partition allocation of the data preparation before any "
                           "model was fitted.",
                   label="tab:si-roles")


def table_pools(preflight: Mapping[str, Any]) -> str:
    rows = []
    for slug in CITY_ORDER:
        item = preflight["cities"][slug]
        folds = item["fold_rows"]
        if slug == WESTMINSTER:
            rows.append([city(slug), "--", "--", "--", f"{thousands(item['confirmation_rows'])} "
                         f"({thousands(item['confirmation_groups'])})", f"{thousands(item['development_rows'])} "
                         f"({thousands(item['development_groups'])})", "--", thousands(item["tuning_rows"]),
                         " / ".join(thousands(folds[k]) for k in ("0", "1", "2"))])
        else:
            rows.append([city(slug), thousands(item["pool_rows"]), thousands(item["pool_groups"]),
                         thousands(item["exclusions"]["excluded_groups"]),
                         f"{thousands(item['confirmation_rows'])} ({thousands(item['confirmation_groups'])})",
                         f"{thousands(item['development_rows'])} ({thousands(item['development_groups'])})",
                         thousands(item["reserve_rows"]), thousands(item["tuning_rows"]),
                         " / ".join(thousands(folds[k]) for k in ("0", "1", "2"))])
    return tabular("@{}lrrrrrrrr@{}",
                   ["City", "Pool", "Groups", "Excluded", "Confirmation", "Development", "Reserve", "Flagged",
                    "Folds 0 / 1 / 2"], rows, size="\\scriptsize", tabcolsep="3pt",
                   caption="Data roles per city, in dwellings (building groups in brackets). Pool: training and validation "
                           "dwellings whose building group no earlier analysis had used; its groups exclude the listed "
                           "number of groups that the companion studies used. Confirmation: the confirmation set (in "
                           "Westminster the test partition, read in earlier studies). Development: the development pool. "
                           "Reserve: pool dwellings left unread. Flagged: development-pool dwellings in building groups "
                           "flagged as development rows for tuning and early stopping. Folds: development-pool dwellings "
                           "per fold.",
                   label="tab:si-pools")


def table_fields() -> str:
    rows = []
    kinds = [("categorical", config.CATEGORICAL_FEATURES), ("numerical", config.NUMERICAL_FEATURES),
             ("description", config.TEXT_FEATURES)]
    for kind, fields in kinds:
        for field in fields:
            rows.append([f"\\texttt{{{tex_escape(field)}}}", FIELD_NAMES[field], kind])
    if [row[0] for row in rows] != [f"\\texttt{{{tex_escape(field)}}}" for field in config.MODEL_FEATURES]:
        raise ValueError("the field groups do not follow MODEL_FEATURES")
    return tabular("@{}lll@{}", ["Register field", "Content", "Type"], rows,
                   caption="The 17 recorded certificate fields used by every model, in the register's names.",
                   label="tab:si-fields")


def table_segments(preflight: Mapping[str, Any], features: pd.DataFrame, sets: pd.DataFrame) -> str:
    shares = features.drop_duplicates(["city", "scheme", "segment"])
    confirmation = sets.set_index("city")
    rows, keys = [], []
    for slug in CITY_ORDER:
        for scheme in SCHEMES:
            part = shares.loc[shares["city"].eq(slug) & shares["scheme"].eq(scheme)]
            rows.append([city(slug), scheme, len(part), f"{percent(part['share'].min())}--{percent(part['share'].max())}",
                         percent(preflight["cities"][slug][f"{scheme}_fallback_share"], 2),
                         percent(confirmation.loc[slug, f"fallback_{scheme}"], 2)])
            keys.append(slug)
    return tabular("@{}llrrrr@{}", ["City", "Scheme", "Segments", "Share (\\%)", "Outside, pool (\\%)",
                                    "Outside, confirmation (\\%)"], rows, group_rule=_group_starts(keys),
                   size="\\footnotesize",
                   caption="Modelled segments per city and scheme. Share: range of the segments' shares of the city's final "
                           "fitting rows. Outside: share of dwellings outside the modelled segments, which take the "
                           "stock-wide prediction, in the development pool and in the confirmation set.",
                   label="tab:si-segments")


# ---------------------------------------------------------------------------
# S2 Families, fitting and compute
# ---------------------------------------------------------------------------


def table_grids() -> str:
    names = {"ridge": "Ridge", "random_forest": "Random Forest", "lightgbm": "LightGBM", "xgboost": "XGBoost",
             "catboost": "CatBoost"}
    rows = []
    for family in ("ridge", "random_forest", "xgboost", "catboost", "lightgbm"):
        candidates = protocol.TRADITIONAL_GRIDS[family]
        keys = list(candidates[0])
        values = {key: sorted({candidate[key] for candidate in candidates}) for key in keys}
        grid = "; ".join(f"\\texttt{{{tex_escape(key)}}} $\\in\\{{{', '.join(format(v, 'g') for v in values[key])}\\}}$"
                         for key in keys)
        rows.append([names[family], len(candidates), grid])
    return tabular("@{}lrp{0.62\\textwidth}@{}", ["Family", "Candidates", "Grid"], rows,
                   caption="Hyperparameter grids. Every candidate of a grid was fitted and the one with the lowest MAE of the "
                           "clipped predictions on the arm's development rows was kept. The boosting families used a "
                           "learning rate of 0.05, at most 2,000 rounds and early stopping after 50 rounds without "
                           "improvement on the development rows; every family used seed 42.",
                   label="tab:si-grids")


def table_reproduction(reproduce: Mapping[str, Any], comparison: Mapping[str, Any]) -> str:
    laptop = {(item["family"], item["target"]): item for item in reproduce["results"]}
    cluster = comparison["runs"]["a1_zen2_38645718"]["cells"]
    rows, keys = [], []
    for family in ("ridge", "random_forest", "xgboost", "catboost", "lightgbm"):
        for target in TARGETS:
            a = laptop[(family, target)]
            b = cluster[f"{family}/{target}"]
            rows.append([LABELS[family], target, "yes" if a["passed"] else "no", scientific(a["validation_max_abs_gap"]),
                         scientific(a["test_max_abs_gap"]), "yes" if b["same_selected_params"] else "no",
                         scientific(b["validation_max_abs_gap"]), scientific(b["test_max_abs_gap"])])
            keys.append(family)
    return tabular("@{}llrrrrrr@{}", ["Family", "Target", "Laptop: same", "Validation", "Test", "Cluster: same",
                                      "Validation", "Test"], rows, group_rule=_group_starts(keys), size="\\footnotesize",
                   tabcolsep="4.5pt",
                   caption="Reproduction of the companion study's Westminster models with unit weights. Same: the selected "
                           "hyperparameters equal the stored ones. Validation and Test: largest absolute difference from "
                           "the stored predictions on the validation rows used for tuning and on the test partition, in "
                           "rating points. Laptop: the registered reproduction, run on the workstation that holds the "
                           "data. Cluster: the same fits on a zen2 node of the computing cluster.",
                   label="tab:si-reproduction")


CPU_SHORT = {"AMD EPYC 7702 64-Core Processor": "7702", "AMD EPYC 7713 64-Core Processor": "7713",
             "AMD EPYC 7763 64-Core Processor": "7763"}
STAGE_NAMES = {"develop": "development folds", "explore": "exploratory X1 and X3", "explore_x2": "exploratory X2",
               "final": "final fits"}


def table_compute(pilot: Mapping[str, Any], collects: Mapping[str, Mapping[str, Any]]) -> str:
    runs = pilot["run"]["by_city_family"]
    rows = [["pilot", "workstation", "--", thousands(sum(item["fits"] for item in runs)),
             f"{sum(item['seconds'] for item in runs) / 3600:.1f}", "1", "--"]]
    for stage in ("develop", "final", "explore", "explore_x2"):
        item = collects[stage]
        rows.append([STAGE_NAMES[stage], "cluster", thousands(item["present"]), thousands(item["fits_produced"]),
                     f"{item['fit_hours']:.1f}", str(len(item["hosts"])),
                     ", ".join(CPU_SHORT[model] for model in item["cpu_models"])])
    return tabular("@{}llrrrrl@{}", ["Stage", "Platform", "Planned", "Fitted", "Fit hours", "Nodes", "EPYC models"], rows,
                   caption="Fits per stage. Planned: fits the stage required; fits already in the cache from an earlier "
                           "stage were reused, so Fitted counts the fits run in the stage. The cluster fits each used 16 "
                           "cores of an AMD EPYC node.",
                   label="tab:si-compute")


# ---------------------------------------------------------------------------
# S3 Features and rule
# ---------------------------------------------------------------------------


FEATURE_LABELS = {"log_n_s": "size, $\\log n_s$", "share": "share, $n_s/n$", "input_divergence": "distinctness, $q_s$",
                  "relative_bias": "relative bias, $|b_s|$"}


def table_rule(rule: Mapping[str, Any]) -> str:
    rows = [["intercept", signed(rule["SAP"]["intercept"]), "--", "--", signed(rule["EI"]["intercept"]), "--", "--"]]
    for k, feature in enumerate(rule["SAP"]["features"]):
        if rule["EI"]["features"][k] != feature:
            raise ValueError("the two rules order their features differently")
        rows.append([FEATURE_LABELS[feature], signed(rule["SAP"]["coefficients"][k]), plain(rule["SAP"]["mean"][k]),
                     plain(rule["SAP"]["scale"][k]), signed(rule["EI"]["coefficients"][k]), plain(rule["EI"]["mean"][k]),
                     plain(rule["EI"]["scale"][k])])
    offset = len(rule["SAP"]["features"])
    for k, family in enumerate(rule["SAP"]["families"]):
        rows.append([f"family: {LABELS[family]}", signed(rule["SAP"]["coefficients"][offset + k]), "--", "--",
                     signed(rule["EI"]["coefficients"][offset + k]), "--", "--"])
    rows.append(["training cells (share helped)", f"{rule['SAP']['cells']} ({percent(rule['SAP']['helps_share'])}\\%)",
                 "", "", f"{rule['EI']['cells']} ({percent(rule['EI']['helps_share'])}\\%)", "", ""])
    return tabular("@{}lrrrrrr@{}", ["Term", "SAP coefficient", "Mean", "SD", "EI coefficient", "Mean", "SD"], rows,
                   caption="Coefficients of the decision rule fitted on all development cells, per standard deviation of "
                           "each feature, with the mean and standard deviation used to standardise it over the training "
                           "cells. A positive coefficient raises the predicted probability that the separate model is the "
                           "more accurate.",
                   label="tab:si-rule")


def table_rule_auc(summary: Mapping[str, Any], hypotheses: Mapping[str, Any]) -> str:
    loco = summary["leave_one_city_out"]
    rows = [[city(slug), plain(loco["SAP"]["per_city_auc"][slug]), plain(loco["EI"]["per_city_auc"][slug])]
            for slug in CITY_ORDER]
    rows.append(["pooled, development", plain(loco["SAP"]["pooled_auc"]), plain(loco["EI"]["pooled_auc"])])
    rows.append(["five cities, confirmation", f"{plain(hypotheses['primary']['H6']['auc'])} "
                 f"({plain(hypotheses['primary']['H6']['low_2_5'])})",
                 f"{plain(hypotheses['secondary_EI']['H6']['auc'])} ({plain(hypotheses['secondary_EI']['H6']['low_2_5'])})"])
    return tabular("@{}lrr@{}", ["Held-out city or set", "SAP", "EI"], rows, group_rule=[6, 7],
                   caption=f"AUC of the decision rule. Development: each city's cells scored by a rule fitted on the other "
                           f"five cities' development cells ({loco['SAP']['cells']} cells per target in all). Confirmation: "
                           f"the rule fitted on all development cells, over the {hypotheses['primary']['H6']['cells']} "
                           f"confirmation cells, with the 2.5th bootstrap percentile in brackets.",
                   label="tab:si-rule-auc")


# ---------------------------------------------------------------------------
# S4 Confirmation tables
# ---------------------------------------------------------------------------


def table_terms(terms: pd.DataFrame, scheme: str) -> str:
    order = [name for name in TERM_NAMES if name != "P_1 - G"]
    block = terms.loc[terms["scheme"].eq(scheme)]
    rows, keys = [], []
    for target in TARGETS:
        for family in FAMILY_ORDER:
            five = block.loc[block["pool"].eq("five_city") & block["target"].eq(target) & block["family"].eq(family)]
            west = block.loc[block["pool"].eq("westminster") & block["target"].eq(target) & block["family"].eq(family)]
            five, west = five.set_index("term"), west.set_index("term")
            for name in order:
                if name not in five.index:
                    continue
                a = five.loc[name]
                b = west.loc[name] if name in west.index else None
                rows.append([target, LABELS[family], TERM_NAMES[name], signed(a["estimate"]), signed(a["low"]),
                             signed(a["high"]), *(["--"] * 3 if b is None else
                                                  [signed(b["estimate"]), signed(b["low"]), signed(b["high"])])])
                keys.append((target, family))
    extra = ["& & & \\multicolumn{3}{c}{Five-city pool} & \\multicolumn{3}{c}{Westminster test} \\\\",
             "\\cmidrule(lr){4-6} \\cmidrule(l){7-9}"]
    names = {"T": "property type", "A": "construction period", "TA": "property type by period",
             "F": "age-record format"}
    return longtable("@{}lllrrrrrr@{}", ["Target", "Family", "Term", "Est.", "Low", "High", "Est.", "Low", "High"], rows,
                     columns=9, header_extra=extra, group_rule=_group_starts(keys),
                     caption=f"Pooled MAE differences under scheme {scheme} ({names[scheme]}), in rating points, with 95\\% "
                             "building-group bootstrap bounds, over the dwellings in modelled segments. Negative values favour "
                             "the first arm. $P_1-G$ equals the tuning term and is not repeated; the gap is "
                             "$\\mathrm{MAE}(P_{w^*})-\\min\\{\\mathrm{MAE}(P_0),\\mathrm{MAE}(G)\\}$.",
                     label=f"tab:si-terms-{scheme.lower()}")


ARM_ORDER = ("G", "P_0", "P_0.1", "P_0.25", "P_0.5", "P_1", "N", "B", "E", "P_w*")
ARM_NAMES = {"G": "$G$", "P_0": "$P_0$", "P_0.1": "$P_{0.1}$", "P_0.25": "$P_{0.25}$", "P_0.5": "$P_{0.5}$",
             "P_1": "$P_1$", "N": "$N$", "B": "$B$", "E": "$E$", "P_w*": "$P_{w^*}$"}


def table_accuracy(accuracy: pd.DataFrame) -> str:
    block = accuracy.loc[accuracy["scheme"].eq("T")]
    modelled = block.loc[block["population"].eq("modelled")].set_index(["pool", "target", "family", "arm"])
    everyone = block.loc[block["population"].eq("all")].set_index(["pool", "target", "family", "arm"])
    rows, keys = [], []
    for pool in ("five_city", "westminster"):
        for target in TARGETS:
            for family in FAMILY_ORDER:
                for arm in ARM_ORDER:
                    key = (pool, target, family, arm)
                    if key not in modelled.index:
                        continue
                    a, b = modelled.loc[key], everyone.loc[key]
                    rows.append(["five cities" if pool == "five_city" else "Westminster", target, LABELS[family],
                                 ARM_NAMES[arm], plain(a["MAE"]), plain(a["RMSE"]), plain(a["R2"]),
                                 percent(a["serious_error_rate"]), plain(b["MAE"]), percent(b["fallback_share"], 2)])
                    keys.append((pool, target, family))
    dwellings = {pool: int(modelled.xs(pool, level="pool")["dwellings"].iloc[0]) for pool in ("five_city", "westminster")}
    return longtable("@{}lllllrrrrr@{}", ["Pool", "Target", "Family", "Arm", "MAE", "RMSE", "$R^2$", "Serious (\\%)",
                                          "MAE, all", "Outside (\\%)"], rows, group_rule=_group_starts(keys),
                     caption=f"Accuracy of every arm under scheme T. MAE, RMSE, $R^2$ and the share of absolute errors above "
                             f"5 points are over the dwellings in modelled segments ({dwellings['five_city']:,} in the five "
                             f"cities, {dwellings['westminster']:,} in Westminster's test partition); MAE, all covers every "
                             "dwelling, those outside the modelled segments (Outside) taking the stock-wide prediction. The "
                             "other schemes are in the Supplementary Data file pooled\\_accuracy.csv.",
                     label="tab:si-accuracy")


# ---------------------------------------------------------------------------
# S5 Per-city and per-segment results
# ---------------------------------------------------------------------------


def table_city(cells: pd.DataFrame) -> str:
    block = cells.loc[cells["segment"].eq("__modelled__") & cells["scheme"].eq("T")]
    mae = block.pivot_table(index=["target", "city", "family"], columns="arm", values="MAE")
    rows, keys = [], []
    for target in TARGETS:
        for slug in CITY_ORDER:
            row = [target, city(slug)]
            for family in FAMILY_ORDER:
                key = (target, slug, family)
                row.append(f"{mae.loc[key, 'G']:.3f} / {signed(mae.loc[key, 'P_0'] - mae.loc[key, 'G'])}")
            rows.append(row)
            keys.append(target)
    return tabular("@{}ll" + "r" * len(FAMILY_ORDER) + "@{}", ["Target", "City", *[LABELS[f] for f in FAMILY_ORDER]], rows,
                   group_rule=_group_starts(keys), size="\\footnotesize",
                   caption="Per city, scheme T, over the dwellings in modelled segments: the stock-wide model's MAE and the "
                           "net difference $\\mathrm{MAE}(P_0)-\\mathrm{MAE}(G)$, in rating points. Westminster: test "
                           "partition, read in earlier studies.",
                   label="tab:si-city")


def table_segment_nets(segments: pd.DataFrame, target: str) -> str:
    block = segments.loc[segments["target"].eq(target)]
    nets = block.pivot_table(index=["city", "scheme", "segment"], columns="family", values="net")
    sizes = block.drop_duplicates(["city", "scheme", "segment"]).set_index(["city", "scheme", "segment"])
    order = sorted(nets.index, key=lambda key: (CITY_ORDER.index(key[0]), SCHEMES.index(key[1]), key[2]))
    rows, keys = [], []
    for key in order:
        rows.append([city(key[0]), key[1], segment_name(key[2]), thousands(sizes.loc[key, "dwellings"]),
                     percent(sizes.loc[key, "share"]), *[signed(nets.loc[key, family]) for family in FAMILY_ORDER]])
        keys.append(key[0])
    return longtable("@{}lllrr" + "r" * len(FAMILY_ORDER) + "@{}",
                     ["City", "Scheme", "Segment", "Dwellings", "Share (\\%)", *[figures.SHORT[f] for f in FAMILY_ORDER]],
                     rows, group_rule=_group_starts(keys), tabcolsep="3.5pt",
                     caption=f"Net difference $\\mathrm{{MAE}}(P_0)-\\mathrm{{MAE}}(G)$ for {target} in every modelled "
                             "segment, in rating points, for Ridge (Ri), Random Forest (RF), XGBoost (XG), CatBoost (CB) "
                             "and LightGBM (LG). Dwellings: confirmation dwellings in the segment. Share: the segment's "
                             "share of its city's final fitting rows. Westminster: test partition, read in earlier studies. "
                             "The decomposition of every cell is in the Supplementary Data file segment\\_cells.csv.",
                     label=f"tab:si-segments-{target.lower()}")


# ---------------------------------------------------------------------------
# S6 Pooling curves and weights
# ---------------------------------------------------------------------------


def table_development_curves(pooled: pd.DataFrame) -> str:
    mae = pooled.pivot_table(index=["target", "family", "scheme"], columns="arm", values="MAE")
    rows, keys = [], []
    for target in TARGETS:
        for scheme in ("T", "A"):
            for family in FAMILY_ORDER:
                key = (target, family, scheme)
                cells = []
                for w in GRIDS["T"]:
                    arm = "P_0" if w == 0 else ("P_1" if w == 1 else f"P_{w:g}")
                    cells.append(signed(mae.loc[key, arm] - mae.loc[key, "G"]) if w in GRIDS[scheme] else "--")
                rows.append([target, scheme, LABELS[family], *cells])
                keys.append((target, scheme))
    return tabular("@{}lll" + "r" * 5 + "@{}", ["Target", "Scheme", "Family", "$w=0$", "$0.1$", "$0.25$", "$0.5$", "$1$"],
                   rows, group_rule=_group_starts(keys), size="\\footnotesize",
                   caption="Development pooling curves: six-city pooled out-of-fold $\\mathrm{MAE}(P_w)-\\mathrm{MAE}(G)$ "
                           "over the dwellings in modelled segments, in rating points ($w=0$ is $P_0$ and $w=1$ is $P_1$).",
                   label="tab:si-development-curves")


def table_w_star(w_star: pd.DataFrame) -> str:
    counts = w_star.groupby(["target", "scheme", "family", "w_star"]).size()
    rows, keys = [], []
    for target in TARGETS:
        for scheme in ("T", "A"):
            for family in FAMILY_ORDER:
                row = [target, scheme, LABELS[family]]
                for w in GRIDS["T"]:
                    if w not in GRIDS[scheme]:
                        row.append("--")
                    else:
                        row.append(str(int(counts.get((target, scheme, family, w), 0))))
                rows.append(row)
                keys.append((target, scheme))
    return tabular("@{}lll" + "r" * 5 + "@{}", ["Target", "Scheme", "Family", "$w=0$", "$0.1$", "$0.25$", "$0.5$", "$1$"],
                   rows, group_rule=_group_starts(keys), size="\\footnotesize",
                   caption="Number of segments, over the six cities, whose weight $w^*_s$ chosen on development data took "
                           "each value (17 segments under T and 34 under A per family and target).",
                   label="tab:si-w-star")


# ---------------------------------------------------------------------------
# S7 Secondary contrasts
# ---------------------------------------------------------------------------


def table_loss_share(terms: pd.DataFrame, small: pd.DataFrame) -> str:
    rows, keys = [], []
    for pool in ("five_city", "westminster"):
        for target in TARGETS:
            for scheme in ("T", "A"):
                for family in FAMILY_ORDER:
                    a = terms.loc[terms["pool"].eq(pool) & terms["target"].eq(target) & terms["scheme"].eq(scheme)
                                  & terms["family"].eq(family) & terms["term"].eq("B - G")].iloc[0]
                    b = small.loc[small["pool"].eq(pool) & small["target"].eq(target) & small["scheme"].eq(scheme)
                                  & small["family"].eq(family)].iloc[0]
                    rows.append(["five cities" if pool == "five_city" else "Westminster", target, scheme, LABELS[family],
                                 signed(a["estimate"]), signed(a["low"]), signed(a["high"]), signed(b["estimate"]),
                                 signed(b["low"]), signed(b["high"]), thousands(b["dwellings"])])
                    keys.append((pool, target, scheme))
    extra = ["& & & & \\multicolumn{3}{c}{All modelled dwellings} & \\multicolumn{4}{c}{Segments under 15\\%} \\\\",
             "\\cmidrule(lr){5-7} \\cmidrule(l){8-11}"]
    return longtable("@{}llll" + "r" * 7 + "@{}", ["Pool", "Target", "Scheme", "Family", "Est.", "Low", "High", "Est.",
                                                  "Low", "High", "Dwellings"], rows, columns=11, header_extra=extra,
                     group_rule=_group_starts(keys),
                     caption="Loss share, $\\mathrm{MAE}(B)-\\mathrm{MAE}(G)$, in rating points with 95\\% bounds, over all "
                             "dwellings in modelled segments and over those in segments holding less than 15\\% of their "
                             "city's final fitting rows. $B$ was fitted under schemes T and A only.",
                     label="tab:si-loss-share")


def table_encoding(terms: pd.DataFrame) -> str:
    rows, keys = [], []
    for pool in ("five_city", "westminster"):
        for target in TARGETS:
            for family in FAMILY_ORDER:
                part = terms.loc[terms["pool"].eq(pool) & terms["target"].eq(target) & terms["scheme"].eq("T")
                                 & terms["family"].eq(family) & terms["term"].eq("encoding")]
                if part.empty:
                    continue
                item = part.iloc[0]
                rows.append(["five cities" if pool == "five_city" else "Westminster", target, LABELS[family],
                             signed(item["estimate"]), signed(item["low"]), signed(item["high"])])
                keys.append((pool, target))
    return tabular("@{}lllrrr@{}", ["Pool", "Target", "Family", "Est.", "Low", "High"], rows,
                   group_rule=_group_starts(keys), size="\\footnotesize",
                   caption="Encoding contrast under scheme T, $\\mathrm{MAE}(P_0)-\\mathrm{MAE}(E)$, in rating points with "
                           "95\\% bounds, for the four families that encode categories as indicator columns.",
                   label="tab:si-encoding")


def table_pair(pair: pd.DataFrame) -> str:
    rows, keys = [], []
    for pool in ("five_city", "westminster"):
        for target in TARGETS:
            for scheme in SCHEMES:
                item = pair.loc[pair["pool"].eq(pool) & pair["target"].eq(target) & pair["scheme"].eq(scheme)].iloc[0]
                rows.append(["five cities" if pool == "five_city" else "Westminster", target, scheme,
                             signed(item["estimate"]), signed(item["low"]), signed(item["high"]),
                             signed(item["first_net"]), signed(item["second_net"])])
                keys.append((pool, target))
    return tabular("@{}lllrrrrr@{}", ["Pool", "Target", "Scheme", "Est.", "Low", "High", "CatBoost net", "XGBoost net"],
                   rows, group_rule=_group_starts(keys), size="\\footnotesize",
                   caption="CatBoost's net difference minus XGBoost's, on the same dwellings and bootstrap replicates, in "
                           "rating points with 95\\% bounds; a negative value means that separate models helped CatBoost "
                           "more.",
                   label="tab:si-pair")


# ---------------------------------------------------------------------------
# S8 Development stage
# ---------------------------------------------------------------------------


def development_terms(pooled: pd.DataFrame) -> pd.DataFrame:
    mae = pooled.pivot_table(index=["target", "family", "scheme"], columns="arm", values="MAE")
    out = pd.DataFrame(index=mae.index)
    out["net"] = mae["P_0"] - mae["G"]
    out["tuning"] = mae["P_1"] - mae["G"]
    out["quantity"] = mae["N"] - mae["P_1"]
    out["specialisation"] = mae["P_0"] - mae["N"]
    return out


def table_development(pooled: pd.DataFrame, development: pd.DataFrame) -> str:
    terms = development_terms(pooled)
    comparison = development.set_index(["target", "family", "scheme"])
    rows, keys = [], []
    for target in TARGETS:
        for scheme in SCHEMES:
            for family in FAMILY_ORDER:
                key = (target, family, scheme)
                item, conf = terms.loc[key], comparison.loc[key]
                if abs(float(item["net"]) - float(conf["development_six_city"])) > TOLERANCE:
                    raise ValueError(f"development net {key} differs from the confirmation report")
                rows.append([target, scheme, LABELS[family], signed(item["net"]), signed(item["tuning"]),
                             signed(item["quantity"]), signed(item["specialisation"]), signed(conf["five_city"]),
                             signed(conf["westminster"])])
                keys.append((target, scheme))
    extra = ["& & & \\multicolumn{4}{c}{Development, six cities} & \\multicolumn{2}{c}{Confirmation net} \\\\",
             "\\cmidrule(lr){4-7} \\cmidrule(l){8-9}"]
    return longtable("@{}lll" + "r" * 6 + "@{}", ["Target", "Scheme", "Family", "Net", "Tuning", "Quantity",
                                                 "Specialisation", "Five cities", "Westminster"], rows, columns=9,
                     header_extra=extra, group_rule=_group_starts(keys),
                     caption="Development-stage decomposition, pooled over the out-of-fold predictions of the six "
                             "development pools, beside the confirmation net differences, in rating points. Development "
                             "estimates condition on the fold models and carry no interval.",
                     label="tab:si-development")


# ---------------------------------------------------------------------------
# S9 Exploratory analyses
# ---------------------------------------------------------------------------


def _weighted(frame: pd.DataFrame, keys: Sequence[str], values: Sequence[str]) -> pd.DataFrame:
    weighted = frame.assign(**{name: frame[name] * frame["dwellings"] for name in values})
    out = weighted.groupby(list(keys))[[*values, "dwellings"]].sum().reset_index()
    for name in values:
        out[name] = out[name] / out["dwellings"]
    return out


def table_x1(x1: pd.DataFrame, pooled: pd.DataFrame) -> str:
    pooled_x1 = _weighted(x1, ["target", "family", "level"], ["net", "pooled_0.25_minus_G"])
    full = development_terms(pooled)
    rows, keys = [], []
    for target in TARGETS:
        for family in PRIMARY:
            part = pooled_x1.loc[pooled_x1["target"].eq(target) & pooled_x1["family"].eq(family)].set_index("level")
            rows.append([target, LABELS[family], *[signed(part.loc[level, "net"]) for level in (0.125, 0.25, 0.5)],
                         signed(full.loc[(target, family, "T"), "net"]),
                         *[signed(part.loc[level, "pooled_0.25_minus_G"]) for level in (0.125, 0.25, 0.5)]])
            keys.append(target)
    extra = ["& & \\multicolumn{4}{c}{$P_0-G$} & \\multicolumn{3}{c}{$P_{0.25}-G$} \\\\",
             "\\cmidrule(lr){3-6} \\cmidrule(l){7-9}"]
    return tabular("@{}ll" + "r" * 7 + "@{}", ["Target", "Family", "1/8", "1/4", "1/2", "all", "1/8", "1/4", "1/2"], rows,
                   group_rule=_group_starts(keys), size="\\footnotesize", header_extra=extra,
                   caption="Exploratory analysis X1 (development data): six-city pooled differences under scheme T when each "
                           "fold's fitting rows were cut to an eighth, a quarter or a half by building group, in rating "
                           "points; all: the full development fits.",
                   label="tab:si-x1")


def table_x2(x2: pd.DataFrame) -> str:
    pooled = _weighted(x2, ["target", "family", "scheme"], ["net", "tuning", "quantity", "specialisation"])
    rows, keys = [], []
    for target in TARGETS:
        for scheme in ("K", "L"):
            for family in FAMILY_ORDER:
                item = pooled.loc[pooled["target"].eq(target) & pooled["scheme"].eq(scheme)
                                  & pooled["family"].eq(family)].iloc[0]
                rows.append([target, scheme, LABELS[family], signed(item["net"]), signed(item["tuning"]),
                             signed(item["quantity"]), signed(item["specialisation"])])
                keys.append((target, scheme))
    return tabular("@{}lll" + "r" * 4 + "@{}", ["Target", "Scheme", "Family", "Net", "Tuning", "Quantity", "Specialisation"],
                   rows, group_rule=_group_starts(keys), size="\\footnotesize",
                   caption="Exploratory analysis X2 (development data): six-city pooled decomposition under learned segments, "
                           "in rating points. K: eight k-means clusters of the recorded fields; L: leaves of a regression "
                           "tree fitted to the rating, an outcome-defined segmentation.",
                   label="tab:si-x2")


def table_x3(x3: pd.DataFrame) -> str:
    rows, keys = [], []
    for target in TARGETS:
        for family in PRIMARY:
            for slug in CITY_ORDER:
                item = x3.loc[x3["target"].eq(target) & x3["family"].eq(family) & x3["city"].eq(slug)].iloc[0]
                rows.append([target, LABELS[family], city(slug), thousands(item["dwellings"]),
                             plain(item["MAE_pooled_G"]), signed(item["own_minus_pooled"]),
                             signed(item["partial_minus_pooled"]), signed(item["size_match_minus_pooled"])])
                keys.append((target, family))
    return longtable("@{}lllrrrrr@{}", ["Target", "Family", "City", "Dwellings", "MAE, six-city model", "Own city",
                                        "$P_{0.25}$", "$N$"], rows, group_rule=_group_starts(keys),
                     caption="Exploratory analysis X3 (development data): each city's own model, its partially pooled model "
                             "($w=0.25$) and a size-matched model fitted on all six cities, each minus the model fitted to all "
                             "six cities, over the city's out-of-fold predictions, in rating points. Each city contributed at "
                             "most 20,000 dwellings.",
                     label="tab:si-x3")


# ---------------------------------------------------------------------------
# S10 Pilot
# ---------------------------------------------------------------------------


def table_pilot(pilot: Mapping[str, Any], intervals: pd.DataFrame) -> str:
    rows = [[name, "met" if item["met"] else "not met", tex_escape(item["evidence"]).replace("−", "$-$")]
            for name, item in pilot["criteria"].items()]
    return tabular("@{}llp{0.72\\textwidth}@{}", ["Criterion", "Result", "Evidence"], rows, size="\\footnotesize",
                   caption="Pilot criteria (Westminster and Solihull development pools, SAP, schemes T and A). C1: "
                           "correctness; C2: projected compute; C3: precision of the Westminster scheme-T estimates; C4: "
                           "modelled segments and the share of dwellings outside them.",
                   label="tab:si-pilot")


def table_pilot_effects(intervals: pd.DataFrame) -> str:
    rows, keys = [], []
    for pool in (WESTMINSTER, "E08000029_Solihull"):
        for family in FAMILY_ORDER:
            item = intervals.loc[intervals["pool"].eq(pool) & intervals["family"].eq(family) & intervals["scheme"].eq("T")
                                 & intervals["term"].eq("P_0 - G")].iloc[0]
            rows.append([city(pool), LABELS[family], signed(item["estimate"]), signed(item["low"]), signed(item["high"])])
            keys.append(pool)
    return tabular("@{}llrrr@{}", ["Pool", "Family", "Est.", "Low", "High"], rows, group_rule=_group_starts(keys),
                   size="\\footnotesize",
                   caption="Pilot net differences $\\mathrm{MAE}(P_0)-\\mathrm{MAE}(G)$ for SAP under scheme T, over the "
                           "out-of-fold predictions of the two pilot pools, in rating points with 95\\% building-group "
                           "bootstrap bounds.",
                   label="tab:si-pilot-effects")


# ---------------------------------------------------------------------------
# S11 Registration and data-access record
# ---------------------------------------------------------------------------


def table_timeline(data: Mapping[str, Any]) -> str:
    ledger = data["ledger"]

    def first(stage: str) -> str:
        return next(event["accessed_at_utc"] for event in ledger if event["stage"] == stage)

    steps = [
        ("Preflight: pools, confirmation sets, folds and segments fixed", data["preflight"]["created_at_utc"]),
        ("Reproduction of the companion models", data["reproduce"]["created_at_utc"]),
        ("Pilot: first rating read", first("pilot")),
        ("Pilot summary", data["pilot"]["created_at_utc"]),
        ("Development pools read", data["development_read"]["created_at_utc"]),
        ("Development fits collected", data["collect_develop"]["collected_at_utc"]),
        ("Decision rule and weights fixed", data["rule_manifest"]["frozen_at_utc"]),
        ("Final fits collected", data["collect_final"]["collected_at_utc"]),
        ("Predictions and inputs fixed before the confirmation read", data["freeze"]["frozen_at_utc"]),
        ("Author's confirmation of the read recorded", data["authorisation"]["recorded_at_utc"]),
        ("Confirmation ratings read", data["read_record"]["created_at_utc"]),
        ("Registered evaluation", data["hypotheses"]["created_at_utc"]),
        ("Report of the registered quantities", data["report_manifest"]["created_at_utc"]),
        ("Within-family AUC, added afterwards", data["post_manifest"]["created_at_utc"]),
    ]
    rows = [[text, stamp.replace("T", " ").replace("Z", "")] for text, stamp in steps]
    stamps = [stamp for _, stamp in steps]
    if stamps[4:] != sorted(stamps[4:]):
        raise ValueError("the recorded steps are out of order")
    return tabular("@{}p{0.62\\textwidth}l@{}", ["Step", "Recorded (UTC)"], rows, size="\\footnotesize",
                   caption="Order of the study's steps, from the records each step wrote.",
                   label="tab:si-timeline")


LEDGER_STAGES = {"reproduce": "reproduction", "pilot": "pilot", "develop": "development", "unseal": "confirmation"}


def table_ledger(ledger: Sequence[Mapping[str, Any]]) -> str:
    rows = []
    for event in ledger:
        rows.append([event["sequence"], LEDGER_STAGES[event["stage"]], city(event["city_slug"]),
                     event["split"].replace("val", "validation"),
                     thousands(event["rows"]), ", ".join(event["targets"]),
                     event["accessed_at_utc"].replace("T", " ").replace("Z", "")])
    return longtable("@{}rlllrll@{}", ["No.", "Stage", "City", "Partition", "Dwellings", "Ratings", "Read (UTC)"],
                     rows,
                     caption="Every read of ratings in the study, from its hash-chained access record. Each entry carries the "
                             "hash of the rows read, of the workbook and of the values, and the hash of the previous entry.",
                     label="tab:si-ledger")


def table_within(within: pd.DataFrame) -> str:
    rows, keys = [], []
    for target in TARGETS:
        for family in ("all primary families", *PRIMARY):
            item = within.loc[within["target"].eq(target) & within["family"].eq(family)].iloc[0]
            label = "all four" if family == "all primary families" else LABELS[family]
            rows.append([target, label, int(item["cells"]), f"{int(item['helped'])} ({percent(item['helped_share'])}\\%)",
                         plain(item["auc"]), plain(item["low"]), plain(item["high"]), int(item["replicates_dropped"])])
            keys.append(target)
    return tabular("@{}llrrrrrr@{}", ["Target", "Family", "Cells", "Helped", "AUC", "2.5th", "97.5th", "Dropped"], rows,
                   group_rule=_group_starts(keys), size="\\footnotesize",
                   caption="AUC of the decision rule over the confirmation cells, pooled (the registered H6) and within each "
                           "family, computed after the confirmation ratings were read. Helped: cells where the separate model "
                           "was the more accurate. Percentiles: over 1,000 building-group replicates in which each cell's "
                           "net difference was recomputed; Dropped counts replicates whose cells were all of one class.",
                   label="tab:si-within-family")


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def build_tables(data: Mapping[str, Any]) -> dict[str, str]:
    collects = {stage: data[f"collect_{stage}"] for stage in ("develop", "explore", "explore_x2", "final")}
    return {
        "roles.tex": table_roles(),
        "pools.tex": table_pools(data["preflight"]),
        "fields.tex": table_fields(),
        "segments.tex": table_segments(data["preflight"], data["features"], data["sets"]),
        "grids.tex": table_grids(),
        "reproduction.tex": table_reproduction(data["reproduce"], data["comparison"]),
        "compute.tex": table_compute(data["pilot"], collects),
        "rule.tex": table_rule(data["rule"]),
        "rule_auc.tex": table_rule_auc(data["development_summary"], data["hypotheses"]),
        **{f"terms_{scheme.lower()}.tex": table_terms(data["terms"], scheme) for scheme in SCHEMES},
        "accuracy.tex": table_accuracy(data["accuracy"]),
        "city.tex": table_city(data["cells"]),
        "segments_sap.tex": table_segment_nets(data["segments"], "SAP"),
        "segments_ei.tex": table_segment_nets(data["segments"], "EI"),
        "development_curves.tex": table_development_curves(data["development_pooled"]),
        "w_star.tex": table_w_star(data["w_star"]),
        "loss_share.tex": table_loss_share(data["terms"], data["small"]),
        "encoding.tex": table_encoding(data["terms"]),
        "pair.tex": table_pair(data["pair"]),
        "development.tex": table_development(data["development_pooled"], data["development"]),
        "x1.tex": table_x1(data["x1"], data["development_pooled"]),
        "x2.tex": table_x2(data["x2"]),
        "x3.tex": table_x3(data["x3"]),
        "pilot.tex": table_pilot(data["pilot"], data["pilot_intervals"]),
        "pilot_effects.tex": table_pilot_effects(data["pilot_intervals"]),
        "timeline.tex": table_timeline(data),
        "ledger.tex": table_ledger(data["ledger"]),
        "within_family.tex": table_within(data["within"]),
    }


def _publish(source: Path, destination: Path, previous: str | None = None) -> str:
    """Copy byte-identically; an existing file is replaced only if it is this builder's previous draft (``previous``)."""
    digest = sha256_file(source)
    if destination.exists() and sha256_file(destination) not in (digest, previous):
        raise FileExistsError(f"{destination} exists with other content; publish a new version instead")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    if sha256_file(destination) != digest:
        raise ValueError(f"{destination} is not byte-identical to {source.name}")
    return digest


def build_si(repository: Path, *, writing: Path | None = None) -> Path:
    """Write every SI table and the Supplementary Data, with a manifest; optionally publish to the Writing repository."""
    from property_energy.modeling import paper4_runner as runner

    repository = Path(repository)
    study = repository / STUDY_DIR
    events_before = len(runner.read_ledger(study)["events"])
    data = load_inputs(repository)
    output = repository / SI_OUTPUT
    previous_manifest = output / "manifest.json"
    previous = (json.loads(previous_manifest.read_text(encoding="utf-8")).get("published", {})
                if previous_manifest.exists() else {})
    (output / "si_tables").mkdir(parents=True, exist_ok=True)
    (output / "supplementary_data").mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    for name, text in build_tables(data).items():
        path = output / "si_tables" / name
        path.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
        outputs[f"si_tables/{name}"] = sha256_file(path)
    for name, source in SUPPLEMENTARY_DATA.items():
        shutil.copyfile(study / source, output / "supplementary_data" / name)
        outputs[f"supplementary_data/{name}"] = sha256_file(output / "supplementary_data" / name)
        if outputs[f"supplementary_data/{name}"] != data["hashes"][source]:
            raise ValueError(f"supplementary data {name} differs from its checked source")
    if len(runner.read_ledger(study)["events"]) != events_before:
        raise RuntimeError("the access ledger changed while building the SI")
    published: dict[str, str] = {}
    if writing is not None:
        writing = Path(writing)
        for name in outputs:
            key = f"Writing/paper4/{name}"
            published[key] = _publish(output / name, writing / "paper4" / name, previous.get(key))
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "request": "author, 2026-11-16: 可以，先构建补充材料",
        "code_sha256": {"paper4_si": sha256_file(Path(__file__).resolve()),
                        "paper4_figures": sha256_file(Path(figures.__file__).resolve())},
        "inputs": data["hashes"],
        "ledger_events": events_before,
        "outputs": outputs,
        "published": published,
    }
    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def aux_labels(aux: Path) -> dict[str, str]:
    """Label → printed number from a LaTeX .aux file (hyperref's five-field \\newlabel)."""
    import re

    pattern = re.compile(r"\\newlabel\{(?P<label>[^}]+)\}\{\{(?P<number>[^}]*)\}")
    labels = {}
    for line in Path(aux).read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.match(line)
        if match and not match.group("label").startswith(("sub@", "LT@")) and "@cref" not in match.group("label"):
            labels[match.group("label")] = match.group("number")
    return labels


def write_cross_references(paper: Path) -> Path:
    """``cross_document_references.tex`` from the built main text and SI, as for Paper 3."""
    paper = Path(paper)
    main = aux_labels(paper / "build" / "main.aux")
    supplement = aux_labels(paper / "build" / "supplementary_information.aux")
    lines = ["% Generated by property_energy.modeling.paper4_si.write_cross_references from build/main.aux and",
             "% build/supplementary_information.aux; included by both independently compilable documents.",
             "\\newcommand{\\SIref}[1]{\\csname PFourSI#1\\endcsname}",
             "\\newcommand{\\Mainref}[1]{\\csname PFourMain#1\\endcsname}"]
    lines += [f"\\expandafter\\def\\csname PFourSI{label}\\endcsname{{{number}}}" for label, number in supplement.items()
              if label.startswith(("sec:si-", "tab:si-", "fig:si-", "eq:si-"))]
    lines += [f"\\expandafter\\def\\csname PFourMain{label}\\endcsname{{{number}}}" for label, number in main.items()
              if label.startswith(("sec:", "tab:", "fig:", "eq:"))]
    path = paper / "cross_document_references.tex"
    path.write_bytes(("\n".join(lines) + "\n").replace("\n", "\r\n").encode("utf-8"))
    return path


def build_si_figures(repository: Path, output: Path = FIGURE_OUTPUT) -> Path:
    """EI versions of Figures 5 and 6 (previews); the SAP plotted values must equal the approved previews' exactly."""
    from property_energy.modeling import paper4_runner as runner

    repository = Path(repository)
    study = repository / STUDY_DIR
    output = output if output.is_absolute() else repository / output
    output.mkdir(parents=True, exist_ok=True)
    events_before = len(runner.read_ledger(study)["events"])
    inputs = figures.load_inputs(study)
    checks: dict[str, Any] = {}
    builders = {
        "paper4_fig5_partial_pooling": lambda target: figures.figure5(inputs["terms"], inputs["h5"], inputs["hypotheses"],
                                                                      target=target),
        "paper4_fig6_where_segments_help": lambda target: figures.figure6(inputs["segments"], inputs["h6"],
                                                                          inputs["hypotheses"], target=target),
    }
    verification: dict[str, Any] = {}
    for name, build in builders.items():
        with mpl.rc_context(figures.STYLE):
            fig, plotted = build("SAP")
        plt.close(fig)
        check = output / f"check_{name}_sap_values.csv"
        plotted.to_csv(check, index=False)
        stored = repository / PREVIEW_DIR / f"{name}_values.csv"
        same = sha256_file(check) == sha256_file(stored)
        if not same:
            raise ValueError(f"{name}: the SAP plotted values differ from the approved preview")
        checks[name] = {"sap_values_identical_to_approved_preview": same, "sha256": sha256_file(stored)}
        si_name = name.replace("paper4_fig", "paper4_si_fig") + "_ei"
        with mpl.rc_context(figures.STYLE):
            fig, plotted = build("EI")
            verification[si_name] = figures.export(fig, output / si_name)
        plotted.to_csv(output / f"{si_name}_values.csv", index=False)
    if len(runner.read_ledger(study)["events"]) != events_before:
        raise RuntimeError("the access ledger changed while drawing")
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "preview for the author; not published to Writing/figures",
        "code_sha256": {"paper4_figures": sha256_file(Path(figures.__file__).resolve()),
                        "paper4_si": sha256_file(Path(__file__).resolve())},
        "sap_checks": checks,
        "verification": verification,
        "outputs": {path.name: sha256_file(path) for path in sorted(output.iterdir()) if path.name != "manifest.json"},
    }
    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
