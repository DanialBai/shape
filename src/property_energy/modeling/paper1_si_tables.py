"""Paper 1 supplementary tables exported from verified WP5 aggregates.

Every fragment is a complete ``tabular`` environment rendered from an
aggregate row of the verified ``final_evaluation`` metric tables or a frozen
training manifest. No estimate is recomputed. The fragments are intended for
``\\input`` in ``Writing/paper1/supplementary_information.tex`` so that no
supplementary number is retyped by hand. Registered in
``docs/superpowers/specs/2026-09-05-paper1-presentation-aggregates-amendment.md``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from property_energy.data_prep.reporting import sha256_file
from property_energy.modeling.paper1_figures import (
    COMBINATION_STRATEGIES,
    REGIME_ORDER,
    STRATEGY_LABELS,
    _metrics_dir,
    cohort_composition_table,
    paired_gain_table,
    supported_subgroups,
    training_cost_table,
)
from property_energy.modeling.protocol import FOUNDATION_MODELS, FOUNDATION_OUTPUT_ROOT
from property_energy.modeling.wp5_figures import CITY_LABELS, MODEL_LABELS

REGIME_TEXT = {
    "within_city": "Within-city",
    "zero_shot": "Zero-shot",
    "few_shot_500": "500 labels",
    "few_shot_2000": "2,000 labels",
    "few_shot_5000": "5,000 labels",
}
AXIS_TEXT = {
    "CONSTRUCTION_AGE_BAND": "Construction age",
    "MAIN_FUEL": "Main fuel",
    "PROPERTY_TYPE": "Property type",
}
CITY_ORDER = tuple(CITY_LABELS)


def _tex(value: Any) -> str:
    text = str(value)
    return (
        text.replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
        .replace("#", "\\#")
    )


def _num(value: Any, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "--"
    text = f"{float(value):.{digits}f}"
    return text.replace("-", "$-$") if text.startswith("-") else text


def _pct(value: Any, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "--"
    return f"{100 * float(value):.{digits}f}"


def _int(value: Any) -> str:
    return f"{int(round(float(value))):,}"


def _tabular(
    header: list[str],
    rows: list[list[str]],
    spec: str,
    *,
    groups: list[int] | None = None,
) -> str:
    """Render a booktabs tabular; ``groups`` lists row indices preceded by a midrule."""
    lines = [f"\\begin{{tabular}}{{{spec}}}", "  \\toprule", "  " + " & ".join(header) + " \\\\", "  \\midrule"]
    for index, row in enumerate(rows):
        if groups and index in groups and index > 0:
            lines.append("  \\midrule")
        lines.append("  " + " & ".join(row) + " \\\\")
    lines.extend(["  \\bottomrule", "\\end{tabular}"])
    return "\n".join(lines) + "\n"


def point_metrics_fragment(metrics_dir: Path) -> tuple[str, pd.DataFrame]:
    frame = pd.read_csv(metrics_dir / "point_metrics.csv")
    frame = frame.loc[frame["regime"].astype(str).eq("point_model")]
    rows: list[list[str]] = []
    groups: list[int] = []
    table_rows: list[dict[str, Any]] = []
    for city in CITY_ORDER:
        groups.append(len(rows))
        for model in FOUNDATION_MODELS:
            record: dict[str, Any] = {"city": CITY_LABELS[city], "model": MODEL_LABELS[model]}
            cells = [CITY_LABELS[city] if model == FOUNDATION_MODELS[0] else "", MODEL_LABELS[model]]
            for target in ("SAP", "EI"):
                hit = frame.loc[
                    frame["city_slug"].eq(city) & frame["model"].eq(model) & frame["target"].eq(target)
                ]
                if hit.empty:
                    cells.extend(["--", "--", "--"])
                    continue
                row = hit.iloc[0]
                record.update({f"{target}_MAE": row["MAE"], f"{target}_RMSE": row["RMSE"], f"{target}_R2": row["R2"]})
                cells.extend([_num(row["MAE"]), _num(row["RMSE"]), _num(row["R2"])])
            rows.append(cells)
            table_rows.append(record)
    header = ["City", "Model", "SAP MAE", "SAP RMSE", "SAP $R^2$", "EI MAE", "EI RMSE", "EI $R^2$"]
    return _tabular(header, rows, "llrrrrrr", groups=groups), pd.DataFrame(table_rows)


def training_cost_fragment(cost: pd.DataFrame) -> str:
    rows = []
    reference = float(cost.loc[cost["family"].eq("lightgbm"), "train_seconds_total"].iloc[0]) if (cost["family"] == "lightgbm").any() else float(cost["train_seconds_total"].min())
    for _, row in cost.iterrows():
        rows.append(
            [
                MODEL_LABELS[row["family"]],
                _num(row["mean_MAE_SAP"]),
                _num(row["mean_MAE_EI"]),
                _int(row["train_seconds_SAP"]),
                _int(row["train_seconds_EI"]),
                _int(row["train_seconds_total"]),
                _num(float(row["train_seconds_total"]) / reference, 1),
            ]
        )
    header = ["Family", "SAP MAE", "EI MAE", "SAP (s)", "EI (s)", "Total (s)", "Relative to LightGBM"]
    return _tabular(header, rows, "lrrrrrr")


def paired_gain_fragment(gains: pd.DataFrame, target: str) -> str:
    block = gains.loc[gains["target"].eq(target)]
    rows: list[list[str]] = []
    groups: list[int] = []
    for city in CITY_ORDER:
        groups.append(len(rows))
        for regime in REGIME_ORDER:
            cells: list[str] = []
            present = False
            for strategy in COMBINATION_STRATEGIES:
                hit = block.loc[
                    block["city_slug"].eq(city) & block["regime"].eq(regime) & block["strategy"].eq(strategy)
                ]
                if hit.empty:
                    cells.append("--")
                    continue
                present = True
                row = hit.iloc[0]
                mark = "$^{*}$" if bool(row["resolved"]) else ""
                cells.append(f"{_num(row['estimate'])} ({_num(row['lower_95'])}, {_num(row['upper_95'])}){mark}")
            if present:
                rows.append([CITY_LABELS[city] if regime in ("within_city", "zero_shot") else "", REGIME_TEXT[regime]] + cells)
    header = ["City", "Regime"] + [STRATEGY_LABELS[s] for s in COMBINATION_STRATEGIES]
    return _tabular(header, rows, "llrrrr", groups=groups)


def interval_fragment(metrics_dir: Path, target: str) -> tuple[str, pd.DataFrame]:
    frame = pd.read_csv(metrics_dir / "interval_metrics.csv")
    frame = frame.loc[frame["target"].eq(target)]
    nominal = frame["nominal_coverage"].astype(float)
    frame = frame.assign(nominal=nominal.where(nominal > 1, nominal * 100).round().astype(int))
    keys = ["model", "regime"]
    means = frame.groupby(keys + ["nominal"], as_index=False)[
        ["coverage", "mean_width", "interval_score", "lower_tail_failure", "upper_tail_failure", "unsupported_rate"]
    ].mean()
    rows: list[list[str]] = []
    groups: list[int] = []
    records: list[dict[str, Any]] = []
    for model in FOUNDATION_MODELS:
        groups.append(len(rows))
        for regime in REGIME_ORDER:
            c90 = means.loc[means["model"].eq(model) & means["regime"].eq(regime) & means["nominal"].eq(90)]
            c95 = means.loc[means["model"].eq(model) & means["regime"].eq(regime) & means["nominal"].eq(95)]
            if c95.empty:
                continue
            r95 = c95.iloc[0]
            cov90 = c90.iloc[0]["coverage"] if not c90.empty else None
            rows.append(
                [
                    "",
                    REGIME_TEXT[regime],
                    _pct(cov90),
                    _pct(r95["coverage"]),
                    _num(r95["mean_width"], 2),
                    _num(r95["interval_score"], 2),
                    _pct(r95["lower_tail_failure"]),
                    _pct(r95["upper_tail_failure"]),
                    _pct(r95["unsupported_rate"]),
                ]
            )
            records.append({"model": model, "regime": regime, "coverage_90": cov90, **{k: r95[k] for k in c95.columns if k not in keys + ["nominal"]}})
    # Fill the model label only on the first row of each group.
    for start in groups:
        if start < len(rows):
            rows[start][0] = MODEL_LABELS[records[start]["model"]]
    header = ["Model", "Regime", "Cov.\\ 90 (\\%)", "Cov.\\ 95 (\\%)", "Width 95", "Interval score", "Lower tail (\\%)", "Upper tail (\\%)", "Unsupported (\\%)"]
    return _tabular(header, rows, "llrrrrrrr", groups=groups), pd.DataFrame(records)


def subgroups_below_fragment(metrics_dir: Path, *, regime: str = "few_shot_5000", threshold: float = 0.90) -> tuple[str, pd.DataFrame]:
    supported = supported_subgroups(metrics_dir)
    block = supported.loc[supported["regime"].eq(regime) & (supported["coverage_95"].astype(float) < threshold)]
    block = block.sort_values(["coverage_95", "city_slug"])
    rows = [
        [
            CITY_LABELS[str(row["city_slug"])],
            str(row["target"]),
            AXIS_TEXT.get(str(row["subgroup_axis"]), _tex(row["subgroup_axis"])),
            _tex(row["subgroup_level"]),
            f"{_int(row['selected_rows'])}/{_int(row['selected_building_groups'])}",
            _pct(row["coverage_95"]),
            _pct(row["serious_error_rate"]),
            _num(row["MAE"], 2),
        ]
        for _, row in block.iterrows()
    ]
    header = ["City", "Target", "Axis", "Level", "Rows/groups", "Cov.\\ 95 (\\%)", "Serious (\\%)", "MAE"]
    keep = ["city_slug", "target", "subgroup_axis", "subgroup_level", "selected_rows", "selected_building_groups", "coverage_95", "serious_error_rate", "MAE"]
    return _tabular(header, rows, "lllLrrrr".replace("L", "p{0.24\\linewidth}"), ), block[keep].reset_index(drop=True)


def switching_fragment(metrics_dir: Path) -> tuple[str, pd.DataFrame]:
    frame = pd.read_csv(metrics_dir / "selection_switching.csv")
    steps = [("zero_shot", "few_shot_500"), ("few_shot_500", "few_shot_2000"), ("few_shot_2000", "few_shot_5000")]
    rows: list[list[str]] = []
    groups: list[int] = []
    for city in CITY_ORDER:
        if city not in set(frame["city_slug"]):
            continue
        groups.append(len(rows))
        for target in ("SAP", "EI"):
            cells = [CITY_LABELS[city] if target == "SAP" else "", target]
            for src, dst in steps:
                hit = frame.loc[frame["city_slug"].eq(city) & frame["target"].eq(target) & frame["from_regime"].eq(src) & frame["to_regime"].eq(dst)]
                cells.append(_pct(hit.iloc[0]["model_switch_rate"]) if not hit.empty else "--")
            rows.append(cells)
    header = ["City", "Target", "Zero-shot $\\to$ 500 (\\%)", "500 $\\to$ 2,000 (\\%)", "2,000 $\\to$ 5,000 (\\%)"]
    return _tabular(header, rows, "llrrr", groups=groups), frame


def referral_reasons_fragment(metrics_dir: Path) -> tuple[str, pd.DataFrame]:
    frame = pd.read_csv(metrics_dir / "referral_reasons.csv")
    summary = (
        frame.groupby("reason", as_index=False)["rate"]
        .agg(mean="mean", minimum="min", maximum="max", regimes="count")
        .sort_values("mean", ascending=False)
    )
    rows = [
        [_tex(row["reason"]), _int(row["regimes"]), _pct(row["mean"], 2), _pct(row["minimum"], 2), _pct(row["maximum"], 2)]
        for _, row in summary.iterrows()
    ]
    header = ["Referral reason", "Regimes", "Mean (\\%)", "Min (\\%)", "Max (\\%)"]
    return _tabular(header, rows, "lrrrr"), summary


def risk_coverage_fragment(metrics_dir: Path) -> tuple[str, pd.DataFrame]:
    frame = pd.read_csv(metrics_dir / "risk_coverage.csv")
    rows: list[list[str]] = []
    groups: list[int] = []
    records: list[dict[str, Any]] = []
    for city in CITY_ORDER:
        groups.append(len(rows))
        for regime in REGIME_ORDER:
            block = frame.loc[frame["city_slug"].eq(city) & frame["regime"].eq(regime)]
            if block.empty:
                continue

            def value(fraction: float) -> float | None:
                hit = block.loc[(block["coverage_target"].astype(float) - fraction).abs() < 1e-9]
                return float(hit.iloc[0]["joint_serious_error_rate"]) if not hit.empty else None

            record = {"city_slug": city, "regime": regime, "retained_5": value(0.05), "retained_10": value(0.10), "retained_25": value(0.25), "base": value(1.0)}
            records.append(record)
            rows.append(
                [CITY_LABELS[city] if regime in ("within_city", "zero_shot") else "", REGIME_TEXT[regime]]
                + [_pct(record[k]) for k in ("retained_5", "retained_10", "retained_25", "base")]
            )
    header = ["City", "Regime", "Lowest-risk 5\\%", "Lowest-risk 10\\%", "Lowest-risk 25\\%", "All properties"]
    return _tabular(header, rows, "llrrrr", groups=groups), pd.DataFrame(records)


def cohort_composition_fragment(cohort: pd.DataFrame) -> str:
    types = [c for c in ("Flat", "House", "Bungalow", "Maisonette", "Park home") if f"share_{c}" in cohort.columns]
    rows: list[list[str]] = []
    groups: list[int] = []
    for city in CITY_ORDER:
        block = cohort.loc[cohort["city_slug"].eq(city)]
        if block.empty:
            continue
        groups.append(len(rows))
        for stratum in ("recent", "earlier", "all"):
            hit = block.loc[block["stratum"].eq(stratum)]
            if hit.empty:
                continue
            row = hit.iloc[0]
            rows.append(
                [CITY_LABELS[city] if stratum == "recent" else "", {"recent": "Recent band", "earlier": "Earlier bands", "all": "All dwellings"}[stratum], _int(row["rows"])]
                + [_pct(row[f"share_{t}"]) for t in types]
            )
    header = ["City", "Stratum", "Dwellings"] + [f"{t} (\\%)" for t in types]
    return _tabular(header, rows, "llr" + "r" * len(types), groups=groups)


def export_paper1_si_tables(
    *,
    output_root: Path = FOUNDATION_OUTPUT_ROOT,
    prepared_root: Path = Path("outputs/prepared_data/multicity_building_grouped_v1"),
    tables_root: Path = Path("outputs/tables/paper1"),
) -> Path:
    """Write every Paper 1 supplementary table fragment and its CSV, with a manifest."""
    output_root = Path(output_root)
    metrics_dir = _metrics_dir(output_root)
    tables_root = Path(tables_root)
    tables_root.mkdir(parents=True, exist_ok=True)

    cost = training_cost_table(output_root, metrics_dir)
    gains = paired_gain_table(metrics_dir)
    cohort = cohort_composition_table(Path(prepared_root))

    fragments: dict[str, tuple[str, pd.DataFrame | None]] = {}
    fragments["si_point_metrics_by_city"] = point_metrics_fragment(metrics_dir)
    fragments["si_training_cost"] = (training_cost_fragment(cost), cost)
    fragments["si_paired_gain_sap"] = (paired_gain_fragment(gains, "SAP"), gains.loc[gains["target"].eq("SAP")])
    fragments["si_paired_gain_ei"] = (paired_gain_fragment(gains, "EI"), gains.loc[gains["target"].eq("EI")])
    fragments["si_interval_sap"] = interval_fragment(metrics_dir, "SAP")
    fragments["si_interval_ei"] = interval_fragment(metrics_dir, "EI")
    fragments["si_subgroups_below_90"] = subgroups_below_fragment(metrics_dir)
    fragments["si_route_switching"] = switching_fragment(metrics_dir)
    fragments["si_referral_reasons"] = referral_reasons_fragment(metrics_dir)
    fragments["si_risk_coverage"] = risk_coverage_fragment(metrics_dir)
    fragments["si_cohort_composition"] = (cohort_composition_fragment(cohort), cohort)

    manifest: dict[str, Any] = {
        "schema_version": "paper1_si_tables_v1",
        "amendment": "docs/superpowers/specs/2026-09-05-paper1-presentation-aggregates-amendment.md",
        "recomputed_estimates": False,
        "sources": {
            name: sha256_file(metrics_dir / name)
            for name in (
                "point_metrics.csv",
                "bootstrap_intervals.csv",
                "interval_metrics.csv",
                "subgroup_metrics.csv",
                "selection_switching.csv",
                "referral_reasons.csv",
                "risk_coverage.csv",
            )
        },
        "fragments": {},
    }
    for name, (tex, frame) in fragments.items():
        tex_path = tables_root / f"{name}.tex"
        tex_path.write_text(tex, encoding="utf-8")
        entry = {"tex": sha256_file(tex_path)}
        if frame is not None:
            csv_path = tables_root / f"{name}.csv"
            frame.to_csv(csv_path, index=False)
            entry["csv"] = sha256_file(csv_path)
        manifest["fragments"][name] = entry
    manifest_path = tables_root / "paper1_si_tables_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path
