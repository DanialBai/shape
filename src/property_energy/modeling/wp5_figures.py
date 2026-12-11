"""Registered Python-only publication figures for verified WP5 aggregates."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any, Callable, Mapping
from uuid import uuid4

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from property_energy.config import TARGETS
from property_energy.data_prep.cities import CITY_SPECS
from property_energy.data_prep.reporting import sha256_file
from property_energy.modeling.artifacts import write_checksum_manifest
from property_energy.modeling.protocol import (
    FINAL_EVALUATION_VERSION,
    FOUNDATION_MODELS,
    FOUNDATION_OUTPUT_ROOT,
    GATE_MAX_SERIOUS_ERROR_RATE,
    GATE_MIN_ACCEPTED_GROUPS,
    GATE_MIN_ACCEPTED_ROWS,
)
from property_energy.modeling.provenance import artifact_provenance, canonical_json_sha256
from property_energy.modeling.wp5_execution import _bundle_hash


MODEL_COLORS: Mapping[str, str] = {
    "ridge": "#6B7280",
    "random_forest": "#4C78A8",
    "lightgbm": "#72B7B2",
    "xgboost": "#F2CF5B",
    "catboost": "#E99675",
    "multimodal": "#B279A2",
}
MODEL_LABELS: Mapping[str, str] = {
    "ridge": "Ridge",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "multimodal": "Multimodal",
}
REGIME_COLORS: Mapping[str, str] = {
    "within_city": "#4C78A8",
    "zero_shot": "#6B7280",
    "few_shot_500": "#9CC5A1",
    "few_shot_2000": "#55A868",
    "few_shot_5000": "#2F6F44",
}
CITY_LABELS = {city.slug: city.name for city in CITY_SPECS}
CITY_MARKERS = {
    city.slug: marker
    for city, marker in zip(CITY_SPECS, ("o", "s", "^", "D", "P", "X"))
}
REGIME_LABELS = {
    "within_city": "Within-city",
    "zero_shot": "Zero-shot",
    "few_shot_500": "500",
    "few_shot_2000": "2,000",
    "few_shot_5000": "5,000",
}
CITY_ABBREVIATIONS = {
    "E09000033_Westminster": "W",
    "E06000023_Bristol": "Br",
    "E08000003_Manchester": "M",
    "E08000012_Liverpool": "L",
    "E08000025_Birmingham": "B",
    "E08000029_Solihull": "S",
}
EXTERNAL_CITY_COLORS: Mapping[str, str] = {
    "E06000023_Bristol": "#4C78A8",
    "E08000003_Manchester": "#F28E2B",
    "E08000012_Liverpool": "#59A14F",
    "E08000025_Birmingham": "#E15759",
    "E08000029_Solihull": "#B279A2",
}
GATE_REASON_ORDER = (
    "source_development_risk_not_met",
    "inherited_uncertified_source_gate",
    "insufficient_calibration_evidence",
    "target_development_risk_not_met",
    "independent_certification_failed",
    "certified",
)
GATE_REASON_LABELS = {
    "source_development_risk_not_met": "Source development\nrisk not met",
    "inherited_uncertified_source_gate": "Inherited\nsource gate",
    "insufficient_calibration_evidence": "Insufficient\ncalibration evidence",
    "target_development_risk_not_met": "Target development\nrisk not met",
    "independent_certification_failed": "Independent\ncertification failed",
    "certified": "Certified",
}
GATE_REASON_COLORS = {
    "source_development_risk_not_met": "#B45309",
    "inherited_uncertified_source_gate": "#6B7280",
    "insufficient_calibration_evidence": "#4C78A8",
    "target_development_risk_not_met": "#B279A2",
    "independent_certification_failed": "#7F1D1D",
    "certified": "#2F6F44",
}
DEPLOYABLE_SUBGROUP_AXES = (
    "PROPERTY_TYPE",
    "CONSTRUCTION_AGE_BAND",
    "MAIN_FUEL",
)


def configure_publication_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.5,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "xtick.labelsize": 5.8,
            "ytick.labelsize": 5.8,
            "legend.fontsize": 5.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.0,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def _panel_label(axis, label: str) -> None:
    axis.text(
        -0.12,
        1.05,
        label,
        transform=axis.transAxes,
        fontsize=8,
        fontweight="bold",
        va="bottom",
    )


def _city_positions(values: pd.Series) -> tuple[np.ndarray, list[str]]:
    order = [city.slug for city in CITY_SPECS]
    lookup = {city: index for index, city in enumerate(order)}
    return values.astype(str).map(lookup).to_numpy(dtype=float), [
        CITY_LABELS[city] for city in order
    ]


def _gate_reason(*, city_slug: str, regime: str, state: Mapping[str, Any]) -> str:
    certification = state.get("certification", {})
    feasibility = state.get("feasibility", {})
    operational_mode = str(certification.get("operational_mode", ""))
    certification_status = str(certification.get("status", ""))
    feasibility_status = str(feasibility.get("status", ""))
    if operational_mode != "refer_all":
        return "certified"
    if regime == "zero_shot":
        return "inherited_uncertified_source_gate"
    if feasibility_status == "insufficient_evidence_refer_all_without_outcomes":
        return "insufficient_calibration_evidence"
    if certification_status == "independent_certification_failed":
        return "independent_certification_failed"
    if regime == "within_city" and city_slug == "E09000033_Westminster":
        return "source_development_risk_not_met"
    return "target_development_risk_not_met"


def _best_gate_development_row(path: Path) -> dict[str, float | int] | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    metrics = pd.read_csv(path)
    required = {
        "accepted_rows",
        "accepted_building_groups",
        "joint_serious_failures",
        "serious_error_rate",
        "conservative_upper",
    }
    if metrics.empty or not required.issubset(metrics.columns):
        return None
    eligible = metrics.loc[
        metrics["accepted_rows"].astype(int).ge(GATE_MIN_ACCEPTED_ROWS)
        & metrics["accepted_building_groups"].astype(int).ge(
            GATE_MIN_ACCEPTED_GROUPS
        )
        & np.isfinite(metrics["conservative_upper"].astype(float))
    ].copy()
    if eligible.empty:
        return None
    best = eligible.sort_values(
        ["conservative_upper", "accepted_rows", "accepted_building_groups"],
        ascending=[True, False, False],
        kind="mergesort",
    ).iloc[0]
    return {
        "best_development_upper": float(best["conservative_upper"]),
        "best_development_accepted_rows": int(best["accepted_rows"]),
        "best_development_accepted_groups": int(
            best["accepted_building_groups"]
        ),
        "best_development_joint_failures": int(best["joint_serious_failures"]),
        "best_development_serious_error_rate": float(best["serious_error_rate"]),
    }


def _gate_reporting_summary(
    *, output_root: Path, decision: pd.DataFrame
) -> pd.DataFrame:
    final_root = Path(output_root) / "final_evaluation"
    records: list[dict[str, Any]] = []
    for row in decision.itertuples(index=False):
        city_slug = str(row.city_slug)
        regime = str(row.regime)
        leaf = final_root / "decision" / city_slug / regime
        state_path = leaf / "gate_state.json"
        if not state_path.exists():
            raise FileNotFoundError(f"missing gate state for figure reporting: {state_path}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        feasibility = state.get("feasibility", {})
        certification = state.get("certification", {})
        reason = _gate_reason(
            city_slug=city_slug,
            regime=regime,
            state=state,
        )
        if regime == "within_city":
            development_path = (
                Path(output_root)
                / "decision_gate"
                / "development"
                / "threshold_development_metrics.csv"
            )
        elif regime in {"few_shot_2000", "few_shot_5000"}:
            development_path = leaf / "gate_development_metrics.csv"
        else:
            development_path = None
        best = (
            _best_gate_development_row(development_path)
            if development_path is not None
            else None
        )
        record: dict[str, Any] = {
            "city_slug": city_slug,
            "regime": regime,
            "gate_state_reason": reason,
            "feasibility_status": str(feasibility.get("status", "")),
            "certification_status": str(certification.get("status", "")),
            "development_outcomes_accessed": reason
            in {
                "source_development_risk_not_met",
                "target_development_risk_not_met",
                "independent_certification_failed",
                "certified",
            },
            "certification_outcomes_accessed": certification.get("risk") is not None,
            "best_development_upper": np.nan,
            "best_development_accepted_rows": np.nan,
            "best_development_accepted_groups": np.nan,
            "best_development_joint_failures": np.nan,
            "best_development_serious_error_rate": np.nan,
        }
        if best is not None:
            record.update(best)
        records.append(record)
    summary = pd.DataFrame.from_records(records)
    if summary.shape[0] != decision.shape[0]:
        raise ValueError("gate reporting summary does not match decision regimes")
    return summary


def _worst_deployable_subgroup(subgroups: pd.DataFrame) -> pd.DataFrame:
    zero_shot = subgroups.loc[
        subgroups["regime"].astype(str).eq("zero_shot")
        & subgroups["subgroup_axis"].astype(str).isin(DEPLOYABLE_SUBGROUP_AXES)
        & subgroups["inference_eligible"].astype(str).str.lower().eq("true")
        & subgroups["selected_rows"].astype(int).ge(100)
        & subgroups["selected_building_groups"].astype(int).ge(50)
        & np.isfinite(subgroups["coverage_95"].astype(float))
    ].copy()
    if zero_shot.empty:
        raise ValueError("no inference-eligible deployment-observable subgroup")
    worst = zero_shot.sort_values(
        [
            "coverage_95",
            "serious_error_rate",
            "MAE",
            "city_slug",
            "target",
            "subgroup_axis",
            "subgroup_level",
        ],
        ascending=[True, False, False, True, True, True, True],
        kind="mergesort",
    ).iloc[0]
    identity = (
        subgroups["city_slug"].astype(str).eq(str(worst["city_slug"]))
        & subgroups["target"].astype(str).eq(str(worst["target"]))
        & subgroups["subgroup_axis"].astype(str).eq(str(worst["subgroup_axis"]))
        & subgroups["subgroup_level"].astype(str).eq(str(worst["subgroup_level"]))
    )
    trajectory = subgroups.loc[
        identity
        & subgroups["regime"].astype(str).isin(
            ("zero_shot", "few_shot_500", "few_shot_2000", "few_shot_5000")
        )
    ].copy()
    if trajectory.shape[0] != 4:
        raise ValueError("worst deployment subgroup lacks a complete few-shot trajectory")
    return trajectory


def _save_figure(fig: plt.Figure, base: Path) -> dict[str, str]:
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {
        suffix.removeprefix("."): sha256_file(base.with_suffix(suffix))
        for suffix in (".svg", ".pdf", ".tiff", ".png")
    }


def _point_figure(point: pd.DataFrame, bootstrap: pd.DataFrame) -> plt.Figure:
    ci = bootstrap.loc[
        bootstrap["domain"].astype(str).eq("point")
        & bootstrap["metric"].astype(str).eq("MAE")
    ]
    data = point.merge(
        ci[
            [
                "city_slug",
                "model_or_strategy",
                "target",
                "lower_95",
                "upper_95",
            ]
        ],
        left_on=["city_slug", "model", "target"],
        right_on=["city_slug", "model_or_strategy", "target"],
        validate="one_to_one",
    )
    fig, axes = plt.subplots(2, 1, figsize=(183 / 25.4, 128 / 25.4), sharex=True)
    offsets = np.linspace(-0.32, 0.32, len(FOUNDATION_MODELS))
    for axis, target, panel in zip(axes, ("SAP", "EI"), ("a", "b")):
        target_rows = data.loc[data["target"].astype(str).eq(target)]
        _, labels = _city_positions(target_rows["city_slug"])
        for offset, model in zip(offsets, FOUNDATION_MODELS):
            rows = target_rows.loc[target_rows["model"].astype(str).eq(model)]
            x, _ = _city_positions(rows["city_slug"])
            y = rows["MAE"].to_numpy(dtype=float)
            lower = rows["lower_95"].to_numpy(dtype=float)
            upper = rows["upper_95"].to_numpy(dtype=float)
            axis.errorbar(
                x + offset,
                y,
                yerr=np.vstack([y - lower, upper - y]),
                fmt="o",
                ms=3.2,
                capsize=1.5,
                color=MODEL_COLORS[model],
                label=MODEL_LABELS[model],
            )
        axis.set_ylabel(f"{target} MAE")
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.5)
        axis.set_xticks(range(len(labels)), labels, rotation=24, ha="right")
        _panel_label(axis, panel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.01))
    fig.subplots_adjust(top=0.88, left=0.09, right=0.99, bottom=0.16, hspace=0.22)
    return fig


def _interval_figure(intervals: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 145 / 25.4))
    regime_order = {
        regime: index for index, regime in enumerate(REGIME_COLORS)
    }
    for axis, target, coverage, panel in zip(
        axes.ravel(),
        ("SAP", "SAP", "EI", "EI"),
        (90, 95, 90, 95),
        ("a", "b", "c", "d"),
    ):
        rows = intervals.loc[
            intervals["target"].astype(str).eq(target)
            & intervals["nominal_coverage"].astype(int).eq(coverage)
        ]
        for regime in REGIME_COLORS:
            for city_slug in CITY_LABELS:
                selected = rows.loc[
                    rows["regime"].astype(str).eq(regime)
                    & rows["city_slug"].astype(str).eq(city_slug)
                ]
                if selected.empty:
                    continue
                axis.scatter(
                    selected["mean_width"],
                    selected["coverage"],
                    marker=CITY_MARKERS[city_slug],
                    s=8,
                    alpha=0.24,
                    color=REGIME_COLORS[regime],
                    edgecolor="none",
                )
        means = (
            rows.groupby(["city_slug", "regime"], as_index=False)[
                ["mean_width", "coverage"]
            ]
            .mean()
            .assign(
                regime_order=lambda frame: frame["regime"].astype(str).map(
                    regime_order
                )
            )
        )
        for city_slug in CITY_LABELS:
            trajectory = means.loc[
                means["city_slug"].astype(str).eq(city_slug)
            ].sort_values("regime_order", kind="mergesort")
            if trajectory.shape[0] > 1:
                axis.plot(
                    trajectory["mean_width"],
                    trajectory["coverage"],
                    color="#9CA3AF",
                    linewidth=0.55,
                    alpha=0.65,
                    zorder=2,
                )
            for mean_row in trajectory.itertuples(index=False):
                axis.scatter(
                    float(mean_row.mean_width),
                    float(mean_row.coverage),
                    marker=CITY_MARKERS[city_slug],
                    s=25,
                    color=REGIME_COLORS[str(mean_row.regime)],
                    edgecolor="#1F2937",
                    linewidth=0.45,
                    zorder=3,
                )
        axis.axhline(coverage / 100.0, color="#111827", linestyle="--", linewidth=0.7)
        axis.set_title(f"{target}, {coverage}% interval")
        axis.set_xlabel("Mean interval width (score points)")
        axis.set_ylabel("Marginal coverage")
        axis.grid(color="#E5E7EB", linewidth=0.45)
        _panel_label(axis, panel)
    handles = [
        Line2D([0], [0], marker="o", linestyle="", color=color, label=REGIME_LABELS[regime], markersize=3.5)
        for regime, color in REGIME_COLORS.items()
    ]
    handles.extend(
        Line2D([0], [0], marker=CITY_MARKERS[slug], linestyle="", color="#374151", label=label, markersize=3.5)
        for slug, label in CITY_LABELS.items()
    )
    fig.legend(
        handles=handles,
        ncol=6,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.015),
        frameon=False,
    )
    fig.subplots_adjust(top=0.82, left=0.09, right=0.98, bottom=0.09, hspace=0.34, wspace=0.28)
    return fig


def _selection_figure(selection: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 178 / 25.4))
    primary = selection.loc[
        selection["strategy"].astype(str).eq("auditable_selector")
    ].copy()
    identities = primary.loc[:, ["city_slug", "regime"]].drop_duplicates()
    short_regime_labels = {
        "within_city": "within-city",
        "zero_shot": "ZS",
        "few_shot_500": "0.5k",
        "few_shot_2000": "2k",
        "few_shot_5000": "5k",
    }
    identities["label"] = (
        identities["city_slug"].map(CITY_ABBREVIATIONS)
        + " | "
        + identities["regime"].map(short_regime_labels)
    )
    identity_keys = list(zip(identities["city_slug"], identities["regime"]))
    y_lookup = {key: index for index, key in enumerate(identity_keys)}
    for axis, column, title, panel in (
        (axes[0, 0], "global_best_improvement", "MAE gain vs global best", "a"),
        (axes[0, 1], "oracle_regret", "Regret vs outcome-only oracle", "b"),
        (axes[1, 0], "selection_rate", "Selection rate", "c"),
    ):
        for target, offset, marker, color in (
            ("SAP", -0.14, "o", "#4C78A8"),
            ("EI", 0.14, "s", "#E99675"),
        ):
            rows = primary.loc[primary["target"].astype(str).eq(target)]
            y = np.asarray(
                [y_lookup[(city, regime)] for city, regime in zip(rows["city_slug"], rows["regime"])],
                dtype=float,
            )
            axis.scatter(
                rows[column],
                y + offset,
                color=color,
                marker=marker,
                s=13,
                label=target,
            )
        if column != "selection_rate":
            axis.axvline(0.0, color="#6B7280", linewidth=0.6)
        else:
            axis.set_xlim(0.985, 1.0005)
        axis.set_xlabel(title)
        axis.set_yticks(range(len(identities)))
        if axis in (axes[0, 0], axes[1, 0]):
            axis.set_yticklabels(identities["label"])
        else:
            axis.set_yticklabels([])
        axis.set_ylim(len(identities) - 0.4, -0.6)
        axis.grid(axis="x", color="#E5E7EB", linewidth=0.45)
        _panel_label(axis, panel)
    composition = {target: {model: 0 for model in FOUNDATION_MODELS} for target in TARGETS}
    for row in primary.itertuples(index=False):
        raw = getattr(row, "selection_frequencies", "{}")
        values = json.loads(raw) if isinstance(raw, str) and raw else {}
        for model in FOUNDATION_MODELS:
            composition[str(row.target)][model] += int(values.get(model, 0))
    model_x = np.arange(len(FOUNDATION_MODELS))
    for target, offset, hatch in (("SAP", -0.18, ""), ("EI", 0.18, "//")):
        counts = np.asarray([composition[target][model] for model in FOUNDATION_MODELS], dtype=float)
        denominator = counts.sum()
        fractions = counts / denominator if denominator else np.zeros_like(counts)
        axes[1, 1].bar(
            model_x + offset,
            fractions,
            width=0.34,
            color=[MODEL_COLORS[model] for model in FOUNDATION_MODELS],
            hatch=hatch,
            edgecolor="#374151",
            linewidth=0.3,
            label=target,
        )
    axes[1, 1].set_title("Selected-model composition")
    axes[1, 1].set_ylabel("Fraction of selected rows")
    axes[1, 1].set_xticks(
        model_x,
        [MODEL_LABELS[model] for model in FOUNDATION_MODELS],
        rotation=45,
        ha="right",
    )
    axes[1, 1].set_ylim(0, 1.0)
    axes[1, 1].grid(axis="y", color="#E5E7EB", linewidth=0.45)
    axes[1, 1].legend(ncol=2, loc="upper right")
    _panel_label(axes[1, 1], "d")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.005),
        frameon=False,
    )
    fig.subplots_adjust(
        top=0.94,
        left=0.16,
        right=0.99,
        bottom=0.14,
        hspace=0.26,
        wspace=0.22,
    )
    return fig


def _decision_figure(
    decision: pd.DataFrame,
    gate_summary: pd.DataFrame,
) -> plt.Figure:
    rows = decision.copy().reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 86 / 25.4))

    total_rows = float(rows["rows"].astype(int).sum())
    accepted_fraction = (
        rows["operational_accept_rows"].astype(int).sum() / total_rows
    )
    referred_fraction = rows["referral_rows"].astype(int).sum() / total_rows
    fig.text(
        0.5,
        0.97,
        (
            f"Operational disposition  |  {accepted_fraction:.0%} automatically accepted"
            f"  |  {referred_fraction:.0%} referred  |  "
            f"{rows.shape[0]}/{rows.shape[0]} regimes"
        ),
        ha="center",
        va="top",
        fontsize=7,
        fontweight="bold",
        color="#374151",
    )

    counts = gate_summary["gate_state_reason"].value_counts()
    present_reasons = [reason for reason in GATE_REASON_ORDER if counts.get(reason, 0)]
    reason_x = np.arange(len(present_reasons))
    axes[0].bar(
        reason_x,
        [int(counts[reason]) for reason in present_reasons],
        color=[GATE_REASON_COLORS[reason] for reason in present_reasons],
        width=0.68,
    )
    axes[0].set_xticks(
        reason_x,
        [GATE_REASON_LABELS[reason] for reason in present_reasons],
        rotation=24,
        ha="right",
    )
    axes[0].set_ylabel("Number of regimes")
    axes[0].set_ylim(0, max(1, int(counts.max())) * 1.14)
    axes[0].grid(axis="y", color="#E5E7EB", linewidth=0.45)
    _panel_label(axes[0], "a")

    evaluated = gate_summary.loc[
        np.isfinite(gate_summary["best_development_upper"].astype(float))
    ].copy()
    regime_order = {
        "within_city": 0,
        "few_shot_2000": 1,
        "few_shot_5000": 2,
    }
    city_order = {city.slug: index for index, city in enumerate(CITY_SPECS)}
    evaluated["regime_order"] = evaluated["regime"].astype(str).map(regime_order)
    evaluated["city_order"] = evaluated["city_slug"].astype(str).map(city_order)
    evaluated = evaluated.sort_values(
        ["regime_order", "city_order"], kind="mergesort"
    ).reset_index(drop=True)
    evaluated_x = np.arange(len(evaluated))
    evaluated_colors = [
        REGIME_COLORS[str(regime)] for regime in evaluated["regime"]
    ]
    axes[1].scatter(
        evaluated_x,
        evaluated["best_development_upper"].astype(float),
        c=evaluated_colors,
        s=18,
        zorder=3,
    )
    axes[1].axhline(
        GATE_MAX_SERIOUS_ERROR_RATE,
        color="#111827",
        linestyle="--",
        linewidth=0.7,
        label="Prespecified 5% maximum",
    )
    evaluated_labels = [
        f"{CITY_ABBREVIATIONS[str(city)]}\n{REGIME_LABELS[str(regime)]}"
        for city, regime in zip(evaluated["city_slug"], evaluated["regime"])
    ]
    axes[1].set_xticks(evaluated_x, evaluated_labels, rotation=45, ha="right")
    axes[1].set_ylabel("Lowest eligible development upper bound")
    axes[1].set_ylim(
        0,
        max(
            0.12,
            1.12 * evaluated["best_development_upper"].astype(float).max(),
        ),
    )
    axes[1].grid(axis="y", color="#E5E7EB", linewidth=0.45)
    axes[1].legend(loc="upper left", frameon=False)
    _panel_label(axes[1], "b")
    fig.subplots_adjust(
        top=0.80,
        left=0.08,
        right=0.99,
        bottom=0.30,
        wspace=0.30,
    )
    return fig


def _fewshot_figure(
    selection: pd.DataFrame,
    subgroups: pd.DataFrame,
) -> plt.Figure:
    external_order = [city.slug for city in CITY_SPECS if city.role == "external"]
    external = set(external_order)
    regimes = ("zero_shot", "few_shot_500", "few_shot_2000", "few_shot_5000")
    x_lookup = {regime: index for index, regime in enumerate(regimes)}
    primary = selection.loc[
        selection["city_slug"].astype(str).isin(external)
        & selection["regime"].astype(str).isin(regimes)
        & selection["strategy"].astype(str).eq("auditable_selector")
    ].copy()
    worst_subgroup = _worst_deployable_subgroup(subgroups)
    fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 145 / 25.4), sharex=True)
    panels = (
        (axes[0, 0], "coverage_gap_95", "Absolute 95% coverage gap", "a"),
        (axes[0, 1], "mean_width_95", "Mean 95% interval width", "b"),
        (axes[1, 0], "MAE", "Selector MAE", "c"),
    )
    for axis, metric, label, panel in panels:
        for city_slug in external_order:
            for target, linestyle, marker in (("SAP", "-", "o"), ("EI", "--", "s")):
                rows = primary.loc[
                    primary["city_slug"].astype(str).eq(city_slug)
                    & primary["target"].astype(str).eq(target)
                ].copy()
                rows["x"] = rows["regime"].astype(str).map(x_lookup)
                rows = rows.sort_values("x")
                values = (
                    (rows["coverage_95"].astype(float) - 0.95).abs()
                    if metric == "coverage_gap_95"
                    else rows[metric].astype(float)
                )
                axis.plot(
                    rows["x"],
                    values,
                    color=EXTERNAL_CITY_COLORS[city_slug],
                    linestyle=linestyle,
                    marker=marker,
                    markersize=2.7,
                    alpha=0.82,
                )
        axis.set_ylabel(label)
        axis.grid(color="#E5E7EB", linewidth=0.45)
        _panel_label(axis, panel)
    worst_subgroup["x"] = worst_subgroup["regime"].astype(str).map(x_lookup)
    worst_subgroup = worst_subgroup.sort_values("x")
    axes[1, 1].plot(
        worst_subgroup["x"],
        worst_subgroup["coverage_95"].astype(float),
        color="#4C78A8",
        marker="o",
        markersize=3.0,
        label="95% coverage",
    )
    axes[1, 1].plot(
        worst_subgroup["x"],
        worst_subgroup["serious_error_rate"].astype(float),
        color="#7F1D1D",
        linestyle="--",
        marker="s",
        markersize=3.0,
        label="Serious-error rate",
    )
    axes[1, 1].axhline(0.95, color="#4C78A8", linestyle=":", linewidth=0.7)
    axes[1, 1].set_ylabel("Subgroup rate")
    axes[1, 1].set_ylim(-0.02, 1.02)
    axes[1, 1].grid(color="#E5E7EB", linewidth=0.45)
    descriptor = worst_subgroup.iloc[0]
    axes[1, 1].set_title(
        f"{CITY_LABELS[str(descriptor['city_slug'])]} | "
        f"construction-age record: {descriptor['subgroup_level']} | "
        f"{descriptor['target']}\n"
        f"n={int(descriptor['selected_rows']):,}; "
        f"{int(descriptor['selected_building_groups']):,} building groups",
        fontsize=6.5,
        pad=4,
    )
    axes[1, 1].legend(loc="lower right")
    _panel_label(axes[1, 1], "d")
    for axis in axes[1, :]:
        axis.set_xticks(range(len(regimes)), [REGIME_LABELS[value] for value in regimes])
    city_handles = [
        Line2D(
            [0],
            [0],
            color=EXTERNAL_CITY_COLORS[city_slug],
            label=CITY_LABELS[city_slug],
        )
        for city_slug in external_order
    ]
    target_handles = [
        Line2D([0], [0], color="#374151", linestyle="-", marker="o", label="SAP"),
        Line2D([0], [0], color="#374151", linestyle="--", marker="s", label="EI"),
    ]
    city_legend = fig.legend(
        city_handles,
        [handle.get_label() for handle in city_handles],
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.015),
        frameon=False,
    )
    fig.add_artist(city_legend)
    fig.legend(
        target_handles,
        [handle.get_label() for handle in target_handles],
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        frameon=False,
    )
    fig.subplots_adjust(
        top=0.84,
        left=0.09,
        right=0.99,
        bottom=0.10,
        hspace=0.25,
        wspace=0.25,
    )
    return fig


def _heatmap_panel(
    axis,
    frame: pd.DataFrame,
    *,
    title: str,
    panel: str,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "Blues",
    norm: mpl.colors.Normalize | None = None,
) -> mpl.image.AxesImage:
    row_order = [
        f"{city.slug} | {target}"
        for city in CITY_SPECS
        for target in ("SAP", "EI")
    ]
    table = frame.assign(
        row_key=frame["city_slug"].astype(str) + " | " + frame["target"].astype(str)
    ).pivot(index="row_key", columns="model", values="estimate")
    table = table.reindex(index=row_order, columns=list(FOUNDATION_MODELS))
    matrix = table.to_numpy(dtype=float)
    image_kwargs: dict[str, Any] = {
        "aspect": "auto",
        "cmap": cmap,
        "interpolation": "nearest",
    }
    if norm is None:
        image_kwargs.update({"vmin": vmin, "vmax": vmax})
    else:
        image_kwargs["norm"] = norm
    image = axis.imshow(np.ma.masked_invalid(matrix), **image_kwargs)
    masked = ~np.isfinite(matrix)
    for row_index, column_index in zip(*np.where(masked)):
        axis.text(column_index, row_index, "x", ha="center", va="center", color="#6B7280")
    axis.set_xticks(
        range(len(FOUNDATION_MODELS)),
        [MODEL_LABELS[model] for model in FOUNDATION_MODELS],
        rotation=45,
        ha="right",
    )
    axis.set_yticks(
        range(len(row_order)),
        [
            f"{CITY_LABELS[key.split(' | ')[0]]} | {key.split(' | ')[1]}"
            for key in row_order
        ],
    )
    axis.set_title(title)
    _panel_label(axis, panel)
    return image


def _explanation_figure(metrics: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 165 / 25.4))
    specifications = (
        ("fidelity", "deletion_auc_gain", "Deletion fidelity gain", "a", None, None),
        ("background_stability", "top5_jaccard", "Background top-5 stability", "b", 0.0, 1.0),
        ("input_stability", "top5_jaccard", "Input top-5 stability", "c", 0.0, 1.0),
    )
    for axis, (domain, metric, title, panel, vmin, vmax) in zip(
        axes.ravel()[:3], specifications
    ):
        rows = metrics.loc[
            metrics["domain"].astype(str).eq(domain)
            & metrics["metric"].astype(str).eq(metric)
            & metrics["model"].astype(str).isin(FOUNDATION_MODELS)
        ]
        heatmap_kwargs: dict[str, Any] = {}
        if domain == "fidelity":
            limit = max(
                float(np.nanmax(np.abs(rows["estimate"].to_numpy(dtype=float)))),
                1e-12,
            )
            heatmap_kwargs = {
                "cmap": "RdBu",
                "norm": mpl.colors.TwoSlopeNorm(
                    vmin=-limit,
                    vcenter=0.0,
                    vmax=limit,
                ),
            }
        image = _heatmap_panel(
            axis,
            rows,
            title=title,
            panel=panel,
            vmin=vmin,
            vmax=vmax,
            **heatmap_kwargs,
        )
        fig.colorbar(image, ax=axis, fraction=0.045, pad=0.02)
    cross = metrics.loc[
        metrics["domain"].astype(str).eq("cross_model")
        & metrics["metric"].astype(str).eq("top1_disagreement_rate")
        & metrics["model"].astype(str).eq("all_models")
    ].copy()
    cross["row_key"] = (
        cross["city_slug"].astype(str) + " | " + cross["target"].astype(str)
    )
    order = [
        f"{city.slug} | {target}"
        for city in CITY_SPECS
        for target in ("SAP", "EI")
    ]
    cross = cross.set_index("row_key").reindex(order)
    values = cross["estimate"].to_numpy(dtype=float)
    y = np.arange(len(order))
    finite = np.isfinite(values)
    axes[1, 1].scatter(values[finite], y[finite], color="#B279A2", s=14)
    axes[1, 1].scatter(
        np.zeros((~finite).sum()), y[~finite], marker="x", color="#6B7280", s=14
    )
    axes[1, 1].set_xlim(-0.02, 1.02)
    axes[1, 1].set_xlabel("Top-feature disagreement rate")
    axes[1, 1].set_yticks(
        y,
        [
            f"{CITY_LABELS[key.split(' | ')[0]]} | {key.split(' | ')[1]}"
            for key in order
        ],
    )
    axes[1, 1].grid(axis="x", color="#E5E7EB", linewidth=0.45)
    axes[1, 1].set_title("Across model/explainer pipelines")
    _panel_label(axes[1, 1], "d")
    fig.text(
        0.5,
        0.015,
        "Frozen WP4 stochastic-refit stress evidence was reused as development-validation evidence and is not plotted as final-test data.",
        ha="center",
        va="bottom",
        fontsize=5.5,
        color="#4B5563",
    )
    fig.subplots_adjust(top=0.95, left=0.21, right=0.98, bottom=0.15, hspace=0.55, wspace=0.45)
    return fig


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _figure_source_frames(
    point: pd.DataFrame,
    intervals: pd.DataFrame,
    selection: pd.DataFrame,
    decision: pd.DataFrame,
    subgroups: pd.DataFrame,
    gate_summary: pd.DataFrame,
    bootstrap: pd.DataFrame,
    explanations: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    external = {city.slug for city in CITY_SPECS if city.role == "external"}
    worst_subgroup = _worst_deployable_subgroup(subgroups)
    return {
        "figure_1_source_data.csv": pd.concat(
            [
                point.assign(source_table="point_metrics"),
                bootstrap.loc[
                    bootstrap["domain"].astype(str).eq("point")
                    & bootstrap["metric"].astype(str).eq("MAE")
                ].assign(source_table="bootstrap_intervals"),
            ],
            ignore_index=True,
            sort=False,
        ),
        "figure_2_source_data.csv": intervals.copy(),
        "figure_3_source_data.csv": selection.copy(),
        "figure_4_source_data.csv": pd.concat(
            [
                decision.assign(source_table="decision_metrics"),
                gate_summary.assign(source_table="gate_reporting_summary"),
            ],
            ignore_index=True,
            sort=False,
        ),
        "figure_5_source_data.csv": pd.concat(
            [
                selection.loc[
                    selection["city_slug"].astype(str).isin(external)
                    & selection["strategy"].astype(str).eq("auditable_selector")
                ].assign(source_table="selection_metrics"),
                worst_subgroup.assign(source_table="subgroup_metrics"),
            ],
            ignore_index=True,
            sort=False,
        ),
        "figure_6_source_data.csv": explanations.copy(),
    }


def _assert_figure_inputs(
    point: pd.DataFrame,
    intervals: pd.DataFrame,
    selection: pd.DataFrame,
    decision: pd.DataFrame,
    subgroups: pd.DataFrame,
    bootstrap: pd.DataFrame,
    explanations: pd.DataFrame,
) -> None:
    required = {
        "point": (point, {"city_slug", "model", "target", "MAE"}),
        "interval": (
            intervals,
            {"city_slug", "regime", "model", "target", "coverage", "mean_width"},
        ),
        "selection": (
            selection,
            {
                "city_slug",
                "regime",
                "target",
                "strategy",
                "MAE",
                "coverage_95",
                "global_best_improvement",
                "oracle_regret",
                "selection_rate",
                "selection_frequencies",
            },
        ),
        "decision": (
            decision,
            {
                "city_slug",
                "regime",
                "rows",
                "operational_accept_rows",
                "referral_rows",
                "operational_acceptance_rate",
                "referral_rate",
                "serious_error_rate",
                "conservative_serious_error_upper",
                "failure_capture_rate",
            },
        ),
        "subgroup": (
            subgroups,
            {
                "city_slug",
                "regime",
                "target",
                "subgroup_axis",
                "subgroup_level",
                "selected_rows",
                "selected_building_groups",
                "inference_eligible",
                "MAE",
                "serious_error_rate",
                "coverage_95",
            },
        ),
        "bootstrap": (
            bootstrap,
            {"city_slug", "domain", "metric", "lower_95", "upper_95"},
        ),
        "explanation": (
            explanations,
            {"city_slug", "model", "target", "domain", "metric", "estimate"},
        ),
    }
    for label, (frame, columns) in required.items():
        missing = sorted(columns - set(frame.columns))
        if missing or frame.empty:
            raise ValueError(f"WP5 {label} figure input is invalid: missing={missing}")
    prohibited = {"SAP", "EI", "y_true", "target_value", "absolute_error"}
    for label, (frame, _) in required.items():
        leaked = sorted(prohibited & set(frame.columns))
        if leaked:
            raise ValueError(f"WP5 {label} figure source contains row outcomes: {leaked}")


def generate_wp5_figures(
    *,
    output_root: Path = FOUNDATION_OUTPUT_ROOT,
    figures_root: Path = Path("outputs/figures/wp5"),
    formal: bool = True,
) -> Path:
    """Render all registered WP5 figures from verified aggregate leaves."""
    output_root = Path(output_root)
    final_root = output_root / "final_evaluation"
    metrics_dir = final_root / "metrics"
    explanation_dir = final_root / "explanations" / "metrics"
    metrics_hash = _bundle_hash(metrics_dir)
    explanation_hash = _bundle_hash(explanation_dir)
    point = pd.read_csv(metrics_dir / "point_metrics.csv")
    intervals = pd.read_csv(metrics_dir / "interval_metrics.csv")
    selection = pd.read_csv(metrics_dir / "selection_metrics.csv")
    decision = pd.read_csv(metrics_dir / "decision_metrics.csv")
    subgroups = pd.read_csv(metrics_dir / "subgroup_metrics.csv")
    bootstrap = pd.read_csv(metrics_dir / "bootstrap_intervals.csv")
    explanations = pd.read_csv(explanation_dir / "explanation_metrics.csv")
    _assert_figure_inputs(
        point, intervals, selection, decision, subgroups, bootstrap, explanations
    )
    gate_summary = _gate_reporting_summary(
        output_root=output_root,
        decision=decision,
    )
    figures_root = Path(figures_root)
    if figures_root.exists():
        _bundle_hash(figures_root)
        return figures_root
    temporary = figures_root.with_name(f".{figures_root.name}-{uuid4().hex}.tmp")
    temporary.mkdir(parents=True)
    try:
        configure_publication_style()
        sources = _figure_source_frames(
            point,
            intervals,
            selection,
            decision,
            subgroups,
            gate_summary,
            bootstrap,
            explanations,
        )
        factories: dict[str, Callable[[], plt.Figure]] = {
            "figure_1_point_prediction": lambda: _point_figure(point, bootstrap),
            "figure_2_interval_calibration": lambda: _interval_figure(intervals),
            "figure_3_sample_selection": lambda: _selection_figure(selection),
            "figure_4_decision_gate": lambda: _decision_figure(
                decision, gate_summary
            ),
            "figure_5_fewshot_trajectories": lambda: _fewshot_figure(
                selection, subgroups
            ),
            "figure_6_explanation_reliability": lambda: _explanation_figure(explanations),
        }
        figure_records: list[dict[str, Any]] = []
        for index, (stem, factory) in enumerate(factories.items(), start=1):
            source_name = f"figure_{index}_source_data.csv"
            source = sources[source_name]
            source.to_csv(temporary / source_name, index=False)
            figure = factory()
            width, height = figure.get_size_inches()
            hashes = _save_figure(figure, temporary / stem)
            record = {
                "figure": index,
                "stem": stem,
                "backend": "python_matplotlib",
                "width_inches": float(width),
                "height_inches": float(height),
                "formats": hashes,
                "source_data": source_name,
                "source_data_sha256": sha256_file(temporary / source_name),
                "visual_qa_status": "pending_manual_review",
            }
            _write_json(temporary / f"{stem}_manifest.json", record)
            figure_records.append(record)
        configuration = {
            "backend": "python_matplotlib",
            "formats": ["svg", "pdf", "tiff", "png"],
            "tiff_dpi": 600,
            "png_dpi": 300,
            "visual_qa_status": "pending_manual_review",
            "figure_count": 6,
        }
        manifest: dict[str, Any] = {
            "configuration": configuration,
            "figures": figure_records,
        }
        manifest.update(
            artifact_provenance(
                input_hashes={
                    "metrics": metrics_hash,
                    "explanations": explanation_hash,
                    "gate_reporting_summary": canonical_json_sha256(
                        json.loads(gate_summary.to_json(orient="records"))
                    ),
                },
                configuration=configuration,
                seed=42,
                parent_artifact_hashes={
                    "metrics": metrics_hash,
                    "explanations": explanation_hash,
                    "gate_reporting_summary": canonical_json_sha256(
                        json.loads(gate_summary.to_json(orient="records"))
                    ),
                },
                schema_version=FINAL_EVALUATION_VERSION,
            )
        )
        if formal and manifest["git_dirty"] is not False:
            raise RuntimeError("formal WP5 figures require clean Git")
        _write_json(temporary / "artifact_manifest.json", manifest)
        write_checksum_manifest(temporary)
        figures_root.parent.mkdir(parents=True, exist_ok=True)
        temporary.rename(figures_root)
    except BaseException:
        plt.close("all")
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return figures_root


def record_wp5_visual_qa(
    figures_root: Path,
    *,
    reviewer: str,
    checks: Mapping[str, bool],
) -> Path:
    """Record the completed manual review without regenerating the figures."""
    figures_root = Path(figures_root)
    _bundle_hash(figures_root)
    required = {
        "clipping",
        "overlap",
        "legend_duplication",
        "grayscale_distinguishability",
        "reference_accuracy",
        "undefined_state_rendering",
    }
    if set(checks) != required or not all(checks.values()):
        raise ValueError("all registered WP5 visual-QA checks must pass")
    qa = {
        "status": "passed",
        "reviewer": str(reviewer),
        "checks": dict(sorted(checks.items())),
    }
    _write_json(figures_root / "visual_qa.json", qa)
    manifest_path = figures_root / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["configuration"]["visual_qa_status"] = "passed"
    for record in manifest["figures"]:
        record["visual_qa_status"] = "passed"
        figure_manifest_path = figures_root / f"{record['stem']}_manifest.json"
        figure_manifest = json.loads(figure_manifest_path.read_text(encoding="utf-8"))
        figure_manifest["visual_qa_status"] = "passed"
        _write_json(figure_manifest_path, figure_manifest)
    manifest["configuration_sha256"] = canonical_json_sha256(
        manifest["configuration"]
    )
    _write_json(manifest_path, manifest)
    write_checksum_manifest(figures_root)
    _bundle_hash(figures_root)
    return figures_root
