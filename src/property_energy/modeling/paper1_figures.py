"""Paper 1 presentation figures replotted from verified WP5 aggregate metrics.

These figures add no estimate. They redraw values already published in the
verified ``final_evaluation`` metric tables for the cross-city deployment
manuscript. The frozen WP5 figure set in :mod:`wp5_figures` is untouched.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from property_energy.data_prep.cities import CITY_SPECS
from property_energy.data_prep.reporting import sha256_file
from property_energy.modeling.protocol import FOUNDATION_MODELS, FOUNDATION_OUTPUT_ROOT
from property_energy.modeling.wp5_figures import (
    CITY_LABELS,
    DEPLOYABLE_SUBGROUP_AXES,
    EXTERNAL_CITY_COLORS,
    MODEL_COLORS,
    MODEL_LABELS,
    REGIME_COLORS,
    REGIME_LABELS,
    _panel_label,
    configure_publication_style,
)


SOURCE_CITY = "E09000033_Westminster"
REGIME_ORDER = (
    "within_city",
    "zero_shot",
    "few_shot_500",
    "few_shot_2000",
    "few_shot_5000",
)
AXIS_COLORS = {
    "CONSTRUCTION_AGE_BAND": "#B45309",
    "MAIN_FUEL": "#4C78A8",
    "PROPERTY_TYPE": "#59A14F",
}
AXIS_LABELS = {
    "CONSTRUCTION_AGE_BAND": "Construction age",
    "MAIN_FUEL": "Main fuel",
    "PROPERTY_TYPE": "Property type",
}
TARGET_MARKERS = {"SAP": "o", "EI": "^"}
TARGETS = ("SAP", "EI")
# Combination strategies compared with the registered global-best model.
STRATEGY_LABELS = {
    "auditable_selector": "Auditable selector",
    "lambda_zero_selector": "Width-free ablation",
    "meta_selector": "Learned router",
    "soft_ensemble": "Soft ensemble",
}
STRATEGY_COLORS = {
    "auditable_selector": "#1F4E79",
    "lambda_zero_selector": "#7FA6D0",
    "meta_selector": "#B45309",
    "soft_ensemble": "#59A14F",
}
STRATEGY_MARKERS = {
    "auditable_selector": "o",
    "lambda_zero_selector": "s",
    "meta_selector": "D",
    "soft_ensemble": "^",
}
COMBINATION_STRATEGIES = tuple(STRATEGY_LABELS)
ROUTERS = ("auditable_selector", "lambda_zero_selector", "meta_selector")
CANONICAL_REGIMES = ("within_city", "zero_shot")
PROPERTY_TYPES = ("Flat", "House", "Bungalow", "Maisonette", "Park home")
COHORT_COLUMNS = ("CONSTRUCTION_AGE_BAND", "PROPERTY_TYPE")
# Registered deployment-relevant subgroup support rule, matching the frozen
# worst-subgroup selection in ``wp5_figures._worst_deployable_subgroup``.
MIN_SUBGROUP_ROWS = 100
MIN_SUBGROUP_GROUPS = 50
RECENT_BAND_YEAR = 2015


def _metrics_dir(output_root: Path) -> Path:
    return output_root / "final_evaluation" / "metrics"


def _is_recent_band(level: str) -> bool:
    text = str(level).strip()
    if text.isdigit():
        return int(text) >= RECENT_BAND_YEAR
    return text in {
        "England and Wales: 2012-2021",
        "England and Wales: 2012 onwards",
        "England and Wales: 2022 onwards",
    }


def supported_subgroups(metrics_dir: Path) -> pd.DataFrame:
    """Return supported deployment-observable subgroups with finite coverage."""
    frame = pd.read_csv(metrics_dir / "subgroup_metrics.csv")
    eligible = frame["inference_eligible"].astype(str).str.lower().eq("true")
    mask = (
        frame["subgroup_axis"].astype(str).isin(DEPLOYABLE_SUBGROUP_AXES)
        & eligible
        & frame["selected_rows"].astype(float).ge(MIN_SUBGROUP_ROWS)
        & frame["selected_building_groups"].astype(float).ge(MIN_SUBGROUP_GROUPS)
        & np.isfinite(frame["coverage_95"].astype(float))
    )
    supported = frame.loc[mask].copy()
    supported["recent_band"] = supported.apply(
        lambda row: bool(
            row["subgroup_axis"] == "CONSTRUCTION_AGE_BAND"
            and _is_recent_band(row["subgroup_level"])
        ),
        axis=1,
    )
    return supported


def subgroup_reliability_summary(supported: pd.DataFrame) -> dict[str, Any]:
    """Registered reporting numbers behind the subgroup-reliability figure."""
    rows: list[dict[str, Any]] = []
    for regime in REGIME_ORDER:
        block = supported.loc[supported["regime"].astype(str).eq(regime)]
        if block.empty:
            continue
        coverage = block["coverage_95"].astype(float)
        rows.append(
            {
                "regime": regime,
                "subgroups": int(block.shape[0]),
                "below_nominal": float((coverage < 0.95).mean()),
                "below_0_90": float((coverage < 0.90).mean()),
                "below_0_80": float((coverage < 0.80).mean()),
                "minimum_coverage": float(coverage.min()),
                "median_coverage": float(coverage.median()),
                "max_serious_error_rate": float(
                    block["serious_error_rate"].astype(float).max()
                ),
            }
        )
    age = supported.loc[
        supported["subgroup_axis"].astype(str).eq("CONSTRUCTION_AGE_BAND")
    ]
    strata = [
        {
            "regime": regime,
            "recent_band": bool(recent),
            "subgroups": int(block.shape[0]),
            "mean_coverage_95": float(block["coverage_95"].astype(float).mean()),
        }
        for (regime, recent), block in age.groupby(["regime", "recent_band"])
        for _ in (0,)
    ]
    return {"by_regime": rows, "by_age_stratum": strata}


def _subgroup_figure(supported: pd.DataFrame) -> plt.Figure:
    fig = plt.figure(figsize=(183 / 25.4, 150 / 25.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.42, wspace=0.28)
    top = fig.add_subplot(grid[0, :])
    left = fig.add_subplot(grid[1, 0])
    right = fig.add_subplot(grid[1, 1])

    rng = np.random.default_rng(42)
    present = [r for r in REGIME_ORDER if (supported["regime"] == r).any()]
    for index, regime in enumerate(present):
        block = supported.loc[supported["regime"].astype(str).eq(regime)]
        coverage = block["coverage_95"].astype(float).to_numpy()
        jitter = rng.uniform(-0.17, 0.17, size=coverage.size)
        top.scatter(
            coverage,
            np.full(coverage.size, index) + jitter,
            s=7,
            color=REGIME_COLORS[regime],
            alpha=0.55,
            linewidths=0,
            zorder=2,
        )
        top.boxplot(
            coverage,
            positions=[index],
            vert=False,
            widths=0.52,
            showfliers=False,
            medianprops={"color": "#111827", "linewidth": 1.0},
            boxprops={"color": "#374151", "linewidth": 0.7},
            whiskerprops={"color": "#374151", "linewidth": 0.7},
            capprops={"color": "#374151", "linewidth": 0.7},
            zorder=3,
        )
        top.text(
            0.205,
            index,
            f"n={coverage.size}  below nominal {100 * (coverage < 0.95).mean():.0f}%",
            va="center",
            fontsize=5.8,
            color="#374151",
        )
    top.axvline(0.95, color="#7F1D1D", linestyle="--", linewidth=0.8, zorder=1)
    top.text(
        0.9515,
        len(present) - 0.42,
        "nominal 95%",
        fontsize=5.8,
        color="#7F1D1D",
        va="center",
    )
    top.set_yticks(range(len(present)))
    top.set_yticklabels([REGIME_LABELS[regime] for regime in present])
    top.set_ylim(-0.7, len(present) - 0.3)
    top.set_xlim(0.15, 1.01)
    top.set_xlabel("Empirical 95% interval coverage within a supported subgroup")
    top.set_ylabel("Calibration regime")
    top.grid(axis="x", color="#E5E7EB", linewidth=0.5)
    top.set_axisbelow(True)
    _panel_label(top, "a")

    age = supported.loc[
        supported["subgroup_axis"].astype(str).eq("CONSTRUCTION_AGE_BAND")
    ]
    cross_city = [regime for regime in present if regime != "within_city"]
    positions = {regime: index for index, regime in enumerate(cross_city)}
    for recent, style in ((False, "#4C78A8"), (True, "#B45309")):
        block = age.loc[
            (age["recent_band"] == recent) & age["regime"].isin(cross_city)
        ]
        means = block.groupby("regime")["coverage_95"].mean()
        counts = block.groupby("regime").size()
        xs = [positions[r] for r in cross_city if r in means.index]
        ys = [means[r] for r in cross_city if r in means.index]
        label = (
            f"Recorded {RECENT_BAND_YEAR} or later ({int(counts.min())} per regime)"
            if recent
            else f"Recorded before {RECENT_BAND_YEAR} ({int(counts.min())} per regime)"
        )
        left.plot(
            xs,
            ys,
            marker="s" if recent else "o",
            markersize=4.5,
            color=style,
            label=label,
            zorder=3,
        )
    left.axhline(0.95, color="#7F1D1D", linestyle="--", linewidth=0.8, zorder=1)
    left.set_xticks(range(len(cross_city)))
    left.set_xticklabels(
        [REGIME_LABELS[regime] for regime in cross_city], rotation=20, ha="right"
    )
    left.set_ylim(0.75, 1.0)
    left.set_ylabel("Mean subgroup 95% coverage")
    left.set_xlabel("Target-city calibration regime")
    left.legend(frameon=False, loc="lower right", title="Construction-age subgroups")
    left.grid(axis="y", color="#E5E7EB", linewidth=0.5)
    left.set_axisbelow(True)
    _panel_label(left, "b")

    final = supported.loc[supported["regime"].astype(str).eq("few_shot_5000")]
    for axis_name, color in AXIS_COLORS.items():
        block = final.loc[final["subgroup_axis"].astype(str).eq(axis_name)]
        for target, marker in TARGET_MARKERS.items():
            part = block.loc[block["target"].astype(str).eq(target)]
            if part.empty:
                continue
            right.scatter(
                part["coverage_95"].astype(float),
                part["serious_error_rate"].astype(float),
                s=np.clip(part["selected_rows"].astype(float) / 60.0, 6, 60),
                facecolor=color,
                edgecolor="white",
                linewidths=0.4,
                alpha=0.75,
                marker=marker,
                label=f"{AXIS_LABELS[axis_name]} ({target})",
                zorder=3,
            )
    right.axvline(0.95, color="#7F1D1D", linestyle="--", linewidth=0.8, zorder=1)
    right.axhline(0.05, color="#374151", linestyle=":", linewidth=0.8, zorder=1)
    worst = final.sort_values("coverage_95").head(2)
    for _, row in worst.iterrows():
        right.annotate(
            f"{CITY_LABELS[str(row['city_slug'])]}, {row['subgroup_level']}",
            xy=(float(row["coverage_95"]), float(row["serious_error_rate"])),
            xytext=(7, 5),
            textcoords="offset points",
            fontsize=5.5,
            color="#374151",
            ha="left",
        )
    right.set_xlim(0.55, 1.03)
    right.set_ylim(-0.03, 1.06)
    right.set_xlabel("Subgroup 95% coverage after 5,000 labels")
    right.set_ylabel("Subgroup serious-error rate")
    right.legend(frameon=False, loc="lower left", ncol=1, handletextpad=0.4)
    right.grid(color="#E5E7EB", linewidth=0.5)
    right.set_axisbelow(True)
    _panel_label(right, "c")
    return fig


def _risk_coverage_figure(risk: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 78 / 25.4))
    curves, bars = axes

    source = risk.loc[
        risk["city_slug"].astype(str).eq(SOURCE_CITY)
        & risk["regime"].astype(str).eq("within_city")
    ].sort_values("coverage_target")
    curves.plot(
        source["coverage_target"].astype(float),
        source["joint_serious_error_rate"].astype(float),
        color="#111827",
        linewidth=1.6,
        label="Westminster (within-city)",
        zorder=4,
    )
    markers = {
        "E06000023_Bristol": "o",
        "E08000003_Manchester": "s",
        "E08000012_Liverpool": "^",
        "E08000025_Birmingham": "D",
        "E08000029_Solihull": "P",
    }
    for city, color in EXTERNAL_CITY_COLORS.items():
        block = risk.loc[
            risk["city_slug"].astype(str).eq(city)
            & risk["regime"].astype(str).eq("zero_shot")
        ].sort_values("coverage_target")
        curves.plot(
            block["coverage_target"].astype(float),
            block["joint_serious_error_rate"].astype(float),
            color=color,
            marker=markers[city],
            markersize=2.6,
            markevery=2,
            linewidth=1.0,
            label=f"{CITY_LABELS[city]} (zero-shot)",
            zorder=3,
        )
    curves.plot(
        [0.0, 0.52],
        [0.05, 0.05],
        color="#7F1D1D",
        linestyle="--",
        linewidth=0.8,
        zorder=1,
    )
    curves.text(0.02, 0.062, "5% serious-error bound", fontsize=5.8, color="#7F1D1D")
    curves.set_xlabel("Share of properties retained by the frozen risk ranking")
    curves.set_ylabel("Serious-error rate among retained properties")
    curves.set_xlim(0.0, 1.02)
    curves.set_ylim(0.0, 0.5)
    curves.legend(
        loc="lower right",
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
    )
    curves.grid(color="#E5E7EB", linewidth=0.5)
    curves.set_axisbelow(True)
    _panel_label(curves, "a")

    regimes = ("zero_shot", "few_shot_5000")
    cities = list(EXTERNAL_CITY_COLORS)
    width = 0.36
    for offset, regime in zip((-width / 2, width / 2), regimes):
        decile = []
        base = []
        for city in cities:
            block = risk.loc[
                risk["city_slug"].astype(str).eq(city)
                & risk["regime"].astype(str).eq(regime)
            ]
            decile.append(
                float(block.loc[block["coverage_target"] == 0.10, "joint_serious_error_rate"].iloc[0])
            )
            base.append(
                float(block.loc[block["coverage_target"] == 1.00, "joint_serious_error_rate"].iloc[0])
            )
        positions = np.arange(len(cities), dtype=float) + offset
        bars.bar(
            positions,
            decile,
            width=width * 0.92,
            color=REGIME_COLORS[regime],
            label=f"Lowest-risk decile, {REGIME_LABELS[regime].lower()}",
            zorder=3,
        )
        bars.scatter(
            positions,
            base,
            marker="_",
            s=90,
            linewidths=1.3,
            color="#111827",
            zorder=4,
            label="All properties" if regime == regimes[0] else None,
        )
    source_decile = float(
        source.loc[source["coverage_target"] == 0.10, "joint_serious_error_rate"].iloc[0]
    )
    bars.axhline(
        source_decile,
        color="#111827",
        linestyle=":",
        linewidth=0.9,
        zorder=2,
    )
    bars.text(
        -0.45,
        source_decile + 0.012,
        f"Westminster within-city decile ({100 * source_decile:.1f}%)",
        fontsize=5.6,
        color="#111827",
    )
    bars.set_xticks(np.arange(len(cities)))
    bars.set_xticklabels([CITY_LABELS[city] for city in cities], rotation=20, ha="right")
    bars.set_ylabel("Serious-error rate")
    bars.set_ylim(0.0, 0.5)
    bars.legend(frameon=False, loc="upper left", ncol=1)
    bars.grid(axis="y", color="#E5E7EB", linewidth=0.5)
    bars.set_axisbelow(True)
    _panel_label(bars, "b")
    return fig


def training_cost_table(output_root: Path, metrics_dir: Path) -> pd.DataFrame:
    """Six-city mean point accuracy joined with the recorded training wall-clock time."""
    point = pd.read_csv(metrics_dir / "point_metrics.csv")
    point = point.loc[point["regime"].astype(str).eq("point_model")]
    rows: list[dict[str, Any]] = []
    for family in FOUNDATION_MODELS:
        record: dict[str, Any] = {"family": family, "label": MODEL_LABELS[family]}
        total = 0.0
        for target in TARGETS:
            block = point.loc[point["model"].eq(family) & point["target"].eq(target)]
            record[f"mean_MAE_{target}"] = float(block["MAE"].astype(float).mean())
            record[f"mean_RMSE_{target}"] = float(block["RMSE"].astype(float).mean())
            record[f"mean_R2_{target}"] = float(block["R2"].astype(float).mean())
            record[f"cities_{target}"] = int(block.shape[0])
            summary_path = Path(output_root) / "models" / family / target / "fit_summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            seconds = float(summary["train_seconds"])
            record[f"train_seconds_{target}"] = seconds
            record[f"selected_params_{target}"] = json.dumps(
                summary.get("selected_params", {}), sort_keys=True
            )
            total += seconds
        record["train_seconds_total"] = total
        rows.append(record)
    return pd.DataFrame(rows)


def _pareto_front(cost: pd.DataFrame, target: str) -> pd.DataFrame:
    """Families not dominated on (lower cost, lower MAE), in increasing cost order."""
    ordered = cost.sort_values("train_seconds_total")
    best = np.inf
    keep = []
    for _, row in ordered.iterrows():
        mae = float(row[f"mean_MAE_{target}"])
        if mae < best:
            best = mae
            keep.append(row)
    return pd.DataFrame(keep)


def _cost_frontier_figure(cost: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 72 / 25.4), sharex=True)
    offsets = {
        "ridge": (6, 4),
        "random_forest": (-7, 3),
        "lightgbm": (-7, 3),
        "xgboost": (6, 4),
        "catboost": (6, 4),
        "multimodal": (-7, 4),
    }
    for axis, target, label in zip(axes, TARGETS, ("a", "b")):
        front = _pareto_front(cost, target)
        axis.plot(
            front["train_seconds_total"].astype(float),
            front[f"mean_MAE_{target}"].astype(float),
            color="#9CA3AF",
            linewidth=0.9,
            linestyle="--",
            zorder=1,
            label="Accuracy--cost frontier",
        )
        for _, row in cost.iterrows():
            family = str(row["family"])
            axis.scatter(
                float(row["train_seconds_total"]),
                float(row[f"mean_MAE_{target}"]),
                s=34,
                color=MODEL_COLORS[family],
                edgecolor="#111827",
                linewidths=0.5,
                zorder=3,
            )
            dx, dy = offsets[family]
            axis.annotate(
                MODEL_LABELS[family],
                xy=(float(row["train_seconds_total"]), float(row[f"mean_MAE_{target}"])),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=6,
                ha="right" if dx < 0 else "left",
                color="#111827",
            )
        axis.set_xscale("log")
        low = float(cost[f"mean_MAE_{target}"].min())
        high = float(cost[f"mean_MAE_{target}"].max())
        pad = 0.12 * (high - low) if high > low else 0.1
        axis.set_ylim(low - pad, high + pad)
        axis.set_xlim(
            float(cost["train_seconds_total"].min()) / 2.5,
            float(cost["train_seconds_total"].max()) * 3.0,
        )
        axis.set_xlabel("Recorded training time, both targets (s, log scale)")
        axis.set_ylabel(f"Six-city mean test MAE, {target}")
        axis.grid(color="#E5E7EB", linewidth=0.5)
        axis.set_axisbelow(True)
        _panel_label(axis, label)
    axes[0].legend(frameon=False, loc="lower left")
    return fig


def paired_gain_table(metrics_dir: Path) -> pd.DataFrame:
    """Paired MAE gain over global-best with 95% bootstrap intervals for the four strategies."""
    frame = pd.read_csv(metrics_dir / "bootstrap_intervals.csv")
    block = frame.loc[
        frame["domain"].astype(str).eq("selection")
        & frame["metric"].astype(str).eq("global_best_improvement")
        & frame["model_or_strategy"].astype(str).isin(COMBINATION_STRATEGIES)
    ].copy()
    block = block.rename(columns={"model_or_strategy": "strategy"})
    lower = block["lower_95"].astype(float)
    upper = block["upper_95"].astype(float)
    block["resolved"] = (lower > 0) | (upper < 0)
    block["canonical"] = block["regime"].astype(str).isin(CANONICAL_REGIMES)
    block["city"] = block["city_slug"].astype(str).map(CITY_LABELS)
    keep = [
        "city_slug",
        "city",
        "regime",
        "target",
        "strategy",
        "estimate",
        "lower_95",
        "upper_95",
        "resolved",
        "canonical",
    ]
    return block[keep].reset_index(drop=True)


def _paired_gain_figure(gains: pd.DataFrame) -> plt.Figure:
    canonical = gains.loc[gains["canonical"]]
    cities = [city.slug for city in CITY_SPECS if city.slug in set(canonical["city_slug"])]
    offsets = np.linspace(0.27, -0.27, num=len(COMBINATION_STRATEGIES))
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 80 / 25.4), sharey=True)
    for axis, target, label in zip(axes, TARGETS, ("a", "b")):
        block = canonical.loc[canonical["target"].eq(target)]
        for offset, strategy in zip(offsets, COMBINATION_STRATEGIES):
            part = block.loc[block["strategy"].eq(strategy)].set_index("city_slug")
            ys = []
            xs = []
            err_low = []
            err_high = []
            resolved = []
            for index, city in enumerate(cities):
                if city not in part.index:
                    continue
                row = part.loc[city]
                ys.append(index + offset)
                estimate = float(row["estimate"])
                xs.append(estimate)
                err_low.append(estimate - float(row["lower_95"]))
                err_high.append(float(row["upper_95"]) - estimate)
                resolved.append(bool(row["resolved"]))
            xs_arr = np.asarray(xs)
            ys_arr = np.asarray(ys)
            axis.errorbar(
                xs_arr,
                ys_arr,
                xerr=np.vstack([err_low, err_high]),
                fmt="none",
                ecolor=STRATEGY_COLORS[strategy],
                elinewidth=0.9,
                capsize=1.5,
                zorder=2,
            )
            filled = np.asarray(resolved)
            axis.scatter(
                xs_arr[filled],
                ys_arr[filled],
                marker=STRATEGY_MARKERS[strategy],
                s=18,
                color=STRATEGY_COLORS[strategy],
                edgecolor="#111827",
                linewidths=0.4,
                zorder=3,
                label=STRATEGY_LABELS[strategy] if target == "SAP" else None,
            )
            axis.scatter(
                xs_arr[~filled],
                ys_arr[~filled],
                marker=STRATEGY_MARKERS[strategy],
                s=18,
                facecolor="white",
                edgecolor=STRATEGY_COLORS[strategy],
                linewidths=0.9,
                zorder=3,
            )
        axis.axvline(0.0, color="#7F1D1D", linestyle="--", linewidth=0.8, zorder=1)
        axis.set_yticks(range(len(cities)))
        axis.set_yticklabels(
            [
                f"{CITY_LABELS[city]} (within-city)" if city == SOURCE_CITY else CITY_LABELS[city]
                for city in cities
            ]
        )
        axis.invert_yaxis()
        axis.set_xlabel(f"Paired MAE gain over global-best, {target} (score points)")
        axis.grid(axis="x", color="#E5E7EB", linewidth=0.5)
        axis.set_axisbelow(True)
        _panel_label(axis, label)
    axes[0].scatter([], [], marker="o", facecolor="white", edgecolor="#374151", label="Interval includes zero")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="lower center",
        ncol=len(labels),
        bbox_to_anchor=(0.5, -0.04),
        fontsize=5.8,
        handletextpad=0.4,
        columnspacing=1.2,
    )
    fig.subplots_adjust(bottom=0.24, wspace=0.08)
    return fig


def router_composition_table(metrics_dir: Path) -> pd.DataFrame:
    """Pooled selected-family composition of each router over all city--regime combinations."""
    frame = pd.read_csv(metrics_dir / "selection_metrics.csv")
    rows: list[dict[str, Any]] = []
    for strategy in ROUTERS:
        for target in TARGETS:
            block = frame.loc[frame["strategy"].eq(strategy) & frame["target"].eq(target)]
            totals: dict[str, float] = {family: 0.0 for family in FOUNDATION_MODELS}
            for text in block["selection_frequencies"].dropna():
                for family, count in json.loads(str(text)).items():
                    if family in totals:
                        totals[family] += float(count)
            pooled = sum(totals.values())
            for family in FOUNDATION_MODELS:
                rows.append(
                    {
                        "strategy": strategy,
                        "target": target,
                        "family": family,
                        "selected_rows": totals[family],
                        "share": totals[family] / pooled if pooled else float("nan"),
                        "comparisons": int(block.shape[0]),
                    }
                )
    return pd.DataFrame(rows)


def _router_composition_figure(composition: pd.DataFrame) -> plt.Figure:
    fig, axis = plt.subplots(figsize=(183 / 25.4, 62 / 25.4))
    bars = [(strategy, target) for strategy in ROUTERS for target in TARGETS]
    for position, (strategy, target) in enumerate(bars):
        block = composition.loc[
            composition["strategy"].eq(strategy) & composition["target"].eq(target)
        ].set_index("family")
        left = 0.0
        for family in FOUNDATION_MODELS:
            share = float(block.loc[family, "share"])
            axis.barh(
                position,
                share,
                left=left,
                height=0.66,
                color=MODEL_COLORS[family],
                edgecolor="white",
                linewidth=0.5,
                label=MODEL_LABELS[family] if position == 0 else None,
                zorder=2,
            )
            if share >= 0.08:
                axis.text(
                    left + share / 2,
                    position,
                    f"{100 * share:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=5.6,
                    color="#111827",
                )
            left += share
    axis.set_yticks(range(len(bars)))
    axis.set_yticklabels([f"{STRATEGY_LABELS[s]}, {t}" for s, t in bars])
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axis.set_xticklabels(["0", "25", "50", "75", "100"])
    axis.set_xlabel("Share of routed dwellings pooled over 21 city--regime combinations (%)")
    axis.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.32),
        ncol=6,
        handlelength=1.0,
        columnspacing=1.0,
    )
    axis.grid(axis="x", color="#E5E7EB", linewidth=0.5)
    axis.set_axisbelow(True)
    return fig


def cohort_composition_table(prepared_root: Path) -> pd.DataFrame:
    """Property-type composition of the recent construction-age stratum per test cohort.

    Reads only the two descriptor columns named in ``COHORT_COLUMNS``; no outcome
    column is loaded. Registered in the 2026-09-05 Paper 1 amendment, section 4.
    """
    rows: list[dict[str, Any]] = []
    for city in CITY_SPECS:
        path = Path(prepared_root) / city.slug / "test_set.xlsx"
        if not path.exists():
            continue
        frame = pd.read_excel(path, usecols=list(COHORT_COLUMNS))
        age = frame["CONSTRUCTION_AGE_BAND"]
        missing_age = int(age.isna().sum())
        known = frame.loc[age.notna()].copy()
        known["recent_band"] = known["CONSTRUCTION_AGE_BAND"].map(_is_recent_band)
        strata = {
            "all": known,
            "recent": known.loc[known["recent_band"]],
            "earlier": known.loc[~known["recent_band"]],
        }
        for stratum, block in strata.items():
            record: dict[str, Any] = {
                "city_slug": city.slug,
                "city": city.name,
                "stratum": stratum,
                "rows": int(block.shape[0]),
                "test_rows": int(frame.shape[0]),
                "missing_age_band": missing_age,
            }
            counts = block["PROPERTY_TYPE"].astype(str).value_counts()
            total = int(counts.sum())
            for property_type in PROPERTY_TYPES:
                count = int(counts.get(property_type, 0))
                record[f"count_{property_type}"] = count
                record[f"share_{property_type}"] = count / total if total else float("nan")
            other = total - sum(int(counts.get(p, 0)) for p in PROPERTY_TYPES)
            record["count_other"] = int(other)
            record["share_other"] = other / total if total else float("nan")
            rows.append(record)
    return pd.DataFrame(rows)


def _save(fig: plt.Figure, base: Path) -> dict[str, str]:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {
        suffix.removeprefix("."): sha256_file(base.with_suffix(suffix))
        for suffix in (".pdf", ".png")
    }


def generate_paper1_figures(
    *,
    output_root: Path = FOUNDATION_OUTPUT_ROOT,
    figures_root: Path = Path("outputs/figures/paper1"),
    prepared_root: Path | None = Path("outputs/prepared_data/multicity_building_grouped_v1"),
) -> Path:
    """Redraw the Paper 1 presentation figures and tables from verified aggregates."""
    configure_publication_style()
    output_root = Path(output_root)
    metrics_dir = _metrics_dir(output_root)
    figures_root = Path(figures_root)
    figures_root.mkdir(parents=True, exist_ok=True)

    supported = supported_subgroups(metrics_dir)
    risk = pd.read_csv(metrics_dir / "risk_coverage.csv")
    cost = training_cost_table(output_root, metrics_dir)
    gains = paired_gain_table(metrics_dir)
    composition = router_composition_table(metrics_dir)

    sources = {
        name: sha256_file(metrics_dir / name)
        for name in (
            "subgroup_metrics.csv",
            "risk_coverage.csv",
            "point_metrics.csv",
            "bootstrap_intervals.csv",
            "selection_metrics.csv",
        )
    }
    for family in FOUNDATION_MODELS:
        for target in TARGETS:
            relative = Path("models") / family / target / "fit_summary.json"
            sources[str(relative).replace("\\", "/")] = sha256_file(output_root / relative)

    canonical = gains.loc[gains["canonical"]]
    manifest: dict[str, Any] = {
        "schema_version": "paper1_presentation_v2",
        "amendment": "docs/superpowers/specs/2026-09-05-paper1-presentation-aggregates-amendment.md",
        "recomputed_estimates": False,
        "sources": sources,
        "summary": {
            **subgroup_reliability_summary(supported),
            "training_cost": cost[
                ["family", "mean_MAE_SAP", "mean_MAE_EI", "train_seconds_SAP", "train_seconds_EI", "train_seconds_total"]
            ].to_dict(orient="records"),
            "paired_gain_canonical": [
                {
                    "strategy": strategy,
                    "comparisons": int(block.shape[0]),
                    "mean_gain": float(block["estimate"].astype(float).mean()),
                    "min_gain": float(block["estimate"].astype(float).min()),
                    "max_gain": float(block["estimate"].astype(float).max()),
                    "resolved_negative": int(((block["upper_95"].astype(float) < 0)).sum()),
                    "resolved_positive": int(((block["lower_95"].astype(float) > 0)).sum()),
                }
                for strategy, block in canonical.groupby("strategy")
            ],
            "router_composition": composition.to_dict(orient="records"),
        },
        "figures": {},
    }
    manifest["figures"]["paper1_figure_subgroup_reliability"] = _save(
        _subgroup_figure(supported),
        figures_root / "paper1_figure_subgroup_reliability",
    )
    manifest["figures"]["paper1_figure_risk_coverage"] = _save(
        _risk_coverage_figure(risk),
        figures_root / "paper1_figure_risk_coverage",
    )
    manifest["figures"]["paper1_figure_cost_frontier"] = _save(
        _cost_frontier_figure(cost), figures_root / "paper1_figure_cost_frontier"
    )
    manifest["figures"]["paper1_figure_paired_gain"] = _save(
        _paired_gain_figure(gains), figures_root / "paper1_figure_paired_gain"
    )
    manifest["figures"]["paper1_figure_router_composition"] = _save(
        _router_composition_figure(composition),
        figures_root / "paper1_figure_router_composition",
    )
    for name, frame in (
        ("paper1_figure_cost_frontier", cost),
        ("paper1_figure_paired_gain", gains),
        ("paper1_figure_router_composition", composition),
    ):
        source_path = figures_root / f"{name}_source.csv"
        frame.to_csv(source_path, index=False)
        manifest["figures"][name]["source_csv"] = sha256_file(source_path)

    if prepared_root is not None and Path(prepared_root).exists():
        cohort = cohort_composition_table(Path(prepared_root))
        cohort_path = figures_root / "paper1_cohort_composition.csv"
        cohort.to_csv(cohort_path, index=False)
        manifest["cohort_composition"] = {
            "columns_read": list(COHORT_COLUMNS),
            "sources": {
                f"{city.slug}/test_set.xlsx": sha256_file(Path(prepared_root) / city.slug / "test_set.xlsx")
                for city in CITY_SPECS
                if (Path(prepared_root) / city.slug / "test_set.xlsx").exists()
            },
            "table": sha256_file(cohort_path),
            "recent_stratum": cohort.loc[cohort["stratum"].eq("recent"), ["city", "rows", "share_Flat", "share_House"]].to_dict(orient="records"),
        }
    manifest_path = figures_root / "paper1_figure_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path
