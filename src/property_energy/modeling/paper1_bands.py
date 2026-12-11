"""Rating-band diagnostics for the frozen Westminster predictions, intervals and scenarios.

Registered by ``docs/superpowers/specs/2026-09-18-paper1-engine-counterfactual-and-band-amendment.md``.

Bands are the SAP 2012 bands shared by both ratings. A continuous score is rounded to
the nearest integer rating, as the register does, then banded. Registered test scores
are read only for the declared descriptive diagnostics and the reproduction checks;
no gate, selector or threshold uses a band.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from property_energy.data_prep.reporting import sha256_file
from property_energy.modeling.paper1_si_tables import _int, _num, _pct, _tabular

BANDS = ("G", "F", "E", "D", "C", "B", "A")
BAND_LOWER = np.array([1, 21, 39, 55, 69, 81, 92])
TARGETS = ("SAP", "EI")
MODELS = ("ridge", "random_forest", "lightgbm", "xgboost", "catboost", "multimodal")
MODEL_LABELS = dict(zip(MODELS, ("Ridge", "Random Forest", "LightGBM", "XGBoost", "CatBoost", "Multimodal")))
STRATEGIES = ("global_best", "auditable_selector")
STRATEGY_LABELS = {"global_best": "Global-best", "auditable_selector": "Primary selector"}
LEVELS = (90, 95)
MEASURES = {1: "Wall", 2: "Window", 4: "Roof"}
CITY = "E09000033_Westminster"

# Published values the run must reproduce before writing.
PUBLISHED_MAE = {("catboost", "SAP"): 3.487, ("catboost", "EI"): 4.379}
PUBLISHED_SELECTED = {("auditable_selector", "SAP", 95): (15_481, 0.956, 19.26),
                      ("auditable_selector", "EI", 95): (15_498, 0.956, 23.77)}


# --- bands ---------------------------------------------------------------------------------

def rating(score) -> np.ndarray:
    """Nearest integer rating on the 1--100 reporting domain (halves round up)."""
    values = np.asarray(score, dtype=float)
    if np.isnan(values).any():
        raise ValueError("Cannot band a missing score")
    return np.clip(np.floor(values + .5), 1, 100)


def band_index(score) -> np.ndarray:
    """0 for G through 6 for A, from the rounded rating."""
    return np.searchsorted(BAND_LOWER, rating(score), side="right") - 1


def band_letter(score) -> np.ndarray:
    return np.array(BANDS)[band_index(score)]


def bands_spanned(lower, upper) -> np.ndarray:
    """Number of bands intersected by an interval whose endpoints are banded like scores."""
    lower_index, upper_index = band_index(lower), band_index(upper)
    if (upper_index < lower_index).any():
        raise ValueError("Interval endpoints are unordered")
    return upper_index - lower_index + 1


# --- test frame ------------------------------------------------------------------------------

def load_test_frame(root: Path) -> tuple[pd.DataFrame, dict[str, Path]]:
    """Long frame of per-family and post-selection predictions and intervals with registered scores."""
    root = Path(root)
    evaluation = root / "outputs/uncertainty_aware_v1/final_evaluation"
    inputs: dict[str, Path] = {}
    registry_path = evaluation / f"point_predictions/{CITY}/test/catboost/SAP/registry.csv"
    registry = pd.read_csv(registry_path, usecols=["split_row_id", "workbook_row", "building_group_key"])
    inputs["registry"] = registry_path
    workbook_path = root / "outputs/prepared_data/building_grouped_v1/test_set.xlsx"
    registered = pd.read_excel(workbook_path, usecols=list(TARGETS))  # declared outcome read
    inputs["test_workbook"] = workbook_path
    if registry["workbook_row"].max() >= len(registered) or registry["split_row_id"].duplicated().any():
        raise ValueError("Test registry does not index the test workbook")
    for target in TARGETS:
        registry[f"registered_{target}"] = registered[target].to_numpy()[registry["workbook_row"]]

    blocks = []
    for model in MODELS:
        for target in TARGETS:
            prediction_path = evaluation / f"point_predictions/{CITY}/test/{model}/{target}/predictions.csv"
            interval_path = evaluation / f"model_intervals/{CITY}/within_city/{model}/{target}/test_intervals.csv"
            inputs[f"{model}/{target}/predictions"] = prediction_path
            inputs[f"{model}/{target}/intervals"] = interval_path
            predictions = pd.read_csv(prediction_path, usecols=["split_row_id", "prediction"])
            intervals = pd.read_csv(interval_path, usecols=["split_row_id", "nominal_coverage", "lower", "upper"])
            wide = intervals.pivot(index="split_row_id", columns="nominal_coverage", values=["lower", "upper"])
            wide.columns = [f"{side}_{int(level)}" for side, level in wide.columns]
            frame = predictions.merge(wide.reset_index(), on="split_row_id", how="inner")
            if len(frame) != len(registry):
                raise ValueError(f"{model}/{target}: predictions and intervals do not cover the test set")
            frame["source"] = model
            frame["target"] = target
            blocks.append(frame)
    for target in TARGETS:
        selected_path = evaluation / f"selection/{CITY}/within_city/{target}/test_selected_intervals.csv"
        inputs[f"selection/{target}"] = selected_path
        selected = pd.read_csv(selected_path, usecols=["split_row_id", "strategy", "selected", "prediction",
                                                       "nominal_coverage", "lower", "upper"])
        selected = selected.loc[selected["strategy"].isin(STRATEGIES) & selected["selected"].astype(bool)]
        for strategy in STRATEGIES:
            part = selected.loc[selected["strategy"].eq(strategy)]
            wide = part.pivot(index="split_row_id", columns="nominal_coverage", values=["lower", "upper"])
            wide.columns = [f"{side}_{int(level)}" for side, level in wide.columns]
            point = part.drop_duplicates("split_row_id").set_index("split_row_id")["prediction"]
            frame = wide.join(point).reset_index()
            frame["source"] = strategy
            frame["target"] = target
            blocks.append(frame)
    long = pd.concat(blocks, ignore_index=True).merge(registry, on="split_row_id", how="left")
    if long["workbook_row"].isna().any():
        raise ValueError("A prediction row is missing from the test registry")
    long["registered"] = np.where(long["target"].eq("SAP"), long["registered_SAP"], long["registered_EI"])
    return long.drop(columns=["registered_SAP", "registered_EI"]), inputs


def verify_published(frame: pd.DataFrame) -> dict:
    checks = {}
    for (model, target), published in PUBLISHED_MAE.items():
        block = frame.loc[frame["source"].eq(model) & frame["target"].eq(target)]
        mae = float(np.abs(block["registered"] - block["prediction"]).mean())
        if len(block) != 15_512 or abs(mae - published) > 6e-4:
            raise ValueError(f"{model}/{target}: reproduced n={len(block)}, MAE={mae:.4f} against {published}")
        checks[f"{model}/{target}/MAE"] = round(mae, 4)
    for (strategy, target, level), (n, coverage, width) in PUBLISHED_SELECTED.items():
        block = frame.loc[frame["source"].eq(strategy) & frame["target"].eq(target)]
        inside = ((block["registered"] >= block[f"lower_{level}"]) & (block["registered"] <= block[f"upper_{level}"])).mean()
        mean_width = (block[f"upper_{level}"] - block[f"lower_{level}"]).mean()
        if len(block) != n or abs(round(float(inside), 3) - coverage) > 1e-9 or abs(mean_width - width) > 5e-3:
            raise ValueError(f"{strategy}/{target}/{level}: reproduced n={len(block)}, coverage={inside:.4f}, "
                             f"width={mean_width:.3f} against {n}, {coverage}, {width}")
        checks[f"{strategy}/{target}/{level}"] = {"n": int(len(block)), "coverage": round(float(inside), 4),
                                                  "mean_width": round(float(mean_width), 2)}
    return checks


# --- diagnostics ------------------------------------------------------------------------------

def band_agreement(frame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for source in (*MODELS, *STRATEGIES):
        for target in TARGETS:
            block = frame.loc[frame["source"].eq(source) & frame["target"].eq(target)]
            if block.empty:
                continue
            gap = band_index(block["prediction"]) - band_index(block["registered"])
            records.append({"source": source, "target": target, "n": int(len(block)),
                            "exact_share": float((gap == 0).mean()),
                            "adjacent_share": float((np.abs(gap) == 1).mean()),
                            "two_or_more_share": float((np.abs(gap) >= 2).mean()),
                            "predicted_higher_share": float((gap > 0).mean()),
                            "predicted_lower_share": float((gap < 0).mean())})
    return pd.DataFrame(records)


def confusion(frame: pd.DataFrame, source: str, target: str) -> pd.DataFrame:
    block = frame.loc[frame["source"].eq(source) & frame["target"].eq(target)]
    table = pd.crosstab(pd.Categorical(band_letter(block["registered"]), categories=BANDS[::-1]),
                        pd.Categorical(band_letter(block["prediction"]), categories=BANDS[::-1]),
                        dropna=False)
    table.index.name, table.columns.name = "registered", "predicted"
    return table


def interval_spans(frame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for source in (*MODELS, *STRATEGIES):
        for target in TARGETS:
            block = frame.loc[frame["source"].eq(source) & frame["target"].eq(target)]
            if block.empty:
                continue
            for level in LEVELS:
                lower, upper = block[f"lower_{level}"], block[f"upper_{level}"]
                spans = bands_spanned(lower, upper)
                registered_band = band_index(block["registered"])
                records.append({
                    "source": source, "target": target, "nominal_coverage": level, "n": int(len(block)),
                    "mean_width": float((upper - lower).mean()),
                    "mean_bands": float(spans.mean()),
                    "one_band_share": float((spans == 1).mean()),
                    "two_band_share": float((spans == 2).mean()),
                    "three_band_share": float((spans == 3).mean()),
                    "four_plus_share": float((spans >= 4).mean()),
                    "band_coverage": float(((band_index(lower) <= registered_band)
                                            & (registered_band <= band_index(upper))).mean()),
                    "score_coverage": float(((block["registered"] >= lower) & (block["registered"] <= upper)).mean()),
                })
    return pd.DataFrame(records)


def marginal_benchmark(frame: pd.DataFrame) -> pd.DataFrame:
    """Width of the registered test distribution against the primary selector's mean width."""
    records = []
    for target in TARGETS:
        registered = frame.loc[frame["source"].eq("catboost") & frame["target"].eq(target), "registered"].to_numpy(dtype=float)
        selected = frame.loc[frame["source"].eq("auditable_selector") & frame["target"].eq(target)]
        if registered.size == 0 or selected.empty:
            continue
        for level in LEVELS:
            tail = (100 - level) / 2
            marginal = float(np.percentile(registered, 100 - tail) - np.percentile(registered, tail))
            width = float((selected[f"upper_{level}"] - selected[f"lower_{level}"]).mean())
            records.append({"target": target, "nominal_coverage": level, "n_test": int(len(registered)),
                            "registered_sd": float(registered.std(ddof=1)),
                            "registered_central_range": marginal, "selected_mean_width": width,
                            "relative_width": width / marginal})
    return pd.DataFrame(records)


def scenario_transitions(projections: pd.DataFrame, current: pd.Series | None = None) -> pd.DataFrame:
    """Band changes between projected baseline and edited points on common all-state support.

    ``current`` maps ``split_row_id`` to the registered current rating for the optional
    second basis, registered score plus projected change.
    """
    single = projections.loc[projections["state"].isin(MEASURES) & projections["common_all_states_supported"].astype(bool)]
    records = []
    bases = [("projected", "baseline", "edited")]
    if current is not None:
        single = single.assign(registered_current=single["split_row_id"].map(current))
        if single["registered_current"].isna().any():
            raise ValueError("Registered current rating missing for a scenario row")
        single = single.assign(registered_after=single["registered_current"] + single["score_change"])
        bases.append(("registered_plus_change", "registered_current", "registered_after"))
    for basis, before_column, after_column in bases:
        for state, measure in MEASURES.items():
            for strategy in STRATEGIES:
                for target in TARGETS:
                    block = single.loc[single["state"].eq(state) & single["strategy"].eq(strategy) & single["target"].eq(target)]
                    if block.empty:
                        continue
                    before, after = band_index(block[before_column]), band_index(block[after_column])
                    if (after < before).any():
                        raise ValueError("A nondecreasing projection lowered a band")
                    gain = after - before
                    fg, e, d = before <= 1, before == 2, before == 3
                    records.append({
                        "basis": basis, "state": state, "measure": measure, "strategy": strategy, "target": target,
                        "n": int(len(block)),
                        "same_band_share": float((gain == 0).mean()),
                        "one_band_share": float((gain == 1).mean()),
                        "two_plus_share": float((gain >= 2).mean()),
                        "crossing_n": int((gain >= 1).sum()),
                        "fg_n": int(fg.sum()), "fg_to_e_plus_n": int((fg & (after >= 2)).sum()),
                        "e_n": int(e.sum()), "e_to_d_plus_n": int((e & (after >= 3)).sum()),
                        "d_n": int(d.sum()), "d_to_c_plus_n": int((d & (after >= 4)).sum()),
                    })
    return pd.DataFrame(records)


def transition_matrix(projections: pd.DataFrame, state: int, strategy: str, target: str) -> pd.DataFrame:
    block = projections.loc[projections["state"].eq(state) & projections["strategy"].eq(strategy)
                            & projections["target"].eq(target) & projections["common_all_states_supported"].astype(bool)]
    table = pd.crosstab(pd.Categorical(band_letter(block["baseline"]), categories=BANDS[::-1]),
                        pd.Categorical(band_letter(block["edited"]), categories=BANDS[::-1]), dropna=False)
    table.index.name, table.columns.name = "baseline", "edited"
    return table


# --- fragments --------------------------------------------------------------------------------

def _label(source: str) -> str:
    return MODEL_LABELS.get(source) or STRATEGY_LABELS[source]


def reliability_fragment(agreement: pd.DataFrame, spans: pd.DataFrame) -> str:
    header = ["Model or strategy", "$n$", "Exact", "Within one", "One band", "Spanned",
              "Exact", "Within one", "One band", "Spanned"]
    rows, groups = [], [0, len(MODELS)]
    for source in (*MODELS, *STRATEGIES):
        cells = []
        n_values = []
        for target in TARGETS:
            a = agreement.loc[agreement["source"].eq(source) & agreement["target"].eq(target)].iloc[0]
            s = spans.loc[spans["source"].eq(source) & spans["target"].eq(target) & spans["nominal_coverage"].eq(95)].iloc[0]
            n_values.append(int(a.n))
            cells += [_pct(a.exact_share) + "\\%", _pct(a.exact_share + a.adjacent_share) + "\\%",
                      _pct(s.one_band_share) + "\\%", _num(s.mean_bands, 2)]
        n_text = _int(n_values[0]) if n_values[0] == n_values[1] else f"{_int(n_values[0])} / {_int(n_values[1])}"
        rows.append([_label(source), n_text, *cells])
    body = _tabular(header, rows, "@{}lrrrrrrrrr@{}", groups=groups)
    # Add a target super-header above the two four-column blocks.
    super_header = ("   &  & \\multicolumn{4}{c}{SAP} & \\multicolumn{4}{c}{EI} \\\\\n"
                    "  \\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\n")
    return body.replace("  \\toprule\n", "  \\toprule\n" + super_header, 1)


def spans_fragment(spans: pd.DataFrame) -> str:
    header = ["Target", "Model or strategy", "Level", "Mean width", "One band", "Two", "Three", "Four or more",
              "Band coverage", "Score coverage"]
    rows, groups = [], []
    for target in TARGETS:
        groups.append(len(rows))
        for source in (*MODELS, *STRATEGIES):
            for level in LEVELS:
                s = spans.loc[spans["source"].eq(source) & spans["target"].eq(target) & spans["nominal_coverage"].eq(level)].iloc[0]
                rows.append([target if (source == MODELS[0] and level == LEVELS[0]) else "",
                             _label(source) if level == LEVELS[0] else "", f"{level}\\%", _num(s.mean_width, 2),
                             _pct(s.one_band_share) + "\\%", _pct(s.two_band_share) + "\\%",
                             _pct(s.three_band_share) + "\\%", _pct(s.four_plus_share) + "\\%",
                             _pct(s.band_coverage) + "\\%", _pct(s.score_coverage) + "\\%"])
    return _tabular(header, rows, "@{}lllrrrrrrr@{}", groups=groups)


def benchmark_fragment(benchmark: pd.DataFrame) -> str:
    header = ["Target", "Level", "$n$", "Registered SD", "Registered central range", "Mean selected width",
              "Relative width"]
    rows = []
    for row in benchmark.itertuples():
        rows.append([row.target, f"{int(row.nominal_coverage)}\\%", _int(row.n_test), _num(row.registered_sd, 2),
                     _num(row.registered_central_range, 1), _num(row.selected_mean_width, 2),
                     _pct(row.relative_width) + "\\%"])
    return _tabular(header, rows, "@{}llrrrrr@{}")


def confusion_fragment(table: pd.DataFrame, row_label: str = "Registered") -> str:
    header = [row_label, *[f"{band}" for band in table.columns], "Total"]
    rows = []
    for band, row in table.iterrows():
        rows.append([str(band), *[_int(v) for v in row.to_numpy()], _int(row.sum())])
    rows.append(["Total", *[_int(v) for v in table.sum(axis=0).to_numpy()], _int(table.to_numpy().sum())])
    return _tabular(header, rows, "@{}l" + "r" * (len(table.columns) + 1) + "@{}", groups=[len(rows) - 1])


def transitions_fragment(transitions: pd.DataFrame, *, basis: str = "projected", target: str = "SAP") -> str:
    header = ["Measure", "Strategy", "$n$", "Changed band", "F/G", "To E or above",
              "E", "To D or above", "D", "To C or above"]

    def reach(count: float, total: float) -> str:
        share = _pct(count / total) + "\\%" if total else "--"
        return f"\\shortstack{{{_int(count)}\\\\[-1pt]{{\\scriptsize {share}}}}}"

    rows, groups = [], []
    for state, measure in MEASURES.items():
        groups.append(len(rows))
        for strategy in STRATEGIES:
            t = transitions.loc[transitions["basis"].eq(basis) & transitions["state"].eq(state)
                                & transitions["strategy"].eq(strategy) & transitions["target"].eq(target)].iloc[0]
            rows.append([measure if strategy == STRATEGIES[0] else "", STRATEGY_LABELS[strategy], _int(t.n),
                         _pct(1 - t.same_band_share) + "\\%",
                         _int(t.fg_n), reach(t.fg_to_e_plus_n, t.fg_n),
                         _int(t.e_n), reach(t.e_to_d_plus_n, t.e_n),
                         _int(t.d_n), reach(t.d_to_c_plus_n, t.d_n)])
    return _tabular(header, rows, "@{}llrrrrrrrr@{}", groups=groups)


# --- figure ----------------------------------------------------------------------------------

def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .7, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "legend.frameon": False, "legend.fontsize": 7.2})
    return plt


# One hue, light to dark, for the ordinal counts of bands.
SPAN_COLORS = ("#D5DEE8", "#9DB1C6", "#5F7B98", "#2E4761")
SPAN_LABELS = ("One band", "Two bands", "Three bands", "Four or more")
GAIN_COLORS = ("#D5DEE8", "#7F97B1", "#2E4761")
GAIN_LABELS = ("Same band", "One band higher", "Two or more higher")
FIGURE_STEM = "paper1_results_bands"


def figure(spans: pd.DataFrame, transitions: pd.DataFrame, destination: Path) -> dict:
    plt = _style()
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(2, 2, figsize=(183/25.4, 122/25.4), sharey="row")
    fig.subplots_adjust(left=.262, right=.955, bottom=.08, top=.875, wspace=.10, hspace=.72)
    sources = (*MODELS, *STRATEGIES)
    for column, target in enumerate(TARGETS):
        ax = axes[0, column]
        block = spans.loc[spans["target"].eq(target) & spans["nominal_coverage"].eq(95)].set_index("source").loc[list(sources)]
        y = np.arange(len(sources))[::-1]
        left = np.zeros(len(sources))
        for share, color in zip(("one_band_share", "two_band_share", "three_band_share", "four_plus_share"), SPAN_COLORS):
            values = 100 * block[share].to_numpy()
            ax.barh(y, values, left=left, height=.62, color=color, edgecolor="white", linewidth=.6)
            left += values
        # Direct label: share of intervals that stay inside one band, only where it is legible.
        for yi, value in zip(y, 100 * block["one_band_share"].to_numpy()):
            if value >= 3:
                ax.text(value + 1.0, yi, f"{value:.0f}%", va="center", ha="left", fontsize=6.6, color="#1F2933")
        ax.set_yticks(y)
        ax.set_yticklabels([_label(s) for s in sources])
        ax.axhline(1.5, color="#9AA5B1", lw=.6, ls=":")
        ax.set_xlim(0, 100)
        ax.set_xlabel("Nominal 95% intervals (%)")
        ax.set_title(f"{target}: bands spanned by the 95% interval", loc="left", pad=8)
        ax.grid(axis="x", color="#E1E5E8", linewidth=.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    for column, target in enumerate(TARGETS):
        ax = axes[1, column]
        labels, y_positions, position = [], [], 0
        block = transitions.loc[transitions["basis"].eq("projected") & transitions["target"].eq(target)]
        for state, measure in MEASURES.items():
            for strategy in STRATEGIES:
                t = block.loc[block["state"].eq(state) & block["strategy"].eq(strategy)].iloc[0]
                left = 0.
                for share, color in zip(("same_band_share", "one_band_share", "two_plus_share"), GAIN_COLORS):
                    value = 100 * float(t[share])
                    ax.barh(position, value, left=left, height=.62, color=color, edgecolor="white", linewidth=.6)
                    left += value
                # Direct label: share of candidates whose projected point moves to a higher band.
                ax.text(101.5, position, f"{100*(1-t.same_band_share):.0f}%", va="center", ha="left",
                        fontsize=6.6, color="#1F2933", clip_on=False)
                labels.append(f"{measure}, {STRATEGY_LABELS[strategy].lower()} (n = {int(t.n):,})")
                y_positions.append(position)
                position -= 1
            position -= .5
        ax.set_yticks(y_positions)
        ax.set_yticklabels(labels)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Common-support candidates (%)")
        ax.set_title(f"{target}: projected band change per measure", loc="left", pad=8)
        ax.grid(axis="x", color="#E1E5E8", linewidth=.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    for letter, (row, column) in zip("abcd", ((0, 0), (0, 1), (1, 0), (1, 1))):
        ax = axes[row, column]
        position = ax.get_position()
        x = .012 if column == 0 else position.x0 - .022
        fig.text(x, position.y1 + .035, letter, weight="bold", fontsize=10, va="bottom")
    span_handles = [Patch(facecolor=c, label=l) for c, l in zip(SPAN_COLORS, SPAN_LABELS)]
    gain_handles = [Patch(facecolor=c, label=l) for c, l in zip(GAIN_COLORS, GAIN_LABELS)]
    fig.legend(handles=span_handles, loc="upper center", ncol=4, bbox_to_anchor=(.595, .995), columnspacing=1.4,
               handlelength=1.4, handletextpad=.5)
    fig.legend(handles=gain_handles, loc="upper center", ncol=3, bbox_to_anchor=(.595, .515), columnspacing=1.4,
               handlelength=1.4, handletextpad=.5)
    destination.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(destination / f"{FIGURE_STEM}.{suffix}", dpi=600, facecolor="white")
    plt.close(fig)
    source = destination / f"{FIGURE_STEM}_source.csv"
    pd.concat([spans.assign(panel="spans"), transitions.assign(panel="transitions")], ignore_index=True)\
        .to_csv(source, index=False, encoding="utf-8")
    manifest = {"backend": "Python/matplotlib", "dimensions_mm": [183, 122],
                "top_row": "share of nominal 95% intervals intersecting one to four or more rating bands, all 15,512 test dwellings per family; routed dwellings per strategy",
                "bottom_row": "share of common-support candidates whose projected point moves to a higher band",
                "source_sha256": sha256_file(source), "generator_sha256": sha256_file(Path(__file__)),
                "outputs": {p.name: sha256_file(p) for p in destination.glob(FIGURE_STEM + ".*")},
                "visual_review": "pending"}
    (destination / f"{FIGURE_STEM}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


# --- run -------------------------------------------------------------------------------------

def run(root: Path, destination: Path) -> dict:
    from property_energy.modeling.paper1_engine_validation import (
        OFFICIAL_COLUMNS, PROJECTION_COLUMNS, manifest_rows)

    root, destination = Path(root), Path(destination)
    frame, inputs = load_test_frame(root)
    checks = verify_published(frame)
    agreement = band_agreement(frame)
    spans = interval_spans(frame)
    benchmark = marginal_benchmark(frame)

    scenario_path = root / "outputs/scenarios/paper1_monotone_rank_v1/paired_properties.pkl"
    inputs["projections"] = scenario_path
    projections = pd.read_pickle(scenario_path)
    projections = projections.loc[projections["state"].isin(MEASURES), list(PROJECTION_COLUMNS)]
    manifest_path = root / "outputs/prepared_data/building_grouped_v1/split_manifest.csv"
    inputs["manifest"] = manifest_path
    rows = manifest_rows(pd.read_csv(manifest_path, usecols=["certificate_number", "split", "building_group_key"]))
    certificate_path = root / "data/E09000033_Westminster/certificates.csv"
    inputs["certificates"] = certificate_path
    certificates = pd.read_csv(certificate_path, low_memory=False,
                               usecols=["certificate_number", OFFICIAL_COLUMNS["SAP"][0], OFFICIAL_COLUMNS["EI"][0]])
    current = rows.merge(certificates, on="certificate_number", how="left").set_index("scenario_row_id")
    transition_blocks = []
    for target in TARGETS:
        mapping = pd.to_numeric(current[OFFICIAL_COLUMNS[target][0]], errors="coerce")
        part = scenario_transitions(projections.loc[projections["target"].eq(target)], mapping)
        transition_blocks.append(part)
    transitions = pd.concat(transition_blocks, ignore_index=True)

    destination.mkdir(parents=True, exist_ok=True)
    publication = destination / "publication"
    publication.mkdir(exist_ok=True)
    written = {}
    for name, table in (("band_agreement.csv", agreement), ("band_interval_spans.csv", spans),
                        ("band_marginal_benchmark.csv", benchmark), ("band_scenario_transitions.csv", transitions)):
        path = destination / name
        table.to_csv(path, index=False, encoding="utf-8")
        written[name] = sha256_file(path)
    fragments = {
        "band_reliability.tex": reliability_fragment(agreement, spans),
        "band_spans.tex": spans_fragment(spans),
        "band_benchmark.tex": benchmark_fragment(benchmark),
        "band_transitions_sap.tex": transitions_fragment(transitions, basis="projected", target="SAP"),
        "band_transitions_ei.tex": transitions_fragment(transitions, basis="projected", target="EI"),
        "band_transitions_registered_sap.tex": transitions_fragment(transitions, basis="registered_plus_change", target="SAP"),
        "band_confusion_catboost_sap.tex": confusion_fragment(confusion(frame, "catboost", "SAP")),
        "band_confusion_catboost_ei.tex": confusion_fragment(confusion(frame, "catboost", "EI")),
        "band_confusion_selector_sap.tex": confusion_fragment(confusion(frame, "auditable_selector", "SAP")),
        "band_transition_matrix_wall_sap.tex": confusion_fragment(
            transition_matrix(projections, 1, "global_best", "SAP"), row_label="Baseline"),
    }
    for name, text in fragments.items():
        path = publication / name
        path.write_text(text, encoding="utf-8")
        written[f"publication/{name}"] = sha256_file(path)
    figure_manifest = figure(spans, transitions, destination / "figures")

    manifest = {
        "spec": "docs/superpowers/specs/2026-09-18-paper1-engine-counterfactual-and-band-amendment.md",
        "inputs": {str(path.relative_to(root)): sha256_file(path) for path in inputs.values()},
        "reproduced_published": checks,
        "outputs": written,
        "figure": figure_manifest,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
