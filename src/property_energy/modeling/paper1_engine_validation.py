"""Compare frozen scenario projections with the register's own improvement calculation.

Registered by ``docs/superpowers/specs/2026-09-18-paper1-engine-counterfactual-and-band-amendment.md``.

A certificate whose recommendation list holds exactly one RdSAP Appendix T measure
records, in ``potential - current``, the official engine's single-measure score change
for that dwelling. This module joins those certificates to the frozen single-measure
projections and compares the two changes dwelling by dwelling. It opens no model, reruns
no scenario, and reads the recommendation and potential fields as references only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from property_energy.data_prep.reporting import sha256_file
from property_energy.modeling.paper1_si_tables import _int, _num, _pct, _tabular

TARGETS = ("SAP", "EI")
STRATEGIES = ("global_best", "auditable_selector")
STRATEGY_LABELS = {"global_best": "Global-best", "auditable_selector": "Primary selector"}
MEASURES = ("wall", "window", "roof")
MEASURE_LABELS = {"wall": "Wall", "window": "Window", "roof": "Roof"}
STATES = {"wall": 1, "window": 2, "roof": 4}
# Appendix T identifiers whose end state corresponds to the coarse edit.
MEASURE_IDS = {"wall": (6, 7), "window": (8,), "roof": (5, 45, 46)}
ID_LABELS = {
    5: "Loft insulation to 270 mm",
    6: "Cavity wall insulation",
    7: "Internal or external wall insulation",
    8: "Single to low-E double glazing",
    45: "Flat roof or sloping ceiling insulation",
    46: "Room-in-roof insulation",
}
OFFICIAL_COLUMNS = {
    "SAP": ("current_energy_efficiency", "potential_energy_efficiency"),
    "EI": ("environment_impact_current", "environment_impact_potential"),
}
POPULATIONS = ("common_all_states_supported", "raw_pair_supported", "candidate")
POPULATION_LABELS = {
    "common_all_states_supported": "Common all-state support",
    "raw_pair_supported": "Baseline and edit supported",
    "candidate": "All joined candidates",
}
SPLITS = ("train", "val", "test")
SERIOUS_ERROR = 5.0
REPLICATES = 1000
SEED = 42

# Published frozen counts the run must reproduce before anything is written.
PUBLISHED_CANDIDATES = {1: 72_384, 2: 51_255, 4: 14_882}
PUBLISHED_COMMON = {1: 59_550, 2: 40_830, 4: 10_093}

RANGE_COLUMNS = ("change_lower_90", "change_upper_90", "change_lower_95", "change_upper_95")
PROJECTION_COLUMNS = ("split_row_id", "state", "target", "strategy", "model", "raw_baseline",
                      "raw_edited", "baseline", "edited", "score_change",
                      "common_all_states_supported", "raw_pair_supported", *RANGE_COLUMNS)


# --- identity ---------------------------------------------------------------------------

def manifest_rows(manifest: pd.DataFrame) -> pd.DataFrame:
    """Attach the scenario row identity ``<split>:<workbook row>`` to the split manifest.

    Workbook rows follow the manifest's file order within each split; the run checks
    this against every workbook's floor area before using it.
    """
    required = {"certificate_number", "split", "building_group_key"}
    if missing := required - set(manifest.columns):
        raise ValueError(f"Split manifest lacks {sorted(missing)}")
    if manifest["certificate_number"].duplicated().any():
        raise ValueError("Split manifest repeats a certificate")
    if not set(manifest["split"]).issubset(SPLITS):
        raise ValueError("Split manifest holds an unknown split label")
    rows = manifest.loc[:, ["certificate_number", "split", "building_group_key"]].copy()
    rows["workbook_row"] = rows.groupby("split").cumcount()
    rows["scenario_row_id"] = rows["split"] + ":" + rows["workbook_row"].astype(str)
    return rows


def check_row_identity(rows: pd.DataFrame, membership: pd.DataFrame, areas: dict[str, np.ndarray]) -> int:
    """Every scenario row must sit on the workbook row with the same floor area."""
    joined = membership.merge(rows, left_on="scenario_row_id", right_on="scenario_row_id", how="left")
    if joined["certificate_number"].isna().any():
        raise ValueError("A scenario row has no manifest certificate")
    workbook_area = np.array([areas[split][row] for split, row in
                              zip(joined["split"], joined["workbook_row"])], dtype=float)
    if not np.allclose(workbook_area, joined["TOTAL_FLOOR_AREA"].to_numpy(dtype=float)):
        raise ValueError("Scenario rows do not align with workbook rows")
    return int(len(joined))


# --- register references -----------------------------------------------------------------

def recommendation_sets(recommendations: pd.DataFrame) -> pd.Series:
    """Distinct Appendix T identifiers per certificate, as frozensets of integers."""
    ids = pd.to_numeric(recommendations["improvement_id"], errors="coerce")
    if ids.isna().any():
        raise ValueError("A recommendation lacks an integer improvement identifier")
    frame = pd.DataFrame({"certificate_number": recommendations["certificate_number"], "improvement_id": ids.astype(int)})
    return frame.groupby("certificate_number")["improvement_id"].agg(lambda s: frozenset(int(x) for x in s))


def single_measure_certificates(rows: pd.DataFrame, sets: pd.Series, measure: str) -> pd.DataFrame:
    """Cohort certificates whose only recommendation is one identifier of ``measure``."""
    wanted = set(MEASURE_IDS[measure])
    attached = rows.join(sets.rename("recommendations"), on="certificate_number")
    attached["recommendations"] = attached["recommendations"].apply(
        lambda value: value if isinstance(value, frozenset) else frozenset())
    only_one = attached["recommendations"].apply(len).eq(1)
    in_measure = attached["recommendations"].apply(lambda s: len(s & wanted) == 1)
    selected = attached.loc[only_one & in_measure].copy()
    selected["improvement_id"] = selected["recommendations"].apply(lambda s: next(iter(s)))
    selected["measure"] = measure
    return selected.drop(columns=["recommendations"]).reset_index(drop=True)


def official_changes(certificates: pd.DataFrame) -> pd.DataFrame:
    """Register change per target: potential minus current rating."""
    frame = pd.DataFrame({"certificate_number": certificates["certificate_number"]})
    for target, (current, potential) in OFFICIAL_COLUMNS.items():
        now = pd.to_numeric(certificates[current], errors="coerce")
        later = pd.to_numeric(certificates[potential], errors="coerce")
        frame[f"official_{target}"] = later - now
        frame[f"current_{target}"] = now
    return frame


# --- pairing ---------------------------------------------------------------------------

def load_projections(path: Path) -> pd.DataFrame:
    """Single-measure rows of the frozen paired projections, with counts reproduced."""
    projections = pd.read_pickle(path)
    if {"SAP", "EI", "y_true", "target_value"} & set(projections.columns):
        raise ValueError("Scenario projections must not carry outcome columns")
    single = projections.loc[projections["state"].isin(STATES.values()), list(PROJECTION_COLUMNS)].copy()
    reference = single.loc[single["strategy"].eq("global_best") & single["target"].eq("SAP")]
    for state, published in PUBLISHED_CANDIDATES.items():
        block = reference.loc[reference["state"].eq(state)]
        if len(block) != published or int(block["common_all_states_supported"].sum()) != PUBLISHED_COMMON[state]:
            raise ValueError(f"State {state}: frozen counts {len(block)} / "
                             f"{int(block['common_all_states_supported'].sum())} differ from published")
    single["raw_change"] = single["raw_edited"] - single["raw_baseline"]
    single["candidate"] = True
    return single


def paired_frame(projections: pd.DataFrame, singles: pd.DataFrame, official: pd.DataFrame) -> pd.DataFrame:
    """One row per certificate, target and strategy with register and projected changes."""
    blocks = []
    for measure in MEASURES:
        certificates = singles.loc[singles["measure"].eq(measure)]
        if certificates.empty:
            continue
        state_rows = projections.loc[projections["state"].eq(STATES[measure])]
        for target in TARGETS:
            for strategy in STRATEGIES:
                part = state_rows.loc[state_rows["target"].eq(target) & state_rows["strategy"].eq(strategy)]
                if part["split_row_id"].duplicated().any():
                    raise ValueError("Duplicate projection for a dwelling, target and strategy")
                joined = certificates.merge(part, left_on="scenario_row_id", right_on="split_row_id", how="inner")
                joined = joined.merge(official[["certificate_number", f"official_{target}", f"current_{target}"]],
                                      on="certificate_number", how="left")
                joined = joined.rename(columns={f"official_{target}": "official", f"current_{target}": "current"})
                if joined["official"].isna().any():
                    raise ValueError("Register change missing for a matched certificate")
                joined["difference"] = joined["score_change"] - joined["official"]
                joined["raw_difference"] = joined["raw_change"] - joined["official"]
                blocks.append(joined.drop(columns=["split_row_id"]))
    paired = pd.concat(blocks, ignore_index=True)
    return paired


# --- statistics -------------------------------------------------------------------------

def group_bootstrap_mean(values: np.ndarray, groups: np.ndarray, *, replicates: int = REPLICATES,
                         seed: int = SEED) -> tuple[float, float]:
    """95% percentile interval of a dwelling-weighted mean under building-group resampling."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return float("nan"), float("nan")
    codes, inverse = np.unique(np.asarray(groups), return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(codes))
    counts = np.bincount(inverse, minlength=len(codes)).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(codes), size=(replicates, len(codes)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lower, upper = np.percentile(means, [2.5, 97.5])
    return float(lower), float(upper)


def _agreement(block: pd.DataFrame) -> dict:
    difference = block["difference"].to_numpy(dtype=float)
    lower, upper = group_bootstrap_mean(difference, block["building_group_key"].to_numpy())
    inside = {}
    for level in (90, 95):
        inside[level] = float(((block["official"] >= block[f"change_lower_{level}"])
                               & (block["official"] <= block[f"change_upper_{level}"])).mean())
    if block["official"].nunique() > 1 and block["score_change"].nunique() > 1:
        spearman = float(block[["score_change", "official"]].corr(method="spearman").iloc[0, 1])
    else:
        spearman = float("nan")
    return {
        "n": int(len(block)),
        "n_building_groups": int(block["building_group_key"].nunique()),
        "official_mean": float(block["official"].mean()),
        "projected_mean": float(block["score_change"].mean()),
        "raw_mean": float(block["raw_change"].mean()),
        "difference_mean": float(difference.mean()),
        "difference_lower_95": lower,
        "difference_upper_95": upper,
        "difference_mae": float(np.abs(difference).mean()),
        "within_serious_share": float((np.abs(difference) <= SERIOUS_ERROR).mean()),
        "spearman": spearman,
        "range_cover_90": inside[90],
        "range_cover_95": inside[95],
    }


def summarise(paired: pd.DataFrame) -> pd.DataFrame:
    """Agreement by measure, identifier, target, strategy, population and split scope."""
    records = []
    for measure in MEASURES:
        by_measure = paired.loc[paired["measure"].eq(measure)]
        if by_measure.empty:
            continue
        identifier_groups = [("pooled", by_measure)] + [
            (str(identifier), by_measure.loc[by_measure["improvement_id"].eq(identifier)])
            for identifier in MEASURE_IDS[measure]]
        for identifier, by_id in identifier_groups:
            for target in TARGETS:
                for strategy in STRATEGIES:
                    cell = by_id.loc[by_id["target"].eq(target) & by_id["strategy"].eq(strategy)]
                    for population in POPULATIONS:
                        in_population = cell.loc[cell[population].astype(bool)]
                        for scope in ("all", *SPLITS):
                            block = in_population if scope == "all" else in_population.loc[in_population["split"].eq(scope)]
                            if len(block) < 20:
                                continue
                            records.append({"measure": measure, "improvement_id": identifier, "target": target,
                                            "strategy": strategy, "population": population, "split_scope": scope,
                                            **_agreement(block)})
    return pd.DataFrame(records)


def screening_table(rows: pd.DataFrame, sets: pd.Series, projections: pd.DataFrame) -> pd.DataFrame:
    """Coarse candidate flag against 'the register recommends a measure of the family'."""
    attached = rows.join(sets.rename("recommendations"), on="certificate_number")
    attached["recommendations"] = attached["recommendations"].apply(
        lambda value: value if isinstance(value, frozenset) else frozenset())
    records = []
    for measure in MEASURES:
        wanted = set(MEASURE_IDS[measure])
        recommended = attached["recommendations"].apply(lambda s: len(s & wanted) > 0)
        candidates = set(projections.loc[projections["state"].eq(STATES[measure])
                                         & projections["strategy"].eq("global_best")
                                         & projections["target"].eq("SAP"), "split_row_id"])
        candidate = attached["scenario_row_id"].isin(candidates)
        both = int((candidate & recommended).sum())
        candidate_only = int((candidate & ~recommended).sum())
        recommended_only = int((~candidate & recommended).sum())
        neither = int((~candidate & ~recommended).sum())
        records.append({
            "measure": measure, "candidate_and_recommended": both, "candidate_only": candidate_only,
            "recommended_only": recommended_only, "neither": neither,
            "candidates": both + candidate_only, "recommended": both + recommended_only,
            "share_of_recommended_that_are_candidates": both / (both + recommended_only),
            "share_of_candidates_recommended": both / (both + candidate_only),
        })
    frame = pd.DataFrame(records)
    if (frame["candidates"].to_numpy() != np.array([PUBLISHED_CANDIDATES[STATES[m]] for m in MEASURES])).any():
        raise ValueError("Candidate totals in the screening table differ from the published inventory")
    return frame


# --- publication fragments -----------------------------------------------------------------

def _bracket(value: float, lower: float, upper: float, digits: int = 2) -> str:
    return (f"\\shortstack{{{_num(value, digits)}\\\\[-1pt]{{\\scriptsize [{_num(lower, digits)}, "
            f"{_num(upper, digits)}]}}}}")


def _pick(summary: pd.DataFrame, **keys) -> pd.Series:
    block = summary
    for key, value in keys.items():
        block = block.loc[block[key].eq(value)]
    if len(block) != 1:
        raise ValueError(f"Expected one summary row for {keys}; found {len(block)}")
    return block.iloc[0]


def measures_fragment(summary: pd.DataFrame) -> str:
    """Main-text table: pooled identifiers, common support, all splits."""
    header = ["Target", "Measure", "Strategy", "$n$", "Register", "Projected",
              "Difference", "MAD", "Within 5", "Range cover"]
    rows, groups = [], []
    for target in TARGETS:
        groups.append(len(rows))
        for measure in MEASURES:
            for strategy in STRATEGIES:
                row = _pick(summary, measure=measure, improvement_id="pooled", target=target, strategy=strategy,
                            population="common_all_states_supported", split_scope="all")
                rows.append([target if (measure == "wall" and strategy == "global_best") else "",
                             MEASURE_LABELS[measure] if strategy == "global_best" else "",
                             STRATEGY_LABELS[strategy], _int(row.n), _num(row.official_mean, 2),
                             _num(row.projected_mean, 2),
                             _bracket(row.difference_mean, row.difference_lower_95, row.difference_upper_95),
                             _num(row.difference_mae, 2), _pct(row.within_serious_share) + "\\%",
                             _pct(row.range_cover_95) + "\\%"])
    return _tabular(header, rows, "@{}lllrrrrrrr@{}", groups=groups)


ID_SHORT = {
    5: "Loft to 270 mm (5)",
    6: "Cavity wall (6)",
    7: "Solid wall, 50 mm (7)",
    8: "Single to double (8)",
    45: "Flat or sloping roof (45)",
    46: "Room in roof (46)",
}


def identifiers_fragment(summary: pd.DataFrame) -> str:
    header = ["Appendix T measure", "Strategy", "$n$", "SAP register", "Projected", "Difference",
              "EI register", "Projected", "Difference"]
    rows, groups = [], []
    for measure in MEASURES:
        groups.append(len(rows))
        for identifier in MEASURE_IDS[measure]:
            for strategy in STRATEGIES:
                cells = {}
                for target in TARGETS:
                    block = summary.loc[summary["measure"].eq(measure) & summary["improvement_id"].eq(str(identifier))
                                        & summary["target"].eq(target) & summary["strategy"].eq(strategy)
                                        & summary["population"].eq("common_all_states_supported")
                                        & summary["split_scope"].eq("all")]
                    cells[target] = block.iloc[0] if len(block) == 1 else None
                if cells["SAP"] is None or cells["EI"] is None:
                    continue
                sap, ei = cells["SAP"], cells["EI"]
                rows.append([ID_SHORT[identifier] if strategy == "global_best" else "",
                             STRATEGY_LABELS[strategy], _int(sap.n), _num(sap.official_mean, 2),
                             _num(sap.projected_mean, 2),
                             _bracket(sap.difference_mean, sap.difference_lower_95, sap.difference_upper_95),
                             _num(ei.official_mean, 2), _num(ei.projected_mean, 2),
                             _bracket(ei.difference_mean, ei.difference_lower_95, ei.difference_upper_95)])
    return _tabular(header, rows, "@{}llrrrrrrr@{}", groups=groups)


def splits_fragment(summary: pd.DataFrame) -> str:
    header = ["Measure", "Partition", "Strategy", "$n$", "$\\Delta$SAP difference", "MAD",
              "$\\Delta$EI difference", "MAD"]
    rows, groups = [], []
    for measure in MEASURES:
        groups.append(len(rows))
        for scope in SPLITS:
            for strategy in STRATEGIES:
                cells = {}
                for target in TARGETS:
                    block = summary.loc[summary["measure"].eq(measure) & summary["improvement_id"].eq("pooled")
                                        & summary["target"].eq(target) & summary["strategy"].eq(strategy)
                                        & summary["population"].eq("common_all_states_supported")
                                        & summary["split_scope"].eq(scope)]
                    cells[target] = block.iloc[0] if len(block) == 1 else None
                if cells["SAP"] is None or cells["EI"] is None:
                    continue
                sap, ei = cells["SAP"], cells["EI"]
                label = {"train": "Training", "val": "Validation", "test": "Test"}[scope]
                rows.append([MEASURE_LABELS[measure] if (scope == "train" and strategy == "global_best") else "",
                             label if strategy == "global_best" else "", STRATEGY_LABELS[strategy], _int(sap.n),
                             _bracket(sap.difference_mean, sap.difference_lower_95, sap.difference_upper_95),
                             _num(sap.difference_mae, 2),
                             _bracket(ei.difference_mean, ei.difference_lower_95, ei.difference_upper_95),
                             _num(ei.difference_mae, 2)])
    return _tabular(header, rows, "@{}lllrrrrr@{}", groups=groups)


def populations_fragment(summary: pd.DataFrame) -> str:
    header = ["Measure", "Population", "Strategy", "$n$", "$\\Delta$SAP difference", "Within 5",
              "$\\Delta$EI difference", "Within 5"]
    rows, groups = [], []
    for measure in MEASURES:
        groups.append(len(rows))
        for population in POPULATIONS:
            for strategy in STRATEGIES:
                sap = _pick(summary, measure=measure, improvement_id="pooled", target="SAP", strategy=strategy,
                            population=population, split_scope="all")
                ei = _pick(summary, measure=measure, improvement_id="pooled", target="EI", strategy=strategy,
                           population=population, split_scope="all")
                rows.append([MEASURE_LABELS[measure] if (population == POPULATIONS[0] and strategy == "global_best") else "",
                             POPULATION_LABELS[population] if strategy == "global_best" else "",
                             STRATEGY_LABELS[strategy], _int(sap.n),
                             _bracket(sap.difference_mean, sap.difference_lower_95, sap.difference_upper_95),
                             _pct(sap.within_serious_share) + "\\%",
                             _bracket(ei.difference_mean, ei.difference_lower_95, ei.difference_upper_95),
                             _pct(ei.within_serious_share) + "\\%"])
    return _tabular(header, rows, "@{}lllrrrrr@{}", groups=groups)


def agreement_fragment(summary: pd.DataFrame) -> str:
    header = ["Target", "Measure", "Strategy", "$n$", "Spearman", "MAD raw", "Cover 90\\%", "Cover 95\\%"]
    rows, groups = [], []
    for target in TARGETS:
        groups.append(len(rows))
        for measure in MEASURES:
            for strategy in STRATEGIES:
                row = _pick(summary, measure=measure, improvement_id="pooled", target=target, strategy=strategy,
                            population="common_all_states_supported", split_scope="all")
                rows.append([target if (measure == "wall" and strategy == "global_best") else "",
                             MEASURE_LABELS[measure] if strategy == "global_best" else "",
                             STRATEGY_LABELS[strategy], _int(row.n), _num(row.spearman, 2),
                             _num(abs(row.raw_mean - row.official_mean), 2),
                             _pct(row.range_cover_90) + "\\%", _pct(row.range_cover_95) + "\\%"])
    return _tabular(header, rows, "@{}lllrrrrr@{}", groups=groups)


def screening_fragment(screening: pd.DataFrame) -> str:
    header = ["Measure", "Both", "Candidate only", "Recommended only", "Neither",
              "Of recommended", "Of candidates"]
    rows = []
    for row in screening.itertuples():
        rows.append([MEASURE_LABELS[row.measure], _int(row.candidate_and_recommended), _int(row.candidate_only),
                     _int(row.recommended_only), _int(row.neither),
                     _pct(row.share_of_recommended_that_are_candidates) + "\\%",
                     _pct(row.share_of_candidates_recommended) + "\\%"])
    return _tabular(header, rows, "@{}lrrrrrr@{}")


# --- figure -------------------------------------------------------------------------------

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


COLORS = {"global_best": "#41678B", "auditable_selector": "#BA8045"}
MARKERS = {"global_best": "o", "auditable_selector": "D"}
FIGURE_STEM = "paper1_results_engine_validation"


def binned_points(paired: pd.DataFrame, *, minimum: int = 20) -> pd.DataFrame:
    """Mean and quartiles of the projected change within integer register-change bins."""
    common = paired.loc[paired["common_all_states_supported"].astype(bool)].copy()
    common["register_bin"] = np.rint(common["official"]).astype(int)
    grouped = common.groupby(["measure", "target", "strategy", "register_bin"])["score_change"]
    frame = grouped.agg(n="size", mean="mean", q1=lambda s: s.quantile(.25),
                        q3=lambda s: s.quantile(.75)).reset_index()
    return frame.loc[frame["n"] >= minimum].reset_index(drop=True)


def figure(paired: pd.DataFrame, destination: Path) -> dict:
    """Projected against register change, per measure and target, both strategies."""
    plt = _style()
    from matplotlib.lines import Line2D
    points = binned_points(paired)
    fig, axes = plt.subplots(2, 3, figsize=(183/25.4, 116/25.4))
    fig.subplots_adjust(left=.075, right=.985, bottom=.095, top=.865, wspace=.28, hspace=.45)
    letters = iter("abcdef")
    for row_index, target in enumerate(TARGETS):
        for column, measure in enumerate(MEASURES):
            ax = axes[row_index, column]
            block = points.loc[points["measure"].eq(measure) & points["target"].eq(target)]
            n_common = int(paired.loc[paired["measure"].eq(measure) & paired["target"].eq(target)
                                      & paired["strategy"].eq("global_best")
                                      & paired["common_all_states_supported"].astype(bool)].shape[0])
            limit = max(block["register_bin"].max(), block["q3"].max()) + 1 if len(block) else 10
            ax.plot([0, limit], [0, limit], color="#9AA5B1", lw=.8, ls="--", zorder=1)
            for shift, strategy in zip((-.12, .12), STRATEGIES):
                part = block.loc[block["strategy"].eq(strategy)]
                ax.vlines(part["register_bin"] + shift, part["q1"], part["q3"],
                          color=COLORS[strategy], lw=1.0, zorder=2)
                ax.scatter(part["register_bin"] + shift, part["mean"], color=COLORS[strategy],
                           marker=MARKERS[strategy], s=16, edgecolor="white", linewidth=.4, zorder=3)
            ax.set_xlim(-.5, limit)
            ax.set_ylim(-.5, limit)
            ax.grid(color="#E1E5E8", linewidth=.5)
            ax.set_axisbelow(True)
            ax.set_title(f"{MEASURE_LABELS[measure]}, {target} (n = {n_common:,})", loc="left", pad=10)
            ax.text(-.20, 1.07, next(letters), transform=ax.transAxes, weight="bold", fontsize=10)
            if row_index == 1:
                ax.set_xlabel(f"Register {target} change (points)")
            if column == 0:
                ax.set_ylabel(f"Projected {target} change (points)")
    handles = [Line2D([], [], color=COLORS[s], marker=MARKERS[s], markersize=5, linestyle="none",
                      label=STRATEGY_LABELS[s]) for s in STRATEGIES]
    handles.append(Line2D([], [], color="#9AA5B1", lw=.8, ls="--", label="Identity"))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(.5, .995),
               columnspacing=1.6, handletextpad=.5)
    destination.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(destination / f"{FIGURE_STEM}.{suffix}", dpi=600, facecolor="white")
    plt.close(fig)
    source = destination / f"{FIGURE_STEM}_source.csv"
    points.to_csv(source, index=False, encoding="utf-8")
    manifest = {"backend": "Python/matplotlib", "dimensions_mm": [183, 116],
                "centre": "mean projected change within integer register-change bins (n >= 20)",
                "spread": "interquartile range of the projected change within the bin",
                "population": "common all-state support; single-recommendation certificates",
                "reference": "register potential minus current rating, RdSAP Appendix T single measure",
                "source_sha256": sha256_file(source), "generator_sha256": sha256_file(Path(__file__)),
                "outputs": {p.name: sha256_file(p) for p in destination.glob(FIGURE_STEM + ".*")},
                "visual_review": "pending"}
    (destination / f"{FIGURE_STEM}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


# --- run ---------------------------------------------------------------------------------

def run(root: Path, destination: Path) -> dict:
    root, destination = Path(root), Path(destination)
    data = root / "data/E09000033_Westminster"
    prepared = root / "outputs/prepared_data/building_grouped_v1"
    scenario = root / "outputs/scenarios/paper1_monotone_rank_v1"
    inputs = {
        "certificates": data / "certificates.csv",
        "recommendations": data / "recommendations.csv",
        "manifest": prepared / "split_manifest.csv",
        "membership": scenario / "population_membership.csv",
        "projections": scenario / "paired_properties.pkl",
        **{f"{split}_workbook": prepared / f"{split}_set.xlsx" for split in SPLITS},
    }

    rows = manifest_rows(pd.read_csv(inputs["manifest"],
                                     usecols=["certificate_number", "split", "building_group_key"]))
    membership = pd.read_csv(inputs["membership"], usecols=["scenario_row_id", "TOTAL_FLOOR_AREA"])
    areas = {split: pd.read_excel(inputs[f"{split}_workbook"], usecols=["TOTAL_FLOOR_AREA"])
             ["TOTAL_FLOOR_AREA"].to_numpy(dtype=float) for split in SPLITS}
    aligned = check_row_identity(rows, membership, areas)

    certificates = pd.read_csv(inputs["certificates"], low_memory=False,
                               usecols=["certificate_number", *sum(OFFICIAL_COLUMNS.values(), ())])
    official = official_changes(certificates)
    sets = recommendation_sets(pd.read_csv(inputs["recommendations"], low_memory=False,
                                           usecols=["certificate_number", "improvement_id"]))
    projections = load_projections(inputs["projections"])
    singles = pd.concat([single_measure_certificates(rows, sets, measure) for measure in MEASURES],
                        ignore_index=True)
    paired = paired_frame(projections, singles, official)
    summary = summarise(paired)
    screening = screening_table(rows, sets, projections)

    destination.mkdir(parents=True, exist_ok=True)
    publication = destination / "publication"
    publication.mkdir(exist_ok=True)
    written = {}
    for name, frame in (("engine_validation_summary.csv", summary), ("engine_validation_screening.csv", screening),
                        ("engine_validation_single_recommendation_counts.csv",
                         singles.groupby(["measure", "improvement_id", "split"]).size().rename("n").reset_index())):
        path = destination / name
        frame.to_csv(path, index=False, encoding="utf-8")
        written[name] = sha256_file(path)
    fragments = {
        "engine_validation_measures.tex": measures_fragment(summary),
        "engine_validation_identifiers.tex": identifiers_fragment(summary),
        "engine_validation_splits.tex": splits_fragment(summary),
        "engine_validation_populations.tex": populations_fragment(summary),
        "engine_validation_agreement.tex": agreement_fragment(summary),
        "engine_validation_screening.tex": screening_fragment(screening),
    }
    for name, text in fragments.items():
        path = publication / name
        path.write_text(text, encoding="utf-8")
        written[f"publication/{name}"] = sha256_file(path)
    figure_manifest = figure(paired, destination / "figures")

    manifest = {
        "spec": "docs/superpowers/specs/2026-09-18-paper1-engine-counterfactual-and-band-amendment.md",
        "inputs": {str(path.relative_to(root)): sha256_file(path) for path in inputs.values()},
        "row_identity_checked": aligned,
        "single_recommendation_certificates": {m: int(singles["measure"].eq(m).sum()) for m in MEASURES},
        "matched_common_support": {
            m: int(paired.loc[paired["measure"].eq(m) & paired["target"].eq("SAP") & paired["strategy"].eq("global_best"),
                              "common_all_states_supported"].sum()) for m in MEASURES},
        "outputs": written,
        "figure": figure_manifest,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
