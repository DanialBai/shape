"""Paper 4 segment pooling study: the confirmation report (registration §7, §8 and §12).

Written after the one-time unsealing (§10 step 8) and the evaluation (step 9). It reads the
frozen confirmation predictions, the unsealed outcomes through the ledgered loader's cache
(which adds no ledger event) and the stored evaluation. It changes none of them and writes
only under ``confirmation_report/``.

Besides tables of the stored evaluation, it computes only quantities that the registration
names and the evaluation did not write:

- the accuracy measures of §7.1 over the dwellings of each pool (the five external cities,
  and the Westminster test partition);
- two registered secondary contrasts of §8, with the registered bootstrap of §9 on the same
  resampled building groups:
  - B − G in segments holding less than 15% of a city's fitting rows;
  - CatBoost's net difference minus XGBoost's;
- the per-cell tables behind H5 (frozen w* beside segment size) and H6 (the frozen rule's
  score beside the confirmation net).

Before writing anything, it reproduces:

- the stored scheme-T pooled terms, with the same resampled groups;
- the H1–H4 verdicts, from the stored terms;
- H5's point correlations, from the frozen w* table;
- H6's point AUC, from its per-cell table.

It raises an error if any of these differs.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from property_energy.data_prep.reporting import sha256_file
from property_energy.modeling import paper4_analysis as analysis
from property_energy.modeling import paper4_confirm as confirm
from property_energy.modeling import paper4_design as design
from property_energy.modeling import paper4_develop as develop
from property_energy.modeling import paper4_runner as runner

REPORT_DIR = "confirmation_report"
SMALL_SHARE = 0.15
FAMILY_CONTRAST: tuple[str, str] = ("catboost", "xgboost")
POOLS: dict[str, tuple[str, ...]] = {"five_city": confirm.FIVE_CITY_POOL, "westminster": (confirm.WESTMINSTER,)}
EVALUATION_FILES: tuple[str, ...] = ("hypotheses.json", "pooled_terms.csv", "cells.csv", "decomposition.csv")
REPRODUCTION_TOLERANCE = 1e-12
FAMILY_NAMES: dict[str, str] = {"ridge": "Ridge", "random_forest": "Random Forest", "lightgbm": "LightGBM",
                                "xgboost": "XGBoost", "catboost": "CatBoost"}
FAMILY_ORDER: tuple[str, ...] = ("ridge", "random_forest", "xgboost", "catboost", "lightgbm")
POOL_TITLES: dict[str, str] = {"five_city": "Five-city confirmation pool (Q_c)",
                               "westminster": "Westminster test partition (previously read; descriptive)"}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _city(slug: str) -> str:
    return slug.split("_", 1)[1] if "_" in slug else slug


def _family(name: str) -> str:
    return FAMILY_NAMES.get(name, name)


# ---------------------------------------------------------------------------
# Registered quantities the evaluation did not write
# ---------------------------------------------------------------------------


def _absolute_errors(table: pd.DataFrame, context: pd.DataFrame, index: pd.Index, target: str,
                     name: str) -> tuple[np.ndarray, np.ndarray]:
    values = table.loc[index, name].to_numpy(dtype=float)
    if np.isnan(values).any():
        raise ValueError(f"{name}: a prediction is missing for a dwelling it must cover")
    y = context.loc[index, target].to_numpy(dtype=float)
    return analysis._group_codes(context, index), np.abs(values - y)


def pooled_accuracy(tables: Mapping[tuple[str, str, str], pd.DataFrame], contexts_: Mapping[str, pd.DataFrame],
                    modelled: Mapping[tuple[str, str], Sequence[str]], pools: Mapping[str, Sequence[str]], *,
                    schemes: Sequence[str] = design.SCHEMES) -> pd.DataFrame:
    """§7.1 measures over each pool's dwellings, weighted by dwellings.

    ``modelled`` covers the dwellings of modelled segments; ``all`` covers every dwelling, with G's prediction where
    an arm has none (the fallback, §5). Every city of the pool must contribute.
    """
    records = []
    families = sorted({family for _, _, family in tables})
    for pool, members in pools.items():
        for target in design.TARGETS:
            for family in families:
                if any((city, target, family) not in tables for city in members):
                    continue
                for scheme in schemes:
                    parts: dict[tuple[str, str], list[tuple[np.ndarray, ...]]] = {}
                    for city in members:
                        table = tables[(city, target, family)]
                        context = contexts_[city]
                        y = context.loc[table.index, target].to_numpy(dtype=float)
                        groups = (city + "|" + context.loc[table.index, "building_group_key"].astype(str)).to_numpy()
                        labels = context.loc[table.index, scheme].to_numpy(dtype=object)
                        inside = np.isin(labels, list(modelled.get((city, scheme), ())))
                        global_values = table["G"].to_numpy(dtype=float)
                        for arm in ("G", *confirm.CONFIRM_ARMS):
                            name = "G" if arm == "G" else develop.column(scheme, arm)
                            if name not in table:
                                continue
                            values = table[name].to_numpy(dtype=float)
                            missing = np.isnan(values)
                            if inside.any() and not missing[inside].any():
                                parts.setdefault(("modelled", arm), []).append(
                                    (y[inside], values[inside], groups[inside], missing[inside]))
                            parts.setdefault(("all", arm), []).append(
                                (y, np.where(missing, global_values, values), groups, missing))
                    for (population, arm), pieces in parts.items():
                        if len(pieces) != len(members):
                            continue
                        y, values, groups, missing = (np.concatenate([piece[number] for piece in pieces]) for number in range(4))
                        records.append({"pool": pool, "target": target, "family": family, "scheme": scheme,
                                        "population": population, "arm": arm,
                                        "building_groups": int(len(np.unique(groups))), **analysis.metrics(y, values),
                                        "fallback_share": float(missing.mean())})
    return pd.DataFrame(records)


def small_segment_loss_share(tables: Mapping[tuple[str, str, str], pd.DataFrame], contexts_: Mapping[str, pd.DataFrame],
                             modelled: Mapping[tuple[str, str], Sequence[str]], counts: Mapping[str, np.ndarray],
                             pools: Mapping[str, Sequence[str]], shares: Mapping[tuple[str, str, str], float], *,
                             threshold: float = SMALL_SHARE, schemes: Sequence[str] = design.SCHEMES) -> pd.DataFrame:
    """B − G over the dwellings of modelled segments holding less than ``threshold`` of their city's fitting rows (§8).

    ``shares[(city, scheme, segment)]`` is the segment's share of the city's final fitting rows (§7.4). A city without
    such a segment contributes no dwellings. The interval uses the given resampled groups.
    """
    records = []
    families = sorted({family for _, _, family in tables})
    for pool, members in pools.items():
        for target in design.TARGETS:
            for family in families:
                for scheme in schemes:
                    name = develop.column(scheme, "B")
                    quantities: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {"G": {}, "B": {}}
                    segments = 0
                    for city in members:
                        table = tables.get((city, target, family))
                        if table is None or name not in table:
                            continue
                        small = [segment for segment in modelled.get((city, scheme), ())
                                 if shares.get((city, scheme, segment), math.inf) < threshold]
                        context = contexts_[city]
                        labels = context.loc[table.index, scheme].to_numpy(dtype=object)
                        chosen = np.isin(labels, small)
                        if not chosen.any():
                            continue
                        index = table.index[chosen]
                        quantities["G"][city] = _absolute_errors(table, context, index, target, "G")
                        quantities["B"][city] = _absolute_errors(table, context, index, target, name)
                        segments += len(set(labels[chosen]))
                    if not quantities["G"]:
                        continue
                    point = {arm: analysis._pooled_mae(per_city) for arm, per_city in quantities.items()}
                    replicates = analysis.bootstrap_mae(contexts_, counts, quantities)
                    low, high = analysis.interval(replicates["B"] - replicates["G"])
                    records.append({"pool": pool, "target": target, "family": family, "scheme": scheme,
                                    "estimate": point["B"] - point["G"], "low": low, "high": high,
                                    "dwellings": int(sum(len(errors) for _, errors in quantities["G"].values())),
                                    "segments": segments, "cities": len(quantities["G"])})
    return pd.DataFrame(records)


def family_net_difference(tables: Mapping[tuple[str, str, str], pd.DataFrame], contexts_: Mapping[str, pd.DataFrame],
                          modelled: Mapping[tuple[str, str], Sequence[str]], counts: Mapping[str, np.ndarray],
                          pools: Mapping[str, Sequence[str]], *, families: tuple[str, str] = FAMILY_CONTRAST,
                          schemes: Sequence[str] = design.SCHEMES) -> pd.DataFrame:
    """One family's pooled net difference P_0 − G minus another's, on the same dwellings and resampled groups (§8)."""
    first, second = families
    records = []
    for pool, members in pools.items():
        for target in design.TARGETS:
            for scheme in schemes:
                nets: dict[str, float] = {}
                replicate_nets: dict[str, np.ndarray] = {}
                dwellings = 0
                for family in families:
                    name = develop.column(scheme, "P_0")
                    quantities: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {"G": {}, "P_0": {}}
                    for city in members:
                        table = tables.get((city, target, family))
                        if table is None or name not in table:
                            continue
                        context = contexts_[city]
                        labels = context.loc[table.index, scheme].to_numpy(dtype=object)
                        chosen = np.isin(labels, list(modelled.get((city, scheme), ())))
                        if not chosen.any():
                            continue
                        index = table.index[chosen]
                        quantities["G"][city] = _absolute_errors(table, context, index, target, "G")
                        quantities["P_0"][city] = _absolute_errors(table, context, index, target, name)
                    if set(quantities["G"]) != set(members):
                        break
                    point = {arm: analysis._pooled_mae(per_city) for arm, per_city in quantities.items()}
                    replicates = analysis.bootstrap_mae(contexts_, counts, quantities)
                    nets[family] = point["P_0"] - point["G"]
                    replicate_nets[family] = replicates["P_0"] - replicates["G"]
                    dwellings = int(sum(len(errors) for _, errors in quantities["G"].values()))
                else:
                    low, high = analysis.interval(replicate_nets[first] - replicate_nets[second])
                    records.append({"pool": pool, "target": target, "scheme": scheme, "first": first, "second": second,
                                    "estimate": nets[first] - nets[second], "low": low, "high": high,
                                    "first_net": nets[first], "second_net": nets[second], "dwellings": dwellings})
    return pd.DataFrame(records)


def h5_cells(w_star: pd.DataFrame, features: pd.DataFrame, *, target: str) -> pd.DataFrame:
    """The frozen w* of each T and A development cell of the primary families, beside the segment's log n_s (H5)."""
    cells = w_star.loc[w_star["target"].eq(target) & w_star["family"].isin(design.PRIMARY_FAMILIES)
                       & w_star["scheme"].isin(develop.CURVE_SCHEMES)]
    sizes = features.drop_duplicates(["city", "scheme", "segment"]).loc[:, ["city", "scheme", "segment", "n_s", "log_n_s"]]
    return cells.merge(sizes, on=["city", "scheme", "segment"], how="left", validate="many_to_one").reset_index(drop=True)


def h5_point_correlations(cells: pd.DataFrame) -> dict[str, float]:
    return {family: float(spearmanr(block["w_star"], block["log_n_s"]).correlation)
            for family, block in cells.groupby("family", sort=True)}


def h6_cells(tables: Mapping[tuple[str, str, str], pd.DataFrame], contexts_: Mapping[str, pd.DataFrame],
             modelled: Mapping[tuple[str, str], Sequence[str]], rule: Mapping[str, Any], features: pd.DataFrame, *,
             target: str, cities: Sequence[str] = confirm.FIVE_CITY_POOL) -> pd.DataFrame:
    """The cells of H6: the frozen rule's score beside the confirmation net P_0 − G of each cell (the point AUC's data)."""
    records = []
    for city in cities:
        context = contexts_[city]
        for family in design.PRIMARY_FAMILIES:
            table = tables.get((city, target, family))
            if table is None:
                continue
            for scheme in develop.RULE_SCHEMES:
                name = develop.column(scheme, "P_0")
                for segment in modelled.get((city, scheme), ()):
                    chosen = context.loc[table.index, scheme].eq(segment).to_numpy()
                    if not chosen.any() or name not in table:
                        continue
                    index = table.index[chosen]
                    if np.isnan(table.loc[index, name].to_numpy(dtype=float)).any():
                        continue
                    point = {arm: analysis._pooled_mae({city: _absolute_errors(table, context, index, target, column)})
                             for arm, column in (("P_0", name), ("G", "G"))}
                    records.append({"city": city, "family": family, "scheme": scheme, "segment": segment,
                                    "dwellings": int(len(index)), "net": point["P_0"] - point["G"]})
    data = pd.DataFrame(records)
    if data.empty:
        return data
    data = data.merge(features.loc[features["target"].eq(target)].drop(columns="target"),
                      on=["city", "family", "scheme", "segment"], how="left", validate="one_to_one")
    data["score"] = develop.rule_scores(rule, data)
    data["helps"] = (data["net"] < 0).astype(int)
    data.insert(0, "target", target)
    return data


def segment_cells(decomposition: pd.DataFrame, cells: pd.DataFrame, features: pd.DataFrame,
                  w_star: pd.DataFrame) -> pd.DataFrame:
    """Every modelled segment cell of the evaluation, with its dwellings, fitting share and frozen w* (§12)."""
    keys = ["city", "target", "family", "scheme", "segment"]
    segments = decomposition.loc[~decomposition["segment"].isin(["__all__", "__modelled__"])]
    sizes = cells.loc[cells["arm"].eq("G"), [*keys, "dwellings", "building_groups"]]
    shares = features.drop_duplicates(["city", "scheme", "segment"]).loc[:, ["city", "scheme", "segment", "n_s", "share"]]
    out = segments.merge(sizes, on=keys, how="left", validate="one_to_one")
    out = out.merge(shares, on=["city", "scheme", "segment"], how="left", validate="many_to_one")
    out = out.merge(w_star, on=keys, how="left", validate="one_to_one")
    return out.sort_values(keys).reset_index(drop=True)


def confirmation_sets(contexts_: Mapping[str, pd.DataFrame], modelled: Mapping[tuple[str, str], Sequence[str]]) -> pd.DataFrame:
    """Dwellings, building groups and the fallback share of every scheme per confirmation set."""
    records = []
    for city, context in contexts_.items():
        record: dict[str, Any] = {"city": city, "role": "secondary (previously read)" if city == confirm.WESTMINSTER else "Q_c",
                                  "dwellings": int(len(context)), "building_groups": int(context["building_group_key"].nunique())}
        for scheme in design.SCHEMES:
            inside = context[scheme].isin(list(modelled.get((city, scheme), ())))
            record[f"fallback_{scheme}"] = float(1.0 - inside.mean())
        records.append(record)
    return pd.DataFrame(records)


def development_comparison(pooled_development: pd.DataFrame, terms: pd.DataFrame) -> pd.DataFrame:
    """Development six-city pooled P_0 − G (out of fold) beside the confirmation estimates with intervals."""
    wide = pooled_development.pivot_table(index=["target", "family", "scheme"], columns="arm", values="MAE")
    development = (wide["P_0"] - wide["G"]).rename("development_six_city").reset_index()
    net = terms.loc[terms["term"].eq("P_0 - G")]
    out = development
    for pool in POOLS:
        block = net.loc[net["pool"].eq(pool), ["target", "family", "scheme", "estimate", "low", "high"]]
        out = out.merge(block.rename(columns={"estimate": f"{pool}", "low": f"{pool}_low", "high": f"{pool}_high"}),
                        on=["target", "family", "scheme"], how="left")
    return out


# ---------------------------------------------------------------------------
# Reproduction of the stored evaluation
# ---------------------------------------------------------------------------


def _max_difference(merged: pd.DataFrame, columns: Iterable[str]) -> float:
    largest = 0.0
    for column in columns:
        left = merged[column].to_numpy(dtype=float)
        right = merged[f"{column}_stored"].to_numpy(dtype=float)
        if not np.array_equal(np.isnan(left), np.isnan(right)):
            return math.inf
        both = ~np.isnan(left)
        if both.any():
            largest = max(largest, float(np.max(np.abs(left[both] - right[both]))))
    return largest


def _same(recomputed: Any, stored: Any, tolerance: float = REPRODUCTION_TOLERANCE) -> bool:
    if isinstance(recomputed, Mapping):
        return isinstance(stored, Mapping) and set(recomputed) == set(stored) and all(
            _same(recomputed[key], stored[key], tolerance) for key in recomputed)
    if isinstance(recomputed, (bool, np.bool_)) or isinstance(stored, bool):
        return bool(recomputed) == bool(stored)
    if isinstance(recomputed, (int, float, np.floating, np.integer)):
        return abs(float(recomputed) - float(stored)) <= tolerance
    return recomputed == stored


def reproduce_terms(recomputed: pd.DataFrame, stored: pd.DataFrame) -> dict[str, Any]:
    """The recomputed pooled terms must match the stored rows exactly (within float tolerance)."""
    keys = ["pool", "target", "family", "scheme", "term"]
    part = stored.loc[stored["scheme"].isin(recomputed["scheme"].unique())]
    merged = recomputed.merge(part, on=keys, how="outer", suffixes=("", "_stored"), indicator=True)
    if not merged["_merge"].eq("both").all():
        raise ValueError("the recomputed pooled terms differ from the stored ones in their rows")
    difference = _max_difference(merged, ("estimate", "low", "high"))
    if difference > REPRODUCTION_TOLERANCE:
        raise ValueError(f"the recomputed pooled terms differ from the stored ones by {difference:.3e}")
    return {"rows": int(len(merged)), "max_abs_difference": difference}


def reproduce_hypotheses(terms: pd.DataFrame, hypotheses: Mapping[str, Any], h5_frames: Mapping[str, pd.DataFrame],
                         h6_frames: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """H1–H4 from the stored terms, H5's point correlations from the frozen w* and H6's point AUC from its cells."""
    result: dict[str, Any] = {}
    for block, target in (("primary", "SAP"), ("secondary_EI", "EI")):
        recomputed = confirm.hypotheses_h1_h4(terms, pool="five_city", target=target)
        stored = {name: hypotheses[block][name] for name in ("H1", "H2", "H3", "H4")}
        if not _same(json.loads(json.dumps(recomputed, default=float)), stored):
            raise ValueError(f"H1–H4 ({target}) differ from the stored verdicts")
        correlations = h5_point_correlations(h5_frames[target])
        cells = h5_frames[target].groupby("family").size()
        h5_difference = 0.0
        for family, value in hypotheses[block]["H5"]["families"].items():
            if int(cells.get(family, 0)) != int(value["cells"]):
                raise ValueError(f"H5 ({target}, {family}): the frozen w* table has another number of cells")
            h5_difference = max(h5_difference, abs(correlations[family] - float(value["spearman"])))
        if h5_difference > REPRODUCTION_TOLERANCE:
            raise ValueError(f"H5 ({target}): point correlations differ by {h5_difference:.3e}")
        frame = h6_frames[target]
        auc = float(roc_auc_score(frame["helps"], frame["score"]))
        stored_h6 = hypotheses[block]["H6"]
        if int(stored_h6["cells"]) != len(frame) or abs(auc - float(stored_h6["auc"])) > REPRODUCTION_TOLERANCE \
                or abs(float(frame["helps"].mean()) - float(stored_h6["helps_share"])) > REPRODUCTION_TOLERANCE:
            raise ValueError(f"H6 ({target}): the per-cell table does not reproduce the stored AUC")
        result[target] = {"h1_h4": "reproduced", "h5_max_abs_difference": h5_difference,
                          "h6_auc_abs_difference": abs(auc - float(stored_h6["auc"])), "h6_cells": int(len(frame))}
    return result


def reproduce_family_nets(pair: pd.DataFrame, terms: pd.DataFrame) -> float:
    """Each family's net inside the CatBoost − XGBoost contrast must equal its stored pooled P_0 − G."""
    net = terms.loc[terms["term"].eq("P_0 - G")].set_index(["pool", "target", "family", "scheme"])["estimate"]
    largest = 0.0
    for row in pair.itertuples():
        for family, value in ((row.first, row.first_net), (row.second, row.second_net)):
            largest = max(largest, abs(float(value) - float(net.loc[(row.pool, row.target, family, row.scheme)])))
    if largest > REPRODUCTION_TOLERANCE:
        raise ValueError(f"the family nets differ from the stored pooled terms by {largest:.3e}")
    return largest


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


def _signed(value: Any, digits: int = 3) -> str:
    number = float(value)
    if math.isnan(number):
        return "–"
    return f"{number:+.{digits}f}"


def _with_interval(estimate: Any, low: Any, high: Any, digits: int = 3) -> str:
    if any(math.isnan(float(value)) for value in (estimate, low, high)):
        return _signed(estimate, digits)
    return f"{_signed(estimate, digits)} ({_signed(low, digits)}, {_signed(high, digits)})"


def _percent(value: Any, digits: int = 1) -> str:
    number = float(value)
    return "–" if math.isnan(number) else f"{100 * number:.{digits}f}%"


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines + [""]


def _ordered(families: Iterable[str]) -> list[str]:
    present = set(families)
    return [family for family in FAMILY_ORDER if family in present] + sorted(present - set(FAMILY_ORDER))


def _term_lookup(terms: pd.DataFrame) -> dict[tuple[str, str, str, str, str], tuple[float, float, float]]:
    return {(row.pool, row.target, row.family, row.scheme, row.term): (row.estimate, row.low, row.high)
            for row in terms.itertuples()}


def verdict_rows(block: Mapping[str, Any], delta: float) -> list[list[str]]:
    """Per-family rows of H1–H6 with the registered criterion of each (§8)."""
    def by_family(values: Mapping[str, Any]) -> list[tuple[str, Any]]:
        return [(family, values[family]) for family in _ordered(values)]

    rows = [["H1", "Ridge", "P_0 − G", _signed(block["H1"]["ridge"]["estimate"]),
             f"upper {_signed(block['H1']['ridge']['high'])}", "estimate < −δ and upper < 0",
             "met" if block["H1"]["met"] else "not met"]]
    for family, value in by_family(block["H2"]["families"]):
        rows.append(["H2", _family(family), "P_0 − G", _signed(value["estimate"]), f"lower {_signed(value['low'])}",
                     "lower > −δ", "met" if value["low"] > -delta else "not met"])
    for family, value in by_family(block["H3"]["specialisation"]):
        rows.append(["H3", _family(family), "specialisation", _signed(value["estimate"]), f"upper {_signed(value['high'])}",
                     "upper < 0", "met" if value["high"] < 0 else "not met"])
    for family, value in by_family(block["H3"]["quantity"]):
        rows.append(["H3", _family(family), "quantity", _signed(value["estimate"]), f"lower {_signed(value['low'])}",
                     "lower > 0", "met" if value["low"] > 0 else "not met"])
    for family, value in by_family(block["H4"]["families"]):
        rows.append(["H4", _family(family), "MAE(P_w*) − min(MAE(P_0), MAE(G))", _signed(value["estimate"]),
                     f"upper {_signed(value['high'])}", "upper < δ", "met" if value["high"] < delta else "not met"])
    for family, value in by_family(block["H5"]["families"]):
        rows.append(["H5", _family(family), f"Spearman(w*, log n_s), {value['cells']} cells", _signed(value["spearman"]),
                     f"97.5th percentile {_signed(value['upper_97_5'])}", "97.5th percentile < 0",
                     "met" if value["met"] else "not met"])
    h6 = block["H6"]
    rows.append(["H6", "four primary families", f"AUC, {h6['cells']} cells", f"{h6['auc']:.3f}",
                 f"2.5th percentile {h6['low_2_5']:.3f}", "2.5th percentile > 0.5", "met" if h6["met"] else "not met"])
    return rows


def _verdict_line(block: Mapping[str, Any]) -> str:
    parts = []
    for name in ("H1", "H2", "H3", "H4", "H5", "H6"):
        parts.append(f"{name} {'met' if block[name]['met'] else 'not met'}")
    return "; ".join(parts) + "."


def _pooled_mae_g(accuracy: pd.DataFrame) -> dict[tuple[str, str, str, str], float]:
    block = accuracy.loc[accuracy["population"].eq("modelled") & accuracy["arm"].eq("G")]
    return {(row.pool, row.target, row.family, row.scheme): row.MAE for row in block.itertuples()}


def _scheme_tables(pool: str, scheme: str, lookup: Mapping[tuple[str, str, str, str, str], tuple[float, float, float]],
                   mae_g: Mapping[tuple[str, str, str, str], float], families: Sequence[str]) -> list[str]:
    lines: list[str] = []
    decomposition_rows, contrast_rows = [], []
    for target in design.TARGETS:
        for family in families:
            if (pool, target, family, scheme, "P_0 - G") not in lookup:
                continue

            def cell(term: str) -> str:
                value = lookup.get((pool, target, family, scheme, term))
                return "–" if value is None else _with_interval(*value)

            decomposition_rows.append([target, _family(family), f"{mae_g.get((pool, target, family, scheme), math.nan):.3f}",
                                       cell("P_0 - G"), cell("tuning"), cell("quantity"), cell("specialisation")])
            contrast_rows.append([target, _family(family), cell("P_w* - G"), cell("w_star_gap"), cell("B - G"), cell("encoding")])
    if decomposition_rows:
        lines += [f"Scheme {scheme}: net difference and its decomposition (MAE differences in score points, 95% intervals).", ""]
        lines += _table(["Target", "Family", "MAE G", "P_0 − G", "tuning", "quantity", "specialisation"], decomposition_rows)
        header = ["Target", "Family", "P_w* − G", "w* gap", "B − G", "P_0 − E"]
        kept = [0, 1] + [number for number in range(2, len(header)) if any(row[number] != "–" for row in contrast_rows)]
        if len(kept) > 2:
            lines += [f"Scheme {scheme}: " + ", ".join(header[number] for number in kept[2:]) + ".", ""]
            lines += _table([header[number] for number in kept], [[row[number] for number in kept] for row in contrast_rows])
    return lines


def _count(number: int, singular: str, plural: str | None = None) -> str:
    return f"{number} {singular}" if number == 1 else f"{number} {plural or singular + 's'}"


def render_report(*, created: str, provenance: Mapping[str, Any], checks: Mapping[str, Any], hypotheses: Mapping[str, Any],
                  terms: pd.DataFrame, accuracy: pd.DataFrame, small: pd.DataFrame, pair: pd.DataFrame,
                  h5_frames: Mapping[str, pd.DataFrame], h6_frames: Mapping[str, pd.DataFrame], segments: pd.DataFrame,
                  sets: pd.DataFrame, development: pd.DataFrame, cells: pd.DataFrame) -> str:
    """The confirmation report in Markdown (registration §12)."""
    delta = float(hypotheses["delta"])
    lookup = _term_lookup(terms)
    mae_g = _pooled_mae_g(accuracy) if not accuracy.empty else {}
    families = _ordered(terms["family"].unique()) if not terms.empty else list(FAMILY_ORDER)
    lines = [
        "# Paper 4 confirmation report",
        "",
        f"Created {created}. Registration §10 step 9 and §12; gate decision §16.",
        "",
        "- **Confirmation sets.** Q_c holds dwellings of five external cities that no study had read before the",
        "  unsealing. The Westminster test partition had been read for the WP1–WP5 models; it is a secondary set,",
        "  reported descriptively.",
        "- **Predictions.** The frozen final fits, each fitted on its city's whole development pool (§10 step 6).",
        "- **Intervals.** 95% percentile intervals from 1,000 replicates (seed 42) that resample building groups within",
        "  city, with the same resampled groups for every quantity (§9). They condition on the frozen final fits;",
        "  refitting variance is not included.",
        f"- **Reading the numbers.** Differences are MAE differences in score points; a negative value means the arm is",
        f"  more accurate than the global model G. The smallest effect of interest is δ = {delta:g}.",
        "",
        "## Provenance",
        "",
    ]
    lines += [f"- {item}" for item in provenance["lines"]]
    lines += ["", "Reproduced before writing (the report stops if any check fails):", ""]
    lines += [f"- {item}" for item in checks["lines"]]
    lines += [""]
    if not sets.empty:
        lines += ["## Confirmation sets", "",
                  "Fallback: the share of dwellings outside the scheme's modelled segments, which take G's prediction (§5).", ""]
        lines += _table(["City", "Role", "Dwellings", "Building groups", *[f"Fallback {scheme}" for scheme in design.SCHEMES]],
                        [[_city(row["city"]), row["role"], f"{row['dwellings']:,}", f"{row['building_groups']:,}",
                          *[_percent(row[f"fallback_{scheme}"], 2) for scheme in design.SCHEMES]]
                         for _, row in sets.iterrows()])
    lines += ["## Verdicts (§8)", "",
              "Primary basis: SAP, scheme T, the five-city pool, over dwellings in modelled segments. Secondary basis:",
              "EI, under the same criteria. H5 uses the T and A development cells of the six cities, so its data were",
              "read in the development stage; it was first computed in this evaluation.", ""]
    for block, title in (("primary", "Primary: SAP"), ("secondary_EI", "Secondary: EI")):
        lines += [f"### {title}", "", f"Verdicts: {_verdict_line(hypotheses[block])}", ""]
        lines += _table(["Hypothesis", "Family", "Quantity", "Estimate", "Bound", "Criterion", "Result"],
                        verdict_rows(hypotheses[block], delta))
    for pool in POOLS:
        if not any(key[0] == pool for key in lookup):
            continue
        lines += [f"## {POOL_TITLES[pool]}", ""]
        if pool == "five_city":
            lines += ["Pooled over the dwellings in modelled segments of the five cities. Scheme T is primary; A, TA",
                      "and F are registered secondary results. The w* gap is MAE(P_w*) − min(MAE(P_0), MAE(G)). The arms",
                      "follow §6.2: P_w* and B exist for T and A, E for T only (one-hot families), and TA and F have",
                      "G, P_0, P_1 and N only.", ""]
        else:
            lines += ["The Westminster test partition was read before this study for the WP1–WP5 models. Its",
                      "results are descriptive and carry no verdict.", ""]
        for scheme in design.SCHEMES:
            lines += _scheme_tables(pool, scheme, lookup, mae_g, families)
    curve_rows: dict[str, list[list[str]]] = {}
    for pool in POOLS:
        for scheme in develop.CURVE_SCHEMES:
            grid = design.W_GRIDS[scheme]
            rows = []
            for target in design.TARGETS:
                for family in families:
                    values = [lookup.get((pool, target, family, scheme, f"{develop.w_label(w)} - G")) for w in grid]
                    if all(value is None for value in values):
                        continue
                    star = lookup.get((pool, target, family, scheme, "P_w* - G"))
                    rows.append([target, _family(family), *["–" if value is None else _with_interval(*value) for value in values],
                                 "–" if star is None else _with_interval(*star)])
            if rows:
                curve_rows[f"{pool}|{scheme}"] = rows
    if curve_rows:
        lines += ["## Pooling curves at confirmation (T and A)", "",
                  "Pooled P_w − G at each registered weight, and the frozen per-segment choice P_w* (§7.3). w = 0 is",
                  "P_0 and w = 1 is P_1.", ""]
        for key, rows in curve_rows.items():
            pool, scheme = key.split("|")
            grid = design.W_GRIDS[scheme]
            lines += [f"{POOL_TITLES[pool]}, scheme {scheme}.", ""]
            lines += _table(["Target", "Family", *[f"w = {w:g}" for w in grid], "P_w*"], rows)
    if not accuracy.empty:
        lines += ["## Accuracy (§7.1)", "",
                  "Pooled over each pool's dwellings (weighted by dwellings), scheme T. Every scheme and arm, the",
                  "building-group counts and the all-dwelling values of every arm are in `pooled_accuracy.csv`; every",
                  "city and segment is in `evaluate/cells.csv`.", ""]
        for pool in POOLS:
            block = accuracy.loc[accuracy["pool"].eq(pool) & accuracy["scheme"].eq("T")]
            if block.empty:
                continue
            modelled_rows = block.loc[block["population"].eq("modelled")].set_index(["target", "family", "arm"])
            all_rows = block.loc[block["population"].eq("all")].set_index(["target", "family", "arm"])
            rows = []
            for target in design.TARGETS:
                for family in families:
                    for arm in ("G", "P_0", "P_w*"):
                        if (target, family, arm) not in modelled_rows.index:
                            continue
                        row = modelled_rows.loc[(target, family, arm)]
                        whole = all_rows.loc[(target, family, arm)] if (target, family, arm) in all_rows.index else None
                        rows.append([target, _family(family), arm, f"{int(row['dwellings']):,}", f"{row['MAE']:.3f}",
                                     f"{row['RMSE']:.3f}", f"{row['R2']:.3f}", _percent(row["serious_error_rate"]),
                                     "–" if whole is None else f"{whole['MAE']:.3f}",
                                     "–" if whole is None else _percent(whole["fallback_share"], 2)])
            lines += [f"{POOL_TITLES[pool]}, scheme T.", ""]
            lines += _table(["Target", "Family", "Arm", "Dwellings", "MAE", "RMSE", "R²", "Serious errors",
                             "MAE, all dwellings", "Fallback"], rows)
        per_city = cells.loc[cells["segment"].eq("__modelled__") & cells["scheme"].eq("T")]
        if not per_city.empty:
            mae = per_city.pivot_table(index=["target", "city", "family"], columns="arm", values="MAE")
            rows = []
            for target in design.TARGETS:
                for city in sorted({key[1] for key in mae.index if key[0] == target},
                                   key=lambda slug: (slug != confirm.WESTMINSTER, slug)):
                    row = [target, _city(city)]
                    for family in families:
                        key = (target, city, family)
                        row.append("–" if key not in mae.index else f"{mae.loc[key, 'G']:.3f} / {_signed(mae.loc[key, 'P_0'] - mae.loc[key, 'G'])}")
                    rows.append(row)
            lines += ["Per city, scheme T, dwellings in modelled segments: MAE of G / P_0 − G.", ""]
            lines += _table(["Target", "City", *[_family(family) for family in families]], rows)
    lines += ["## Registered secondary contrasts (§8, no verdict)", "",
              "- The tuning term, every A, TA and F result, LightGBM and Westminster are in the tables above.",
              "- E − P_0 is the negative of the P_0 − E column above (one-hot families only).", ""]
    if not small.empty:
        lines += [f"B − G in segments holding less than {SMALL_SHARE:.0%} of their city's final fitting rows, pooled over",
                  "the dwellings of those segments. B is registered for schemes T and A only (§6.2).", ""]
        for pool in POOLS:
            block = small.loc[small["pool"].eq(pool)]
            if block.empty:
                continue
            rows = []
            for (target, scheme), part in block.groupby(["target", "scheme"], sort=False):
                values = part.set_index("family")
                first = part.iloc[0]
                rows.append([target, scheme, f"{int(first['dwellings']):,} ({_count(int(first['segments']), 'segment')}, "
                                             f"{_count(int(first['cities']), 'city', 'cities')})",
                             *["–" if family not in values.index else _with_interval(values.loc[family, "estimate"],
                                                                                      values.loc[family, "low"],
                                                                                      values.loc[family, "high"])
                               for family in families]])
            lines += [f"{POOL_TITLES[pool]}.", ""]
            lines += _table(["Target", "Scheme", "Dwellings", *[_family(family) for family in families]], rows)
    if not pair.empty:
        first, second = pair.iloc[0]["first"], pair.iloc[0]["second"]
        lines += [f"{_family(first)}'s net difference minus {_family(second)}'s, on the same dwellings and resampled groups.",
                  f"The registered conjecture is that {_family(first)}'s symmetric trees gain more from segmentation,",
                  "which a negative value would indicate.", ""]
        lines += _table(["Pool", "Target", "Scheme", f"{_family(first)} − {_family(second)}", f"{_family(first)} P_0 − G",
                         f"{_family(second)} P_0 − G"],
                        [["Westminster test" if row.pool == "westminster" else "five cities", row.target, row.scheme,
                          _with_interval(row.estimate, row.low, row.high), _signed(row.first_net), _signed(row.second_net)]
                         for row in pair.itertuples()])
    lines += ["## H5 and H6 in detail", ""]
    for target in design.TARGETS:
        frame = h5_frames.get(target)
        if frame is None or frame.empty:
            continue
        counts = frame.groupby(["family", "scheme", "w_star"]).size()
        block = hypotheses["primary" if target == "SAP" else "secondary_EI"]["H5"]["families"]
        rows = []
        for family in _ordered(frame["family"].unique()):
            spread = "; ".join(f"{scheme} " + ", ".join(f"{w:g}: {int(n)}" for (fam, sch, w), n in counts.items()
                                                       if fam == family and sch == scheme)
                               for scheme in develop.CURVE_SCHEMES)
            value = block.get(family, {})
            rows.append([target, _family(family), value.get("cells", "–"), _signed(value.get("spearman", math.nan)),
                         _signed(value.get("upper_97_5", math.nan)), spread])
        lines += [f"H5, {target}: frozen w* against log n_s over the T and A development cells (the cells are in",
                  "`h5_cells.csv`).", ""]
        lines += _table(["Target", "Family", "Cells", "Spearman", "97.5th percentile", "Frozen w* (segments)"], rows)
    rows = []
    for target in design.TARGETS:
        frame = h6_frames.get(target)
        if frame is None or frame.empty:
            continue
        h6 = hypotheses["primary" if target == "SAP" else "secondary_EI"]["H6"]
        by_scheme = ", ".join(f"{scheme} {int(part['helps'].sum())}/{len(part)}" for scheme, part in frame.groupby("scheme", sort=False))
        rows.append([target, h6["cells"], f"{h6['auc']:.3f}", f"{h6['low_2_5']:.3f}", _percent(h6["helps_share"]), by_scheme])
    if rows:
        lines += ["H6: the frozen rule's score against whether segmenting helped (net < 0) in each confirmation cell of",
                  "the four primary families and schemes T, A, TA and F (the cells are in `h6_cells.csv`).", ""]
        lines += _table(["Target", "Cells", "AUC", "2.5th percentile", "Segmenting helped", "Helped by scheme"], rows)
    if not development.empty:
        lines += ["## Development and confirmation (scheme T)", "",
                  "P_0 − G: development six-city pool (out of fold; conditions on the fold models, without interval)",
                  "beside the confirmation estimates with intervals.", ""]
        indexed = development.loc[development["scheme"].eq("T")].set_index(["target", "family"])
        rows = []
        for target in design.TARGETS:
            for family in families:
                if (target, family) not in indexed.index:
                    continue
                row = indexed.loc[(target, family)]
                rows.append([target, _family(family), _signed(row["development_six_city"]),
                             _with_interval(row["five_city"], row["five_city_low"], row["five_city_high"]),
                             _with_interval(row["westminster"], row["westminster_low"], row["westminster_high"])])
        lines += _table(["Target", "Family", "Development, six cities", "Confirmation, five cities", "Westminster test"], rows)
    if not segments.empty:
        lines += ["## Segment cells (§12)", "",
                  "P_0 − G of every modelled segment cell, beside its dwellings and its share of the city's final fitting",
                  "rows. The decomposition, loss share, encoding and frozen w* of every cell are in `segment_cells.csv`.", ""]
        for target in design.TARGETS:
            block = segments.loc[segments["target"].eq(target)]
            if block.empty:
                continue
            nets = block.pivot_table(index=["city", "scheme", "segment"], columns="family", values="net")
            sizes = block.drop_duplicates(["city", "scheme", "segment"]).set_index(["city", "scheme", "segment"])
            rows = []
            order = sorted(nets.index, key=lambda key: (key[0] != confirm.WESTMINSTER, key[0],
                                                        list(design.SCHEMES).index(key[1]), key[2]))
            for key in order:
                rows.append([_city(key[0]), key[1], key[2], f"{int(sizes.loc[key, 'dwellings']):,}",
                             _percent(sizes.loc[key, "share"]),
                             *[_signed(nets.loc[key, family]) if family in nets.columns else "–" for family in families]])
            lines += [f"{target}.", ""]
            lines += _table(["City", "Scheme", "Segment", "Dwellings", "Share", *[_family(family) for family in families]], rows)
    lines += ["## Labels, disclosures and limits (§12)", ""]
    lines += [f"- {item}" for item in provenance["disclosures"]]
    lines += ["", "## Files", "", "Source tables of this report (SHA-256 in `manifest.json`):", ""]
    lines += [f"- `{name}`: {description}" for name, description in provenance["files"].items()]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


OUTPUT_FILES: dict[str, str] = {
    "pooled_accuracy.csv": "§7.1 measures per pool, target, family, scheme, arm and population (modelled or all dwellings)",
    "small_segment_loss_share.csv": "B − G in segments under 15% of their city's fitting rows, with intervals",
    "family_net_difference.csv": "CatBoost's net difference minus XGBoost's, with intervals",
    "h5_cells.csv": "frozen w* and log n_s of every T and A development cell of the primary families",
    "h6_cells.csv": "the frozen rule's features and score and the confirmation net of every H6 cell",
    "segment_cells.csv": "decomposition, loss share, encoding, dwellings, share and frozen w* of every segment cell",
    "confirmation_sets.csv": "dwellings, building groups and fallback shares per confirmation set",
    "development_comparison.csv": "development six-city P_0 − G beside the confirmation estimates",
}


def write_confirmation_report(root: Path) -> Path:
    """``confirmation_report/report.md`` with its source tables and hash manifest; reads no new outcome."""
    root = Path(root)
    freeze_record = confirm.verify_freeze(root)
    required = [root / "unseal" / "read_record.json", root / runner.ACCESS_PLANS_DIR / runner.UNSEAL_AUTHORISATION,
                *(root / "evaluate" / name for name in EVALUATION_FILES)]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"the confirmation report follows the evaluation; missing: {missing}")
    events_before = runner.read_ledger(root)["events"]
    evaluate_dir = root / "evaluate"
    hypotheses = json.loads((evaluate_dir / "hypotheses.json").read_text(encoding="utf-8"))
    terms = pd.read_csv(evaluate_dir / "pooled_terms.csv")
    cells = pd.read_csv(evaluate_dir / "cells.csv", dtype={"segment": str})
    decomposition = pd.read_csv(evaluate_dir / "decomposition.csv", dtype={"segment": str})
    features = pd.read_csv(root / confirm.FREEZE_DIR / "confirmation_features.csv", dtype={"segment": str})
    rules = json.loads((root / "rule" / "rule.json").read_text(encoding="utf-8"))
    w_star = pd.read_csv(root / "rule" / "w_star.csv", dtype={"segment": str})
    development_features = pd.read_csv(root / "develop" / "segment_features.csv", dtype={"segment": str})
    pooled_development = pd.read_csv(root / "develop" / "pooled_modelled.csv")
    authorisation = json.loads((root / runner.ACCESS_PLANS_DIR / runner.UNSEAL_AUTHORISATION).read_text(encoding="utf-8"))
    read_record = json.loads((root / "unseal" / "read_record.json").read_text(encoding="utf-8"))

    tables = confirm.tables_from_long(pd.read_parquet(root / confirm.FREEZE_DIR / "confirmation_predictions.parquet"))
    contexts_ = confirm.confirmation_contexts(root)
    modelled = {(city, scheme): develop.modelled_segments(root, city, scheme) for city in contexts_ for scheme in design.SCHEMES}
    counts = analysis.bootstrap_counts(contexts_)
    shares = {(row.city, row.scheme, row.segment): float(row.share)
              for row in features.drop_duplicates(["city", "scheme", "segment"]).itertuples()}

    terms_check = reproduce_terms(confirm.pooled_terms(tables, contexts_, modelled, counts, POOLS, schemes=("T",)), terms)
    h5_frames = {target: h5_cells(w_star, development_features, target=target) for target in design.TARGETS}
    h6_frames = {target: h6_cells(tables, contexts_, modelled, rules[target], features, target=target)
                 for target in design.TARGETS}
    hypotheses_check = reproduce_hypotheses(terms, hypotheses, h5_frames, h6_frames)

    accuracy = pooled_accuracy(tables, contexts_, modelled, POOLS)
    small = small_segment_loss_share(tables, contexts_, modelled, counts, POOLS, shares)
    pair = family_net_difference(tables, contexts_, modelled, counts, POOLS)
    nets_check = reproduce_family_nets(pair, terms)
    segments = segment_cells(decomposition, cells, features, w_star)
    sets = confirmation_sets(contexts_, modelled)
    development = development_comparison(pooled_development, terms)

    events_after = runner.read_ledger(root)["events"]
    if len(events_after) != len(events_before):
        raise RuntimeError("the confirmation report added a ledger event; it may only use the cached unsealed outcomes")

    folder = root / REPORT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    frames = {
        "pooled_accuracy.csv": accuracy,
        "small_segment_loss_share.csv": small,
        "family_net_difference.csv": pair,
        "h5_cells.csv": pd.concat(list(h5_frames.values()), ignore_index=True),
        "h6_cells.csv": pd.concat(list(h6_frames.values()), ignore_index=True),
        "segment_cells.csv": segments,
        "confirmation_sets.csv": sets,
        "development_comparison.csv": development,
    }
    for name, frame in frames.items():
        frame.to_csv(folder / name, index=False)

    freeze_sha = sha256_file(root / confirm.FREEZE_DIR / "freeze.json")
    head = events_after[-1]["event_sha256"]
    unseal_events = [event["sequence"] for event in events_after if event["stage"] == "unseal"]
    code_sha = sha256_file(Path(__file__).resolve())
    created = _now()
    provenance = {
        "lines": [
            f"Freeze: `freeze/freeze.json` (SHA-256 `{freeze_sha[:16]}…`), frozen at {freeze_record['frozen_at_utc']}; it "
            "verifies at the time of this report.",
            f"The author's confirmation of the unsealing, quoted verbatim: \"{authorisation['author_confirmation']}\", recorded "
            f"at {authorisation['recorded_at_utc']} in `access_plans/unseal_authorisation.json`, bound to that freeze.",
            f"Unsealing: `unseal/read_record.json`, created {read_record['created_at_utc']}; ledger events "
            f"{min(unseal_events)}–{max(unseal_events)} read SAP and EI of "
            + ", ".join(f"{_city(city)} {value['rows']:,}" for city, value in read_record["cities"].items()) + ".",
            f"Access ledger: {len(events_after)} events, head `{head[:16]}…`. This report added no event; it reads the "
            "unsealed outcomes from the ledgered loader's cache.",
            f"Evaluation: `evaluate/hypotheses.json`, created {hypotheses['created_at_utc']}, with `pooled_terms.csv`, "
            "`cells.csv` and `decomposition.csv`.",
            f"Report code: `src/property_energy/modeling/paper4_confirm_report.py` (SHA-256 `{code_sha[:16]}…`), written after "
            "the unsealing. It is not part of the freeze.",
        ],
        "disclosures": [
            "The Westminster test partition was read before this study for the WP1–WP5 models; its results here are "
            "descriptive. Q_c had never been read before the unsealing.",
            "Pilot results are pilot results (`pilot/pilot_report.md`). The development results and the exploratory analyses "
            "of §11 (X1 data size, X2 learned and clustered segments, X3 city pooling) are in `develop/report.md`; they carry "
            "no verdict, and scheme L of X2 is outcome-defined.",
            "Every fit ran on CPU nodes of King's CREATE HPC (gate decision §16). Random Forest, LightGBM and CatBoost "
            "reproduced the WP1 Westminster models within 1e-9 there; Ridge (up to 0.1 points) and XGBoost (a different "
            "selected candidate) did not, because of the BLAS under Ridge's solver and the C++ sampling distributions of "
            "XGBoost. The author accepted these as numerically different realisations of the WP1 protocol.",
            "A first freeze (2026-11-16T05:54:42Z) was superseded before any confirmation outcome was read, because the "
            "planned authorisation of the unsealing would have edited a hashed module. Its files are kept in "
            "`freeze_superseded_20261116T055442Z/`; the ten hashed files of the freeze in force are byte-identical to it.",
            "The unsealing ran through the study CLI's `main([\"unseal\"])` from a wrapper that first opted the process out "
            "of Windows power throttling (core placement only).",
            "This report's code was written after the unsealing. Beyond tables of the stored evaluation, it computes only "
            "registered quantities: the pooled accuracy measures of §7.1, the two secondary contrasts with the registered "
            "bootstrap, and the per-cell tables behind H5 and H6.",
            "Confirmation intervals resample building groups and condition on the frozen final fits; refitting variance is "
            "not included. Development estimates condition on the fold models (§9).",
            "Weighted pooling, stratified fitting and partial pooling are established techniques; no new algorithm is claimed.",
            "The claims are limited to the registered EPC data of six English local authorities and to these five model "
            "families. Nothing here concerns prediction intervals, the acceptance gate or explanations.",
        ],
        "files": OUTPUT_FILES,
    }
    check_lines = [
        f"the stored scheme-T pooled terms ({terms_check['rows']} rows, both pools and targets), recomputed with the same "
        f"resampled building groups: largest difference {terms_check['max_abs_difference']:.1e};",
        "the H1–H4 verdicts and their estimates and bounds, recomputed from the stored pooled terms (SAP and EI): identical;",
        "H5's point correlations, from the frozen w* table and the development segment sizes: largest difference "
        f"{max(value['h5_max_abs_difference'] for value in hypotheses_check.values()):.1e};",
        "H6's point AUC and cell count, from the per-cell table: largest difference "
        f"{max(value['h6_auc_abs_difference'] for value in hypotheses_check.values()):.1e};",
        f"each family's net inside the CatBoost − XGBoost contrast equals its stored P_0 − G (largest difference {nets_check:.1e}).",
    ]
    text = render_report(created=created, provenance=provenance, checks={"lines": check_lines}, hypotheses=hypotheses,
                         terms=terms, accuracy=accuracy, small=small, pair=pair, h5_frames=h5_frames, h6_frames=h6_frames,
                         segments=segments, sets=sets, development=development, cells=cells)
    report = folder / "report.md"
    report.write_text(text, encoding="utf-8")
    inputs = ["freeze/freeze.json", "freeze/confirmation_predictions.parquet", "freeze/confirmation_features.csv",
              f"{runner.ACCESS_PLANS_DIR}/{runner.UNSEAL_AUTHORISATION}", "unseal/read_record.json",
              *(f"evaluate/{name}" for name in EVALUATION_FILES), "rule/rule.json", "rule/w_star.csv",
              "develop/segment_features.csv", "develop/pooled_modelled.csv",
              *(f"outcomes/unseal/{city}.pkl" for city in sorted(contexts_))]
    manifest = {
        "created_at_utc": created,
        "registration": "§10 step 9 and §12 (report)",
        "code_sha256": {"paper4_confirm_report": code_sha, **confirm.code_hashes()},
        "inputs": {name: sha256_file(root / name) for name in inputs},
        "ledger": {"events": len(events_after), "head": head},
        "checks": {"pooled_terms_T": terms_check, "hypotheses": hypotheses_check, "family_nets_max_abs_difference": nets_check},
        "outputs": {name: sha256_file(folder / name) for name in [*frames, "report.md"]},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return report
