"""Paper 4 segment pooling study: dispatch of registered fits to King's CREATE HPC.

Plan: ``docs/superpowers/plans/2026-11-15-paper4-hpc-execution-plan.md`` (§3.5).

- The coordinator (the laptop) enumerates a stage's fit requests, estimates their
  cost from the pilot time model, packs them longest-first into shards and writes
  a manifest. The manifest records the library versions, the SHA-256 of the
  Paper 4 code, the preflight record, the stage's outcome extracts and the ledger
  head.
- Each cluster worker checks its environment and inputs against the manifest,
  re-enumerates the same requests, refuses any request whose cache key differs
  from the manifest's, and fits only its shard's keys into a content-addressed
  cache, appending one receipt per fit.
- Workers never read a workbook and never append to the ledger. They reuse
  outcome extracts that the coordinator has already read and ledgered.
  :func:`paper4_runner.read_outcomes` fails closed when an extract is missing.
- The coordinator then verifies every cache record and receipt
  (:func:`collect_shards`).

The enumeration in :func:`fold_tasks` repeats the loop of
:func:`paper4_runner.stage_pilot` so that equal requests have equal keys.
"""

from __future__ import annotations

import heapq
import json
import math
import os
import socket
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

from property_energy.data_prep.cities import CITY_BY_SLUG
from property_energy.data_prep.reporting import sha256_file
from property_energy.modeling import paper4_design as design
from property_energy.modeling import paper4_runner as runner
from property_energy.modeling import paper4_training as training
from property_energy.modeling.paper2_seam_repair import nested_closest_greedy

SCHEMA_VERSION = "paper4_dispatch_v1"
TASK_FIELDS: tuple[str, ...] = ("city", "target", "fold", "family", "scheme", "segment", "arm", "w", "variant")
CODE_MODULES: tuple[str, ...] = ("paper4_design", "paper4_training", "paper4_runner", "paper4_dispatch", "paper4_learned")
DISPATCH_STAGES: tuple[str, ...] = ("pilot", "develop", "explore", "explore_x2", "final")
DEFAULT_SPEED_FACTOR = 1.5
X1_LEVELS: tuple[float, ...] = (0.125, 0.25, 0.5)
X3_CITY_CAP = 20_000
POOLED = "pooled"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _w_label(w: float) -> str:
    return "P_" + format(float(w), "g")


@dataclass
class Task:
    """One registered fit (``kind == "fit"``) or a derived P_1 re-selection (``kind == "derived"``)."""

    kind: str
    entry: dict[str, Any]
    request: training.FitRequest | None = None
    global_key: str | None = None
    development_ids: pd.Index | None = None
    development_y: np.ndarray | None = None
    prediction: str = "evaluation"
    evaluation_ids: pd.Index | None = None
    key: str | None = field(default=None)

    def cache_key(self) -> str:
        if self.request is None:
            raise ValueError("a derived task has no fit request")
        if self.key is None:
            self.key = self.request.cache_key()
        return self.key


def city_inputs(root: Path, stage: str, city: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Development rows, model inputs, ledgered outcomes (of ``stage``'s access plan) and segment tables of a city."""
    root = Path(root)
    spec = CITY_BY_SLUG[city]
    rows = runner.load_rows(root, spec)
    rows = rows.loc[rows["role"].eq(design.DEVELOPMENT)].reset_index(drop=True)
    rows["tuning"] = rows["tuning"].astype(str).str.casefold().eq("true")
    rows["fold"] = rows["fold"].astype(int)
    features = runner.load_features(root, spec)
    outcomes = runner.read_outcomes(root, stage=stage, city=spec, rows=rows)
    return rows, features, outcomes, runner.load_segments(root, spec)


@dataclass
class FoldFrames:
    fit_rows: pd.DataFrame
    dev_rows: pd.DataFrame
    eval_rows: pd.DataFrame
    fit_x: pd.DataFrame
    fit_y: np.ndarray
    dev_x: pd.DataFrame
    dev_y: np.ndarray
    eval_x: pd.DataFrame


def fold_frames(rows: pd.DataFrame, features: pd.DataFrame, values: pd.Series, fold: int) -> FoldFrames:
    """Fitting, development and evaluation rows of one development fold (registration §3.6)."""
    roles = design.fold_roles(rows, fold)
    fit_rows = rows.loc[roles["fitting"]].reset_index(drop=True)
    dev_rows = rows.loc[roles["development"]].reset_index(drop=True)
    eval_rows = rows.loc[roles["evaluation"]].reset_index(drop=True)
    return FoldFrames(
        fit_rows, dev_rows, eval_rows,
        features.loc[fit_rows["split_row_id"]], values.loc[fit_rows["split_row_id"]].to_numpy(),
        features.loc[dev_rows["split_row_id"]], values.loc[dev_rows["split_row_id"]].to_numpy(),
        features.loc[eval_rows["split_row_id"]],
    )


def fold_tasks(
    root: Path,
    *,
    stage: str,
    city: str,
    targets: Sequence[str],
    folds: Sequence[int],
    families: Sequence[str],
    schemes: Sequence[str],
    arms_by_scheme: Mapping[str, Sequence[str]],
) -> Iterator[Task]:
    """Every fit of one city's development folds, in the order of :func:`paper4_runner.stage_pilot`.

    ``stage`` names the access-plan role whose ledgered outcome extract is used.
    """
    spec = CITY_BY_SLUG[city]
    rows, features, outcomes, segment_tables = city_inputs(root, stage, city)
    for target in targets:
        values = outcomes[target]
        for fold in folds:
            frames = fold_frames(rows, features, values, fold)
            fit_rows, dev_rows, eval_rows = frames.fit_rows, frames.dev_rows, frames.eval_rows
            fit_x, fit_y, dev_x, dev_y, eval_x = frames.fit_x, frames.fit_y, frames.dev_x, frames.dev_y, frames.eval_x
            for family in families:
                base = {"city": city, "target": target, "fold": fold, "family": family}
                global_task = Task(
                    "fit",
                    {**base, "scheme": "*", "segment": "*", "arm": "G", "w": ""},
                    training.FitRequest(
                        family=family, target=target, fitting=fit_x, fitting_y=fit_y,
                        development=dev_x, development_y=dev_y, predict={"evaluation": eval_x},
                    ),
                )
                yield global_task
                for scheme in schemes:
                    allowed = list(arms_by_scheme[scheme])
                    table = segment_tables.loc[segment_tables["scheme"].eq(scheme)]
                    modelled = design.modelled_segments(table)
                    fit_segments = fit_rows[scheme].to_numpy(dtype=object)
                    if "B" in allowed:
                        yield Task(
                            "fit",
                            {**base, "scheme": scheme, "segment": "*", "arm": "B", "w": ""},
                            training.FitRequest(
                                family=family, target=target, fitting=fit_x, fitting_y=fit_y,
                                weights=design.balanced_weights(fit_segments, modelled),
                                development=dev_x, development_y=dev_y, predict={"evaluation": eval_x},
                            ),
                        )
                    for segment in modelled:
                        in_fit = fit_rows[scheme].eq(segment).to_numpy()
                        in_dev = dev_rows[scheme].eq(segment).to_numpy()
                        in_eval = eval_rows[scheme].eq(segment).to_numpy()
                        if in_dev.sum() == 0 or in_eval.sum() == 0:
                            raise ValueError(f"{city} fold {fold} {scheme}/{segment} has no development or evaluation rows")
                        seg_dev_x, seg_dev_y = dev_x.loc[in_dev], dev_y[in_dev]
                        seg_eval = {"evaluation": eval_x.loc[in_eval]}
                        entry = {**base, "scheme": scheme, "segment": segment}
                        if "P_0" in allowed:
                            yield Task(
                                "fit",
                                {**entry, "arm": "P_0", "w": 0.0},
                                training.FitRequest(
                                    family=family, target=target, fitting=fit_x.loc[in_fit], fitting_y=fit_y[in_fit],
                                    development=seg_dev_x, development_y=seg_dev_y, predict=seg_eval,
                                ),
                            )
                        for w in design.W_GRIDS.get(scheme, ()):
                            label = _w_label(w)
                            if w in (0.0, 1.0) or label not in allowed:
                                continue
                            yield Task(
                                "fit",
                                {**entry, "arm": label, "w": w},
                                training.FitRequest(
                                    family=family, target=target, fitting=fit_x, fitting_y=fit_y,
                                    weights=design.pooling_weights(fit_segments, segment, w),
                                    development=seg_dev_x, development_y=seg_dev_y, predict=seg_eval,
                                ),
                            )
                        if "P_1" in allowed:
                            if family in ("ridge", "random_forest"):
                                yield Task(
                                    "derived",
                                    {**entry, "arm": "P_1", "w": 1.0},
                                    global_key=global_task.cache_key(),
                                    development_ids=seg_dev_x.index,
                                    development_y=seg_dev_y,
                                    evaluation_ids=seg_eval["evaluation"].index,
                                )
                            else:
                                yield Task(
                                    "fit",
                                    {**entry, "arm": "P_1", "w": 1.0},
                                    training.FitRequest(
                                        family=family, target=target, fitting=fit_x, fitting_y=fit_y,
                                        development=seg_dev_x, development_y=seg_dev_y, predict=seg_eval,
                                    ),
                                )
                        if "N" in allowed:
                            chosen = design.closest_greedy_groups(
                                fit_rows, city_code=spec.code, purpose=design.size_purpose(scheme, segment, fold),
                                target_rows=int(in_fit.sum()),
                            )
                            in_subset = fit_rows["building_group_key"].astype(str).isin(chosen).to_numpy()
                            yield Task(
                                "fit",
                                {**entry, "arm": "N", "w": ""},
                                training.FitRequest(
                                    family=family, target=target, fitting=fit_x.loc[in_subset], fitting_y=fit_y[in_subset],
                                    development=seg_dev_x, development_y=seg_dev_y, predict=seg_eval,
                                ),
                            )
                        if "E" in allowed and family in design.ONE_HOT_FAMILIES:
                            yield Task(
                                "fit",
                                {**entry, "arm": "E", "w": ""},
                                training.FitRequest(
                                    family=family, target=target, fitting=fit_x.loc[in_fit], fitting_y=fit_y[in_fit],
                                    preprocess_on=fit_x, development=seg_dev_x, development_y=seg_dev_y, predict=seg_eval,
                                ),
                            )


# ---------------------------------------------------------------------------
# Final fits (registration §10 step 6)
# ---------------------------------------------------------------------------

CONFIRMATION_ROLES: tuple[str, ...] = (design.CONFIRMATION, design.CONFIRMATION_SECONDARY)
FINAL_FOLD = "final"
CONFIRMATION = "confirmation"


def final_tasks(
    root: Path,
    *,
    stage: str,
    city: str,
    targets: Sequence[str],
    families: Sequence[str],
    schemes: Sequence[str],
    arms_by_scheme: Mapping[str, Sequence[str]],
) -> Iterator[Task]:
    """Every arm of T, A, TA and F refitted on the whole development pool.

    - Unflagged rows fit; flagged rows select the grid candidate and early-stop.
    - Predictions are made outcome-blind on the city's confirmation rows: Q_c in the
      external cities, the test partition in Westminster.
    - N's groups are ordered with ``final`` in place of the fold.
    - A segment without confirmation rows forms no confirmation cell and is skipped.
    """
    spec = CITY_BY_SLUG[city]
    rows, features, outcomes, segment_tables = city_inputs(root, stage, city)
    everything = runner.load_rows(root, spec)
    confirmation_rows = everything.loc[everything["role"].isin(CONFIRMATION_ROLES)].reset_index(drop=True)
    confirmation_x = features.loc[confirmation_rows["split_row_id"]]
    roles = design.fold_roles(rows, None)
    fit_rows = rows.loc[roles["fitting"]].reset_index(drop=True)
    dev_rows = rows.loc[roles["development"]].reset_index(drop=True)
    fit_x = features.loc[fit_rows["split_row_id"]]
    dev_x = features.loc[dev_rows["split_row_id"]]
    for target in targets:
        values = outcomes[target]
        fit_y = values.loc[fit_rows["split_row_id"]].to_numpy()
        dev_y = values.loc[dev_rows["split_row_id"]].to_numpy()
        for family in families:
            base = {"city": city, "target": target, "fold": FINAL_FOLD, "family": family}
            global_task = Task(
                "fit",
                {**base, "scheme": "*", "segment": "*", "arm": "G", "w": ""},
                training.FitRequest(family=family, target=target, fitting=fit_x, fitting_y=fit_y, development=dev_x,
                                    development_y=dev_y, predict={CONFIRMATION: confirmation_x}),
            )
            yield global_task
            for scheme in schemes:
                allowed = list(arms_by_scheme[scheme])
                table = segment_tables.loc[segment_tables["scheme"].eq(scheme)]
                modelled = design.modelled_segments(table)
                fit_segments = fit_rows[scheme].to_numpy(dtype=object)
                if "B" in allowed:
                    yield Task(
                        "fit",
                        {**base, "scheme": scheme, "segment": "*", "arm": "B", "w": ""},
                        training.FitRequest(family=family, target=target, fitting=fit_x, fitting_y=fit_y,
                                            weights=design.balanced_weights(fit_segments, modelled), development=dev_x,
                                            development_y=dev_y, predict={CONFIRMATION: confirmation_x}),
                    )
                for segment in modelled:
                    in_fit = fit_rows[scheme].eq(segment).to_numpy()
                    in_dev = dev_rows[scheme].eq(segment).to_numpy()
                    in_confirmation = confirmation_rows[scheme].eq(segment).to_numpy()
                    if in_dev.sum() == 0:
                        raise ValueError(f"{city} final {scheme}/{segment} has no development rows")
                    if in_confirmation.sum() == 0:
                        continue
                    seg_dev_x, seg_dev_y = dev_x.loc[in_dev], dev_y[in_dev]
                    seg_predict = {CONFIRMATION: confirmation_x.loc[in_confirmation]}
                    entry = {**base, "scheme": scheme, "segment": segment}
                    if "P_0" in allowed:
                        yield Task("fit", {**entry, "arm": "P_0", "w": 0.0}, training.FitRequest(
                            family=family, target=target, fitting=fit_x.loc[in_fit], fitting_y=fit_y[in_fit],
                            development=seg_dev_x, development_y=seg_dev_y, predict=seg_predict))
                    for w in design.W_GRIDS.get(scheme, ()):
                        label = _w_label(w)
                        if w in (0.0, 1.0) or label not in allowed:
                            continue
                        yield Task("fit", {**entry, "arm": label, "w": w}, training.FitRequest(
                            family=family, target=target, fitting=fit_x, fitting_y=fit_y,
                            weights=design.pooling_weights(fit_segments, segment, w),
                            development=seg_dev_x, development_y=seg_dev_y, predict=seg_predict))
                    if "P_1" in allowed:
                        if family in ("ridge", "random_forest"):
                            yield Task("derived", {**entry, "arm": "P_1", "w": 1.0}, global_key=global_task.cache_key(),
                                       development_ids=seg_dev_x.index, development_y=seg_dev_y,
                                       evaluation_ids=seg_predict[CONFIRMATION].index, prediction=CONFIRMATION)
                        else:
                            yield Task("fit", {**entry, "arm": "P_1", "w": 1.0}, training.FitRequest(
                                family=family, target=target, fitting=fit_x, fitting_y=fit_y,
                                development=seg_dev_x, development_y=seg_dev_y, predict=seg_predict))
                    if "N" in allowed:
                        chosen = design.closest_greedy_groups(
                            fit_rows, city_code=spec.code, purpose=design.size_purpose(scheme, segment, FINAL_FOLD),
                            target_rows=int(in_fit.sum()),
                        )
                        in_subset = fit_rows["building_group_key"].astype(str).isin(chosen).to_numpy()
                        yield Task("fit", {**entry, "arm": "N", "w": ""}, training.FitRequest(
                            family=family, target=target, fitting=fit_x.loc[in_subset], fitting_y=fit_y[in_subset],
                            development=seg_dev_x, development_y=seg_dev_y, predict=seg_predict))
                    if "E" in allowed and family in design.ONE_HOT_FAMILIES:
                        yield Task("fit", {**entry, "arm": "E", "w": ""}, training.FitRequest(
                            family=family, target=target, fitting=fit_x.loc[in_fit], fitting_y=fit_y[in_fit],
                            preprocess_on=fit_x, development=seg_dev_x, development_y=seg_dev_y, predict=seg_predict))


# ---------------------------------------------------------------------------
# Exploratory analyses (registration §11): X1 data size and X3 city pooling
# ---------------------------------------------------------------------------


def size_level_tasks(
    root: Path,
    *,
    stage: str,
    city: str,
    targets: Sequence[str],
    folds: Sequence[int],
    families: Sequence[str],
) -> Iterator[Task]:
    """X1: scheme T, arms G, P_0 and P_0.25 on nested building-group subsets of each fold's fitting rows.

    - Subsets hold 1/8, 1/4 and 1/2 of the fitting rows. Groups are ordered by
      ``SHA256(20261114|paper4_pooling|<city_code>|size_level|<key>)`` and chosen by the
      nested closest-greedy rule, so the smaller subsets lie inside the larger ones.
    - Development and evaluation rows are unchanged.
    - A segment with no fitting, development or evaluation row at a level is skipped.
    """
    spec = CITY_BY_SLUG[city]
    rows, features, outcomes, segment_tables = city_inputs(root, stage, city)
    modelled = design.modelled_segments(segment_tables.loc[segment_tables["scheme"].eq("T")])
    for target in targets:
        values = outcomes[target]
        for fold in folds:
            frames = fold_frames(rows, features, values, fold)
            groups = design.ordered_groups(frames.fit_rows, city_code=spec.code, purpose="size_level")
            budgets = {index: int(round(level * len(frames.fit_rows))) for index, level in enumerate(X1_LEVELS)}
            chosen = nested_closest_greedy(groups, budgets)
            dev_segments = frames.dev_rows["T"].to_numpy(dtype=object)
            eval_segments = frames.eval_rows["T"].to_numpy(dtype=object)
            for family in families:
                for index, level in enumerate(X1_LEVELS):
                    in_subset = frames.fit_rows["building_group_key"].astype(str).isin(chosen[index]).to_numpy()
                    sub_x, sub_y = frames.fit_x.loc[in_subset], frames.fit_y[in_subset]
                    sub_segments = frames.fit_rows.loc[in_subset, "T"].to_numpy(dtype=object)
                    base = {"city": city, "target": target, "fold": fold, "family": family, "scheme": "X1",
                            "variant": format(level, "g")}
                    yield Task(
                        "fit",
                        {**base, "segment": "*", "arm": "G", "w": ""},
                        training.FitRequest(
                            family=family, target=target, fitting=sub_x, fitting_y=sub_y, development=frames.dev_x,
                            development_y=frames.dev_y, predict={"evaluation": frames.eval_x},
                        ),
                    )
                    for segment in modelled:
                        in_fit = sub_segments == segment
                        in_dev = dev_segments == segment
                        in_eval = eval_segments == segment
                        if not (in_fit.any() and in_dev.any() and in_eval.any()):
                            continue
                        seg_dev_x, seg_dev_y = frames.dev_x.loc[in_dev], frames.dev_y[in_dev]
                        seg_eval = {"evaluation": frames.eval_x.loc[in_eval]}
                        entry = {**base, "segment": segment}
                        yield Task(
                            "fit",
                            {**entry, "arm": "P_0", "w": 0.0},
                            training.FitRequest(
                                family=family, target=target, fitting=sub_x.loc[in_fit], fitting_y=sub_y[in_fit],
                                development=seg_dev_x, development_y=seg_dev_y, predict=seg_eval,
                            ),
                        )
                        yield Task(
                            "fit",
                            {**entry, "arm": "P_0.25", "w": 0.25},
                            training.FitRequest(
                                family=family, target=target, fitting=sub_x, fitting_y=sub_y,
                                weights=design.pooling_weights(sub_segments, segment, 0.25),
                                development=seg_dev_x, development_y=seg_dev_y, predict=seg_eval,
                            ),
                        )


def city_pool(root: Path, stage: str, cities: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """X3's pooled development rows: at most 20,000 dwellings per city.

    Groups are ordered by ``SHA256(20261114|paper4_pooling|<city_code>|city_pool|<key>)``
    and taken in that order while the city's total stays within 20,000. Each row keeps
    its own fold and tuning flag. Building-group keys are prefixed with the city.
    """
    parts, inputs, values = [], [], []
    for city in cities:
        spec = CITY_BY_SLUG[city]
        rows, features, outcomes, _ = city_inputs(root, stage, city)
        groups = design.ordered_groups(rows, city_code=spec.code, purpose="city_pool")
        chosen: set[str] = set()
        total = 0
        for key, size in zip(groups["building_group_key"].astype(str), groups["rows"].astype(int)):
            if total + size <= X3_CITY_CAP:
                chosen.add(key)
                total += size
        part = rows.loc[rows["building_group_key"].astype(str).isin(chosen)].copy()
        part["pool_city"] = city
        part["building_group_key"] = city + "|" + part["building_group_key"].astype(str)
        parts.append(part)
        inputs.append(features.loc[part["split_row_id"]])
        values.append(outcomes.loc[part["split_row_id"]])
    return pd.concat(parts, ignore_index=True), pd.concat(inputs), pd.concat(values)


def city_pooling_tasks(
    root: Path,
    *,
    stage: str,
    cities: Sequence[str],
    targets: Sequence[str],
    folds: Sequence[int],
    families: Sequence[str],
) -> Iterator[Task]:
    """X3: segments are cities.

    - G pools all cities; P_0 uses the city alone.
    - P_0.25 and N are as in §6. N's groups are ordered by the §6.1 hash with scheme
      ``X3`` and the city as segment, and selected from the pooled fitting rows.
    """
    pooled, features, outcomes = city_pool(root, stage, cities)
    for target in targets:
        values = outcomes[target]
        for fold in folds:
            frames = fold_frames(pooled, features, values, fold)
            fit_city = frames.fit_rows["pool_city"].to_numpy(dtype=object)
            dev_city = frames.dev_rows["pool_city"].to_numpy(dtype=object)
            eval_city = frames.eval_rows["pool_city"].to_numpy(dtype=object)
            for family in families:
                base = {"city": POOLED, "target": target, "fold": fold, "family": family, "scheme": "X3", "variant": ""}
                yield Task(
                    "fit",
                    {**base, "segment": "*", "arm": "G", "w": ""},
                    training.FitRequest(
                        family=family, target=target, fitting=frames.fit_x, fitting_y=frames.fit_y,
                        development=frames.dev_x, development_y=frames.dev_y, predict={"evaluation": frames.eval_x},
                    ),
                )
                for city in cities:
                    spec = CITY_BY_SLUG[city]
                    in_fit, in_dev, in_eval = fit_city == city, dev_city == city, eval_city == city
                    seg_dev_x, seg_dev_y = frames.dev_x.loc[in_dev], frames.dev_y[in_dev]
                    seg_eval = {"evaluation": frames.eval_x.loc[in_eval]}
                    entry = {**base, "segment": city}
                    yield Task(
                        "fit",
                        {**entry, "arm": "P_0", "w": 0.0},
                        training.FitRequest(
                            family=family, target=target, fitting=frames.fit_x.loc[in_fit], fitting_y=frames.fit_y[in_fit],
                            development=seg_dev_x, development_y=seg_dev_y, predict=seg_eval,
                        ),
                    )
                    yield Task(
                        "fit",
                        {**entry, "arm": "P_0.25", "w": 0.25},
                        training.FitRequest(
                            family=family, target=target, fitting=frames.fit_x, fitting_y=frames.fit_y,
                            weights=design.pooling_weights(fit_city, city, 0.25),
                            development=seg_dev_x, development_y=seg_dev_y, predict=seg_eval,
                        ),
                    )
                    chosen = design.closest_greedy_groups(
                        frames.fit_rows, city_code=spec.code, purpose=design.size_purpose("X3", city, fold),
                        target_rows=int(in_fit.sum()),
                    )
                    in_subset = frames.fit_rows["building_group_key"].astype(str).isin(chosen).to_numpy()
                    yield Task(
                        "fit",
                        {**entry, "arm": "N", "w": ""},
                        training.FitRequest(
                            family=family, target=target, fitting=frames.fit_x.loc[in_subset],
                            fitting_y=frames.fit_y[in_subset], development=seg_dev_x, development_y=seg_dev_y,
                            predict=seg_eval,
                        ),
                    )


# ---------------------------------------------------------------------------
# Stage scopes
# ---------------------------------------------------------------------------


def stage_scope(stage: str) -> dict[str, Any]:
    """The registered fits a dispatch stage covers (only authorised stages).

    ``explore`` holds the §11 exploratory fits of the development stage and needs its authorisation.
    """
    authority = "develop" if stage in ("explore", "explore_x2", "final") else stage
    if stage not in DISPATCH_STAGES or authority not in runner.AUTHORISED_STAGES:
        raise PermissionError(f"stage {stage!r} is not authorised for dispatch")
    if stage == "explore":
        return {
            "kind": "explore",
            "outcome_stage": "develop",
            "items": ["X1", "X3"],
            "cities": [city.slug for city in design.ALL_CITIES],
            "targets": list(design.TARGETS),
            "folds": list(range(design.FOLDS)),
            "families": list(design.PRIMARY_FAMILIES),
        }
    if stage == "explore_x2":
        # §11 X2 for every family; its K and L labels are stored inputs (paper4_learned.build_labels).
        from property_energy.modeling import paper4_learned as learned

        cities = [city.slug for city in design.ALL_CITIES]
        return {
            "kind": "explore",
            "outcome_stage": "develop",
            "items": ["X2"],
            "cities": cities,
            "targets": list(design.TARGETS),
            "folds": list(range(design.FOLDS)),
            "families": list(design.FAMILIES),
            "extra_inputs": [(learned.LABELS_DIR / name).as_posix() for name in ("manifest.json", *[f"{c}.csv" for c in cities])],
        }
    if stage == "final":
        # Registration §10 step 6; planned only after the rule and w* table are frozen (step 5).
        return {
            "kind": "final",
            "outcome_stage": "develop",
            "cities": [city.slug for city in design.ALL_CITIES],
            "targets": list(design.TARGETS),
            "folds": [FINAL_FOLD],
            "families": list(design.FAMILIES),
            "schemes": list(design.SCHEMES),
            "arms_by_scheme": {scheme: list(arms) for scheme, arms in design.ARMS_BY_SCHEME.items()},
            "extra_inputs": ["rule/manifest.json", "rule/rule.json", "rule/w_star.csv"],
        }
    if stage == "pilot":
        return {
            "cities": list(design.PILOT_CITY_SLUGS),
            "targets": list(design.PILOT_TARGETS),
            "folds": list(range(design.FOLDS)),
            "families": list(design.FAMILIES),
            "schemes": list(design.PILOT_SCHEMES),
            "arms_by_scheme": {scheme: list(arms) for scheme, arms in design.PILOT_ARMS.items()},
        }
    if stage == "develop":
        # Registration §10 step 4: every registered arm and scheme in the development folds of all six cities.
        return {
            "cities": [city.slug for city in design.ALL_CITIES],
            "targets": list(design.TARGETS),
            "folds": list(range(design.FOLDS)),
            "families": list(design.FAMILIES),
            "schemes": list(design.SCHEMES),
            "arms_by_scheme": {scheme: list(arms) for scheme, arms in design.ARMS_BY_SCHEME.items()},
        }
    raise PermissionError(f"stage {stage!r} has no dispatch scope")  # pragma: no cover


def outcome_stage(stage: str, scope: Mapping[str, Any]) -> str:
    """The access-plan stage whose ledgered outcome extracts a dispatch stage uses."""
    return str(scope.get("outcome_stage", stage))


def stage_tasks(root: Path, stage: str, scope: Mapping[str, Any], *,
                only: Mapping[str, Iterable[tuple[str, int, str]]] | None = None) -> Iterator[Task]:
    """All tasks of ``scope``; ``only`` restricts each city (or ``pooled``) to (target, fold, family) combinations."""
    reads = outcome_stage(stage, scope)

    def narrowed(name: str) -> tuple[set | None, list, list, list] | None:
        combos = None if only is None else {(str(t), str(f), str(m)) for t, f, m in only.get(name, ())}
        if combos is not None and not combos:
            return None
        targets = [t for t in scope["targets"] if combos is None or any(c[0] == t for c in combos)]
        folds = [f for f in scope["folds"] if combos is None or any(c[1] == str(f) for c in combos)]
        families = [m for m in scope["families"] if combos is None or any(c[2] == m for c in combos)]
        return combos, targets, folds, families

    def keep(task: Task, combos: set | None) -> bool:
        return combos is None or (task.entry["target"], str(task.entry["fold"]), task.entry["family"]) in combos

    if scope.get("kind") == "final":
        for city in scope["cities"]:
            selection = narrowed(city)
            if selection is None:
                continue
            combos, targets, _, families = selection
            for task in final_tasks(root, stage=reads, city=city, targets=targets, families=families,
                                    schemes=scope["schemes"], arms_by_scheme=scope["arms_by_scheme"]):
                if keep(task, combos):
                    yield task
        return
    if scope.get("kind") == "explore":
        if "X1" in scope["items"]:
            for city in scope["cities"]:
                selection = narrowed(city)
                if selection is None:
                    continue
                combos, targets, folds, families = selection
                for task in size_level_tasks(root, stage=reads, city=city, targets=targets, folds=folds, families=families):
                    if keep(task, combos):
                        yield task
        if "X3" in scope["items"]:
            selection = narrowed(POOLED)
            if selection is not None:
                combos, targets, folds, families = selection
                for task in city_pooling_tasks(root, stage=reads, cities=scope["cities"], targets=targets, folds=folds,
                                               families=families):
                    if keep(task, combos):
                        yield task
        if "X2" in scope["items"]:
            from property_energy.modeling import paper4_learned as learned

            for city in scope["cities"]:
                selection = narrowed(city)
                if selection is None:
                    continue
                combos, targets, folds, families = selection
                for task in learned.learned_tasks(root, stage=reads, city=city, targets=targets, folds=folds,
                                                  families=families):
                    if keep(task, combos):
                        yield task
        return
    for city in scope["cities"]:
        selection = narrowed(city)
        if selection is None:
            continue
        combos, targets, folds, families = selection
        for task in fold_tasks(root, stage=reads, city=city, targets=targets, folds=folds, families=families,
                               schemes=scope["schemes"], arms_by_scheme=scope["arms_by_scheme"]):
            if keep(task, combos):
                yield task


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def code_hashes() -> dict[str, str]:
    package = Path(training.__file__).resolve().parent
    return {name: sha256_file(package / f"{name}.py") for name in CODE_MODULES}


def input_hashes(root: Path, stage: str, cities: Iterable[str], extra: Iterable[str] = ()) -> dict[str, str]:
    root = Path(root)
    hashes = {"preflight/preflight_record.json": sha256_file(root / "preflight" / "preflight_record.json")}
    for city in cities:
        hashes[f"outcomes/{stage}/{city}.pkl"] = sha256_file(runner._outcome_cache(root, stage, CITY_BY_SLUG[city]))
    for relative in extra:
        hashes[relative] = sha256_file(root / relative)
    events = runner.read_ledger(root)["events"]
    hashes["ledger_head"] = events[-1]["event_sha256"] if events else runner.ZERO_HASH
    return hashes


def pack_shards(estimates: pd.Series, shard_seconds: float) -> pd.Series:
    """Longest-first packing of keyed estimates into the fewest shards of about ``shard_seconds``."""
    if estimates.empty:
        return pd.Series(dtype=int)
    total = float(estimates.sum())
    shards = max(1, math.ceil(total / float(shard_seconds)))
    order = sorted(estimates.items(), key=lambda item: (-float(item[1]), str(item[0])))
    heap = [(0.0, shard) for shard in range(shards)]
    heapq.heapify(heap)
    assignment: dict[Any, int] = {}
    for key, seconds in order:
        load, shard = heapq.heappop(heap)
        assignment[key] = shard
        heapq.heappush(heap, (load + float(seconds), shard))
    return pd.Series(assignment, name="shard").loc[estimates.index]


def estimate_seconds(time_model: Mapping[str, Any], family: str, arm: str, rows: int,
                     speed_factors: Mapping[str, float] | None) -> float:
    from property_energy.modeling import paper4_analysis as analysis

    factor = (speed_factors or {}).get(family, DEFAULT_SPEED_FACTOR)
    return float(analysis.predict_seconds(time_model, family, arm, rows)) * float(factor)


def plan_shards(
    root: Path,
    stage: str,
    job_dir: Path,
    *,
    shard_seconds: float,
    time_model: Mapping[str, Any],
    speed_factors: Mapping[str, float] | None = None,
    tasks: Iterable[Task] | None = None,
    scope: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``tasks.csv`` and ``manifest.json`` for ``stage`` under ``job_dir``; return the manifest path."""
    root, job_dir = Path(root), Path(job_dir)
    scope = dict(scope or stage_scope(stage))
    if stage == "final" and not (root / "rule" / "manifest.json").exists():
        raise PermissionError("the final fits need the frozen rule and w* table (registration §7.5, §10 step 5)")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    derived = 0
    for task in tasks if tasks is not None else stage_tasks(root, stage, scope):
        if task.kind == "derived":
            derived += 1
            continue
        key = task.cache_key()
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            **{name: task.entry.get(name, "") for name in TASK_FIELDS},
            "key": key,
            "fitting_rows": len(task.request.fitting),
            "estimated_seconds": estimate_seconds(time_model, task.entry["family"], task.entry["arm"],
                                                  len(task.request.fitting), speed_factors),
        })
    table = pd.DataFrame(rows)
    table["shard"] = pack_shards(table.set_index("key")["estimated_seconds"], shard_seconds).to_numpy()
    job_dir.mkdir(parents=True, exist_ok=True)
    tasks_path = job_dir / "tasks.csv"
    table.to_csv(tasks_path, index=False)
    loads = table.groupby("shard")["estimated_seconds"].sum()
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "plan": "docs/superpowers/plans/2026-11-15-paper4-hpc-execution-plan.md",
        "stage": stage,
        "created_at_utc": _now(),
        "scope": scope,
        "versions": training.library_versions(),
        "training_code_sha256": training.code_sha256(),
        "code_sha256": code_hashes(),
        "inputs": input_hashes(root, outcome_stage(stage, scope), scope["cities"], scope.get("extra_inputs", ())),
        "tasks": int(len(table)),
        "derived_tasks": int(derived),
        "tasks_sha256": sha256_file(tasks_path),
        "shards": int(table["shard"].nunique()),
        "shard_seconds_target": float(shard_seconds),
        "shard_seconds_max": float(loads.max()),
        "estimated_seconds_total": float(table["estimated_seconds"].sum()),
        "speed_factors": dict(speed_factors or {}),
    }
    path = job_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return path


def read_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unknown dispatch manifest schema")
    if sha256_file(Path(path).parent / "tasks.csv") != manifest["tasks_sha256"]:
        raise ValueError("tasks.csv does not match its manifest")
    return manifest


def check_environment(root: Path, manifest: Mapping[str, Any]) -> None:
    """Refuse to fit unless versions, code and inputs equal the manifest's."""
    problems = []
    if training.library_versions() != manifest["versions"]:
        problems.append(f"library versions {training.library_versions()} != {manifest['versions']}")
    if training.code_sha256() != manifest["training_code_sha256"]:
        problems.append("paper4_training.py differs")
    if code_hashes() != manifest["code_sha256"]:
        problems.append("Paper 4 code differs")
    if input_hashes(root, outcome_stage(manifest["stage"], manifest["scope"]), manifest["scope"]["cities"],
                    manifest["scope"].get("extra_inputs", ())) != manifest["inputs"]:
        problems.append("inputs differ (preflight record, outcome extracts or ledger head)")
    if problems:
        raise RuntimeError("dispatch environment check failed: " + "; ".join(problems))


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------


def _host() -> dict[str, Any]:
    model = ""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            model = next((line.split(":", 1)[1].strip() for line in handle if line.startswith("model name")), "")
    except OSError:
        pass
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return {
        "host": socket.gethostname(),
        "cpu_model": model,
        "affinity_cpus": affinity,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID", ""),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
    }


def run_shard(
    root: Path,
    manifest_path: Path,
    shard: int,
    *,
    cache_dir: Path,
    tasks: Callable[[Mapping[str, Iterable[tuple[str, int, str]]]], Iterable[Task]] | None = None,
) -> dict[str, Any]:
    """Fit one shard's keys into ``cache_dir``; append a receipt per fit; return a summary."""
    root, manifest_path, cache_dir = Path(root), Path(manifest_path), Path(cache_dir)
    manifest = read_manifest(manifest_path)
    check_environment(root, manifest)
    job_dir = manifest_path.parent
    table = pd.read_csv(job_dir / "tasks.csv", dtype={"key": str, "city": str, "target": str, "family": str})
    mine = table.loc[table["shard"].eq(int(shard))]
    wanted = set(mine["key"])
    only: dict[str, set[tuple[str, int, str]]] = {}
    for item in mine.itertuples():
        only.setdefault(item.city, set()).add((item.target, str(item.fold), item.family))
    source = tasks(only) if tasks is not None else stage_tasks(root, manifest["stage"], manifest["scope"], only=only)
    receipts = job_dir / "receipts" / f"shard_{int(shard):05d}.jsonl"
    receipts.parent.mkdir(parents=True, exist_ok=True)
    host = _host()
    done: set[str] = set()
    fitted = 0
    started = perf_counter()
    for task in source:
        if task.kind != "fit":
            continue
        key = task.cache_key()
        if key not in wanted or key in done:
            continue
        begun = _now()
        clock = perf_counter()
        result, from_cache = training.cached_fit(cache_dir, task.request)
        if result.key != key:
            raise RuntimeError(f"cache key changed for {task.entry}")
        done.add(key)
        fitted += int(not from_cache)
        receipt = {
            "key": key,
            **{name: task.entry.get(name, "") for name in TASK_FIELDS},
            "from_cache": bool(from_cache),
            "fit_seconds": float(result.seconds),
            "wall_seconds": perf_counter() - clock,
            "started_at_utc": begun,
            "finished_at_utc": _now(),
            **host,
        }
        with receipts.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(receipt, sort_keys=True, default=str) + "\n")
    missing = sorted(wanted - done)
    summary = {
        "shard": int(shard),
        "keys": len(wanted),
        "done": len(done),
        "fitted": fitted,
        "missing": missing,
        "seconds": perf_counter() - started,
        "finished_at_utc": _now(),
        **host,
    }
    (job_dir / "receipts" / f"shard_{int(shard):05d}.summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    if missing:
        raise RuntimeError(f"shard {shard}: {len(missing)} planned keys were not enumerated")
    return summary


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------


def read_receipts(job_dir: Path) -> pd.DataFrame:
    records = []
    for path in sorted((Path(job_dir) / "receipts").glob("shard_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return pd.DataFrame(records)


def collect_shards(manifest_path: Path, *, cache_dir: Path) -> dict[str, Any]:
    """Verify every planned key's cache record and receipt; write and return ``collect.json``."""
    manifest_path, cache_dir = Path(manifest_path), Path(cache_dir)
    manifest = read_manifest(manifest_path)
    job_dir = manifest_path.parent
    table = pd.read_csv(job_dir / "tasks.csv", dtype={"key": str})
    receipts = read_receipts(job_dir)
    receipted = set(receipts["key"]) if not receipts.empty else set()
    missing, mismatched = [], []
    for key in table["key"]:
        record_path = cache_dir / key[:2] / key / "record.json"
        if not (record_path.is_file() and (record_path.parent / "predictions.npz").is_file()):
            missing.append(key)
            continue
        record = json.loads(record_path.read_text(encoding="utf-8"))
        payload = record.get("payload", {})
        if (record.get("key") != key or payload.get("code_sha256") != manifest["training_code_sha256"]
                or payload.get("versions") != manifest["versions"] or record.get("device") != "cpu"):
            mismatched.append(key)
    unreceipted = sorted(set(table["key"]) - receipted - set(missing))
    hosts = sorted(set(receipts["host"])) if not receipts.empty else []
    models = sorted(set(receipts["cpu_model"])) if not receipts.empty else []
    produced = receipts.loc[~receipts["from_cache"].astype(bool)] if not receipts.empty else receipts
    report = {
        "collected_at_utc": _now(),
        "stage": manifest["stage"],
        "tasks": int(len(table)),
        "present": int(len(table) - len(missing)),
        "missing": missing,
        "mismatched": mismatched,
        "without_receipt": unreceipted,
        "fits_produced": int(len(produced)),
        "fit_hours": float(produced["fit_seconds"].sum() / 3600) if len(produced) else 0.0,
        "hosts": hosts,
        "cpu_models": models,
        "complete": not missing and not mismatched and not unreceipted,
    }
    (job_dir / "collect.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Slurm array script
# ---------------------------------------------------------------------------


def code_snapshot_id(manifest: Mapping[str, Any]) -> str:
    """Short identifier of the code a manifest was planned with (its cluster snapshot folder)."""
    blob = json.dumps({"modules": manifest["code_sha256"], "training": manifest["training_code_sha256"]}, sort_keys=True)
    return sha256(blob.encode("utf-8")).hexdigest()[:12]


def write_array_script(
    job_dir: Path,
    *,
    cluster_code: str,
    cluster_root: str,
    cluster_job_dir: str,
    cluster_python: str,
    shards: int,
    concurrency: int = 43,
    hours: int = 8,
    memory: str = "32G",
    constraint: str | None = "zen2",
    account: str = "kcl",
    dependency: str | None = None,
) -> Path:
    """The ``sbatch`` array script that runs every shard on the cluster (16 cores per fit).

    ``cluster_code`` is the immutable code snapshot the manifest was planned with, so later
    code changes never alter a queued shard; ``cluster_root`` is the study namespace.
    """
    job_dir = Path(job_dir)
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name=p4-{job_dir.name}",
        f"#SBATCH --account={account}",
        "#SBATCH --partition=cpu",
        *([f"#SBATCH --constraint={constraint}"] if constraint else []),
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        "#SBATCH --cpus-per-task=16",
        f"#SBATCH --mem={memory}",
        f"#SBATCH --time={hours:02d}:00:00",
        f"#SBATCH --array=0-{shards - 1}%{concurrency}",
        *([f"#SBATCH --dependency={dependency}"] if dependency else []),
        f"#SBATCH --output={cluster_job_dir}/logs/%A_%a.out",
        "set -uo pipefail",
        "umask 077",
        f"export PYTHONPATH={cluster_code}/src",
        "export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK",
        "export PYTHONIOENCODING=utf-8 MPLBACKEND=Agg",
        f"cd {cluster_code}",
        f"{cluster_python} scripts/run_paper4_segment_pooling.py fit-shard --root {cluster_root} --job-dir {cluster_job_dir} "
        "--shard $SLURM_ARRAY_TASK_ID",
    ]
    (job_dir / "logs").mkdir(parents=True, exist_ok=True)
    path = job_dir / "array.sbatch"
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))  # LF line endings for bash
    return path
