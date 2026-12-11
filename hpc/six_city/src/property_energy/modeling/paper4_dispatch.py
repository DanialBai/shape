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

SCHEMA_VERSION = "paper4_dispatch_v1"
TASK_FIELDS: tuple[str, ...] = ("city", "target", "fold", "family", "scheme", "segment", "arm", "w")
CODE_MODULES: tuple[str, ...] = ("paper4_design", "paper4_training", "paper4_runner", "paper4_dispatch")
DISPATCH_STAGES: tuple[str, ...] = ("pilot",)
DEFAULT_SPEED_FACTOR = 1.5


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
    evaluation_ids: pd.Index | None = None
    key: str | None = field(default=None)

    def cache_key(self) -> str:
        if self.request is None:
            raise ValueError("a derived task has no fit request")
        if self.key is None:
            self.key = self.request.cache_key()
        return self.key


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
    root = Path(root)
    spec = CITY_BY_SLUG[city]
    rows = runner.load_rows(root, spec)
    rows = rows.loc[rows["role"].eq(design.DEVELOPMENT)].reset_index(drop=True)
    rows["tuning"] = rows["tuning"].astype(str).str.casefold().eq("true")
    rows["fold"] = rows["fold"].astype(int)
    features = runner.load_features(root, spec)
    outcomes = runner.read_outcomes(root, stage=stage, city=spec, rows=rows)
    segment_tables = runner.load_segments(root, spec)
    for target in targets:
        values = outcomes[target]
        for fold in folds:
            roles = design.fold_roles(rows, fold)
            fit_rows = rows.loc[roles["fitting"]].reset_index(drop=True)
            dev_rows = rows.loc[roles["development"]].reset_index(drop=True)
            eval_rows = rows.loc[roles["evaluation"]].reset_index(drop=True)
            fit_x = features.loc[fit_rows["split_row_id"]]
            fit_y = values.loc[fit_rows["split_row_id"]].to_numpy()
            dev_x = features.loc[dev_rows["split_row_id"]]
            dev_y = values.loc[dev_rows["split_row_id"]].to_numpy()
            eval_x = features.loc[eval_rows["split_row_id"]]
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
# Stage scopes
# ---------------------------------------------------------------------------


def stage_scope(stage: str) -> dict[str, Any]:
    """The registered fits a dispatch stage covers (only authorised stages)."""
    if stage not in DISPATCH_STAGES or stage not in runner.AUTHORISED_STAGES:
        raise PermissionError(f"stage {stage!r} is not authorised for dispatch")
    if stage == "pilot":
        return {
            "cities": list(design.PILOT_CITY_SLUGS),
            "targets": list(design.PILOT_TARGETS),
            "folds": list(range(design.FOLDS)),
            "families": list(design.FAMILIES),
            "schemes": list(design.PILOT_SCHEMES),
            "arms_by_scheme": {scheme: list(arms) for scheme, arms in design.PILOT_ARMS.items()},
        }
    raise PermissionError(f"stage {stage!r} has no dispatch scope")  # pragma: no cover


def stage_tasks(root: Path, stage: str, scope: Mapping[str, Any], *,
                only: Mapping[str, Iterable[tuple[str, int, str]]] | None = None) -> Iterator[Task]:
    """All tasks of ``scope``; ``only`` restricts each city to (target, fold, family) combinations."""
    for city in scope["cities"]:
        combos = None if only is None else set(only.get(city, ()))
        if combos is not None and not combos:
            continue
        targets = [t for t in scope["targets"] if combos is None or any(c[0] == t for c in combos)]
        folds = [f for f in scope["folds"] if combos is None or any(c[1] == f for c in combos)]
        families = [m for m in scope["families"] if combos is None or any(c[2] == m for c in combos)]
        for task in fold_tasks(root, stage=stage, city=city, targets=targets, folds=folds, families=families,
                               schemes=scope["schemes"], arms_by_scheme=scope["arms_by_scheme"]):
            if combos is None or (task.entry["target"], int(task.entry["fold"]), task.entry["family"]) in combos:
                yield task


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def code_hashes() -> dict[str, str]:
    package = Path(training.__file__).resolve().parent
    return {name: sha256_file(package / f"{name}.py") for name in CODE_MODULES}


def input_hashes(root: Path, stage: str, cities: Iterable[str]) -> dict[str, str]:
    root = Path(root)
    hashes = {"preflight/preflight_record.json": sha256_file(root / "preflight" / "preflight_record.json")}
    for city in cities:
        hashes[f"outcomes/{stage}/{city}.pkl"] = sha256_file(runner._outcome_cache(root, stage, CITY_BY_SLUG[city]))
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
            **{name: task.entry[name] for name in TASK_FIELDS},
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
        "inputs": input_hashes(root, stage, scope["cities"]),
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
    if input_hashes(root, manifest["stage"], manifest["scope"]["cities"]) != manifest["inputs"]:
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
        only.setdefault(item.city, set()).add((item.target, int(item.fold), item.family))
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
            **{name: task.entry[name] for name in TASK_FIELDS},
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


def write_array_script(
    job_dir: Path,
    *,
    cluster_repo: str,
    cluster_python: str,
    shards: int,
    concurrency: int = 43,
    hours: int = 8,
    memory: str = "32G",
    constraint: str | None = "zen2",
    account: str = "kcl",
) -> Path:
    """The ``sbatch`` array script that runs every shard on the cluster (16 cores per fit)."""
    job_dir = Path(job_dir)
    relative = job_dir.relative_to(design.REPOSITORY_ROOT).as_posix() if job_dir.is_absolute() else job_dir.as_posix()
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
        f"#SBATCH --output={cluster_repo}/{relative}/logs/%A_%a.out",
        "set -uo pipefail",
        "umask 077",
        f"export PYTHONPATH={cluster_repo}/src",
        "export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK",
        "export PYTHONIOENCODING=utf-8 MPLBACKEND=Agg",
        f"cd {cluster_repo}",
        f"{cluster_python} scripts/run_paper4_segment_pooling.py fit-shard --job-dir {relative} --shard $SLURM_ARRAY_TASK_ID",
    ]
    (job_dir / "logs").mkdir(parents=True, exist_ok=True)
    path = job_dir / "array.sbatch"
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))  # LF line endings for bash
    return path
