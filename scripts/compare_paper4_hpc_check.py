"""Compare the Paper 4 HPC reproduce checks (plan 2026-11-15, Phase 2) with each other and with the laptop.

Usage: python scripts/compare_paper4_hpc_check.py [hpc_check_dir]

``hpc_check_dir`` (default ``outputs/paper4_segment_pooling_20261114/hpc_check``) holds one
folder per cluster run (``a1_<node type>_<job id>``) with the run's ``reproduce/record.json``
and ``cache/``. The script reads no outcome. It reports:

- A1: the registered reproduce result of each cluster run (WP1 within 1e-9), reported only;
- cache-key parity: every cluster key equals the laptop key of the same family and target;
- A2: agreement of every candidate's predictions between cluster runs on different node types;
- cross-platform identity with the laptop cache (informative) and the cluster/laptop speed factors.

A2 requires bit identity, except for Random Forest. scikit-learn's forest ``predict``
adds the trees' outputs from worker threads in completion order, so two fits on the
same machine already differ in the last bits (Phase 1, 2026-11-15). For Random Forest,
A2 requires the same selected candidate and differences within the registered
reproduction tolerance (1e-9).

It writes ``comparison.json`` in ``hpc_check_dir``.
"""

from __future__ import annotations

import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from property_energy.modeling import paper4_design as design
from property_energy.modeling import paper4_training as training


SUMMATION_ORDER_FAMILIES = {"random_forest": 1e-9}


def _record(root: Path) -> dict:
    return json.loads((root / "reproduce" / "record.json").read_text(encoding="utf-8"))


def a2_agrees(family: str, comparison: dict) -> bool:
    """A2: bit identity, or for Random Forest the same selection within the registered 1e-9."""
    if comparison.get("missing"):
        return False
    if comparison["identical"]:
        return True
    tolerance = SUMMATION_ORDER_FAMILIES.get(family)
    return tolerance is not None and comparison["same_selection"] and comparison["max_abs_difference"] <= tolerance


def _by_cell(record: dict) -> dict[tuple[str, str], dict]:
    return {(item["family"], item["target"]): item for item in record["results"]}


def compare_results(left: training.FitResult, right: training.FitResult) -> dict:
    """Bit identity and largest absolute difference over every candidate's predictions."""
    identical = len(left.candidates) == len(right.candidates) and left.selected == right.selected
    largest = 0.0
    for first, second in zip(left.candidates, right.candidates):
        for name, values in first.predictions.items():
            other = second.predictions[name]
            identical = identical and np.array_equal(values, other)
            if len(values):
                largest = max(largest, float(np.max(np.abs(values - other))))
    return {"identical": bool(identical), "max_abs_difference": largest, "same_selection": left.selected == right.selected}


def main(argv: list[str]) -> int:
    check_dir = Path(argv[1]) if len(argv) > 1 else design.STUDY_ROOT / "hpc_check"
    runs = sorted(path for path in check_dir.glob("a1_*") if (path / "reproduce" / "record.json").exists())
    if not runs:
        raise SystemExit(f"no cluster runs under {check_dir}")
    laptop_record = _record(design.STUDY_ROOT)
    laptop = _by_cell(laptop_record)
    report: dict = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "laptop_record_created_at_utc": laptop_record["created_at_utc"],
        "runs": {},
        "a2_between_runs": {},
        "cross_platform": {},
    }
    cluster: dict[str, dict] = {}
    for run in runs:
        record = _record(run)
        cells = _by_cell(record)
        cluster[run.name] = cells
        report["runs"][run.name] = {
            "a1_passed": record["passed"],
            "versions_match_laptop": record["versions"] == laptop_record["versions"],
            "code_matches_laptop": record["training_code_sha256"] == laptop_record["training_code_sha256"],
            "cells": {
                f"{family}/{target}": {
                    "a1_passed": item["passed"],
                    "validation_max_abs_gap": item["validation_max_abs_gap"],
                    "test_max_abs_gap": item["test_max_abs_gap"],
                    "development_mae_gap": item["development_mae_gap"],
                    "same_selected_params": item["selected_params"] == item["stored_params"],
                    "key_matches_laptop": item["cache_key"] == laptop[(family, target)]["cache_key"],
                    "fit_seconds": item["fit_seconds"],
                    "speed_factor_vs_laptop": item["fit_seconds"] / laptop[(family, target)]["fit_seconds"],
                }
                for (family, target), item in cells.items()
            },
        }
        laptop_cache = design.STUDY_ROOT / "cache"
        report["cross_platform"][run.name] = {}
        for (family, target), item in cells.items():
            mine = training.load_result(run / "cache", item["cache_key"])
            theirs = training.load_result(laptop_cache, laptop[(family, target)]["cache_key"])
            report["cross_platform"][run.name][f"{family}/{target}"] = (
                compare_results(mine, theirs) if mine is not None and theirs is not None else {"missing": True}
            )
    for first, second in itertools.combinations(runs, 2):
        pair = f"{first.name}|{second.name}"
        report["a2_between_runs"][pair] = {}
        for (family, target), item in cluster[first.name].items():
            other = cluster[second.name][(family, target)]
            left = training.load_result(first / "cache", item["cache_key"])
            right = training.load_result(second / "cache", other["cache_key"])
            comparison = compare_results(left, right) if left is not None and right is not None else {"missing": True}
            comparison["a2_agrees"] = a2_agrees(family, comparison)
            report["a2_between_runs"][pair][f"{family}/{target}"] = comparison
    (check_dir / "comparison.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    for name, run in report["runs"].items():
        print(f"{name}: A1 passed={run['a1_passed']} versions={run['versions_match_laptop']} code={run['code_matches_laptop']}")
        for cell, values in run["cells"].items():
            print(
                f"  {cell:22s} A1={values['a1_passed']!s:5s} val={values['validation_max_abs_gap']:.1e} "
                f"test={values['test_max_abs_gap']:.1e} key={values['key_matches_laptop']!s:5s} "
                f"x{values['speed_factor_vs_laptop']:.2f} laptop time"
            )
    for pair, cells in report["a2_between_runs"].items():
        identical = [values.get("identical", False) for values in cells.values()]
        agrees = [values["a2_agrees"] for values in cells.values()]
        print(f"A2 {pair}: {sum(agrees)}/{len(agrees)} agree ({sum(identical)} bit-identical)")
        for cell, values in cells.items():
            if not values.get("identical", False):
                print(f"  {cell}: {values}")
    for name, cells in report["cross_platform"].items():
        flags = [values.get("identical", False) for values in cells.values()]
        print(f"cross-platform {name} vs laptop: {sum(flags)}/{len(flags)} bit-identical")
        for cell, values in cells.items():
            if not values.get("identical", False):
                print(f"  {cell}: max abs difference {values.get('max_abs_difference')}, same selection {values.get('same_selection')}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv))
