from __future__ import annotations

# ruff: noqa: E402 -- repository entry points add the local src tree first.

import argparse
import os
from collections.abc import Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from property_energy.modeling import paper4_design as design
from property_energy.modeling import paper4_runner as runner

STAGES = ("preflight", "reproduce", "pilot", "pilot-refit", "device-check", "device-check-arm", "record-tests",
          "pilot-report", "develop-read", "build-x2-labels", "plan-shards", "fit-shard", "collect-shards",
          "assemble", "develop", "explore-summary", "rule", "freeze", "authorise-unseal", "unseal", "evaluate",
          "confirmation-report", *runner.LATER_STAGES)


# Long laptop stages opt out of Windows power throttling (it changes core placement only, never a result).
FITTING_STAGES = ("reproduce", "pilot", "pilot-refit", "device-check", "device-check-arm", "fit-shard", "develop-read",
                  "build-x2-labels", "assemble", "develop", "explore-summary", "freeze", "evaluate", "confirmation-report")
CLUSTER_BASE = os.environ.get("SHAPE_CLUSTER_BASE", str(PROJECT_ROOT.parent))
CLUSTER_ROOT = os.environ.get("SHAPE_CLUSTER_STUDY", str(design.STUDY_ROOT))
CLUSTER_PYTHON = os.environ.get("CES_PYTHON", "python")


def _job_dir(root: Path, args: argparse.Namespace) -> Path:
    if args.job_dir is not None:
        return args.job_dir if args.job_dir.is_absolute() else PROJECT_ROOT / args.job_dir
    return Path(root) / "hpc" / args.dispatch_stage


def pilot_key_check(root: Path, job_dir: Path) -> dict[str, int]:
    """Planned pilot keys against the laptop pilot's arm index (fitted entries only)."""
    import pandas as pd

    index = pd.read_csv(Path(root) / "pilot" / "arm_index.csv", dtype=str, keep_default_na=False)
    fitted = set(index.loc[index.get("derived_from", "").astype(str).eq(""), "key"])
    planned = set(pd.read_csv(job_dir / "tasks.csv", dtype={"key": str})["key"])
    return {"planned": len(planned), "pilot_fitted": len(fitted), "common": len(planned & fitted),
            "planned_only": len(planned - fitted), "pilot_only": len(fitted - planned)}


def _list(value: str | None) -> list[str] | None:
    return None if value is None else [item.strip() for item in value.split(",") if item.strip()]


def disable_power_throttling() -> str:
    """Opt this process out of Windows execution-speed power throttling.

    Windows may confine a background process to its efficiency cores; on
    2026-11-14 this slowed the pilot about fourfold. Every adapter fixes its
    thread count, so core placement changes no prediction.
    """
    if sys.platform != "win32":
        return "power throttling: not Windows"
    import ctypes
    from ctypes import wintypes

    class PowerThrottlingState(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.SetProcessInformation.restype = wintypes.BOOL
    state = PowerThrottlingState(1, 1, 0)  # version 1; control execution speed; throttling off
    if kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)):
        return "power throttling: disabled for this process"
    return f"power throttling: unchanged (Windows error {ctypes.get_last_error()})"


def record_tests(root: Path, *, paper4_only: bool, folder: str = "pilot") -> Path:
    """Run the test suite (or the Paper 4 tests) and record its summary (C1; registration §13 before outcome reads)."""
    files = sorted(str(path.relative_to(PROJECT_ROOT).as_posix()) for path in (PROJECT_ROOT / "tests").glob("test_modeling_paper4_*.py"))
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--basetemp=outputs/pt", *(files if paper4_only else [])]
    completed = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    summary = next((line for line in reversed(lines) if re.search(r"\d+ (passed|failed)", line)), "")
    counts = {name: int(value) for value, name in re.findall(r"(\d+) (passed|failed|errors?|skipped)", summary)}
    record = {
        "recorded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scope": "Paper 4 tests" if paper4_only else "full suite",
        "command": " ".join(["python", *command[1:]]),
        "returncode": completed.returncode,
        "summary": summary,
        "passed": counts.get("passed", 0),
        "failed": counts.get("failed", 0),
        "errors": counts.get("error", 0) + counts.get("errors", 0),
        "skipped": counts.get("skipped", 0),
    }
    path = Path(root) / folder / "test_record.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Paper 4 segment pooling study (registration 2026-11-14; gate decision 2026-11-15, §16)."
    )
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--root", type=Path, default=design.STUDY_ROOT)
    parser.add_argument("--cities", help="comma-separated city slugs (pilot)")
    parser.add_argument("--folds", help="comma-separated folds (pilot)")
    parser.add_argument("--schemes", help="comma-separated schemes (pilot)")
    parser.add_argument("--arms", help="comma-separated arms (pilot)")
    parser.add_argument("--families", help="comma-separated families (reproduce, pilot)")
    parser.add_argument("--stop-after", type=int, help="stop deliberately after this many new fits (pilot)")
    parser.add_argument("--paper4-tests-only", action="store_true", help="record only the Paper 4 tests (record-tests)")
    parser.add_argument("--record-folder", default="pilot", help="study sub-folder of test_record.json (record-tests)")
    parser.add_argument("--dispatch-stage", default="pilot", help="stage whose fits are dispatched (plan-shards, assemble)")
    parser.add_argument("--job-dir", type=Path, help="dispatch job folder (default <root>/hpc/<dispatch stage>)")
    parser.add_argument("--shard", type=int, help="shard number (fit-shard)")
    parser.add_argument("--cache-dir", type=Path, help="fit cache for dispatched fits (default <root>/cache_hpc)")
    parser.add_argument("--shard-hours", type=float, default=3.0, help="target cluster hours per shard (plan-shards)")
    parser.add_argument("--speed-factors", help="JSON object: cluster/laptop time ratio per family (plan-shards)")
    parser.add_argument("--concurrency", type=int, default=43, help="concurrent array tasks (plan-shards)")
    parser.add_argument("--hours", type=int, default=8, help="wall-time limit per array task (plan-shards)")
    parser.add_argument("--constraint", default="zen2", help="Slurm node feature, or '' for none (plan-shards)")
    parser.add_argument("--dependency", help="Slurm dependency of the array, e.g. afterany:<job id> (plan-shards)")
    parser.add_argument("--confirmation", help="the author's confirmation of the unsealing, quoted verbatim (authorise-unseal)")
    args = parser.parse_args(argv)
    if args.stage in runner.LATER_STAGES:
        runner.refuse_later_stage(args.stage)
    if args.stage in FITTING_STAGES:
        print(disable_power_throttling(), file=sys.stderr, flush=True)
    if args.stage == "preflight":
        print(runner.stage_preflight(args.root))
    elif args.stage == "reproduce":
        families = _list(args.families) or list(design.FAMILIES)
        print(runner.stage_reproduce(args.root, families=families))
    elif args.stage == "pilot":
        kwargs = {}
        if args.cities:
            kwargs["cities"] = _list(args.cities)
        if args.folds:
            kwargs["folds"] = [int(value) for value in _list(args.folds)]
        if args.schemes:
            kwargs["schemes"] = _list(args.schemes)
        if args.arms:
            kwargs["arms"] = _list(args.arms)
        if args.families:
            kwargs["families"] = _list(args.families)
        print(runner.stage_pilot(args.root, stop_after=args.stop_after, **kwargs))
    elif args.stage == "pilot-refit":
        print(runner.determinism_check(args.root))
    elif args.stage == "device-check":
        print(runner.device_check(args.root))
    elif args.stage == "device-check-arm":
        print(runner.device_check_arm(args.root))
    elif args.stage == "record-tests":
        path = record_tests(args.root, paper4_only=args.paper4_tests_only, folder=args.record_folder)
        print(path, json.loads(path.read_text(encoding="utf-8"))["summary"])
    elif args.stage == "pilot-report":
        from property_energy.modeling import paper4_analysis as analysis

        print(analysis.write_pilot_report(args.root))
    elif args.stage == "develop-read":
        print(runner.stage_develop_read(args.root))
    elif args.stage == "build-x2-labels":
        from property_energy.modeling import paper4_learned as learned

        print(learned.build_labels(args.root))
    elif args.stage in ("assemble", "develop", "rule"):
        from property_energy.modeling import paper4_develop as develop

        if args.stage == "assemble":
            print(develop.assemble(args.root, args.dispatch_stage, cache_dir=args.cache_dir))
        elif args.stage == "develop":
            print(develop.development_analysis(args.root, cache_dir=args.cache_dir))
            print(develop.write_development_report(args.root))
        else:
            print(develop.freeze_rule(args.root))
    elif args.stage == "explore-summary":
        from property_energy.modeling import paper4_develop as develop

        print(develop.exploratory_analysis(args.root, cache_dir=args.cache_dir))
        if (Path(args.root) / "develop" / "development_summary.json").exists():
            print(develop.write_development_report(args.root))
    elif args.stage in ("freeze", "authorise-unseal", "unseal", "evaluate"):
        from property_energy.modeling import paper4_confirm as confirm

        if args.stage == "freeze":
            print(confirm.freeze(args.root, cache_dir=args.cache_dir))
        elif args.stage == "authorise-unseal":
            if not args.confirmation:
                parser.error("authorise-unseal needs --confirmation with the author's words")
            print(confirm.authorise_unseal(args.root, args.confirmation))
        elif args.stage == "unseal":
            print(confirm.stage_unseal(args.root))
        else:
            print(confirm.evaluate(args.root, cache_dir=args.cache_dir))
    elif args.stage == "confirmation-report":
        from property_energy.modeling import paper4_confirm_report as confirm_report

        print(confirm_report.write_confirmation_report(args.root))
    elif args.stage in ("plan-shards", "fit-shard", "collect-shards"):
        from property_energy.modeling import paper4_dispatch as dispatch

        job_dir = _job_dir(args.root, args)
        cache_dir = args.cache_dir or Path(args.root) / "cache_hpc"
        if args.stage == "plan-shards":
            projection = json.loads((Path(args.root) / "pilot" / "projection.json").read_text(encoding="utf-8"))
            speed = json.loads(args.speed_factors) if args.speed_factors else None
            manifest = dispatch.plan_shards(args.root, args.dispatch_stage, job_dir, shard_seconds=args.shard_hours * 3600,
                                            time_model=projection["time_model"], speed_factors=speed)
            record = json.loads(manifest.read_text(encoding="utf-8"))
            snapshot = dispatch.code_snapshot_id(record)
            cluster_job_dir = f"{CLUSTER_ROOT}/{job_dir.resolve().relative_to(Path(args.root).resolve()).as_posix()}"
            script = dispatch.write_array_script(
                job_dir, cluster_code=f"{CLUSTER_BASE}/code/{snapshot}", cluster_root=CLUSTER_ROOT,
                cluster_job_dir=cluster_job_dir, cluster_python=CLUSTER_PYTHON, shards=record["shards"],
                concurrency=args.concurrency, hours=args.hours, constraint=args.constraint or None,
                dependency=args.dependency,
            )
            print(manifest, script, "code snapshot", snapshot)
            print({name: record[name] for name in ("tasks", "derived_tasks", "shards", "shard_seconds_max", "estimated_seconds_total")})
            if args.dispatch_stage == "pilot":
                print("pilot key check:", pilot_key_check(args.root, job_dir))
        elif args.stage == "fit-shard":
            if args.shard is None:
                parser.error("fit-shard needs --shard")
            print(json.dumps(dispatch.run_shard(args.root, job_dir / "manifest.json", args.shard, cache_dir=cache_dir), indent=1))
        else:
            report = dispatch.collect_shards(job_dir / "manifest.json", cache_dir=cache_dir)
            print(json.dumps({name: (value if not isinstance(value, list) else len(value)) for name, value in report.items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
