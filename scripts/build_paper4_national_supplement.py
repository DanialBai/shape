"""Laptop stages of the supplementary national analyses of Paper 4 (registration of 2026-12-23).

``part-a`` computes the analyses of the frozen forecasts (registration §4). ``freeze`` records the forecasts of
the new fits before any of them is compared with a later rating, and ``evaluate`` computes the quantities of
registration §6. Every stage first verifies the frozen national study, reads the later ratings from the stored
cache of the one-time unsealing and decrypts nothing. Each stage appends an event to the supplement's own
ledger; the national ledger and every file under the national folder stay as they are.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from property_energy.external_validation.prepare import digest  # noqa: E402
from property_energy.national_validation import ledger  # noqa: E402
from property_energy.national_validation import supplement_engine as engine  # noqa: E402
from property_energy.national_validation import supplement_part_a as part_a  # noqa: E402
from property_energy.national_validation.evaluation import DRAWS  # noqa: E402

NATIONAL = ROOT / "outputs" / "paper4_national_20261121"
OUT = ROOT / "outputs" / "paper4_national_supplement_20261223"
CLASSES = ROOT / "outputs" / "paper4_national_urban_rural_20261207" / "authority_classes.csv"
SPEC = ROOT / "docs" / "superpowers" / "specs" / "2026-12-23-paper4-national-own-borrowed-shared-registration.md"
SOURCE = ROOT / "src" / "property_energy" / "national_validation"


def disable_power_throttling() -> None:
    """Keep Windows from confining a long run to the efficiency cores. Thread counts and results are unaffected."""
    if sys.platform != "win32":
        return
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.SetProcessInformation.restype = wintypes.BOOL
    state = State(1, 1, 0)
    kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state))


def national_state() -> dict:
    """Hashes that show the national study untouched before and after a stage."""
    names = ("freeze.json", "ledger.json", "test_access.json", "results/summary.json", "private/test_quality.parquet")
    return {name: digest(NATIONAL / name) for name in names}


def write_tables(folder: Path, tables: dict[str, pd.DataFrame]) -> dict[str, str]:
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, table in tables.items():
        path = folder / f"{name}.csv"
        payload = table.to_csv(index=False, lineterminator="\n", float_format="%.10g").encode("utf-8")
        if path.exists() and path.read_bytes() != payload:
            raise SystemExit(f"{path.name} exists with other content; a stage never overwrites its results")
        path.write_bytes(payload)
        hashes[path.name] = digest(path)
    return hashes


def stage_part_a(draws: int) -> None:
    folder = OUT / "part_a"
    if (folder / "manifest.json").exists():
        raise SystemExit("Part A has been computed; its results are not overwritten")
    before = national_state()
    inputs = part_a.load_inputs(NATIONAL, OUT / "tables", CLASSES)
    rows = engine.load_rows(NATIONAL)
    tables = part_a.run(rows, inputs["catalogue"], inputs["preparation"], inputs["selection"], inputs["classes"],
                        inputs["sets"], draws=draws)
    results = tables.pop("_results")
    reproduction = {family: engine.reproduce(NATIONAL, results, inputs["sets"], tenths=engine.TENTHS,
                                             thresholds=engine.THRESHOLDS, family=family) for family in part_a.FAMILIES}
    if national_state() != before:
        raise SystemExit("A file of the national study changed during the run")
    hashes = write_tables(folder, tables)
    manifest = {"stage": "part_a", "registration": SPEC.name, "registration_sha256": digest(SPEC), "draws": draws,
                "computed_utc": datetime.now(timezone.utc).isoformat(), "files": hashes, "reproduction": reproduction,
                "national_state": before, "tables_manifest_sha256": digest(OUT / "tables" / "manifest.json"),
                "rural_urban_classes_sha256": digest(CLASSES),
                "code_sha256": {name: digest(SOURCE / name) for name in ("supplement_engine.py", "supplement_part_a.py")},
                "script_sha256": digest(Path(__file__)), "status": "computed after the later ratings had been read; no "
                "registered verdict", "later_ratings": "stored cache of the unsealing of 2026-11-22; nothing decrypted"}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    ledger.append(OUT / "ledger.json", "part_a", {"manifest_sha256": digest(folder / "manifest.json"), "draws": draws,
                                                  "reproduction": reproduction})
    print(json.dumps({"files": len(hashes), "reproduction": reproduction}, indent=2))


CRITERIA = {
    "S1": "pooled model without own records minus local model, listed later E-G homes: 95% interval above zero",
    "S2": "shared model minus pooled model without own records: 95% interval within one home per 100 listed homes",
    "S3": "nearest-stock donor's model minus local model: 95% interval below zero",
    "setting": "CatBoost, the 307 authorities of N1, 10% capacity, later SAP below 55; registered resampling",
}


def verified_exports() -> dict:
    """The export of the new forecasts, after every file is checked against its manifest."""
    exports = OUT / "exports"
    manifest = json.loads((exports / "manifest.json").read_text(encoding="utf-8"))
    for name, checksum in manifest["files"].items():
        if digest(exports / name) != checksum:
            raise SystemExit(f"{name} differs from the export manifest")
    tables = json.loads((OUT / "tables" / "manifest.json").read_text(encoding="utf-8"))
    if manifest["tables_manifest_sha256"] != digest(OUT / "tables" / "manifest.json") or any(
            manifest["files"][f"tables/{name}"] != checksum for name, checksum in tables["files"].items()):
        raise SystemExit("The export was made from other tables than those of Part A")
    return manifest


def code_hashes() -> dict:
    names = ("supplement_engine.py", "supplement_part_a.py", "supplement_part_b.py")
    return {**{name: digest(SOURCE / name) for name in names}, "build_paper4_national_supplement.py": digest(Path(__file__))}


def stage_freeze() -> None:
    """Record the forecasts of the new fits before any of them is compared with a later rating."""
    manifest = verified_exports()
    record = {"exports": manifest["files"], "export_manifest_sha256": digest(OUT / "exports" / "manifest.json"),
              "fits": manifest["fits"], "tables_manifest_sha256": manifest["tables_manifest_sha256"],
              "registration": SPEC.name, "registration_sha256": digest(SPEC), "code_sha256": code_hashes(),
              "national_state": national_state(), "part_a_manifest_sha256": digest(OUT / "part_a" / "manifest.json"),
              "draws": DRAWS, "criteria": CRITERIA,
              "resampling": "whole building groups within authority; generator default_rng([42, crc32(authority)])"}
    path = OUT / "freeze.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if record != {key: value for key, value in existing.items() if key != "frozen_at_utc"}:
            raise SystemExit("An incompatible freeze already exists")
        print("already frozen at", existing["frozen_at_utc"])
        return
    if (OUT / "results").exists():
        raise SystemExit("Results exist without a freeze")
    record["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    ledger.append(OUT / "ledger.json", "freeze", {"freeze_sha256": digest(path), "fits": manifest["fits"],
                                                  "export_manifest_sha256": record["export_manifest_sha256"]})
    print("frozen at", record["frozen_at_utc"], "fits", manifest["fits"])


def stage_evaluate(draws: int) -> None:
    """The quantities of registration §6, from the frozen forecasts of the new fits."""
    import numpy as np

    from property_energy.national_validation import supplement_part_b as part_b

    folder = OUT / "results"
    if (folder / "manifest.json").exists():
        raise SystemExit("Part B has been evaluated; its results are not overwritten")
    frozen = json.loads((OUT / "freeze.json").read_text(encoding="utf-8"))
    manifest = verified_exports()
    if manifest["files"] != frozen["exports"] or code_hashes() != frozen["code_sha256"] or digest(SPEC) != frozen["registration_sha256"]:
        raise SystemExit("Forecasts, code or registration differ from the freeze")
    before = national_state()
    if before != frozen["national_state"]:
        raise SystemExit("The national study differs from its state at the freeze")
    exports = OUT / "exports"
    inputs = part_a.load_inputs(NATIONAL, OUT / "tables", CLASSES)
    rows = engine.load_rows(NATIONAL)
    index = json.loads((exports / "donor_index.json").read_text(encoding="utf-8"))
    forecasts = pd.read_parquet(exports / "forecasts.parquet")
    matrices = {family: np.load(exports / f"donor_{family}.npy", mmap_mode="r") for family in part_b.FAMILIES}
    if any(matrix.shape != (len(index["donors"]), len(forecasts)) for matrix in matrices.values()) or index["rows"] != len(forecasts):
        raise SystemExit("The donor forecasts do not match the export")
    tables = {"authorities": inputs["catalogue"],
              **{name: pd.read_csv(OUT / "tables" / f"{name}.csv", keep_default_na=False) for name in ("donors", "pools", "stock_profile")}}
    full = int(inputs["selection"]["shared"]["catboost"]["fit_rows"])
    registered = [name for family in part_b.FAMILIES for name in (f"{family}_global", f"{family}_partial", f"{family}_shared")]
    local = sorted(inputs["catalogue"].loc[inputs["catalogue"]["local_model"], "authority"])
    check = engine.evaluate(rows, ["carry_sap", *registered], local, tenths=engine.TENTHS, thresholds=engine.THRESHOLDS, draws=draws)
    reproduction = {family: engine.reproduce(NATIONAL, check, inputs["sets"], tenths=engine.TENTHS,
                                             thresholds=engine.THRESHOLDS, family=family) for family in part_b.FAMILIES}
    del check
    out = part_b.run(rows, forecasts, matrices, index["donors"], tables, inputs["sets"], full, draws=draws)
    summary = out.pop("_summary")
    if national_state() != before:
        raise SystemExit("A file of the national study changed during the run")
    hashes = write_tables(folder, out)
    summary.update({"draws": draws, "reproduction": reproduction, "freeze_sha256": digest(OUT / "freeze.json"),
                    "status": "subsequent analyses, computed after the later ratings had been read; S1 to S3 follow "
                              "criteria fixed before the models were fitted"})
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result = {"stage": "evaluation", "files": {**hashes, "summary.json": digest(folder / "summary.json")},
              "freeze_sha256": digest(OUT / "freeze.json"), "computed_utc": datetime.now(timezone.utc).isoformat(),
              "draws": draws, "reproduction": reproduction, "full_pool_fitting_homes": full}
    (folder / "manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    ledger.append(OUT / "ledger.json", "evaluation", {"manifest_sha256": digest(folder / "manifest.json"),
                                                      "statements": {name: value["supported"] for name, value in summary["statements"].items()}})
    print(json.dumps(summary["statements"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("part-a").add_argument("--draws", type=int, default=DRAWS)
    stages.add_parser("freeze")
    stages.add_parser("evaluate").add_argument("--draws", type=int, default=DRAWS)
    args = parser.parse_args()
    disable_power_throttling()
    if args.stage == "part-a":
        stage_part_a(args.draws)
    elif args.stage == "freeze":
        stage_freeze()
    else:
        stage_evaluate(args.draws)


if __name__ == "__main__":
    main()
