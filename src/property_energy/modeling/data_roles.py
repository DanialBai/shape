from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import shutil
from typing import Any
from uuid import uuid4

import pandas as pd

from property_energy.data_prep.config import SplitRules
from property_energy.data_prep.reporting import (
    MAJOR_CATEGORY_MIN_PROPORTION,
    sha256_file,
    validate_prepared_data,
)
from property_energy.data_prep.splitting import assign_building_groups
from property_energy.modeling.protocol import (
    FOUNDATION_VERSION,
    VALIDATION_RATIOS,
    VALIDATION_ROLES,
    WESTMINSTER_CITY_CODE,
)
from property_energy.modeling.provenance import artifact_provenance


@dataclass(frozen=True)
class ValidationAllocation:
    manifest: pd.DataFrame
    objective: float
    audit: dict[str, Any]


@dataclass(frozen=True)
class ProtocolArtifacts:
    protocol_dir: Path
    train_registry_path: Path
    validation_registry_path: Path
    protocol_hash: str


def _split_row_id(city_code: str, certificate_number: str) -> str:
    payload = f"{city_code}|{certificate_number}".encode("utf-8")
    return sha256(payload).hexdigest()


def build_row_registry(
    model_frame: pd.DataFrame,
    manifest: pd.DataFrame,
    *,
    split: str,
    city_code: str,
) -> pd.DataFrame:
    audit = manifest.loc[manifest["split"].eq(split)].reset_index(drop=True)
    if len(audit) != len(model_frame):
        raise ValueError(
            f"{split} row count mismatch: workbook={len(model_frame)} "
            f"manifest={len(audit)}"
        )
    required = {
        "certificate_number",
        "dwelling_key",
        "building_group_key",
        "split",
    }
    missing = sorted(required - set(audit.columns))
    if missing:
        raise ValueError("Missing registry columns: " + ", ".join(missing))
    result = pd.DataFrame(
        {
            "split_row_id": [
                _split_row_id(city_code, str(value))
                for value in audit["certificate_number"]
            ],
            "city_code": city_code,
            "split": split,
            "workbook_row": range(len(audit)),
            "certificate_number": audit["certificate_number"].astype(str),
            "dwelling_key": audit["dwelling_key"].astype(str),
            "building_group_key": audit["building_group_key"].astype(str),
        }
    )
    if result["split_row_id"].duplicated().any():
        raise ValueError(f"{split} split_row_id values are not unique")
    return result


def _validation_split_frame(
    validation: pd.DataFrame,
    registry: pd.DataFrame,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dwelling_key": registry["dwelling_key"],
            "building_group_key": registry["building_group_key"],
            "current_energy_efficiency": validation["SAP"],
            "environment_impact_current": validation["EI"],
            "property_type": validation["PROPERTY_TYPE"],
            "construction_age_band": validation["CONSTRUCTION_AGE_BAND"],
        }
    )


def _validation_rules() -> SplitRules:
    return SplitRules(
        ratios=VALIDATION_RATIOS,
        split_names=VALIDATION_ROLES,
        seed=42,
        size_tolerance=0.005,
        target_mean_tolerance=0.5,
        category_tolerance=0.01,
    )


def _allocation_optimization_frame(split_frame: pd.DataFrame) -> pd.DataFrame:
    optimized = split_frame.copy()
    for column in ("property_type", "construction_age_band"):
        values = optimized[column].fillna("Unknown").astype(str)
        proportions = values.value_counts(normalize=True)
        major_categories = proportions[
            proportions >= MAJOR_CATEGORY_MIN_PROPORTION
        ].index
        optimized[column] = values.where(
            values.isin(major_categories),
            "__OTHER_MINOR_CATEGORY__",
        )
    return optimized


def allocate_validation(
    validation: pd.DataFrame,
    registry: pd.DataFrame,
) -> ValidationAllocation:
    if len(validation) != len(registry):
        raise ValueError("validation and registry row count mismatch")
    split_frame = _validation_split_frame(validation, registry)
    rules = _validation_rules()
    assigned = assign_building_groups(
        _allocation_optimization_frame(split_frame),
        rules,
    )
    manifest = registry.loc[
        :, ["split_row_id", "building_group_key", "workbook_row"]
    ].copy()
    manifest["allocation"] = manifest["building_group_key"].map(assigned.mapping)
    if manifest["allocation"].isna().any():
        raise ValueError("validation allocation contains unassigned rows")
    assigned_for_audit = split_frame.copy()
    assigned_for_audit["split"] = assigned_for_audit[
        "building_group_key"
    ].map(assigned.mapping)
    audit = validate_prepared_data(assigned_for_audit, rules)
    return ValidationAllocation(
        manifest=manifest,
        objective=float(assigned.objective),
        audit=audit,
    )


def _write_checksum_manifest(directory: Path) -> None:
    files = sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.name != "checksums.sha256"
    )
    lines = [f"{sha256_file(path)}  {path.name}" for path in files]
    (directory / "checksums.sha256").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _verify_protocol_artifacts(
    train_registry: pd.DataFrame,
    validation_registry: pd.DataFrame,
    allocation: ValidationAllocation,
    validation: pd.DataFrame,
) -> None:
    all_ids = pd.concat(
        [train_registry["split_row_id"], validation_registry["split_row_id"]],
        ignore_index=True,
    )
    if all_ids.duplicated().any():
        raise ValueError("split_row_id values are not unique across registries")
    if (
        allocation.manifest.groupby("building_group_key")["allocation"]
        .nunique()
        .gt(1)
        .any()
    ):
        raise ValueError("validation building groups span multiple allocations")

    assigned = _validation_split_frame(validation, validation_registry)
    assigned["split"] = allocation.manifest["allocation"].to_numpy()
    validate_prepared_data(assigned, _validation_rules())


def prepare_model_protocol(
    data_dir: Path,
    output_root: Path,
) -> ProtocolArtifacts:
    data_dir = Path(data_dir)
    output_root = Path(output_root)
    protocol_dir = output_root / "protocol"
    registry_dir = output_root / "row_registry"
    if protocol_dir.exists():
        raise FileExistsError(f"Protocol directory already exists: {protocol_dir}")
    if registry_dir.exists():
        raise FileExistsError(f"Row registry directory already exists: {registry_dir}")

    train = pd.read_excel(data_dir / "train_set.xlsx")
    validation = pd.read_excel(data_dir / "val_set.xlsx")
    source_manifest = pd.read_csv(data_dir / "split_manifest.csv")
    train_registry = build_row_registry(
        train,
        source_manifest,
        split="train",
        city_code=WESTMINSTER_CITY_CODE,
    )
    validation_registry = build_row_registry(
        validation,
        source_manifest,
        split="val",
        city_code=WESTMINSTER_CITY_CODE,
    )
    allocation = allocate_validation(validation, validation_registry)
    _verify_protocol_artifacts(
        train_registry,
        validation_registry,
        allocation,
        validation,
    )

    train_workbook_hash = sha256_file(data_dir / "train_set.xlsx")
    validation_workbook_hash = sha256_file(data_dir / "val_set.xlsx")
    split_manifest_hash = sha256_file(data_dir / "split_manifest.csv")
    validation_rules = _validation_rules()
    protocol_payload: dict[str, Any] = {
        "version": FOUNDATION_VERSION,
        "city_code": WESTMINSTER_CITY_CODE,
        "seed": 42,
        "data_dir": str(data_dir.resolve()),
        "train_workbook_sha256": train_workbook_hash,
        "validation_workbook_sha256": validation_workbook_hash,
        "split_manifest_sha256": split_manifest_hash,
        "validation_roles": list(VALIDATION_ROLES),
        "validation_ratios": list(VALIDATION_RATIOS),
        "allocation_objective": allocation.objective,
        "allocation_audit": allocation.audit,
        "test_sealed": True,
    }
    protocol_payload.update(
        artifact_provenance(
            input_hashes={
                "split_manifest": split_manifest_hash,
                "train_workbook": train_workbook_hash,
                "validation_workbook": validation_workbook_hash,
            },
            configuration={
                "city_code": WESTMINSTER_CITY_CODE,
                "seed": 42,
                "validation_roles": list(VALIDATION_ROLES),
                "validation_ratios": list(VALIDATION_RATIOS),
                "allocation_tolerances": {
                    "size": validation_rules.size_tolerance,
                    "target_mean": validation_rules.target_mean_tolerance,
                    "category": validation_rules.category_tolerance,
                },
            },
            seed=42,
            parent_artifact_hashes={},
        )
    )

    output_root.mkdir(parents=True, exist_ok=True)
    temporary_protocol_dir = output_root / f".protocol-{uuid4().hex}"
    temporary_registry_dir = output_root / f".row_registry-{uuid4().hex}"
    published_directories: list[Path] = []
    try:
        temporary_protocol_dir.mkdir()
        temporary_registry_dir.mkdir()
        train_registry.to_csv(
            temporary_registry_dir / "westminster_train.csv",
            index=False,
        )
        validation_registry.to_csv(
            temporary_registry_dir / "westminster_val.csv",
            index=False,
        )
        allocation.manifest.to_csv(
            temporary_protocol_dir / "validation_allocation.csv",
            index=False,
        )
        (temporary_protocol_dir / "protocol.json").write_text(
            json.dumps(protocol_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _write_checksum_manifest(temporary_protocol_dir)
        _write_checksum_manifest(temporary_registry_dir)

        temporary_registry_dir.rename(registry_dir)
        published_directories.append(registry_dir)
        temporary_protocol_dir.rename(protocol_dir)
        published_directories.append(protocol_dir)
    except Exception:
        for published_directory in reversed(published_directories):
            shutil.rmtree(published_directory, ignore_errors=True)
        shutil.rmtree(temporary_protocol_dir, ignore_errors=True)
        shutil.rmtree(temporary_registry_dir, ignore_errors=True)
        raise

    return ProtocolArtifacts(
        protocol_dir=protocol_dir,
        train_registry_path=registry_dir / "westminster_train.csv",
        validation_registry_path=registry_dir / "westminster_val.csv",
        protocol_hash=sha256_file(protocol_dir / "protocol.json"),
    )
