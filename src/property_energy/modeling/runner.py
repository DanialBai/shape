"""Validation-only orchestration for the sealed-test six-model foundation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil
import stat
from typing import Any, Iterable

import numpy as np
import pandas as pd

from property_energy.config import MODEL_FEATURES, TARGETS
from property_energy.data_prep.reporting import verify_checksum_manifest
from property_energy.metrics import regression_metrics
from property_energy.modeling.artifacts import (
    FOUNDATION_DEVELOPMENT_METRIC_COLUMNS,
    MODEL_TARGET_PREDICTION_COLUMNS,
    MODEL_TARGET_REQUIRED_FILES,
    MULTIMODAL_REQUIRED_FILES,
    atomic_model_target_dir,
    model_target_checksums,
    prediction_frame,
    sha256_file,
    write_artifact_manifest,
    write_checksum_manifest,
)
from property_energy.modeling.contracts import FitSummary, ModelAdapter, validate_model_frame
from property_energy.modeling.multimodal_training import MultimodalAdapter
from property_energy.modeling.provenance import artifact_provenance, canonical_json_sha256
from property_energy.modeling.protocol import (
    FOUNDATION_MODELS,
    MULTIMODAL_GRID,
    TRADITIONAL_GRIDS,
    VALIDATION_ROLES,
)
from property_energy.modeling.traditional import build_traditional_adapter


_DEVELOPMENT_ROLE = "model_knn_development"


@dataclass(frozen=True)
class ModelTargetRun:
    model_name: str
    target: str
    output_dir: Path
    predictions_path: Path
    metrics_path: Path
    reused: bool


@dataclass(frozen=True)
class FoundationRun:
    model_target_runs: tuple[ModelTargetRun, ...]
    complete: bool


@dataclass(frozen=True)
class _ProtocolContext:
    payload: dict[str, Any]
    protocol_hash: str
    protocol_manifest_hash: str
    registry_manifest_hash: str
    train_hash: str
    validation_hash: str
    allocation_hash: str


@dataclass(frozen=True)
class _OwnedPath:
    path: Path
    device: int
    inode: int


def _absolute_path(path: Path) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    return candidate.resolve()


def _validate_identity(model_name: str, target: str) -> None:
    if model_name not in FOUNDATION_MODELS:
        raise ValueError(f"unsupported foundation model {model_name!r}")
    if target not in TARGETS:
        raise ValueError(f"unsupported target {target!r}")


def build_model_adapter(model_name: str, target: str, seed: int) -> ModelAdapter:
    """Construct one of the registered foundation adapters."""
    _validate_identity(model_name, target)
    if model_name == "multimodal":
        return MultimodalAdapter(target=target, seed=seed)
    return build_traditional_adapter(model_name, target=target, seed=seed)


def build_frozen_model_adapter(
    model_name: str,
    target: str,
    seed: int,
    selected_params: dict[str, Any],
) -> ModelAdapter:
    """Build a one-candidate adapter from a verified WP1 selection."""
    _validate_identity(model_name, target)
    if not isinstance(selected_params, dict) or not selected_params:
        raise ValueError("selected_params must be a non-empty mapping")
    registry = MULTIMODAL_GRID if model_name == "multimodal" else TRADITIONAL_GRIDS[model_name]
    frozen = dict(selected_params)
    if frozen not in [dict(candidate) for candidate in registry]:
        raise ValueError("selected_params are not in the registered foundation grid")
    grid = (frozen,)
    if model_name == "multimodal":
        return MultimodalAdapter(target=target, seed=seed, grid=grid)
    return build_traditional_adapter(
        model_name,
        target=target,
        seed=seed,
        grid=grid,
    )


def load_model_adapter(model_name: str, target: str, artifact_path: Path) -> ModelAdapter:
    """Load an adapter while checking its path identity against its payload."""
    _validate_identity(model_name, target)
    if model_name == "multimodal":
        loaded = MultimodalAdapter.load(artifact_path)
    else:
        template = build_traditional_adapter(model_name, target=target, seed=42)
        loaded = type(template).load(artifact_path)
    if loaded.model_name != model_name or loaded.target != target:
        raise ValueError("loaded adapter identity does not match artifact path")
    return loaded


def _load_verified_protocol(data_dir: Path, output_root: Path) -> _ProtocolContext:
    data_dir = Path(data_dir)
    output_root = Path(output_root)
    protocol_dir = output_root / "protocol"
    registry_dir = output_root / "row_registry"
    protocol_manifest = verify_checksum_manifest(protocol_dir)
    registry_manifest = verify_checksum_manifest(registry_dir)
    protocol_path = protocol_dir / "protocol.json"
    if "protocol.json" not in protocol_manifest:
        raise ValueError("protocol checksum manifest does not register protocol.json")
    payload = json.loads(protocol_path.read_text(encoding="utf-8"))
    if payload.get("test_sealed") is not True:
        raise ValueError("protocol does not seal the test set")
    expected = {
        "train_workbook_sha256": data_dir / "train_set.xlsx",
        "validation_workbook_sha256": data_dir / "val_set.xlsx",
    }
    hashes: dict[str, str] = {}
    for key, path in expected.items():
        actual = sha256_file(path)
        if payload.get(key) != actual:
            raise ValueError(f"protocol hash mismatch for {path.name}")
        hashes[key] = actual
    allocation_path = protocol_dir / "validation_allocation.csv"
    if "validation_allocation.csv" not in protocol_manifest:
        raise ValueError("protocol checksum manifest does not register allocation")
    if not {"westminster_train.csv", "westminster_val.csv"}.issubset(registry_manifest):
        raise ValueError("row registry checksum manifest is incomplete")
    return _ProtocolContext(
        payload=payload,
        protocol_hash=sha256_file(protocol_path),
        protocol_manifest_hash=sha256_file(protocol_dir / "checksums.sha256"),
        registry_manifest_hash=sha256_file(registry_dir / "checksums.sha256"),
        train_hash=hashes["train_workbook_sha256"],
        validation_hash=hashes["validation_workbook_sha256"],
        allocation_hash=sha256_file(allocation_path),
    )


def _ordered_requested(values: Iterable[str], canonical: tuple[str, ...], label: str) -> tuple[str, ...]:
    requested = tuple(values)
    if not requested:
        raise ValueError(f"at least one {label} is required")
    if len(set(requested)) != len(requested):
        raise ValueError(f"duplicate {label} request")
    unknown = set(requested) - set(canonical)
    if unknown:
        raise ValueError(f"unsupported {label}: {sorted(unknown)}")
    return tuple(value for value in canonical if value in requested)


def _read_model_frames(data_dir: Path, output_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, tuple[str, ...], _ProtocolContext]:
    context = _load_verified_protocol(data_dir, output_root)
    # The test workbook is deliberately never named or opened in this module.
    train = pd.read_excel(Path(data_dir) / "train_set.xlsx")
    validation = pd.read_excel(Path(data_dir) / "val_set.xlsx")
    registry_dir = Path(output_root) / "row_registry"
    train_registry = pd.read_csv(registry_dir / "westminster_train.csv")
    validation_registry = pd.read_csv(registry_dir / "westminster_val.csv")
    allocation = pd.read_csv(Path(output_root) / "protocol" / "validation_allocation.csv")
    for frame, name, expected_rows in (
        (train_registry, "train registry", len(train)),
        (validation_registry, "validation registry", len(validation)),
    ):
        required = {"split_row_id", "workbook_row"}
        if not required.issubset(frame.columns) or len(frame) != expected_rows:
            raise ValueError(f"invalid {name}")
        if frame["split_row_id"].duplicated().any():
            raise ValueError(f"{name} has duplicate split_row_id")
        if frame["workbook_row"].tolist() != list(range(expected_rows)):
            raise ValueError(f"{name} does not preserve workbook order")
    allocation_required = {"split_row_id", "allocation"}
    if not allocation_required.issubset(allocation.columns):
        raise ValueError("validation allocation is missing required columns")
    if len(allocation) != len(validation_registry):
        raise ValueError("validation allocation row count must exactly match registry")
    registry_ids = set(validation_registry["split_row_id"].astype(str))
    allocation_ids = set(allocation["split_row_id"].astype(str))
    if registry_ids != allocation_ids:
        raise ValueError("validation allocation identifiers must exactly match registry")
    if allocation["split_row_id"].duplicated().any():
        raise ValueError("validation allocation has duplicate split_row_id")
    joined = validation_registry.loc[:, ["split_row_id", "workbook_row"]].merge(
        allocation.loc[:, ["split_row_id", "allocation"]],
        how="left",
        on="split_row_id",
        validate="one_to_one",
    ).sort_values("workbook_row", kind="stable")
    if joined["allocation"].isna().any():
        raise ValueError("validation allocation is incomplete")
    if set(joined["allocation"]) != set(VALIDATION_ROLES):
        raise ValueError("validation allocation does not contain every role")
    return train, validation, joined["allocation"].reset_index(drop=True), tuple(validation_registry["split_row_id"].astype(str)), context


def _family_configuration(model_name: str, adapter: ModelAdapter) -> dict[str, Any]:
    if model_name == "multimodal":
        return {
            "kind": "multimodal",
            "architecture": "DistilBERT + tabular gated fusion (spatial input disabled)",
            "modal_dim": 128,
            "candidate_grid": [dict(item) for item in MULTIMODAL_GRID],
            "preprocessing": "train-fitted categorical vocabularies and numerical state",
        }
    return {
        "kind": "traditional",
        "candidate_grid": [dict(item) for item in TRADITIONAL_GRIDS[model_name]],
        "preprocessing": "train-fitted one-hot categorical/text encoding and train-only numerical imputation",
        "adapter_class": type(adapter).__name__,
    }


def _representation_payload(model_name: str, representation: np.ndarray) -> dict[str, Any]:
    matrix = np.asarray(representation)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("representation must be a finite two-dimensional matrix")
    if model_name == "ridge":
        if matrix.shape[1] != len(MODEL_FEATURES):
            raise ValueError("ridge representation must have exactly 17 features")
        representation_type = "feature_contributions"
    elif model_name == "multimodal":
        if matrix.shape[1] != 128:
            raise ValueError("multimodal representation must have 128 columns")
        if not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-6):
            raise ValueError("multimodal representations must be L2 normalized")
        representation_type = "normalized_fusion_embedding"
    else:
        if not np.issubdtype(matrix.dtype, np.integer) or matrix.shape[1] < 1:
            raise ValueError("tree representation must be a non-empty integer leaf matrix")
        representation_type = "leaf_indices"
    return {
        "representation_type": representation_type,
        "shape": list(matrix.shape),
        "dtype": str(matrix.dtype),
        "finite": bool(np.isfinite(matrix).all()),
    }


def _write_json(path: Path, payload: Any) -> _OwnedPath:
    resolved = Path(path)
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ownership: _OwnedPath | None = None
    try:
        with resolved.open("x", encoding="utf-8") as handle:
            ownership = _owned_path(resolved)
            handle.write(encoded)
    except BaseException:
        _remove_owned_file(ownership)
        raise
    if ownership is None:
        raise RuntimeError("JSON output ownership was not established")
    return ownership


def _required_bundle_files(model_name: str) -> tuple[str, ...]:
    model_file = "model.pt" if model_name == "multimodal" else "model.joblib"
    base = MULTIMODAL_REQUIRED_FILES if model_name == "multimodal" else MODEL_TARGET_REQUIRED_FILES
    return (*base, model_file, "checksums.sha256")


def _verify_model_bundle(
    directory: Path,
    *,
    model_name: str,
    target: str,
    seed: int,
    context: _ProtocolContext,
    expected_rows: int,
    row_ids: tuple[str, ...] | None = None,
    allocation: pd.Series | None = None,
) -> None:
    directory = Path(directory)
    required = set(_required_bundle_files(model_name))
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise ValueError(f"model bundle is missing files: {sorted(missing)}")
    if model_name != "multimodal" and ((directory / "routing_diagnostics.csv").exists() or (directory / "tokenizer").exists()):
        raise ValueError("traditional bundle contains multimodal artifacts")
    recorded = _read_recursive_checksum_manifest(directory)
    actual = model_target_checksums(directory)
    if recorded != actual:
        raise ValueError("model bundle checksum mismatch")
    manifest = json.loads((directory / "artifact_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("model") != model_name or manifest.get("target") != target or manifest.get("seed") != seed:
        raise ValueError("model bundle identity mismatch")
    expected_file = "model.pt" if model_name == "multimodal" else "model.joblib"
    if manifest.get("model_file") != expected_file:
        raise ValueError("model bundle filename mismatch")
    configuration = manifest.get("configuration")
    if not isinstance(configuration, dict) or configuration.get("model") != model_name or configuration.get("target") != target:
        raise ValueError("model bundle configuration mismatch")
    if configuration.get("ordered_features") != list(MODEL_FEATURES) or configuration.get("clipping_bounds") != [1.0, 100.0]:
        raise ValueError("model bundle feature boundary mismatch")
    if manifest.get("configuration_sha256") != canonical_json_sha256(configuration):
        raise ValueError("model bundle configuration checksum mismatch")
    if manifest.get("input_hashes") != {
        "allocation": context.allocation_hash,
        "train_workbook": context.train_hash,
        "validation_workbook": context.validation_hash,
    }:
        raise ValueError("model bundle input provenance mismatch")
    if manifest.get("parent_artifact_hashes") != {
        "protocol_json": context.protocol_hash,
        "protocol_checksums": context.protocol_manifest_hash,
        "row_registry_checksums": context.registry_manifest_hash,
    }:
        raise ValueError("model bundle parent provenance mismatch")
    predictions = pd.read_csv(directory / "validation_predictions.csv")
    if tuple(predictions.columns) != MODEL_TARGET_PREDICTION_COLUMNS or len(predictions) != expected_rows:
        raise ValueError("model bundle prediction schema mismatch")
    if "y_true" in predictions or set(predictions["model"]) != {model_name} or set(predictions["target"]) != {target}:
        raise ValueError("model bundle predictions are invalid")
    if predictions["split_row_id"].duplicated().any():
        raise ValueError("model bundle prediction identifiers are not unique")
    if row_ids is not None and tuple(predictions["split_row_id"].astype(str)) != row_ids:
        raise ValueError("model bundle prediction rows are not registry aligned")
    if allocation is not None and tuple(predictions["allocation"].astype(str)) != tuple(allocation.astype(str)):
        raise ValueError("model bundle prediction allocations are not registry aligned")
    metrics = json.loads((directory / "development_metrics.json").read_text(encoding="utf-8"))
    if metrics.get("model") != model_name or metrics.get("target") != target or metrics.get("split") != _DEVELOPMENT_ROLE:
        raise ValueError("model bundle metrics identity mismatch")
    metric_values = [metrics.get(name) for name in ("MAE", "RMSE", "R2")]
    if not all(isinstance(value, (int, float)) and np.isfinite(value) for value in metric_values):
        raise ValueError("model bundle metrics must be finite")
    representation = json.loads((directory / "representation.json").read_text(encoding="utf-8"))
    if not {"representation_type", "shape", "dtype", "finite"}.issubset(representation) or representation["finite"] is not True:
        raise ValueError("model bundle representation metadata is invalid")
    if model_name == "multimodal":
        diagnostics = pd.read_csv(directory / "routing_diagnostics.csv")
        if diagnostics.columns.tolist() != ["split_row_id", "alpha_tab", "alpha_text"] or len(diagnostics) != expected_rows:
            raise ValueError("multimodal routing diagnostics schema mismatch")
        values = diagnostics.loc[:, ["alpha_tab", "alpha_text"]].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0.0).any() or (values > 1.0).any() or not np.allclose(values.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError("multimodal routing diagnostics are invalid")
        if row_ids is not None and tuple(diagnostics["split_row_id"].astype(str)) != row_ids:
            raise ValueError("multimodal diagnostics are not registry aligned")


def _read_recursive_checksum_manifest(directory: Path) -> dict[str, str]:
    manifest = Path(directory) / "checksums.sha256"
    expected: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, separator, name = line.partition("  ")
        if not separator or len(digest) != 64 or not name or name in expected:
            raise ValueError("invalid model checksum manifest")
        expected[name] = digest
    return expected


def _is_reparse_link(path: Path) -> bool:
    try:
        status = Path(path).lstat()
    except FileNotFoundError:
        return False
    return Path(path).is_symlink() or bool(
        getattr(status, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _owned_path(path: Path) -> _OwnedPath:
    status = Path(path).stat()
    return _OwnedPath(Path(path), status.st_dev, status.st_ino)


def _owns_path(ownership: _OwnedPath) -> bool:
    try:
        status = ownership.path.stat()
    except FileNotFoundError:
        return False
    return (status.st_dev, status.st_ino) == (ownership.device, ownership.inode)


def _remove_owned_file(ownership: _OwnedPath | None) -> None:
    if ownership is not None and _owns_path(ownership):
        ownership.path.unlink()


def _link_owned_file(temporary: _OwnedPath, final: Path) -> _OwnedPath:
    """Publish a hard link; callers own subsequent temporary-file cleanup."""
    if not _owns_path(temporary):
        raise RuntimeError(f"temporary output ownership was lost: {temporary.path}")
    if final.exists():
        raise FileExistsError(f"output already exists: {final}")
    os.link(temporary.path, final)
    return _OwnedPath(Path(final), temporary.device, temporary.inode)


def _cleanup_owned_files(*ownerships: _OwnedPath | None) -> BaseException | None:
    first_error: BaseException | None = None
    for ownership in ownerships:
        try:
            _remove_owned_file(ownership)
        except BaseException as error:
            if first_error is None:
                first_error = error
    return first_error


def _safe_clear_staging(
    final_dir: Path,
    *,
    output_root: Path,
    model_name: str,
    resume: bool,
) -> None:
    root = Path(output_root).resolve()
    raw_final = Path(final_dir)
    raw_staging = raw_final.with_name(raw_final.name + ".tmp")
    models_root = root / "models"
    model_parent = models_root / model_name
    if _is_reparse_link(models_root) or _is_reparse_link(model_parent):
        raise ValueError("models and model parent must not be symlinks or reparse links")
    if raw_final.absolute() != model_parent / raw_final.name or raw_final.name not in TARGETS:
        raise ValueError("model-target final path is not canonical")
    if _is_reparse_link(raw_final) or _is_reparse_link(raw_staging):
        raise ValueError("model-target final and staging paths must not be symlinks or reparse links")
    final = raw_final.resolve()
    staging = raw_staging.resolve()
    resolved_parent = model_parent.resolve()
    if not resolved_parent.is_relative_to(models_root.resolve()) or final.resolve().parent != resolved_parent or staging.resolve().parent != resolved_parent:
        raise ValueError("staging path escapes model directory")
    if not staging.exists():
        return
    if not resume:
        raise FileExistsError(f"uncommitted model-target staging exists: {staging}")
    if final.exists():
        raise FileExistsError("cannot clear staging while final model bundle exists")
    if not staging.is_dir():
        raise ValueError("model-target staging must be a regular directory")
    shutil.rmtree(staging)


def run_model_target(
    *,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    allocation: pd.Series,
    row_ids: tuple[str, ...],
    output_root: Path,
    model_name: str,
    target: str,
    seed: int,
    context: _ProtocolContext,
    resume: bool,
) -> ModelTargetRun:
    """Fit one adapter and atomically publish its validation-only bundle."""
    output_root = _absolute_path(output_root)
    _validate_identity(model_name, target)
    train_selected = validate_model_frame(train, target=target, require_target=True)
    validation_selected = validate_model_frame(validation, target=target, require_target=True)
    allocation = pd.Series(allocation, copy=False).reset_index(drop=True)
    if len(validation_selected) != len(allocation) or len(row_ids) != len(validation_selected):
        raise ValueError("validation, allocation, and row ids must align")
    if set(allocation) != set(VALIDATION_ROLES):
        raise ValueError("validation allocation roles are incomplete")
    development_mask = allocation.eq(_DEVELOPMENT_ROLE).to_numpy()
    if not development_mask.any():
        raise ValueError("model_knn_development allocation is empty")
    final_dir = Path(output_root) / "models" / model_name / target
    _safe_clear_staging(
        final_dir,
        output_root=output_root,
        model_name=model_name,
        resume=resume,
    )
    if final_dir.exists():
        _verify_model_bundle(final_dir, model_name=model_name, target=target, seed=seed, context=context, expected_rows=len(validation_selected), row_ids=row_ids, allocation=allocation)
        return ModelTargetRun(model_name, target, final_dir, final_dir / "validation_predictions.csv", final_dir / "development_metrics.json", True)
    adapter = build_model_adapter(model_name, target, seed)
    with atomic_model_target_dir(final_dir) as temporary:
        summary = adapter.fit(train_selected, validation_selected.loc[development_mask].reset_index(drop=True))
        if summary.model_name != model_name or summary.target != target:
            raise ValueError("adapter fit summary identity mismatch")
        batch = adapter.predict(validation_selected, row_ids=row_ids)
        adapter.save(temporary / ("model.pt" if model_name == "multimodal" else "model.joblib"))
        predictions = prediction_frame(batch, allocation=allocation, model_name=model_name, target=target)
        predictions.to_csv(temporary / "validation_predictions.csv", index=False)
        metrics = regression_metrics(validation_selected.loc[development_mask, target].to_numpy(dtype=float), batch.operational[development_mask])
        metrics.update({"model": model_name, "target": target, "split": _DEVELOPMENT_ROLE})
        _write_json(temporary / "development_metrics.json", metrics)
        published_summary = asdict(summary)
        published_summary["development_mae"] = metrics["MAE"]
        _write_json(temporary / "fit_summary.json", published_summary)
        representation = _representation_payload(model_name, adapter.representation(validation_selected.iloc[: min(32, len(validation_selected))]))
        _write_json(temporary / "representation.json", representation)
        diagnostics = adapter.diagnostics(validation_selected)
        if model_name == "multimodal":
            if set(diagnostics) != {"alpha_tab", "alpha_text"}:
                raise ValueError("multimodal diagnostics must contain exactly alpha_tab and alpha_text")
            diagnostic_frame = pd.DataFrame({"split_row_id": row_ids, **diagnostics})
            values = diagnostic_frame.loc[:, ["alpha_tab", "alpha_text"]].to_numpy(dtype=float)
            if values.shape != (len(validation_selected), 2) or not np.isfinite(values).all() or (values < 0.0).any() or (values > 1.0).any() or not np.allclose(values.sum(axis=1), 1.0, atol=1e-6):
                raise ValueError("multimodal routing diagnostics are invalid")
            diagnostic_frame.to_csv(temporary / "routing_diagnostics.csv", index=False)
        elif diagnostics:
            raise ValueError("traditional adapters must not emit diagnostics")
        model_file = "model.pt" if model_name == "multimodal" else "model.joblib"
        configuration = {
            "model": model_name,
            "target": target,
            "ordered_features": list(MODEL_FEATURES),
            "clipping_bounds": [1.0, 100.0],
            "family": _family_configuration(model_name, adapter),
            "selected_params": summary.selected_params,
            "representation_type": representation["representation_type"],
        }
        manifest: dict[str, Any] = {
            "model": model_name,
            "target": target,
            "model_file": model_file,
            "configuration": configuration,
        }
        manifest.update(artifact_provenance(
            input_hashes={"train_workbook": context.train_hash, "validation_workbook": context.validation_hash, "allocation": context.allocation_hash},
            configuration=configuration,
            seed=seed,
            parent_artifact_hashes={"protocol_json": context.protocol_hash, "protocol_checksums": context.protocol_manifest_hash, "row_registry_checksums": context.registry_manifest_hash},
        ))
        write_artifact_manifest(manifest, temporary / "artifact_manifest.json")
        write_checksum_manifest(temporary)
        _verify_model_bundle(temporary, model_name=model_name, target=target, seed=seed, context=context, expected_rows=len(validation_selected), row_ids=row_ids, allocation=allocation)
    return ModelTargetRun(model_name, target, final_dir, final_dir / "validation_predictions.csv", final_dir / "development_metrics.json", False)


def _write_aggregate_temporary(path: Path, frame: pd.DataFrame) -> _OwnedPath:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if path.exists() or temporary.exists():
        raise FileExistsError(f"aggregate output already exists: {path}")
    with temporary.open("x", encoding="utf-8", newline="") as handle:
        frame.to_csv(handle, index=False)
    ownership = _owned_path(temporary)
    written = pd.read_csv(temporary)
    if tuple(written.columns) != tuple(frame.columns) or len(written) != len(frame):
        _remove_owned_file(ownership)
        raise ValueError("temporary aggregate failed schema verification")
    return ownership


def _publish_aggregate_pair(
    prediction_path: Path,
    predictions: pd.DataFrame,
    metric_path: Path,
    metrics: pd.DataFrame,
) -> tuple[_OwnedPath, _OwnedPath]:
    prediction_temporary: _OwnedPath | None = None
    metric_temporary: _OwnedPath | None = None
    prediction_final: _OwnedPath | None = None
    metric_final: _OwnedPath | None = None
    try:
        prediction_temporary = _write_aggregate_temporary(prediction_path, predictions)
        metric_temporary = _write_aggregate_temporary(metric_path, metrics)
        if prediction_path.exists() or metric_path.exists():
            raise FileExistsError("aggregate output appeared during staging")
        prediction_final = _link_owned_file(prediction_temporary, prediction_path)
        metric_final = _link_owned_file(metric_temporary, metric_path)
        cleanup_error = _cleanup_owned_files(prediction_temporary, metric_temporary)
        if cleanup_error is not None:
            raise cleanup_error
        return prediction_final, metric_final
    except BaseException:
        _cleanup_owned_files(metric_final, prediction_final)
        _cleanup_owned_files(prediction_temporary, metric_temporary)
        raise


def _write_success_manifest(output_root: Path, *, runs: tuple[ModelTargetRun, ...], context: _ProtocolContext, seed: int, smoke_rows_per_role: int | None) -> _OwnedPath:
    root = Path(output_root)
    predictions = root / "predictions" / "foundation_validation_predictions.csv"
    metrics = root / "metrics" / "foundation_development_metrics.csv"
    success_name = "smoke_success.json" if smoke_rows_per_role is not None else "foundation_success.json"
    success = root / success_name
    temporary = success.with_name(success.name + ".tmp")
    if success.exists() or temporary.exists():
        raise FileExistsError(f"success manifest already exists: {success}")
    parent = {"protocol_checksums": context.protocol_manifest_hash}
    parent.update({f"{run.model_name}_{run.target}": sha256_file(run.output_dir / "checksums.sha256") for run in runs})
    configuration = {"models": list(FOUNDATION_MODELS), "targets": list(TARGETS), "smoke_rows_per_role": smoke_rows_per_role}
    payload = artifact_provenance(
        input_hashes={"aggregate_predictions": sha256_file(predictions), "aggregate_metrics": sha256_file(metrics)},
        configuration=configuration,
        seed=seed,
        parent_artifact_hashes=parent,
    )
    payload["configuration"] = configuration
    temporary_ownership: _OwnedPath | None = None
    success_ownership: _OwnedPath | None = None
    try:
        temporary_ownership = _write_json(temporary, payload)
        success_ownership = _link_owned_file(temporary_ownership, success)
        cleanup_error = _cleanup_owned_files(temporary_ownership)
        if cleanup_error is not None:
            raise cleanup_error
        return success_ownership
    except BaseException:
        _cleanup_owned_files(success_ownership)
        _cleanup_owned_files(temporary_ownership)
        raise


def _sample_smoke(train: pd.DataFrame, validation: pd.DataFrame, allocation: pd.Series, row_ids: tuple[str, ...], rows: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, tuple[str, ...]]:
    selected = pd.Series(False, index=validation.index)
    for role in VALIDATION_ROLES:
        selected |= allocation.eq(role).cumsum().le(rows) & allocation.eq(role)
    indices = np.flatnonzero(selected.to_numpy())
    return train.iloc[: max(32, 5 * rows)].reset_index(drop=True), validation.iloc[indices].reset_index(drop=True), allocation.iloc[indices].reset_index(drop=True), tuple(row_ids[index] for index in indices)


def run_foundation(
    *,
    data_dir: Path,
    output_root: Path,
    models: tuple[str, ...] = FOUNDATION_MODELS,
    targets: tuple[str, ...] = TARGETS,
    seed: int = 42,
    resume: bool = False,
    smoke_rows_per_role: int | None = None,
) -> FoundationRun:
    """Train registered models on train plus allocated validation roles only."""
    data_dir = _absolute_path(data_dir)
    output_root = _absolute_path(output_root)
    ordered_models = _ordered_requested(models, FOUNDATION_MODELS, "models")
    ordered_targets = _ordered_requested(targets, TARGETS, "targets")
    if smoke_rows_per_role is not None and smoke_rows_per_role < 1:
        raise ValueError("smoke_rows_per_role must be positive")
    if smoke_rows_per_role is not None and smoke_rows_per_role < 2:
        raise ValueError("smoke_rows_per_role must be at least two for finite R2")
    if smoke_rows_per_role is not None and "smoke" not in Path(output_root).resolve().name.lower():
        raise ValueError("smoke sampling requires an output root named with 'smoke'")
    train, validation, allocation, row_ids, context = _read_model_frames(data_dir, output_root)
    if smoke_rows_per_role is not None:
        train, validation, allocation, row_ids = _sample_smoke(train, validation, allocation, row_ids, smoke_rows_per_role)
    if int(allocation.eq(_DEVELOPMENT_ROLE).sum()) < 2:
        raise ValueError("model_knn_development must contain at least two rows for finite R2")
    runs: list[ModelTargetRun] = []
    for model_name in ordered_models:
        for target in ordered_targets:
            runs.append(run_model_target(train=train, validation=validation, allocation=allocation, row_ids=row_ids, output_root=output_root, model_name=model_name, target=target, seed=seed, context=context, resume=resume))
    complete_request = ordered_models == FOUNDATION_MODELS and ordered_targets == TARGETS
    if not complete_request:
        return FoundationRun(tuple(runs), False)
    verified_runs = tuple(runs)
    for run in verified_runs:
        _verify_model_bundle(run.output_dir, model_name=run.model_name, target=run.target, seed=seed, context=context, expected_rows=len(validation), row_ids=row_ids, allocation=allocation)
    predictions = pd.concat([pd.read_csv(run.predictions_path) for run in verified_runs], ignore_index=True)
    metrics = pd.DataFrame([json.loads(run.metrics_path.read_text(encoding="utf-8")) for run in verified_runs])
    predictions = predictions.loc[:, list(MODEL_TARGET_PREDICTION_COLUMNS)]
    metrics = metrics.loc[:, list(FOUNDATION_DEVELOPMENT_METRIC_COLUMNS)]
    if len(predictions) != len(validation) * len(FOUNDATION_MODELS) * len(TARGETS) or len(metrics) != len(FOUNDATION_MODELS) * len(TARGETS):
        raise ValueError("aggregate row count mismatch")
    prediction_final, metric_final = _publish_aggregate_pair(
        Path(output_root) / "predictions" / "foundation_validation_predictions.csv",
        predictions,
        Path(output_root) / "metrics" / "foundation_development_metrics.csv",
        metrics,
    )
    try:
        _write_success_manifest(
            output_root,
            runs=verified_runs,
            context=context,
            seed=seed,
            smoke_rows_per_role=smoke_rows_per_role,
        )
    except BaseException:
        _remove_owned_file(metric_final)
        _remove_owned_file(prediction_final)
        raise
    return FoundationRun(verified_runs, True)
