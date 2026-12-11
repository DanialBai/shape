"""Registered WP5 prediction, adaptation, selection, and gate execution.

All workbook outcome access is routed through :mod:`wp5_runner`.  Test-row
artifacts written here are deliberately label-free; outcome-derived residuals
and conformal scores are confined to the registered adaptation namespaces.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd

from property_energy.config import MODEL_FEATURES, TARGETS
from property_energy.data_prep.cities import CITY_BY_SLUG, CITY_SPECS, CitySpec
from property_energy.data_prep.reporting import sha256_file
from property_energy.modeling.artifacts import (
    model_target_checksums,
    write_checksum_manifest,
)
from property_energy.modeling.contracts import PredictionBatch
from property_energy.modeling.decision_gate import (
    DEVELOPMENT_METRIC_COLUMNS,
    GATE_SPLIT_COLUMNS,
    GateCertification,
    GateProposal,
    build_gate_split_manifest,
)
from property_energy.modeling.local_uncertainty import (
    NeighborBatch,
    SupportThresholds,
)
from property_energy.modeling.protocol import (
    CANONICAL_DATA_DIR,
    FINAL_EVALUATION_VERSION,
    FOUNDATION_MODELS,
    FOUNDATION_OUTPUT_ROOT,
    MULTICITY_DATA_DIR,
)
from property_energy.modeling.provenance import artifact_provenance, canonical_json_sha256
from property_energy.modeling.runner import load_model_adapter
from property_energy.modeling.sample_selection import (
    POST_SELECTION_INTERVAL_COLUMNS,
    SCORED_CANDIDATE_COLUMNS,
    STRATEGY_OUTPUT_COLUMNS,
)
from property_energy.modeling.wp5 import (
    WP5_BASE_INTERVAL_COLUMNS,
    WP5_DEPLOYABLE_STRATEGIES,
    WP5_FIXED_MODEL_STRATEGIES,
    WP5_SELECTION_STRATEGIES,
    WP5_MODEL_INTERVAL_COLUMNS,
    WP5_PROPERTY_DECISION_COLUMNS,
    WP5_REFERENCE_RESIDUAL_COLUMNS,
    PerModelCalibration,
    SelectorInference,
    apply_gate_to_evaluation,
    apply_per_model_calibration,
    apply_post_selection_corrections,
    assess_gate_feasibility,
    augment_residual_reference,
    build_external_residual_addition,
    build_final_property_inputs,
    calibrate_external_gate,
    fit_per_model_calibration,
    fit_post_selection_corrections,
    infer_model_target_base,
    intervals_to_risk_features,
    merge_neighbor_batches,
    normalize_reference_residuals,
    query_exact_neighbors,
    run_frozen_selector_strategies,
)
from property_energy.modeling.wp5_protocol import (
    EXTERNAL_GATE_CALIBRATION_ROLE,
    EXTERNAL_PER_MODEL_CALIBRATION_ROLE,
    EXTERNAL_POST_SELECTION_CALIBRATION_ROLE,
    EXTERNAL_RESIDUAL_ROLE,
    WP5_EXTERNAL_CITY_SLUGS,
    WP5_FEWSHOT_BUDGETS,
    WP5_FEWSHOT_MANIFEST_COLUMNS,
    WP5_FEWSHOT_ROLES,
    WP5_REGISTRY_COLUMNS,
)
from property_energy.modeling.wp5_runner import (
    OutcomeAccess,
    OutcomeAuthorization,
    PointInference,
    append_outcome_access,
    compact_temporary_sibling,
    infer_point_frame,
    initialize_access_ledger,
    load_authorized_outcomes,
    load_point_inference,
    publish_point_inference,
    read_feature_only_workbook,
    read_registered_feature_rows,
    verify_authorized_protocol,
)


_TEST_OUTCOME_COLUMNS = frozenset(
    {
        "SAP",
        "EI",
        "target_value",
        "y_true",
        "signed_residual",
        "absolute_error",
        "serious_failure",
        "grade_mismatch",
        "target_band",
    }
)


@dataclass(frozen=True)
class FrozenModelState:
    model_name: str
    target: str
    reference_representations: np.ndarray
    reference_residuals: pd.DataFrame
    k: int
    weighting: str
    thresholds: SupportThresholds
    corrections: dict[int, float]
    parent_hashes: dict[str, str]


@dataclass(frozen=True)
class FrozenSelectorState:
    target: str
    configuration: dict[str, Any]
    meta_models: dict[str, Any]
    post_selection_corrections: dict[str, dict[int, float]]
    parent_hash: str


@dataclass(frozen=True)
class AllocationPoint:
    registry: pd.DataFrame
    inference: PointInference


@dataclass(frozen=True)
class ModelRegimeResult:
    test_intervals: pd.DataFrame
    allocation_intervals: dict[str, pd.DataFrame]
    calibration: PerModelCalibration | None
    external_residuals: pd.DataFrame | None


@dataclass(frozen=True)
class SelectionRegimeResult:
    test_selected_intervals: pd.DataFrame
    test_strategy_outputs: pd.DataFrame
    test_primary_audit: pd.DataFrame
    allocation_selected_intervals: dict[str, pd.DataFrame]
    allocation_primary_audits: dict[str, pd.DataFrame]
    correction_state: dict[str, dict[int, float] | None]
    correction_selected_rows: dict[str, int]
    correction_scores: pd.DataFrame


@dataclass(frozen=True)
class DecisionRegimeResult:
    test_property_inputs: pd.DataFrame
    test_decisions: pd.DataFrame
    calibration_property_inputs: pd.DataFrame | None
    gate_split: pd.DataFrame | None
    feasibility: dict[str, Any]
    certification: GateCertification
    development_metrics: pd.DataFrame


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _write_json(path: Path, payload: Any) -> None:
    Path(path).write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _bundle_hash(directory: Path) -> str:
    directory = Path(directory)
    recorded: dict[str, str] = {}
    for line in (directory / "checksums.sha256").read_text(
        encoding="utf-8"
    ).splitlines():
        digest, separator, name = line.partition("  ")
        if not separator or name in recorded:
            raise ValueError(f"malformed checksum manifest: {directory}")
        recorded[name] = digest
    if recorded != model_target_checksums(directory):
        raise ValueError(f"recursive checksum mismatch: {directory}")
    return sha256_file(directory / "checksums.sha256")


def _validate_label_free_test_frame(frame: pd.DataFrame, *, label: str) -> None:
    prohibited = sorted(set(frame.columns) & _TEST_OUTCOME_COLUMNS)
    if prohibited:
        raise ValueError(f"{label} contains prohibited test outcomes: {prohibited}")


def _publish_leaf(
    directory: Path,
    *,
    frames: Mapping[str, pd.DataFrame] | None = None,
    arrays: Mapping[str, np.ndarray] | None = None,
    json_payloads: Mapping[str, Any] | None = None,
    configuration: Mapping[str, Any],
    input_hashes: Mapping[str, str],
    parent_hashes: Mapping[str, str],
    authorization_token: str,
    label_free: bool,
    formal: bool,
) -> Path:
    directory = Path(directory)
    if formal and len(authorization_token) != 64:
        raise ValueError("formal WP5 leaf requires an authorization token")
    leaf_configuration = dict(configuration)
    leaf_configuration["authorization_token"] = authorization_token
    leaf_configuration["label_free"] = bool(label_free)
    if directory.exists():
        _bundle_hash(directory)
        manifest = _read_json(directory / "artifact_manifest.json")
        if (
            manifest.get("configuration") != leaf_configuration
            or manifest.get("configuration_sha256")
            != canonical_json_sha256(leaf_configuration)
            or manifest.get("input_hashes") != dict(sorted(input_hashes.items()))
            or manifest.get("parent_artifact_hashes")
            != dict(sorted(parent_hashes.items()))
            or manifest.get("git_dirty") is not False
        ):
            raise ValueError(
                f"existing WP5 leaf configuration or parents differ: {directory}"
            )
        return directory
    temporary = compact_temporary_sibling(directory)
    if temporary.exists():
        raise FileExistsError(f"WP5 staging path exists: {temporary}")
    temporary.mkdir(parents=True)
    try:
        for name, frame in (frames or {}).items():
            if label_free:
                _validate_label_free_test_frame(frame, label=name)
            frame.to_csv(temporary / name, index=False)
        for name, array in (arrays or {}).items():
            np.save(temporary / name, np.asarray(array), allow_pickle=False)
        for name, payload in (json_payloads or {}).items():
            _write_json(temporary / name, payload)
        manifest = {"configuration": leaf_configuration}
        manifest.update(
            artifact_provenance(
                input_hashes=input_hashes,
                configuration=leaf_configuration,
                seed=42,
                parent_artifact_hashes=parent_hashes,
                schema_version=FINAL_EVALUATION_VERSION,
            )
        )
        if formal and manifest["git_dirty"] is not False:
            raise RuntimeError("formal WP5 leaf requires clean Git")
        _write_json(temporary / "artifact_manifest.json", manifest)
        write_checksum_manifest(temporary)
        directory.parent.mkdir(parents=True, exist_ok=True)
        temporary.rename(directory)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return directory


def city_workbook_path(
    city: CitySpec,
    split: str,
    *,
    canonical_data_dir: Path = CANONICAL_DATA_DIR,
    multicity_root: Path = MULTICITY_DATA_DIR,
) -> Path:
    if split not in {"train", "val", "test"}:
        raise ValueError("WP5 workbook split is invalid")
    root = Path(canonical_data_dir) if city.role == "source" else Path(multicity_root) / city.slug
    path = root / f"{split}_set.xlsx"
    if not path.is_file():
        raise FileNotFoundError(f"WP5 workbook is missing: {path}")
    return path


def _registry_digest(registry: pd.DataFrame) -> str:
    if tuple(registry.columns) != WP5_REGISTRY_COLUMNS:
        raise ValueError("WP5 registry schema is invalid")
    return canonical_json_sha256(
        registry.astype(str).to_dict(orient="records")
    )


def manifest_role_registry(
    manifest: pd.DataFrame,
    source_registry: pd.DataFrame,
    *,
    city_slug: str,
    budget: int,
    role: str,
) -> pd.DataFrame:
    if tuple(manifest.columns) != WP5_FEWSHOT_MANIFEST_COLUMNS:
        raise ValueError("WP5 few-shot manifest schema is invalid")
    if tuple(source_registry.columns) != WP5_REGISTRY_COLUMNS:
        raise ValueError("WP5 source registry schema is invalid")
    rows = manifest.loc[
        manifest["city_slug"].astype(str).eq(city_slug)
        & manifest["budget"].astype(int).eq(int(budget))
        & manifest["role"].astype(str).eq(role)
    ].copy()
    if rows.empty:
        raise ValueError("WP5 requested adaptation role is empty")
    identifiers = set(rows["split_row_id"].astype(str))
    selected = source_registry.loc[
        source_registry["split_row_id"].astype(str).isin(identifiers)
    ].sort_values("workbook_row", kind="stable").reset_index(drop=True)
    if set(selected["split_row_id"].astype(str)) != identifiers:
        raise ValueError("WP5 adaptation manifest is registry-misaligned")
    return selected.loc[:, list(WP5_REGISTRY_COLUMNS)]


def subset_allocation_point(
    point: AllocationPoint,
    registry: pd.DataFrame,
) -> AllocationPoint:
    indexed = point.inference.predictions.copy()
    indexed["split_row_id"] = indexed["split_row_id"].astype(str)
    indexed["_position"] = np.arange(len(indexed))
    indexed = indexed.set_index("split_row_id")
    identifiers = registry["split_row_id"].astype(str)
    if not set(identifiers).issubset(indexed.index):
        raise ValueError("WP5 point subset is not available")
    positions = indexed.loc[identifiers, "_position"].to_numpy(dtype=int)
    predictions = point.inference.predictions.iloc[positions].reset_index(drop=True)
    if tuple(predictions["split_row_id"].astype(str)) != tuple(identifiers):
        raise ValueError("WP5 point subset order is invalid")
    diagnostics = {
        key: np.asarray(values)[positions]
        for key, values in point.inference.diagnostics.items()
    }
    return AllocationPoint(
        registry.reset_index(drop=True).loc[:, list(WP5_REGISTRY_COLUMNS)],
        PointInference(
            predictions,
            np.asarray(point.inference.representations)[positions],
            diagnostics,
        ),
    )


def _prediction_batch(point: AllocationPoint) -> PredictionBatch:
    frame = point.inference.predictions
    return PredictionBatch(
        tuple(frame["split_row_id"].astype(str)),
        frame["raw_prediction"].to_numpy(dtype=float),
        frame["prediction"].to_numpy(dtype=float),
        frame["prediction_out_of_range"].astype(str).str.casefold().eq("true").to_numpy(dtype=bool)
        if not pd.api.types.is_bool_dtype(frame["prediction_out_of_range"])
        else frame["prediction_out_of_range"].to_numpy(dtype=bool),
    )


def concatenate_allocation_points(
    points: Mapping[str, AllocationPoint],
) -> tuple[PredictionBatch, np.ndarray, dict[str, slice]]:
    row_ids: list[str] = []
    raw: list[np.ndarray] = []
    operational: list[np.ndarray] = []
    flags: list[np.ndarray] = []
    representations: list[np.ndarray] = []
    slices: dict[str, slice] = {}
    start = 0
    width: int | None = None
    for allocation, point in points.items():
        batch = _prediction_batch(point)
        matrix = np.asarray(point.inference.representations)
        if width is None:
            width = matrix.shape[1]
        if matrix.ndim != 2 or matrix.shape != (len(batch.row_ids), width):
            raise ValueError("WP5 allocation representations are incompatible")
        stop = start + len(batch.row_ids)
        slices[allocation] = slice(start, stop)
        start = stop
        row_ids.extend(batch.row_ids)
        raw.append(batch.raw)
        operational.append(batch.operational)
        flags.append(batch.out_of_range)
        representations.append(matrix)
    if len(set(row_ids)) != len(row_ids):
        raise ValueError("WP5 concatenated allocations contain duplicate rows")
    combined_representations = (
        representations[0]
        if len(representations) == 1
        else np.concatenate(representations, axis=0)
    )
    return (
        PredictionBatch(
            tuple(row_ids),
            np.concatenate(raw),
            np.concatenate(operational),
            np.concatenate(flags).astype(bool),
        ),
        combined_representations,
        slices,
    )


def load_frozen_model_state(
    output_root: Path,
    model_name: str,
    target: str,
) -> FrozenModelState:
    if model_name not in FOUNDATION_MODELS or target not in TARGETS:
        raise ValueError("WP5 frozen model-state identity is invalid")
    root = Path(output_root)
    residual_dir = root / "residual_banks" / model_name / target
    representation_dir = root / "representations" / model_name / target
    calibration_dir = root / "calibration" / model_name / target
    model_dir = root / "models" / model_name / target
    parent_hashes = {
        "residual_bank": _bundle_hash(residual_dir),
        "representation": _bundle_hash(representation_dir),
        "calibration": _bundle_hash(calibration_dir),
        "foundation_model": _bundle_hash(model_dir),
    }
    residual_bank = pd.read_csv(residual_dir / "residual_bank.csv")
    residuals = normalize_reference_residuals(residual_bank)
    representations = np.load(
        representation_dir / "train.npy", mmap_mode="r"
    )
    index = pd.read_csv(representation_dir / "train_index.csv")
    if (
        len(representations) != len(residuals)
        or tuple(index["split_row_id"].astype(str))
        != tuple(residuals["split_row_id"].astype(str))
    ):
        raise ValueError("WP5 frozen residual representation is misaligned")
    knn = _read_json(calibration_dir / "knn_config.json")
    threshold_payload = _read_json(
        calibration_dir / "support_thresholds.json"
    )
    correction_payload = _read_json(
        calibration_dir / "conformal_quantiles.json"
    )
    corrections = {
        int(level): float(value) for level, value in correction_payload.items()
    }
    if set(corrections) != {90, 95}:
        raise ValueError("WP5 frozen conformal corrections are incomplete")
    thresholds = SupportThresholds(
        d_k_max=float(threshold_payload["d_k_max"]),
        n_eff_min=float(threshold_payload["n_eff_min"]),
        residual_iqr_max=float(threshold_payload["residual_iqr_max"]),
    )
    k = int(knn["k"])
    weighting = str(knn["weighting"])
    if k < 1 or k > len(residuals) or weighting not in {
        "uniform",
        "adaptive_gaussian",
    }:
        raise ValueError("WP5 frozen KNN configuration is invalid")
    return FrozenModelState(
        model_name,
        target,
        representations,
        residuals,
        k,
        weighting,
        thresholds,
        corrections,
        parent_hashes,
    )


def load_frozen_selector_state(
    output_root: Path,
    target: str,
) -> FrozenSelectorState:
    if target not in TARGETS:
        raise ValueError("WP5 selector target is invalid")
    directory = Path(output_root) / "selection" / target
    parent_hash = _bundle_hash(directory)
    configuration = _read_json(directory / "selector_config.json")
    if configuration.get("target") != target:
        raise ValueError("WP5 frozen selector target is misaligned")
    meta_models = {
        model: joblib.load(directory / "meta_models" / f"{model}.joblib")
        for model in FOUNDATION_MODELS
    }
    payload = _read_json(directory / "post_selection_quantiles.json")
    corrections = {
        str(strategy): {
            int(level): float(value) for level, value in dict(levels).items()
        }
        for strategy, levels in payload.items()
    }
    if set(corrections) != set(WP5_DEPLOYABLE_STRATEGIES) or any(
        set(levels) != {90, 95} for levels in corrections.values()
    ):
        raise ValueError("WP5 frozen post-selection corrections are incomplete")
    return FrozenSelectorState(
        target,
        configuration,
        meta_models,
        corrections,
        parent_hash,
    )


def _point_directory(
    final_root: Path,
    city_slug: str,
    allocation: str,
    model_name: str,
    target: str,
) -> Path:
    return (
        Path(final_root)
        / "point_predictions"
        / city_slug
        / allocation
        / model_name
        / target
    )


def _load_or_run_point(
    *,
    adapter,
    features: pd.DataFrame,
    registry: pd.DataFrame,
    directory: Path,
    city_slug: str,
    allocation: str,
    model_name: str,
    target: str,
    workbook_path: Path,
    parent_hashes: Mapping[str, str],
    authorization: OutcomeAuthorization,
    device: str,
    batch_size: int,
    formal: bool,
) -> None:
    if directory.exists():
        loaded = load_point_inference(directory)
        if tuple(loaded.predictions["split_row_id"].astype(str)) != tuple(
            registry["split_row_id"].astype(str)
        ):
            raise ValueError("existing WP5 point bundle is registry-misaligned")
        return
    inference = infer_point_frame(
        adapter,
        features,
        registry,
        allocation=allocation,
        model_name=model_name,
        target=target,
        device=device,
        batch_size=batch_size,
    )
    publish_point_inference(
        inference,
        registry,
        directory,
        city_slug=city_slug,
        allocation=allocation,
        model_name=model_name,
        target=target,
        input_hashes={
            "workbook": sha256_file(workbook_path),
            "registry": _registry_digest(registry),
        },
        parent_hashes=parent_hashes,
        authorization_token=authorization.token,
        formal=formal,
    )


def run_point_prediction_stage(
    authorization: OutcomeAuthorization,
    *,
    protocol_dir: Path,
    output_root: Path = FOUNDATION_OUTPUT_ROOT,
    canonical_data_dir: Path = CANONICAL_DATA_DIR,
    multicity_root: Path = MULTICITY_DATA_DIR,
    device: str = "cpu",
    batch_size: int = 256,
    formal: bool = True,
) -> tuple[Path, ...]:
    """Predict every registered test and maximum adaptation role without labels."""
    if formal and (
        Path(output_root).resolve() != FOUNDATION_OUTPUT_ROOT.resolve()
        or Path(canonical_data_dir).resolve() != CANONICAL_DATA_DIR.resolve()
        or Path(multicity_root).resolve() != MULTICITY_DATA_DIR.resolve()
        or Path(protocol_dir).resolve()
        != Path(output_root).resolve() / "final_evaluation" / "protocol"
    ):
        raise ValueError("formal WP5 point stage requires canonical paths")
    if formal:
        verify_authorized_protocol(protocol_dir, output_root, authorization)
    protocol_dir = Path(protocol_dir)
    final_root = Path(output_root) / "final_evaluation"
    fewshot = pd.read_csv(protocol_dir / "fewshot_manifest.csv")
    parent_protocol = sha256_file(protocol_dir / "checksums.sha256")
    runs: list[Path] = []
    for city in CITY_SPECS:
        test_registry = pd.read_csv(
            protocol_dir / "city_registries" / city.slug / "test.csv"
        ).loc[:, list(WP5_REGISTRY_COLUMNS)]
        test_workbook = city_workbook_path(
            city,
            "test",
            canonical_data_dir=canonical_data_dir,
            multicity_root=multicity_root,
        )
        allocation_registries: dict[str, pd.DataFrame] = {
            "test": test_registry
        }
        allocation_workbooks: dict[str, Path] = {"test": test_workbook}
        if city.role == "external":
            for role in WP5_FEWSHOT_ROLES:
                split = "train" if role == EXTERNAL_RESIDUAL_ROLE else "val"
                source_registry = pd.read_csv(
                    protocol_dir
                    / "city_registries"
                    / city.slug
                    / f"{split}.csv"
                ).loc[:, list(WP5_REGISTRY_COLUMNS)]
                allocation_registries[role] = manifest_role_registry(
                    fewshot,
                    source_registry,
                    city_slug=city.slug,
                    budget=max(WP5_FEWSHOT_BUDGETS),
                    role=role,
                )
                allocation_workbooks[role] = city_workbook_path(
                    city,
                    split,
                    canonical_data_dir=canonical_data_dir,
                    multicity_root=multicity_root,
                )
        expected_directories = [
            _point_directory(
                final_root,
                city.slug,
                allocation,
                model_name,
                target,
            )
            for model_name in FOUNDATION_MODELS
            for target in TARGETS
            for allocation in allocation_registries
        ]
        if all(directory.exists() for directory in expected_directories):
            for directory in expected_directories:
                load_point_inference(directory)
            runs.extend(expected_directories)
            print(f"WP5 point {city.slug} complete/reused", flush=True)
            continue
        features = {
            allocation: (
                read_feature_only_workbook(workbook)
                if allocation == "test"
                else read_registered_feature_rows(
                    workbook, allocation_registries[allocation]
                )
            )
            for allocation, workbook in allocation_workbooks.items()
        }
        for model_name in FOUNDATION_MODELS:
            for target in TARGETS:
                model_dir = Path(output_root) / "models" / model_name / target
                model_hash = _bundle_hash(model_dir)
                model_file = (
                    model_dir / "model.pt"
                    if model_name == "multimodal"
                    else model_dir / "model.joblib"
                )
                adapter = load_model_adapter(model_name, target, model_file)
                for allocation, registry in allocation_registries.items():
                    directory = _point_directory(
                        final_root,
                        city.slug,
                        allocation,
                        model_name,
                        target,
                    )
                    _load_or_run_point(
                        adapter=adapter,
                        features=features[allocation],
                        registry=registry,
                        directory=directory,
                        city_slug=city.slug,
                        allocation=allocation,
                        model_name=model_name,
                        target=target,
                        workbook_path=allocation_workbooks[allocation],
                        parent_hashes={
                            "protocol": parent_protocol,
                            "authorization": authorization.token,
                            "foundation_model": model_hash,
                        },
                        authorization=authorization,
                        device=device,
                        batch_size=batch_size,
                        formal=formal,
                    )
                    runs.append(directory)
                    print(
                        f"WP5 point {city.slug} {allocation} {model_name}/{target}",
                        flush=True,
                    )
                del adapter
        del features
    return tuple(runs)


def subset_neighbor_batch(
    neighbors: NeighborBatch,
    positions: Sequence[int] | np.ndarray,
) -> NeighborBatch:
    rows = np.asarray(positions, dtype=int)
    if (
        rows.ndim != 1
        or len(rows) < 1
        or (rows < 0).any()
        or (rows >= len(neighbors.indices)).any()
        or len(set(rows.tolist())) != len(rows)
    ):
        raise ValueError("WP5 neighbor subset positions are invalid")
    return NeighborBatch(
        neighbors.indices[rows].copy(),
        neighbors.distances[rows].copy(),
    )


def _target_calibration_outcomes(
    outcomes: pd.DataFrame,
    *,
    target: str,
) -> pd.DataFrame:
    if not {"split_row_id", target}.issubset(outcomes.columns):
        raise ValueError("WP5 target calibration outcomes are incomplete")
    return pd.DataFrame(
        {
            "split_row_id": outcomes["split_row_id"].astype(str),
            "target_value": outcomes[target].to_numpy(dtype=float),
        }
    )


def _split_interval_allocations(
    intervals: pd.DataFrame,
    allocations: Sequence[str],
) -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = {}
    for allocation in allocations:
        rows = intervals.loc[
            intervals["allocation"].astype(str).eq(allocation)
        ].reset_index(drop=True)
        if rows.empty:
            raise ValueError(f"WP5 interval allocation is empty: {allocation}")
        result[str(allocation)] = rows.loc[:, list(WP5_MODEL_INTERVAL_COLUMNS)]
    return result


def evaluate_model_regime(
    state: FrozenModelState,
    test_point: AllocationPoint,
    *,
    regime: str,
    adaptation_points: Mapping[str, AllocationPoint] | None = None,
    residual_outcomes: pd.DataFrame | None = None,
    calibration_outcomes: pd.DataFrame | None = None,
    source_neighbors: NeighborBatch | None = None,
    reference_batch_size: int = 2_048,
    query_batch_size: int = 64,
    tree_workers: int = 1,
) -> ModelRegimeResult:
    """Build one exact model-target regime from frozen point outputs."""
    if regime not in {
        "within_city",
        "zero_shot",
        *(f"few_shot_{budget}" for budget in WP5_FEWSHOT_BUDGETS),
    }:
        raise ValueError("WP5 model regime is invalid")
    few_shot = regime.startswith("few_shot_")
    points: dict[str, AllocationPoint] = {"test": test_point}
    if few_shot:
        if adaptation_points is None or set(adaptation_points) != set(
            WP5_FEWSHOT_ROLES
        ):
            raise ValueError("WP5 few-shot model regime requires all roles")
        points.update(
            {
                role: point
                for role, point in adaptation_points.items()
                if role != EXTERNAL_RESIDUAL_ROLE
            }
        )
    elif any(
        value is not None
        for value in (adaptation_points, residual_outcomes, calibration_outcomes)
    ):
        raise ValueError("WP5 zero/within regime cannot consume adaptation labels")
    prediction, query_representations, slices = concatenate_allocation_points(points)
    if source_neighbors is None:
        source_neighbors = query_exact_neighbors(
            state.model_name,
            query_representations,
            state.reference_representations,
            k=state.k,
            reference_batch_size=reference_batch_size,
            query_batch_size=query_batch_size,
            tree_workers=tree_workers,
        )
    if source_neighbors.indices.shape != (len(prediction.row_ids), state.k):
        raise ValueError("WP5 cached source neighbors are query-misaligned")

    external_residuals: pd.DataFrame | None = None
    calibration: PerModelCalibration | None = None
    reference_residuals = state.reference_residuals
    final_neighbors = source_neighbors
    if few_shot:
        if residual_outcomes is None or calibration_outcomes is None:
            raise ValueError("WP5 few-shot model outcomes are incomplete")
        assert adaptation_points is not None
        residual_point = adaptation_points[EXTERNAL_RESIDUAL_ROLE]
        residual_batch = _prediction_batch(residual_point)
        marked_outcomes = residual_outcomes.copy()
        marked_outcomes.attrs["authorized_target"] = state.target
        external_residuals = build_external_residual_addition(
            residual_batch,
            marked_outcomes,
            residual_point.registry,
            city_code=str(residual_point.registry["city_code"].iloc[0]),
        )
        if set(state.reference_residuals["split_row_id"].astype(str)) & set(
            external_residuals["split_row_id"].astype(str)
        ):
            raise ValueError("WP5 augmented residual identifiers overlap")
        reference_residuals = pd.concat(
            [state.reference_residuals, external_residuals], ignore_index=True
        ).loc[:, list(WP5_REFERENCE_RESIDUAL_COLUMNS)]
        external_k = min(state.k, len(external_residuals))
        external_neighbors = query_exact_neighbors(
            state.model_name,
            query_representations,
            residual_point.inference.representations,
            k=external_k,
            reference_batch_size=reference_batch_size,
            query_batch_size=query_batch_size,
            tree_workers=tree_workers,
        )
        final_neighbors = merge_neighbor_batches(
            source_neighbors,
            external_neighbors,
            secondary_index_offset=len(state.reference_residuals),
            k=state.k,
        )

    base = infer_model_target_base(
        prediction,
        query_representations,
        None,
        reference_residuals,
        allocation="combined",
        model_name=state.model_name,
        target=state.target,
        k=state.k,
        weighting=state.weighting,
        thresholds=state.thresholds,
        neighbors=final_neighbors,
    ).intervals
    # Restore the exact allocation identity after the combined search.
    allocation_values = np.empty(len(prediction.row_ids), dtype=object)
    for allocation, row_slice in slices.items():
        allocation_values[row_slice] = allocation
    allocation_by_id = dict(zip(prediction.row_ids, allocation_values.tolist()))
    base["allocation"] = base["split_row_id"].astype(str).map(allocation_by_id)
    if base["allocation"].isna().any():
        raise ValueError("WP5 combined interval allocation could not be restored")

    if few_shot:
        calibration_rows = base.loc[
            base["allocation"].astype(str).eq(
                EXTERNAL_PER_MODEL_CALIBRATION_ROLE
            )
        ].reset_index(drop=True)
        calibration = fit_per_model_calibration(
            calibration_rows,
            _target_calibration_outcomes(
                calibration_outcomes,
                target=state.target,
            ),
        )
        corrections = calibration.corrections
    else:
        corrections = state.corrections
    calibrated = apply_per_model_calibration(base, corrections)
    split = _split_interval_allocations(calibrated, tuple(points))
    test = split.pop("test")
    return ModelRegimeResult(
        test,
        split,
        calibration,
        external_residuals,
    )


def evaluate_selection_regime(
    model_results: Mapping[str, ModelRegimeResult],
    selector_state: FrozenSelectorState,
    *,
    regime: str,
    post_selection_outcomes: pd.DataFrame | None = None,
) -> SelectionRegimeResult:
    """Replay the frozen target selector and its registered calibration state."""
    if set(model_results) != set(FOUNDATION_MODELS):
        raise ValueError("WP5 selection requires all six model results")
    few_shot = regime.startswith("few_shot_")
    risk_frames: list[pd.DataFrame] = []
    allocation_names: tuple[str, ...] | None = None
    for model_name in FOUNDATION_MODELS:
        result = model_results[model_name]
        allocations = ("test", *tuple(result.allocation_intervals))
        if allocation_names is None:
            allocation_names = allocations
        elif allocation_names != allocations:
            raise ValueError("WP5 model allocation states are inconsistent")
        risk_frames.append(intervals_to_risk_features(result.test_intervals))
        risk_frames.extend(
            intervals_to_risk_features(result.allocation_intervals[allocation])
            for allocation in result.allocation_intervals
        )
    assert allocation_names is not None
    risk_features = pd.concat(risk_frames, ignore_index=True)
    inference = run_frozen_selector_strategies(
        risk_features,
        selector_state.configuration,
        selector_state.meta_models,
    )
    if few_shot:
        if post_selection_outcomes is None:
            raise ValueError("WP5 few-shot selector requires registered outcomes")
        fitted = fit_post_selection_corrections(
            inference.strategy_outputs,
            _target_calibration_outcomes(
                post_selection_outcomes,
                target=selector_state.target,
            ),
            calibration_allocation=EXTERNAL_POST_SELECTION_CALIBRATION_ROLE,
        )
        corrections = fitted.corrections
        selected_rows = fitted.selected_rows
        scores = fitted.scores
    else:
        if post_selection_outcomes is not None:
            raise ValueError("WP5 zero/within selector cannot consume adaptation outcomes")
        corrections = {
            strategy: dict(levels)
            for strategy, levels in selector_state.post_selection_corrections.items()
        }
        corrections.update(
            {
                strategy: {90: 0.0, 95: 0.0}
                for strategy in WP5_FIXED_MODEL_STRATEGIES
            }
        )
        selected_rows = {strategy: -1 for strategy in WP5_SELECTION_STRATEGIES}
        scores = pd.DataFrame(
            columns=[
                "split_row_id",
                "allocation",
                "target",
                "strategy",
                "nominal_coverage",
                "alpha",
                "score",
            ]
        )
    intervals = apply_post_selection_corrections(
        inference.strategy_outputs,
        corrections,
    )

    def selected_for(allocation: str) -> pd.DataFrame:
        rows = intervals.loc[
            intervals["allocation"].astype(str).eq(allocation)
        ].reset_index(drop=True)
        if rows.empty:
            raise ValueError(f"WP5 selected allocation is empty: {allocation}")
        return rows.loc[:, list(POST_SELECTION_INTERVAL_COLUMNS)]

    def outputs_for(allocation: str) -> pd.DataFrame:
        rows = inference.strategy_outputs.loc[
            inference.strategy_outputs["allocation"].astype(str).eq(allocation)
        ].reset_index(drop=True)
        return rows.loc[:, list(STRATEGY_OUTPUT_COLUMNS)]

    def audit_for(allocation: str) -> pd.DataFrame:
        rows = inference.primary_candidate_audit.loc[
            inference.primary_candidate_audit["allocation"].astype(str).eq(
                allocation
            )
        ].reset_index(drop=True)
        return rows.loc[:, list(SCORED_CANDIDATE_COLUMNS)]

    other_allocations = tuple(
        allocation for allocation in allocation_names if allocation != "test"
    )
    return SelectionRegimeResult(
        selected_for("test"),
        outputs_for("test"),
        audit_for("test"),
        {
            allocation: selected_for(allocation)
            for allocation in other_allocations
        },
        {
            allocation: audit_for(allocation)
            for allocation in other_allocations
        },
        corrections,
        selected_rows,
        scores,
    )


def load_frozen_gate_certification(output_root: Path) -> GateCertification:
    root = Path(output_root) / "decision_gate"
    _bundle_hash(root / "development")
    _bundle_hash(root / "certification")
    payload = _read_json(root / "certification" / "gate_config.json")
    proposal_payload = dict(payload.get("proposal") or {})
    proposal = GateProposal(
        status=str(proposal_payload.get("status", "")),
        candidate_id=str(proposal_payload.get("candidate_id", "")),
        thresholds={
            str(key): float(value)
            for key, value in dict(
                proposal_payload.get("thresholds") or {}
            ).items()
        },
        quantiles={
            str(key): float(value)
            for key, value in dict(
                proposal_payload.get("quantiles") or {}
            ).items()
        },
    )
    operational_mode = str(payload.get("operational_mode", ""))
    status = str(payload.get("certification_status", ""))
    if operational_mode not in {"certified", "refer_all"} or not status:
        raise ValueError("WP5 frozen gate certification is invalid")
    # The persisted source state is currently refer-all with no risk object.
    # A future certified parent must expose a verifier-supported risk payload
    # before it can enter this final protocol.
    risk_payload = _read_json(
        root / "certification" / "risk_certification.json"
    ).get("risk")
    if risk_payload is not None:
        raise ValueError("WP5 does not support an unregistered source gate risk payload")
    return GateCertification(status, operational_mode, proposal, None)


def evaluate_decision_regime(
    sap_selection: SelectionRegimeResult,
    ei_selection: SelectionRegimeResult,
    test_registry: pd.DataFrame,
    *,
    regime: str,
    source_certification: GateCertification,
    gate_registry: pd.DataFrame | None = None,
    gate_outcomes: pd.DataFrame | None = None,
) -> DecisionRegimeResult:
    """Freeze one joint SAP/EI gate state and apply it to the common test set."""
    few_shot = regime.startswith("few_shot_")
    test_inputs = build_final_property_inputs(
        test_registry,
        sap_selection.test_selected_intervals,
        sap_selection.test_primary_audit,
        ei_selection.test_selected_intervals,
        ei_selection.test_primary_audit,
        allocation=regime,
    )
    if not few_shot:
        if gate_registry is not None or gate_outcomes is not None:
            raise ValueError("WP5 source/zero-shot gate cannot consume adaptation rows")
        certification = source_certification
        decisions = apply_gate_to_evaluation(
            test_inputs,
            certification.proposal,
            operational_mode=certification.operational_mode,
        )
        return DecisionRegimeResult(
            test_inputs,
            decisions,
            None,
            None,
            {
                "feasible": False,
                "status": "frozen_source_gate",
                "source_operational_mode": certification.operational_mode,
            },
            certification,
            pd.DataFrame(columns=list(DEVELOPMENT_METRIC_COLUMNS)),
        )
    if gate_registry is None:
        raise ValueError("WP5 few-shot gate requires its registered role")
    gate_rows = gate_registry.loc[
        :,
        ["split_row_id", "dwelling_key", "building_group_key", "workbook_row"],
    ]
    split = build_gate_split_manifest(gate_rows)
    sap_intervals = sap_selection.allocation_selected_intervals[
        EXTERNAL_GATE_CALIBRATION_ROLE
    ]
    ei_intervals = ei_selection.allocation_selected_intervals[
        EXTERNAL_GATE_CALIBRATION_ROLE
    ]
    calibration_inputs = build_final_property_inputs(
        gate_registry,
        sap_intervals,
        sap_selection.allocation_primary_audits[
            EXTERNAL_GATE_CALIBRATION_ROLE
        ],
        ei_intervals,
        ei_selection.allocation_primary_audits[
            EXTERNAL_GATE_CALIBRATION_ROLE
        ],
        allocation=regime,
        gate_roles=split["gate_role"],
    )
    label_free_feasibility = assess_gate_feasibility(split)
    if label_free_feasibility.feasible and gate_outcomes is None:
        raise ValueError("WP5 feasible few-shot gate requires authorized outcomes")
    if not label_free_feasibility.feasible and gate_outcomes is not None:
        raise ValueError("WP5 infeasible few-shot gate outcomes must remain sealed")
    feasibility, certification, development = calibrate_external_gate(
        calibration_inputs,
        gate_outcomes,
    )
    if feasibility != label_free_feasibility:
        raise ValueError("WP5 gate feasibility is not deterministic")
    decisions = apply_gate_to_evaluation(
        test_inputs,
        certification.proposal,
        operational_mode=certification.operational_mode,
    )
    return DecisionRegimeResult(
        test_inputs,
        decisions,
        calibration_inputs,
        split,
        asdict(feasibility),
        certification,
        development,
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def load_allocation_point(
    final_root: Path,
    city_slug: str,
    allocation: str,
    model_name: str,
    target: str,
) -> AllocationPoint:
    directory = _point_directory(
        final_root, city_slug, allocation, model_name, target
    )
    inference = load_point_inference(directory)
    registry = pd.read_csv(directory / "registry.csv").loc[
        :, list(WP5_REGISTRY_COLUMNS)
    ]
    if tuple(inference.predictions["split_row_id"].astype(str)) != tuple(
        registry["split_row_id"].astype(str)
    ):
        raise ValueError("WP5 point bundle registry is misaligned")
    return AllocationPoint(registry, inference)


def _model_interval_directory(
    final_root: Path,
    city_slug: str,
    regime: str,
    model_name: str,
    target: str,
) -> Path:
    return (
        Path(final_root)
        / "model_intervals"
        / city_slug
        / regime
        / model_name
        / target
    )


def _model_adaptation_directory(
    final_root: Path,
    city_slug: str,
    regime: str,
    model_name: str,
    target: str,
) -> Path:
    return (
        Path(final_root)
        / "adaptation"
        / city_slug
        / regime
        / "model_intervals"
        / model_name
        / target
    )


def publish_model_regime_result(
    result: ModelRegimeResult,
    state: FrozenModelState,
    *,
    final_root: Path,
    city_slug: str,
    regime: str,
    authorization: OutcomeAuthorization,
    protocol_hash: str,
    formal: bool,
) -> Path:
    configuration = {
        "city_slug": city_slug,
        "regime": regime,
        "model": state.model_name,
        "target": state.target,
        "k": state.k,
        "weighting": state.weighting,
        "support_thresholds": asdict(state.thresholds),
        "test_rows": int(result.test_intervals["split_row_id"].nunique()),
        "nominal_coverages": [90, 95],
    }
    parent_hashes = {"protocol": protocol_hash, **state.parent_hashes}
    if result.calibration is not None:
        if result.external_residuals is None:
            raise ValueError("WP5 adapted interval result has no residual rows")
        adaptation_dir = _model_adaptation_directory(
            final_root,
            city_slug,
            regime,
            state.model_name,
            state.target,
        )
        calibration_payload = {
            "corrections": {
                str(level): value
                for level, value in result.calibration.corrections.items()
            },
            "allocation_rows": {
                allocation: int(rows["split_row_id"].nunique())
                for allocation, rows in result.allocation_intervals.items()
            },
        }
        adaptation_frames = {
            "external_residuals.csv": result.external_residuals,
            "per_model_scores.csv": result.calibration.scores,
            **{
                f"{allocation}_intervals.csv": rows
                for allocation, rows in result.allocation_intervals.items()
            },
        }
        _publish_leaf(
            adaptation_dir,
            frames=adaptation_frames,
            json_payloads={"calibration.json": calibration_payload},
            configuration={**configuration, "scope": "adaptation"},
            input_hashes={
                "external_residual_rows": canonical_json_sha256(
                    result.external_residuals.astype(str).to_dict(orient="records")
                ),
                "per_model_scores": canonical_json_sha256(
                    result.calibration.scores.astype(str).to_dict(orient="records")
                ),
            },
            parent_hashes=parent_hashes,
            authorization_token=authorization.token,
            label_free=False,
            formal=formal,
        )
        parent_hashes["adaptation"] = _bundle_hash(adaptation_dir)
    directory = _model_interval_directory(
        final_root,
        city_slug,
        regime,
        state.model_name,
        state.target,
    )
    return _publish_leaf(
        directory,
        frames={"test_intervals.csv": result.test_intervals},
        configuration={**configuration, "scope": "test"},
        input_hashes={
            "test_rows": canonical_json_sha256(
                result.test_intervals["split_row_id"].astype(str).tolist()
            )
        },
        parent_hashes=parent_hashes,
        authorization_token=authorization.token,
        label_free=True,
        formal=formal,
    )


def load_model_regime_result(
    final_root: Path,
    city_slug: str,
    regime: str,
    model_name: str,
    target: str,
) -> ModelRegimeResult:
    directory = _model_interval_directory(
        final_root, city_slug, regime, model_name, target
    )
    _bundle_hash(directory)
    test = pd.read_csv(directory / "test_intervals.csv").loc[
        :, list(WP5_MODEL_INTERVAL_COLUMNS)
    ]
    adaptation_dir = _model_adaptation_directory(
        final_root, city_slug, regime, model_name, target
    )
    if not adaptation_dir.exists():
        return ModelRegimeResult(test, {}, None, None)
    _bundle_hash(adaptation_dir)
    payload = _read_json(adaptation_dir / "calibration.json")
    corrections = {
        int(level): float(value)
        for level, value in dict(payload["corrections"]).items()
    }
    scores = pd.read_csv(adaptation_dir / "per_model_scores.csv")
    allocation_intervals = {
        allocation: pd.read_csv(
            adaptation_dir / f"{allocation}_intervals.csv"
        ).loc[:, list(WP5_MODEL_INTERVAL_COLUMNS)]
        for allocation in payload["allocation_rows"]
    }
    residuals = pd.read_csv(adaptation_dir / "external_residuals.csv").loc[
        :, list(WP5_REFERENCE_RESIDUAL_COLUMNS)
    ]
    return ModelRegimeResult(
        test,
        allocation_intervals,
        PerModelCalibration(corrections, scores),
        residuals,
    )


def _selection_directory(
    final_root: Path,
    city_slug: str,
    regime: str,
    target: str,
) -> Path:
    return Path(final_root) / "selection" / city_slug / regime / target


def publish_selection_regime_result(
    result: SelectionRegimeResult,
    selector_state: FrozenSelectorState,
    *,
    final_root: Path,
    city_slug: str,
    regime: str,
    authorization: OutcomeAuthorization,
    protocol_hash: str,
    model_parent_hashes: Mapping[str, str],
    formal: bool,
) -> Path:
    directory = _selection_directory(
        final_root, city_slug, regime, selector_state.target
    )
    correction_payload = {
        "corrections": {
            strategy: (
                None
                if levels is None
                else {str(level): value for level, value in levels.items()}
            )
            for strategy, levels in result.correction_state.items()
        },
        "selected_calibration_rows": result.correction_selected_rows,
    }
    frames = {
        "test_selected_intervals.csv": result.test_selected_intervals,
        "test_strategy_outputs.csv": result.test_strategy_outputs,
        "test_primary_candidate_audit.csv": result.test_primary_audit,
        "post_selection_scores.csv": result.correction_scores,
        **{
            f"{allocation}_selected_intervals.csv": rows
            for allocation, rows in result.allocation_selected_intervals.items()
        },
        **{
            f"{allocation}_primary_candidate_audit.csv": rows
            for allocation, rows in result.allocation_primary_audits.items()
        },
    }
    configuration = {
        "city_slug": city_slug,
        "regime": regime,
        "target": selector_state.target,
        "strategies": list(WP5_SELECTION_STRATEGIES),
        "test_rows": int(
            result.test_selected_intervals["split_row_id"].nunique()
        ),
        "allocation_rows": {
            allocation: int(rows["split_row_id"].nunique())
            for allocation, rows in result.allocation_selected_intervals.items()
        },
    }
    return _publish_leaf(
        directory,
        frames=frames,
        json_payloads={"correction_state.json": correction_payload},
        configuration=configuration,
        input_hashes={
            "test_strategy_outputs": canonical_json_sha256(
                result.test_strategy_outputs.astype(str).to_dict(
                    orient="records"
                )
            )
        },
        parent_hashes={
            "protocol": protocol_hash,
            "selector": selector_state.parent_hash,
            **dict(model_parent_hashes),
        },
        authorization_token=authorization.token,
        label_free=False,
        formal=formal,
    )


def load_selection_regime_result(
    final_root: Path,
    city_slug: str,
    regime: str,
    target: str,
) -> SelectionRegimeResult:
    directory = _selection_directory(final_root, city_slug, regime, target)
    _bundle_hash(directory)
    manifest = _read_json(directory / "artifact_manifest.json")
    configuration = dict(manifest["configuration"])
    allocations = tuple(dict(configuration["allocation_rows"]))
    correction_payload = _read_json(directory / "correction_state.json")
    corrections = {
        strategy: (
            None
            if levels is None
            else {
                int(level): float(value)
                for level, value in dict(levels).items()
            }
        )
        for strategy, levels in dict(
            correction_payload["corrections"]
        ).items()
    }
    return SelectionRegimeResult(
        pd.read_csv(directory / "test_selected_intervals.csv").loc[
            :, list(POST_SELECTION_INTERVAL_COLUMNS)
        ],
        pd.read_csv(directory / "test_strategy_outputs.csv").loc[
            :, list(STRATEGY_OUTPUT_COLUMNS)
        ],
        pd.read_csv(directory / "test_primary_candidate_audit.csv").loc[
            :, list(SCORED_CANDIDATE_COLUMNS)
        ],
        {
            allocation: pd.read_csv(
                directory / f"{allocation}_selected_intervals.csv"
            ).loc[:, list(POST_SELECTION_INTERVAL_COLUMNS)]
            for allocation in allocations
        },
        {
            allocation: pd.read_csv(
                directory / f"{allocation}_primary_candidate_audit.csv"
            ).loc[:, list(SCORED_CANDIDATE_COLUMNS)]
            for allocation in allocations
        },
        corrections,
        {
            str(key): int(value)
            for key, value in dict(
                correction_payload["selected_calibration_rows"]
            ).items()
        },
        pd.read_csv(directory / "post_selection_scores.csv"),
    )


def _decision_directory(
    final_root: Path,
    city_slug: str,
    regime: str,
) -> Path:
    return Path(final_root) / "decision" / city_slug / regime


def publish_decision_regime_result(
    result: DecisionRegimeResult,
    *,
    final_root: Path,
    city_slug: str,
    regime: str,
    authorization: OutcomeAuthorization,
    protocol_hash: str,
    selection_parent_hashes: Mapping[str, str],
    source_gate_parent_hash: str,
    formal: bool,
) -> Path:
    directory = _decision_directory(final_root, city_slug, regime)
    configuration = {
        "city_slug": city_slug,
        "regime": regime,
        "test_rows": len(result.test_decisions),
        "operational_mode": result.certification.operational_mode,
        "certification_status": result.certification.status,
        "candidate_id": result.certification.proposal.candidate_id,
        "feasibility": result.feasibility,
    }
    json_payloads = {
        "gate_state.json": {
            "feasibility": result.feasibility,
            "certification": _json_safe(asdict(result.certification)),
        }
    }
    frames = {
        "test_property_inputs.csv": result.test_property_inputs,
        "test_property_decisions.csv": result.test_decisions,
    }
    if result.calibration_property_inputs is not None:
        assert result.gate_split is not None
        frames.update(
            {
                "gate_calibration_property_inputs.csv": (
                    result.calibration_property_inputs
                ),
                "gate_split.csv": result.gate_split,
                "gate_development_metrics.csv": result.development_metrics,
            }
        )
    return _publish_leaf(
        directory,
        frames=frames,
        json_payloads=json_payloads,
        configuration=configuration,
        input_hashes={
            "test_property_inputs": canonical_json_sha256(
                result.test_property_inputs.astype(str).to_dict(
                    orient="records"
                )
            )
        },
        parent_hashes={
            "protocol": protocol_hash,
            "source_gate": source_gate_parent_hash,
            **dict(selection_parent_hashes),
        },
        authorization_token=authorization.token,
        label_free=False,
        formal=formal,
    )


def _subset_outcomes(
    outcomes: pd.DataFrame,
    registry: pd.DataFrame,
) -> pd.DataFrame:
    indexed = outcomes.copy()
    indexed["split_row_id"] = indexed["split_row_id"].astype(str)
    if indexed["split_row_id"].duplicated().any():
        raise ValueError("WP5 cached outcomes are not row-unique")
    indexed = indexed.set_index("split_row_id")
    identifiers = registry["split_row_id"].astype(str)
    if not set(identifiers).issubset(indexed.index):
        raise ValueError("WP5 outcome subset is unavailable")
    selected = indexed.loc[identifiers, list(TARGETS)].reset_index()
    if tuple(selected["split_row_id"].astype(str)) != tuple(identifiers):
        raise ValueError("WP5 outcome subset order is invalid")
    return selected.loc[:, ["split_row_id", *TARGETS]]


def _load_role_outcomes(
    city: CitySpec,
    role: str,
    registry: pd.DataFrame,
    authorization: OutcomeAuthorization,
    *,
    access_ledger_path: Path,
    canonical_data_dir: Path,
    multicity_root: Path,
) -> pd.DataFrame:
    split = "train" if role == EXTERNAL_RESIDUAL_ROLE else "val"
    workbook = city_workbook_path(
        city,
        split,
        canonical_data_dir=canonical_data_dir,
        multicity_root=multicity_root,
    )
    outcomes, access = load_authorized_outcomes(
        workbook,
        registry,
        authorization,
        city_slug=city.slug,
        split=split,
        role=role,
        stage="evaluate",
    )
    append_outcome_access(
        access_ledger_path,
        authorization,
        access,
        stage="evaluate",
    )
    return outcomes


def _regimes_for_city(city: CitySpec) -> tuple[str, ...]:
    return (
        ("within_city",)
        if city.role == "source"
        else (
            "zero_shot",
            "few_shot_500",
            "few_shot_2000",
            "few_shot_5000",
        )
    )


def _regime_budget(regime: str) -> int:
    if not regime.startswith("few_shot_"):
        raise ValueError("WP5 regime has no few-shot budget")
    budget = int(regime.removeprefix("few_shot_"))
    if budget not in WP5_FEWSHOT_BUDGETS:
        raise ValueError("WP5 few-shot regime budget is invalid")
    return budget


def _model_result_complete(
    final_root: Path,
    city_slug: str,
    regime: str,
    model_name: str,
    target: str,
) -> bool:
    interval = _model_interval_directory(
        final_root, city_slug, regime, model_name, target
    )
    if not interval.exists():
        return False
    if regime.startswith("few_shot_") and not _model_adaptation_directory(
        final_root, city_slug, regime, model_name, target
    ).exists():
        return False
    return True


def _query_positions(
    maximum_ids: Sequence[str],
    requested_ids: Sequence[str],
) -> np.ndarray:
    lookup = {str(value): index for index, value in enumerate(maximum_ids)}
    if len(lookup) != len(maximum_ids):
        raise ValueError("WP5 maximum query rows are not unique")
    try:
        positions = np.asarray([lookup[str(value)] for value in requested_ids], dtype=int)
    except KeyError as error:
        raise ValueError("WP5 requested query is not nested in maximum query") from error
    if len(set(positions.tolist())) != len(positions):
        raise ValueError("WP5 requested query positions are duplicated")
    return positions


def run_evaluation_stage(
    authorization: OutcomeAuthorization,
    *,
    protocol_dir: Path,
    output_root: Path = FOUNDATION_OUTPUT_ROOT,
    canonical_data_dir: Path = CANONICAL_DATA_DIR,
    multicity_root: Path = MULTICITY_DATA_DIR,
    device: str = "cpu",
    batch_size: int = 256,
    reference_batch_size: int = 2_048,
    query_batch_size: int = 64,
    tree_workers: int = 1,
    formal: bool = True,
) -> Path:
    """Execute all frozen row-level WP5 states without opening test labels."""
    protocol_dir = Path(protocol_dir)
    output_root = Path(output_root)
    if formal and (
        output_root.resolve() != FOUNDATION_OUTPUT_ROOT.resolve()
        or Path(canonical_data_dir).resolve() != CANONICAL_DATA_DIR.resolve()
        or Path(multicity_root).resolve() != MULTICITY_DATA_DIR.resolve()
        or protocol_dir.resolve()
        != output_root.resolve() / "final_evaluation" / "protocol"
    ):
        raise ValueError("formal WP5 evaluation requires canonical paths")
    final_root = output_root / "final_evaluation"
    if formal:
        verify_authorized_protocol(protocol_dir, output_root, authorization)
    access_ledger_path = final_root / "access_ledger.json"
    initialize_access_ledger(access_ledger_path, authorization)
    run_point_prediction_stage(
        authorization,
        protocol_dir=protocol_dir,
        output_root=output_root,
        canonical_data_dir=canonical_data_dir,
        multicity_root=multicity_root,
        device=device,
        batch_size=batch_size,
        formal=formal,
    )
    fewshot = pd.read_csv(protocol_dir / "fewshot_manifest.csv").loc[
        :, list(WP5_FEWSHOT_MANIFEST_COLUMNS)
    ]
    protocol_hash = sha256_file(protocol_dir / "checksums.sha256")
    source_certification = load_frozen_gate_certification(output_root)
    source_gate_parent_hash = _bundle_hash(
        output_root / "decision_gate" / "certification"
    )

    for city in CITY_SPECS:
        regimes = _regimes_for_city(city)
        registry_root = protocol_dir / "city_registries" / city.slug
        test_registry = pd.read_csv(registry_root / "test.csv").loc[
            :, list(WP5_REGISTRY_COLUMNS)
        ]
        role_registries: dict[int, dict[str, pd.DataFrame]] = {}
        role_max_registries: dict[str, pd.DataFrame] = {}
        if city.role == "external":
            source_registries = {
                split: pd.read_csv(registry_root / f"{split}.csv").loc[
                    :, list(WP5_REGISTRY_COLUMNS)
                ]
                for split in ("train", "val")
            }
            for budget in WP5_FEWSHOT_BUDGETS:
                role_registries[budget] = {}
                for role in WP5_FEWSHOT_ROLES:
                    split = "train" if role == EXTERNAL_RESIDUAL_ROLE else "val"
                    role_registries[budget][role] = manifest_role_registry(
                        fewshot,
                        source_registries[split],
                        city_slug=city.slug,
                        budget=budget,
                        role=role,
                    )
            role_max_registries = role_registries[max(WP5_FEWSHOT_BUDGETS)]

        missing_few_model = city.role == "external" and any(
            not _model_result_complete(
                final_root, city.slug, regime, model_name, target
            )
            for regime in regimes
            if regime.startswith("few_shot_")
            for model_name in FOUNDATION_MODELS
            for target in TARGETS
        )
        missing_few_selection = city.role == "external" and any(
            not _selection_directory(
                final_root, city.slug, regime, target
            ).exists()
            for regime in regimes
            if regime.startswith("few_shot_")
            for target in TARGETS
        )
        cached_outcomes: dict[str, pd.DataFrame] = {}
        if missing_few_model:
            for role in (
                EXTERNAL_RESIDUAL_ROLE,
                EXTERNAL_PER_MODEL_CALIBRATION_ROLE,
            ):
                cached_outcomes[role] = _load_role_outcomes(
                    city,
                    role,
                    role_max_registries[role],
                    authorization,
                    access_ledger_path=access_ledger_path,
                    canonical_data_dir=canonical_data_dir,
                    multicity_root=multicity_root,
                )
        if missing_few_selection:
            cached_outcomes[EXTERNAL_POST_SELECTION_CALIBRATION_ROLE] = (
                _load_role_outcomes(
                    city,
                    EXTERNAL_POST_SELECTION_CALIBRATION_ROLE,
                    role_max_registries[
                        EXTERNAL_POST_SELECTION_CALIBRATION_ROLE
                    ],
                    authorization,
                    access_ledger_path=access_ledger_path,
                    canonical_data_dir=canonical_data_dir,
                    multicity_root=multicity_root,
                )
            )

        for model_name in FOUNDATION_MODELS:
            for target in TARGETS:
                missing_regimes = tuple(
                    regime
                    for regime in regimes
                    if not _model_result_complete(
                        final_root, city.slug, regime, model_name, target
                    )
                )
                if not missing_regimes:
                    continue
                state = load_frozen_model_state(output_root, model_name, target)
                test_point = load_allocation_point(
                    final_root, city.slug, "test", model_name, target
                )
                max_adaptation_points: dict[str, AllocationPoint] = {}
                if city.role == "external":
                    for role in WP5_FEWSHOT_ROLES:
                        maximum = load_allocation_point(
                            final_root, city.slug, role, model_name, target
                        )
                        max_adaptation_points[role] = maximum
                maximum_query_points = {"test": test_point}
                maximum_query_points.update(
                    {
                        role: point
                        for role, point in max_adaptation_points.items()
                        if role != EXTERNAL_RESIDUAL_ROLE
                    }
                )
                maximum_prediction, maximum_representations, _ = (
                    concatenate_allocation_points(maximum_query_points)
                )
                source_neighbors = query_exact_neighbors(
                    model_name,
                    maximum_representations,
                    state.reference_representations,
                    k=state.k,
                    reference_batch_size=reference_batch_size,
                    query_batch_size=query_batch_size,
                    tree_workers=tree_workers,
                )
                maximum_ids = maximum_prediction.row_ids
                del maximum_representations, maximum_prediction

                for regime in missing_regimes:
                    if regime.startswith("few_shot_"):
                        budget = _regime_budget(regime)
                        current_adaptation = {
                            role: subset_allocation_point(
                                max_adaptation_points[role],
                                role_registries[budget][role],
                            )
                            for role in WP5_FEWSHOT_ROLES
                        }
                        query_points = {"test": test_point}
                        query_points.update(
                            {
                                role: point
                                for role, point in current_adaptation.items()
                                if role != EXTERNAL_RESIDUAL_ROLE
                            }
                        )
                        current_ids = tuple(
                            row_id
                            for point in query_points.values()
                            for row_id in point.inference.predictions[
                                "split_row_id"
                            ].astype(str)
                        )
                        cached_neighbors = subset_neighbor_batch(
                            source_neighbors,
                            _query_positions(
                                maximum_ids, current_ids
                            ),
                        )
                        result = evaluate_model_regime(
                            state,
                            test_point,
                            regime=regime,
                            adaptation_points=current_adaptation,
                            residual_outcomes=_subset_outcomes(
                                cached_outcomes[EXTERNAL_RESIDUAL_ROLE],
                                role_registries[budget][EXTERNAL_RESIDUAL_ROLE],
                            ),
                            calibration_outcomes=_subset_outcomes(
                                cached_outcomes[
                                    EXTERNAL_PER_MODEL_CALIBRATION_ROLE
                                ],
                                role_registries[budget][
                                    EXTERNAL_PER_MODEL_CALIBRATION_ROLE
                                ],
                            ),
                            source_neighbors=cached_neighbors,
                            reference_batch_size=reference_batch_size,
                            query_batch_size=query_batch_size,
                            tree_workers=tree_workers,
                        )
                    else:
                        cached_neighbors = subset_neighbor_batch(
                            source_neighbors,
                            _query_positions(
                                maximum_ids,
                                tuple(
                                    test_point.inference.predictions[
                                        "split_row_id"
                                    ].astype(str)
                                ),
                            ),
                        )
                        result = evaluate_model_regime(
                            state,
                            test_point,
                            regime=regime,
                            source_neighbors=cached_neighbors,
                            reference_batch_size=reference_batch_size,
                            query_batch_size=query_batch_size,
                            tree_workers=tree_workers,
                        )
                    directory = publish_model_regime_result(
                        result,
                        state,
                        final_root=final_root,
                        city_slug=city.slug,
                        regime=regime,
                        authorization=authorization,
                        protocol_hash=protocol_hash,
                        formal=formal,
                    )
                    print(
                        f"WP5 intervals {city.slug} {regime} {model_name}/{target}",
                        flush=True,
                    )
                    del result
                del source_neighbors, state, test_point, max_adaptation_points

        for target in TARGETS:
            selector_state = load_frozen_selector_state(output_root, target)
            for regime in regimes:
                directory = _selection_directory(
                    final_root, city.slug, regime, target
                )
                if directory.exists():
                    _bundle_hash(directory)
                    continue
                model_results = {
                    model_name: load_model_regime_result(
                        final_root,
                        city.slug,
                        regime,
                        model_name,
                        target,
                    )
                    for model_name in FOUNDATION_MODELS
                }
                post_outcomes = None
                if regime.startswith("few_shot_"):
                    budget = _regime_budget(regime)
                    if EXTERNAL_POST_SELECTION_CALIBRATION_ROLE not in cached_outcomes:
                        cached_outcomes[
                            EXTERNAL_POST_SELECTION_CALIBRATION_ROLE
                        ] = _load_role_outcomes(
                            city,
                            EXTERNAL_POST_SELECTION_CALIBRATION_ROLE,
                            role_max_registries[
                                EXTERNAL_POST_SELECTION_CALIBRATION_ROLE
                            ],
                            authorization,
                            access_ledger_path=access_ledger_path,
                            canonical_data_dir=canonical_data_dir,
                            multicity_root=multicity_root,
                        )
                    post_outcomes = _subset_outcomes(
                        cached_outcomes[
                            EXTERNAL_POST_SELECTION_CALIBRATION_ROLE
                        ],
                        role_registries[budget][
                            EXTERNAL_POST_SELECTION_CALIBRATION_ROLE
                        ],
                    )
                selection = evaluate_selection_regime(
                    model_results,
                    selector_state,
                    regime=regime,
                    post_selection_outcomes=post_outcomes,
                )
                model_parents = {
                    model_name: _bundle_hash(
                        _model_interval_directory(
                            final_root,
                            city.slug,
                            regime,
                            model_name,
                            target,
                        )
                    )
                    for model_name in FOUNDATION_MODELS
                }
                publish_selection_regime_result(
                    selection,
                    selector_state,
                    final_root=final_root,
                    city_slug=city.slug,
                    regime=regime,
                    authorization=authorization,
                    protocol_hash=protocol_hash,
                    model_parent_hashes=model_parents,
                    formal=formal,
                )
                print(
                    f"WP5 selection {city.slug} {regime} {target}", flush=True
                )
                del selection, model_results

        gate_outcomes_by_budget: dict[int, pd.DataFrame] = {}
        for regime in regimes:
            decision_dir = _decision_directory(final_root, city.slug, regime)
            if decision_dir.exists():
                _bundle_hash(decision_dir)
                continue
            sap_selection = load_selection_regime_result(
                final_root, city.slug, regime, "SAP"
            )
            ei_selection = load_selection_regime_result(
                final_root, city.slug, regime, "EI"
            )
            current_gate_registry = None
            current_gate_outcomes = None
            if regime.startswith("few_shot_"):
                budget = _regime_budget(regime)
                current_gate_registry = role_registries[budget][
                    EXTERNAL_GATE_CALIBRATION_ROLE
                ]
                split = build_gate_split_manifest(
                    current_gate_registry.loc[
                        :,
                        [
                            "split_row_id",
                            "dwelling_key",
                            "building_group_key",
                            "workbook_row",
                        ],
                    ]
                )
                feasible = assess_gate_feasibility(split).feasible
                if feasible:
                    if budget not in gate_outcomes_by_budget:
                        gate_outcomes_by_budget[budget] = _load_role_outcomes(
                            city,
                            EXTERNAL_GATE_CALIBRATION_ROLE,
                            role_registries[budget][
                                EXTERNAL_GATE_CALIBRATION_ROLE
                            ],
                            authorization,
                            access_ledger_path=access_ledger_path,
                            canonical_data_dir=canonical_data_dir,
                            multicity_root=multicity_root,
                        )
                    current_gate_outcomes = gate_outcomes_by_budget[budget]
            decision = evaluate_decision_regime(
                sap_selection,
                ei_selection,
                test_registry,
                regime=regime,
                source_certification=source_certification,
                gate_registry=current_gate_registry,
                gate_outcomes=current_gate_outcomes,
            )
            selection_parents = {
                target: _bundle_hash(
                    _selection_directory(
                        final_root, city.slug, regime, target
                    )
                )
                for target in TARGETS
            }
            publish_decision_regime_result(
                decision,
                final_root=final_root,
                city_slug=city.slug,
                regime=regime,
                authorization=authorization,
                protocol_hash=protocol_hash,
                selection_parent_hashes=selection_parents,
                source_gate_parent_hash=source_gate_parent_hash,
                formal=formal,
            )
            print(f"WP5 decision {city.slug} {regime}", flush=True)
            del decision, sap_selection, ei_selection
        print(f"WP5 city complete {city.slug}", flush=True)

    completion = final_root / "evaluation_complete"
    return _publish_leaf(
        completion,
        configuration={
            "cities": [city.slug for city in CITY_SPECS],
            "model_interval_leaves": 252,
            "selection_leaves": 42,
            "decision_leaves": 21,
            "test_outcomes_opened_during_evaluate": False,
            "registered_prior_incident_opens": 2,
            "external_adaptation_only": True,
        },
        input_hashes={
            "access_ledger": sha256_file(access_ledger_path),
            "protocol": protocol_hash,
        },
        parent_hashes={
            "protocol": protocol_hash,
            "authorization": authorization.token,
        },
        authorization_token=authorization.token,
        label_free=True,
        formal=formal,
    )
