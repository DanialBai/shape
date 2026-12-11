"""Filesystem orchestration and outcome authorization for WP5."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
from typing import Any, Mapping
from uuid import uuid4

import numpy as np
import pandas as pd

from property_energy.config import MODEL_FEATURES, TARGETS
from property_energy.data_prep.cities import CITY_SPECS, CitySpec
from property_energy.data_prep.reporting import (
    sha256_file,
    verify_checksum_manifest,
)
from property_energy.modeling.artifacts import (
    model_target_checksums,
    write_checksum_manifest,
)
from property_energy.modeling.contracts import (
    ModelAdapter,
    PredictionBatch,
    clip_operational_predictions,
)
from property_energy.modeling.multimodal_training import MultimodalAdapter
from property_energy.modeling.protocol import (
    CANONICAL_DATA_DIR,
    FINAL_EVALUATION_VERSION,
    FOUNDATION_MODELS,
    FOUNDATION_OUTPUT_ROOT,
    INTERVAL_ALPHAS,
    MULTICITY_DATA_DIR,
)
from property_energy.modeling.provenance import (
    artifact_provenance,
    canonical_json_sha256,
    git_metadata,
)
from property_energy.modeling.runner import load_model_adapter
from property_energy.modeling.sample_selection import (
    POST_SELECTION_INTERVAL_COLUMNS,
    POST_SELECTION_SCORE_COLUMNS,
    SCORED_CANDIDATE_COLUMNS,
    STRATEGY_OUTPUT_COLUMNS,
)
from property_energy.modeling.decision_gate import (
    GATE_SPLIT_COLUMNS,
    PROPERTY_GATE_INPUT_COLUMNS,
)
from property_energy.modeling.wp5 import (
    WP5_BASE_INTERVAL_COLUMNS,
    WP5_MODEL_INTERVAL_COLUMNS,
    WP5_PER_MODEL_SCORE_COLUMNS,
    WP5_PROPERTY_DECISION_COLUMNS,
    WP5_REFERENCE_RESIDUAL_COLUMNS,
)
from property_energy.modeling.wp5_metrics import (
    BOOTSTRAP_INTERVAL_COLUMNS,
    DECISION_METRIC_COLUMNS,
    INTERVAL_ASSOCIATION_COLUMNS,
    INTERVAL_METRIC_COLUMNS,
    POINT_METRIC_COLUMNS,
    REFERRAL_REASON_COLUMNS,
    RISK_COVERAGE_COLUMNS,
    SELECTION_METRIC_COLUMNS,
    SUBGROUP_METRIC_COLUMNS,
)
from property_energy.modeling.wp5_protocol import (
    EXTERNAL_GATE_CALIBRATION_ROLE,
    EXTERNAL_PER_MODEL_CALIBRATION_ROLE,
    EXTERNAL_POST_SELECTION_CALIBRATION_ROLE,
    EXTERNAL_RESIDUAL_ROLE,
    WP5_CITY_SLUGS,
    WP5_EXTERNAL_CITY_SLUGS,
    WP5_FEWSHOT_BUDGETS,
    WP5_FEWSHOT_MANIFEST_COLUMNS,
    WP5_FEWSHOT_ROLES,
    WP5_EXPLANATION_REGIME_STATE_COLUMNS,
    WP5_FINAL_EXPLANATION_SAMPLE_COLUMNS,
    WP5_REGIMES,
    WP5_REGISTRY_COLUMNS,
    WP5_ROLE_SHARES,
    build_city_registry,
    build_fewshot_manifest,
)


WP5_PARENT_SHA256: Mapping[str, str] = {
    "foundation_success.json": (
        "a0cb029806336ad7889ba701378c313c6fc87267a0dac2a186f207394e0ffd70"
    ),
    "wp2_success.json": (
        "9514755e5dad308c706980a3bf7451ea0fff03a7338e02d4fa47a5756b7d4406"
    ),
    "wp3_success.json": (
        "3ad6920c74bd429d938e8444c5d2de80c6223a6b2e0929b2d4747ee68c4a2db4"
    ),
    "decision_gate_success.json": (
        "7dd9d9de0d97651489e63e94800cf93f2235c1dcd93fc63e9d686efe1c4d3c97"
    ),
    "wp4_success.json": (
        "dc014ff6dcf1141c44c57d2db62c3bae26097d9a1f4aa2c33d5dc5996e51b1c4"
    ),
}
WP5_MULTICITY_CHECKSUM_SHA256 = (
    "3d848824d72cb576d9de004a48be79ab35d73156575a15232c1ea040456df319"
)
WP5_WP4_CONFIGURATION_SHA256 = (
    "472c55e1024a4f7be09d3d61e9487f4995fb04691979bb44816b763487ce57c7"
)
WP5_PRE_UNSEALING_INCIDENT_ID = (
    "wp5_pre_unsealing_structural_equality_check_v1"
)
WP5_REGISTERED_PRIOR_OUTCOME_OPENS = 2
WP5_REGISTERED_PRIOR_EXTERNAL_OPENS = 0

WP5_METRIC_REGISTRY: Mapping[str, tuple[str, ...]] = {
    "point": ("MAE", "RMSE", "R2"),
    "interval": (
        "coverage",
        "coverage_gap",
        "mean_width",
        "median_width",
        "interval_score",
        "lower_tail_failure",
        "upper_tail_failure",
        "global_fallback_rate",
        "unsupported_rate",
    ),
    "selection": (
        "MAE",
        "RMSE",
        "R2",
        "serious_error_rate",
        "selection_rate",
        "referral_rate",
        "global_best_improvement",
        "oracle_regret",
        "coverage",
        "mean_width",
    ),
    "decision": (
        "proposed_acceptance_rate",
        "operational_acceptance_rate",
        "referral_rate",
        "serious_error_rate",
        "conservative_serious_error_upper",
        "failure_capture_rate",
        "risk_coverage_auc",
        "sap_grade_mismatch_rate",
        "ei_grade_mismatch_rate",
    ),
    "subgroup": (
        "MAE",
        "serious_error_rate",
        "coverage_90",
        "coverage_95",
        "mean_width_95",
    ),
    "interval_association": (
        "d_k:spearman_rho",
        "n_eff:spearman_rho",
        "width_95:spearman_rho",
    ),
    "risk_coverage": (
        "joint_serious_error_rate",
        "sap_mae",
        "ei_mae",
    ),
    "referral": ("reason_rate",),
    "switching": (
        "model_switch_rate",
        "referral_to_selection_rows",
        "selection_to_referral_rows",
    ),
    "explanation_pairs": (
        "additivity:maximum_absolute_residual",
        "fidelity:deletion_auc",
        "fidelity:retention_auc",
        "fidelity:deletion_auc_gain",
        "fidelity:retention_auc_gain",
        "global_consistency:local_global_rank_spearman",
        "error_association:absolute_attribution_vs_absolute_error_spearman",
        "background_stability:spearman",
        "background_stability:top5_jaccard",
        "background_stability:sign_agreement",
        "background_stability:magnitude_cosine",
        "input_stability:spearman",
        "input_stability:top5_jaccard",
        "input_stability:sign_agreement",
        "input_stability:magnitude_cosine",
        "cross_model:top1_disagreement_rate",
        "cross_model:top5_disagreement_rate",
        "cross_model:median_prediction_disagreement",
        "cross_model:median_spearman",
        "cross_model:median_top5_jaccard",
        "support_association:absolute_attribution_vs_supported_spearman",
        "decision_association:absolute_attribution_vs_operational_accept_spearman",
        "subgroup_attribution:mean_absolute_attribution",
    ),
    "inference": (
        "bootstrap_lower_95",
        "bootstrap_upper_95",
        "finite_replicates",
    ),
    "undefined_reasons": (
        "",
        "no_selected_predictions",
        "no_operational_acceptances",
        "constant_or_insufficient_values",
        "insufficient_support_for_subgroup_inference",
        "no_structurally_eligible_rows",
        "constant_rank_vector",
        "all_stability_values_undefined",
        "all_cross_model_values_undefined",
        "nonadditive_marginal_replacement",
    ),
}

WP5_AUTHORIZED_OUTCOME_ROLES: Mapping[str, tuple[str, ...]] = {
    "train": (EXTERNAL_RESIDUAL_ROLE,),
    "val": (
        EXTERNAL_PER_MODEL_CALIBRATION_ROLE,
        EXTERNAL_POST_SELECTION_CALIBRATION_ROLE,
        EXTERNAL_GATE_CALIBRATION_ROLE,
    ),
    "test": (
        "final_test_aggregate",
        "final_test_explain",
        "final_test_verify",
    ),
}
WP5_STAGE_OUTCOME_ROLES: Mapping[str, tuple[str, ...]] = {
    "evaluate": (
        EXTERNAL_RESIDUAL_ROLE,
        EXTERNAL_PER_MODEL_CALIBRATION_ROLE,
        EXTERNAL_POST_SELECTION_CALIBRATION_ROLE,
        EXTERNAL_GATE_CALIBRATION_ROLE,
    ),
    "aggregate": ("final_test_aggregate",),
    "explain": ("final_test_explain",),
    "verify_final": ("final_test_verify",),
}
WP5_ACCESS_LEDGER_KEYS: tuple[str, ...] = (
    "version",
    "authorization_token",
    "configuration_sha256",
    "git_commit",
    "incident_id",
    "registered_prior_outcome_opens",
    "registered_prior_external_opens",
    "events",
    "total_outcome_workbook_opens",
    "external_outcome_workbook_opens",
    "updated_at_utc",
)
WP5_ACCESS_EVENT_KEYS: tuple[str, ...] = (
    "sequence",
    "prior_event_sha256",
    "stage",
    "city_slug",
    "split",
    "role",
    "rows",
    "targets",
    "workbook_sha256",
    "registry_sha256",
    "accessed_at_utc",
    "event_sha256",
)


@dataclass(frozen=True)
class WP5Preparation:
    directory: Path
    configuration: dict[str, Any]
    fewshot_manifest: pd.DataFrame
    registries: dict[tuple[str, str], pd.DataFrame]


@dataclass(frozen=True)
class OutcomeAuthorization:
    token: str
    configuration_sha256: str
    git_commit: str
    outcome_access_authorized: bool
    test_external_access_count: int
    external_outcome_access_count: int = WP5_REGISTERED_PRIOR_EXTERNAL_OPENS
    incident_id: str = WP5_PRE_UNSEALING_INCIDENT_ID
    protocol_sha256: str = ""
    freeze_sha256: str = ""


@dataclass(frozen=True)
class OutcomeAccess:
    city_slug: str
    split: str
    role: str
    rows: int
    targets: tuple[str, ...]
    workbook_sha256: str
    registry_sha256: str


POINT_PREDICTION_COLUMNS: tuple[str, ...] = (
    "split_row_id",
    "allocation",
    "model",
    "target",
    "raw_prediction",
    "prediction",
    "prediction_out_of_range",
)
WP5_EXPLANATION_METRIC_COLUMNS: tuple[str, ...] = (
    "city_slug",
    "regime",
    "model",
    "target",
    "domain",
    "metric",
    "estimate",
    "lower_95",
    "upper_95",
    "finite_replicates",
    "p_value",
    "q_value",
    "rejected_fdr_0_05",
    "rows",
    "building_groups",
    "subgroup_axis",
    "subgroup_level",
    "inference_eligible",
    "evidence_stage",
    "undefined_reason",
)


@dataclass(frozen=True)
class PointInference:
    predictions: pd.DataFrame
    representations: np.ndarray
    diagnostics: dict[str, np.ndarray]


@dataclass(frozen=True)
class PointInferenceRun:
    city_slug: str
    allocation: str
    model_name: str
    target: str
    directory: Path
    reused: bool


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def initialize_access_ledger(
    path: Path,
    authorization: OutcomeAuthorization,
) -> dict[str, Any]:
    """Create the append-only hash-chained WP5 outcome-access ledger."""
    path = Path(path)
    if path.exists():
        return verify_access_ledger(path, authorization)
    if not authorization.outcome_access_authorized:
        raise PermissionError("WP5 access ledger requires outcome authorization")
    payload: dict[str, Any] = {
        "version": FINAL_EVALUATION_VERSION,
        "authorization_token": authorization.token,
        "configuration_sha256": authorization.configuration_sha256,
        "git_commit": authorization.git_commit,
        "incident_id": authorization.incident_id,
        "registered_prior_outcome_opens": (
            authorization.test_external_access_count
        ),
        "registered_prior_external_opens": (
            authorization.external_outcome_access_count
        ),
        "events": [],
        "total_outcome_workbook_opens": authorization.test_external_access_count,
        "external_outcome_workbook_opens": (
            authorization.external_outcome_access_count
        ),
        "updated_at_utc": _utc_now(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}-{uuid4().hex}.tmp")
    _write_json(temporary, payload)
    temporary.rename(path)
    return verify_access_ledger(path, authorization)


def verify_access_ledger(
    path: Path,
    authorization: OutcomeAuthorization,
) -> dict[str, Any]:
    payload = _read_json(Path(path))
    if set(payload) != set(WP5_ACCESS_LEDGER_KEYS):
        raise ValueError("WP5 access-ledger schema is invalid")
    required_identity = {
        "version": FINAL_EVALUATION_VERSION,
        "authorization_token": authorization.token,
        "configuration_sha256": authorization.configuration_sha256,
        "git_commit": authorization.git_commit,
        "incident_id": WP5_PRE_UNSEALING_INCIDENT_ID,
        "registered_prior_outcome_opens": WP5_REGISTERED_PRIOR_OUTCOME_OPENS,
        "registered_prior_external_opens": WP5_REGISTERED_PRIOR_EXTERNAL_OPENS,
    }
    for key, value in required_identity.items():
        if payload.get(key) != value:
            raise ValueError(f"WP5 access-ledger identity mismatch: {key}")
    events = payload.get("events")
    if not isinstance(events, list):
        raise ValueError("WP5 access-ledger events are invalid")
    prior = "0" * 64
    external_count = WP5_REGISTERED_PRIOR_EXTERNAL_OPENS
    for sequence, event in enumerate(events, start=1):
        if not isinstance(event, dict):
            raise ValueError("WP5 access-ledger event is invalid")
        if set(event) != set(WP5_ACCESS_EVENT_KEYS):
            raise ValueError("WP5 access-ledger event schema is invalid")
        recorded_hash = str(event.get("event_sha256", ""))
        unhashed = {key: value for key, value in event.items() if key != "event_sha256"}
        if (
            event.get("sequence") != sequence
            or event.get("prior_event_sha256") != prior
            or recorded_hash != canonical_json_sha256(unhashed)
            or event.get("targets") != list(TARGETS)
            or int(event.get("rows", 0)) < 1
        ):
            raise ValueError("WP5 access-ledger hash chain is invalid")
        prior = recorded_hash
        if str(event.get("city_slug")) in WP5_EXTERNAL_CITY_SLUGS:
            external_count += 1
    expected_total = WP5_REGISTERED_PRIOR_OUTCOME_OPENS + len(events)
    if (
        payload.get("total_outcome_workbook_opens") != expected_total
        or payload.get("external_outcome_workbook_opens") != external_count
    ):
        raise ValueError("WP5 access-ledger counters are invalid")
    return payload


def append_outcome_access(
    path: Path,
    authorization: OutcomeAuthorization,
    access: OutcomeAccess,
    *,
    stage: str,
) -> dict[str, Any]:
    if stage not in WP5_STAGE_OUTCOME_ROLES:
        raise ValueError("WP5 outcome-access stage is invalid")
    if access.role not in WP5_STAGE_OUTCOME_ROLES[stage]:
        raise PermissionError("WP5 outcome role is invalid for the access stage")
    payload = verify_access_ledger(path, authorization)
    events = list(payload["events"])
    prior = str(events[-1]["event_sha256"]) if events else "0" * 64
    event: dict[str, Any] = {
        "sequence": len(events) + 1,
        "prior_event_sha256": prior,
        "stage": stage,
        "city_slug": access.city_slug,
        "split": access.split,
        "role": access.role,
        "rows": access.rows,
        "targets": list(access.targets),
        "workbook_sha256": access.workbook_sha256,
        "registry_sha256": access.registry_sha256,
        "accessed_at_utc": _utc_now(),
    }
    event["event_sha256"] = canonical_json_sha256(event)
    events.append(event)
    payload["events"] = events
    payload["total_outcome_workbook_opens"] = (
        WP5_REGISTERED_PRIOR_OUTCOME_OPENS + len(events)
    )
    payload["external_outcome_workbook_opens"] = (
        WP5_REGISTERED_PRIOR_EXTERNAL_OPENS
        + sum(
            str(item["city_slug"]) in WP5_EXTERNAL_CITY_SLUGS
            for item in events
        )
    )
    payload["updated_at_utc"] = _utc_now()
    path = Path(path)
    temporary = path.with_name(f".{path.name}-{uuid4().hex}.tmp")
    _write_json(temporary, payload)
    temporary.replace(path)
    return verify_access_ledger(path, authorization)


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


def compact_temporary_sibling(path: Path) -> Path:
    """Return a collision-resistant staging sibling that stays Windows-safe."""
    return Path(path).with_name(f".t-{uuid4().hex[:12]}.tmp")


def _atomic_directory(final_directory: Path):
    from contextlib import contextmanager

    @contextmanager
    def manager():
        final = Path(final_directory)
        temporary = compact_temporary_sibling(final)
        if final.exists() or temporary.exists():
            raise FileExistsError(f"WP5 output already exists: {final}")
        temporary.mkdir(parents=True)
        try:
            yield temporary
            temporary.rename(final)
        except BaseException:
            if temporary.exists():
                shutil.rmtree(temporary)
            raise

    return manager()


def _relative_or_absolute(path: Path) -> Path:
    candidate = Path(path)
    return candidate.resolve() if candidate.is_absolute() else (Path.cwd() / candidate).resolve()


def read_feature_only_workbook(path: Path) -> pd.DataFrame:
    """Read exactly the 17 approved model inputs and no outcome column."""
    frame = pd.read_excel(Path(path), usecols=list(MODEL_FEATURES))
    missing = [column for column in MODEL_FEATURES if column not in frame.columns]
    if missing:
        raise ValueError("WP5 feature workbook is missing columns: " + ", ".join(missing))
    selected = frame.loc[:, list(MODEL_FEATURES)].copy()
    if set(TARGETS) & set(selected.columns):
        raise AssertionError("WP5 feature-only loader opened target columns")
    return selected


def feature_frame_sha256(frame: pd.DataFrame) -> str:
    """Hash an approved feature frame independently of XLSX container bytes."""
    if tuple(frame.columns) != tuple(MODEL_FEATURES):
        raise ValueError("WP5 feature hash requires exactly MODEL_FEATURES")
    if set(TARGETS) & set(frame.columns):
        raise AssertionError("WP5 feature hash received target columns")
    digest = sha256()
    digest.update(
        json.dumps(
            {
                "columns": list(frame.columns),
                "dtypes": [str(value) for value in frame.dtypes],
                "rows": len(frame),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    row_hashes = pd.util.hash_pandas_object(
        frame, index=True, categorize=True
    ).to_numpy(dtype=np.uint64, copy=False)
    digest.update(row_hashes.tobytes())
    return digest.hexdigest()


def read_registered_feature_rows(
    path: Path,
    registry: pd.DataFrame,
) -> pd.DataFrame:
    """Read only explicitly registered workbook rows and the 17 inputs."""
    if tuple(registry.columns) != WP5_REGISTRY_COLUMNS:
        raise ValueError("WP5 registered feature-row schema is invalid")
    workbook_rows = registry["workbook_row"].astype(int).to_numpy()
    if (
        len(workbook_rows) == 0
        or (workbook_rows < 0).any()
        or np.any(np.diff(workbook_rows) <= 0)
    ):
        raise ValueError("WP5 registered feature rows must be unique and ordered")
    selected_rows = set(workbook_rows.tolist())
    frame = pd.read_excel(
        Path(path),
        usecols=list(MODEL_FEATURES),
        skiprows=lambda row: row > 0 and (row - 1) not in selected_rows,
    )
    if len(frame) != len(registry):
        raise ValueError("WP5 registered feature-row count is invalid")
    return frame.loc[:, list(MODEL_FEATURES)].copy()


def select_registered_feature_rows(
    feature_frame: pd.DataFrame,
    registry: pd.DataFrame,
) -> pd.DataFrame:
    if tuple(registry.columns) != WP5_REGISTRY_COLUMNS:
        raise ValueError("WP5 feature-row registry schema is invalid")
    rows = registry["workbook_row"].astype(int).to_numpy()
    if len(rows) == 0 or (rows < 0).any() or (rows >= len(feature_frame)).any():
        raise ValueError("WP5 feature-row registry contains invalid workbook rows")
    if len(set(rows.tolist())) != len(rows):
        raise ValueError("WP5 feature-row registry contains duplicate workbook rows")
    return feature_frame.iloc[rows].reset_index(drop=True).loc[:, list(MODEL_FEATURES)]


def _validate_wp5_representation(
    model_name: str,
    values: np.ndarray,
    *,
    rows: int,
) -> np.ndarray:
    matrix = np.asarray(values)
    if matrix.ndim != 2 or matrix.shape[0] != rows or matrix.shape[1] < 1:
        raise ValueError("WP5 model representation shape is invalid")
    if not np.isfinite(matrix).all():
        raise ValueError("WP5 model representation contains non-finite values")
    if model_name == "ridge" and matrix.shape[1] != len(MODEL_FEATURES):
        raise ValueError("WP5 Ridge representation must contain 17 fields")
    if model_name == "multimodal":
        norms = np.linalg.norm(matrix.astype(float), axis=1)
        if matrix.shape[1] != 128 or not np.allclose(
            norms, 1.0, rtol=1e-5, atol=1e-5
        ):
            raise ValueError("WP5 Multimodal representation must be normalized 128-D")
        return matrix.astype(np.float32, copy=False)
    if model_name not in {"ridge", "multimodal"}:
        if not np.issubdtype(matrix.dtype, np.integer):
            raise ValueError("WP5 tree representation must contain integer leaves")
        if matrix.min() < 0 or matrix.max() > np.iinfo(np.int32).max:
            raise ValueError("WP5 tree representation exceeds int32 range")
        return matrix.astype(np.int32, copy=False)
    return matrix


def infer_point_frame(
    adapter: ModelAdapter,
    features: pd.DataFrame,
    registry: pd.DataFrame,
    *,
    allocation: str,
    model_name: str,
    target: str,
    device: str = "cpu",
    batch_size: int = 256,
) -> PointInference:
    if model_name not in FOUNDATION_MODELS or target not in TARGETS:
        raise ValueError("WP5 point-inference identity is invalid")
    if adapter.model_name != model_name or adapter.target != target:
        raise ValueError("WP5 point adapter identity is invalid")
    if tuple(features.columns) != tuple(MODEL_FEATURES):
        raise ValueError("WP5 point inference requires exactly MODEL_FEATURES")
    if tuple(registry.columns) != WP5_REGISTRY_COLUMNS or len(features) != len(registry):
        raise ValueError("WP5 point features and registry are misaligned")
    row_ids = tuple(registry["split_row_id"].astype(str))
    if isinstance(adapter, MultimodalAdapter):
        raw, representations, alpha = adapter._inference(
            features,
            device=device,
            batch_size=batch_size,
        )
        operational, flags = clip_operational_predictions(raw)
        prediction = PredictionBatch(row_ids, raw, operational, flags)
        diagnostics = {
            "alpha_tab": np.asarray(alpha[:, 0], dtype=float),
            "alpha_text": np.asarray(alpha[:, 1], dtype=float),
        }
    else:
        if device != "cpu":
            # Traditional production adapters are CPU-bound; requesting CUDA
            # for the overall run must not alter their implementation.
            device = "cpu"
        prediction = adapter.predict(features, row_ids=row_ids)
        representations = adapter.representation(features)
        diagnostics = adapter.diagnostics(features)
    matrix = _validate_wp5_representation(
        model_name,
        representations,
        rows=len(features),
    )
    for name, values in diagnostics.items():
        array = np.asarray(values, dtype=float).reshape(-1)
        if len(array) != len(features) or not np.isfinite(array).all():
            raise ValueError(f"WP5 point diagnostic is invalid: {name}")
    predictions = pd.DataFrame(
        {
            "split_row_id": row_ids,
            "allocation": str(allocation),
            "model": model_name,
            "target": target,
            "raw_prediction": prediction.raw,
            "prediction": prediction.operational,
            "prediction_out_of_range": prediction.out_of_range,
        }
    ).loc[:, list(POINT_PREDICTION_COLUMNS)]
    return PointInference(predictions, matrix, diagnostics)


def publish_point_inference(
    inference: PointInference,
    registry: pd.DataFrame,
    directory: Path,
    *,
    city_slug: str,
    allocation: str,
    model_name: str,
    target: str,
    input_hashes: Mapping[str, str],
    parent_hashes: Mapping[str, str],
    authorization_token: str = "",
    formal: bool = True,
) -> PointInferenceRun:
    directory = Path(directory)
    if tuple(inference.predictions.columns) != POINT_PREDICTION_COLUMNS:
        raise ValueError("WP5 point-prediction schema is invalid")
    if tuple(registry.columns) != WP5_REGISTRY_COLUMNS or tuple(
        inference.predictions["split_row_id"].astype(str)
    ) != tuple(registry["split_row_id"].astype(str)):
        raise ValueError("WP5 point inference is registry-misaligned")
    configuration = {
        "city_slug": city_slug,
        "allocation": allocation,
        "model": model_name,
        "target": target,
        "rows": len(registry),
        "representation_shape": list(inference.representations.shape),
        "representation_dtype": str(inference.representations.dtype),
        "diagnostics": sorted(inference.diagnostics),
        "features": list(MODEL_FEATURES),
        "label_free": True,
        "authorization_token": authorization_token,
    }
    if formal and len(authorization_token) != 64:
        raise ValueError("formal WP5 point inference requires authorization token")
    with _atomic_directory(directory) as temporary:
        inference.predictions.to_csv(temporary / "predictions.csv", index=False)
        registry.loc[:, list(WP5_REGISTRY_COLUMNS)].to_csv(
            temporary / "registry.csv", index=False
        )
        np.save(
            temporary / "representations.npy",
            inference.representations,
            allow_pickle=False,
        )
        if inference.diagnostics:
            diagnostic_frame = pd.DataFrame(
                {
                    "split_row_id": registry["split_row_id"].astype(str),
                    **inference.diagnostics,
                }
            )
            diagnostic_frame.to_csv(temporary / "diagnostics.csv", index=False)
        manifest = {"configuration": configuration}
        manifest.update(
            artifact_provenance(
                input_hashes=input_hashes,
                configuration=configuration,
                seed=42,
                parent_artifact_hashes=parent_hashes,
                schema_version=FINAL_EVALUATION_VERSION,
            )
        )
        if formal and manifest["git_dirty"] is not False:
            raise RuntimeError("formal WP5 point inference requires clean Git")
        _write_json(temporary / "artifact_manifest.json", manifest)
        write_checksum_manifest(temporary)
    return PointInferenceRun(
        city_slug,
        allocation,
        model_name,
        target,
        directory,
        False,
    )


def load_point_inference(directory: Path) -> PointInference:
    directory = Path(directory)
    recorded: dict[str, str] = {}
    for line in (directory / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        digest, separator, name = line.partition("  ")
        if not separator:
            raise ValueError("WP5 point checksum manifest is malformed")
        recorded[name] = digest
    if recorded != model_target_checksums(directory):
        raise ValueError("WP5 point checksum mismatch")
    predictions = pd.read_csv(directory / "predictions.csv")
    if tuple(predictions.columns) != POINT_PREDICTION_COLUMNS:
        raise ValueError("WP5 point prediction schema is invalid")
    representations = np.load(directory / "representations.npy", mmap_mode="r")
    diagnostics: dict[str, np.ndarray] = {}
    diagnostic_path = directory / "diagnostics.csv"
    if diagnostic_path.is_file():
        frame = pd.read_csv(diagnostic_path)
        diagnostics = {
            column: frame[column].to_numpy(dtype=float)
            for column in frame.columns
            if column != "split_row_id"
        }
    return PointInference(predictions, representations, diagnostics)


def load_outcome_authorization(path: Path) -> OutcomeAuthorization:
    payload = _read_json(path)
    authorization = OutcomeAuthorization(
        token=str(payload.get("token", "")),
        configuration_sha256=str(payload.get("configuration_sha256", "")),
        git_commit=str(payload.get("git_commit", "")),
        outcome_access_authorized=bool(payload.get("outcome_access_authorized", False)),
        test_external_access_count=int(payload.get("test_external_access_count", -1)),
        external_outcome_access_count=int(
            payload.get("external_outcome_access_count", -1)
        ),
        incident_id=str(payload.get("incident_id", "")),
        protocol_sha256=str(payload.get("protocol_sha256", "")),
        freeze_sha256=str(payload.get("freeze_sha256", "")),
    )
    basis = {
        "version": str(payload.get("version", "")),
        "configuration_sha256": authorization.configuration_sha256,
        "protocol_sha256": authorization.protocol_sha256,
        "freeze_sha256": authorization.freeze_sha256,
        "git_commit": authorization.git_commit,
        "incident_id": authorization.incident_id,
        "test_external_access_count": authorization.test_external_access_count,
        "external_outcome_access_count": authorization.external_outcome_access_count,
        "outcome_access_authorized": authorization.outcome_access_authorized,
    }
    if (
        not authorization.outcome_access_authorized
        or len(authorization.token) != 64
        or len(authorization.configuration_sha256) != 64
        or len(authorization.git_commit) != 40
        or len(authorization.protocol_sha256) != 64
        or len(authorization.freeze_sha256) != 64
        or basis["version"] != FINAL_EVALUATION_VERSION
        or authorization.token != canonical_json_sha256(basis)
        or authorization.test_external_access_count
        != WP5_REGISTERED_PRIOR_OUTCOME_OPENS
        or authorization.external_outcome_access_count
        != WP5_REGISTERED_PRIOR_EXTERNAL_OPENS
        or authorization.incident_id != WP5_PRE_UNSEALING_INCIDENT_ID
    ):
        raise PermissionError("WP5 outcome authorization is invalid")
    commit, dirty = git_metadata()
    if commit != authorization.git_commit or dirty:
        raise PermissionError("WP5 outcome authorization requires its clean frozen commit")
    return authorization


def verify_authorized_protocol(
    protocol_dir: Path,
    output_root: Path,
    authorization: OutcomeAuthorization,
) -> dict[str, str]:
    """Bind every formal outcome stage to the authorized protocol and freeze."""
    protocol_dir = Path(protocol_dir)
    freeze_dir = Path(output_root) / "final_evaluation" / "freeze"
    if len(authorization.protocol_sha256) != 64 or len(
        authorization.freeze_sha256
    ) != 64:
        raise PermissionError("WP5 authorization lacks protocol/freeze hashes")
    verify_checksum_manifest(protocol_dir)
    verify_checksum_manifest(freeze_dir)
    protocol_hash = sha256_file(protocol_dir / "checksums.sha256")
    freeze_hash = sha256_file(freeze_dir / "checksums.sha256")
    configuration = _read_json(protocol_dir / "wp5_configuration.json")
    manifest = _read_json(protocol_dir / "artifact_manifest.json")
    if (
        protocol_hash != authorization.protocol_sha256
        or freeze_hash != authorization.freeze_sha256
        or canonical_json_sha256(configuration)
        != authorization.configuration_sha256
        or manifest.get("configuration") != configuration
        or manifest.get("configuration_sha256")
        != authorization.configuration_sha256
        or manifest.get("git_commit") != authorization.git_commit
        or manifest.get("git_dirty") is not False
    ):
        raise PermissionError("WP5 authorized protocol/freeze binding is invalid")
    return {"protocol": protocol_hash, "freeze": freeze_hash}


def load_authorized_outcomes(
    workbook_path: Path,
    registry: pd.DataFrame,
    authorization: OutcomeAuthorization,
    *,
    city_slug: str,
    split: str,
    role: str,
    stage: str,
) -> tuple[pd.DataFrame, OutcomeAccess]:
    """The only WP5 loader permitted to read SAP/EI from registered rows."""
    if not authorization.outcome_access_authorized:
        raise PermissionError("WP5 outcome access has not been authorized")
    if split not in WP5_AUTHORIZED_OUTCOME_ROLES or role not in (
        WP5_AUTHORIZED_OUTCOME_ROLES[split]
    ):
        raise PermissionError("WP5 outcome role is not registered")
    if stage not in WP5_STAGE_OUTCOME_ROLES or role not in (
        WP5_STAGE_OUTCOME_ROLES[stage]
    ):
        raise PermissionError("WP5 outcome role is invalid for the access stage")
    if split != "test" and city_slug not in WP5_EXTERNAL_CITY_SLUGS:
        raise PermissionError("WP5 adaptation outcomes require an external city")
    if tuple(registry.columns) != WP5_REGISTRY_COLUMNS:
        raise ValueError("WP5 outcome registry schema is invalid")
    if set(registry["city_slug"].astype(str)) != {city_slug} or set(
        registry["split"].astype(str)
    ) != {split}:
        raise ValueError("WP5 outcome registry identity is invalid")
    rows = registry["workbook_row"].astype(int).to_numpy()
    if len(rows) == 0 or (rows < 0).any() or np.any(np.diff(rows) <= 0):
        raise ValueError("WP5 outcome registry rows must be unique and ordered")
    registered_rows = set(rows.tolist())
    selected = pd.read_excel(
        Path(workbook_path),
        usecols=list(TARGETS),
        skiprows=lambda row: row > 0 and (row - 1) not in registered_rows,
    )
    if len(selected) != len(registry):
        raise ValueError("WP5 authorized outcome row count is invalid")
    selected = selected.loc[:, list(TARGETS)].reset_index(drop=True)
    numeric = selected.loc[:, list(TARGETS)].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric < 1.0).any() or (numeric > 100.0).any():
        raise ValueError("WP5 authorized outcomes are non-finite or out of range")
    outcomes = pd.DataFrame(
        {
            "split_row_id": registry["split_row_id"].astype(str).to_numpy(),
            "SAP": selected["SAP"].to_numpy(dtype=float),
            "EI": selected["EI"].to_numpy(dtype=float),
        }
    )
    registry_digest = canonical_json_sha256(
        registry.loc[:, list(WP5_REGISTRY_COLUMNS)].astype(str).to_dict(orient="records")
    )
    access = OutcomeAccess(
        city_slug=city_slug,
        split=split,
        role=role,
        rows=len(outcomes),
        targets=tuple(TARGETS),
        workbook_sha256=sha256_file(Path(workbook_path)),
        registry_sha256=registry_digest,
    )
    return outcomes, access


def _verify_parent_success_files(output_root: Path, *, formal: bool) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for name, expected in WP5_PARENT_SHA256.items():
        path = Path(output_root) / name
        if not path.is_file():
            raise FileNotFoundError(f"WP5 parent success file is missing: {path}")
        actual = sha256_file(path)
        if formal and actual != expected:
            raise ValueError(f"WP5 parent success hash mismatch: {name}")
        hashes[name.removesuffix(".json")] = actual
    wp4 = _read_json(Path(output_root) / "wp4_success.json")
    if (
        wp4.get("complete") is not True
        or wp4.get("success_verified") is not True
        or wp4.get("test_external_access_count") != 0
        or wp4.get("configuration", {}).get("wp4_configuration_sha256")
        != WP5_WP4_CONFIGURATION_SHA256
    ):
        raise ValueError("WP5 WP4 entry state is invalid")
    gate = _read_json(Path(output_root) / "decision_gate_success.json")
    if gate.get("success_verified") is not True or gate.get("operational_mode") != "refer_all":
        raise ValueError("WP5 decision-gate entry state is invalid")
    return hashes


def _verify_multicity_checksum_tree(multicity_root: Path, *, formal: bool) -> dict[str, str]:
    root = Path(multicity_root)
    root_manifest: dict[str, str] = {}
    for line in (root / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        digest, separator, name = line.partition("  ")
        if not separator or len(digest) != 64 or not name or name in root_manifest:
            raise ValueError("WP5 multicity root checksum manifest is malformed")
        root_manifest[name] = digest
    if formal and sha256_file(root / "checksums.sha256") != WP5_MULTICITY_CHECKSUM_SHA256:
        raise ValueError("WP5 multicity root checksum hash mismatch")
    required_root = {"multicity_summary.csv", "multicity_config.json", *(
        f"{city.slug}/checksums.sha256" for city in CITY_SPECS
    )}
    if set(root_manifest) != required_root:
        raise ValueError("WP5 multicity root checksum registry is invalid")
    for name, expected in root_manifest.items():
        path = root / Path(name)
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"WP5 multicity root checksum mismatch: {name}")
    for city in CITY_SPECS:
        verify_checksum_manifest(root / city.slug)
    config = _read_json(root / "multicity_config.json")
    if config.get("aggregate_stage_counts", {}).get("eligible_latest") != 1_028_681:
        raise ValueError("WP5 multicity eligible count is invalid")
    if config.get("cities") != list(WP5_CITY_SLUGS):
        raise ValueError("WP5 multicity city registry is invalid")
    return root_manifest


def _city_expected_rows(city_dir: Path) -> dict[str, int]:
    config = _read_json(Path(city_dir) / "config.json")
    counts = config.get("stage_counts", {})
    result = {
        "train": int(counts.get("train_rows", 0)),
        "val": int(counts.get("val_rows", 0)),
        "test": int(counts.get("test_rows", 0)),
    }
    if any(value < 1 for value in result.values()):
        raise ValueError(f"WP5 city split counts are invalid: {city_dir}")
    return result


def wp5_configuration(
    *,
    parent_hashes: Mapping[str, str],
    multicity_root: Path,
    canonical_data_dir: Path,
    output_root: Path,
    city_counts: Mapping[str, Mapping[str, int]],
    source_workbook_hashes: Mapping[str, str] | None = None,
    source_feature_hashes: Mapping[str, str] | None = None,
    westminster_multicity_workbook_hashes: Mapping[str, str] | None = None,
    westminster_multicity_feature_hashes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "version": FINAL_EVALUATION_VERSION,
        "seed": 42,
        "cities": list(WP5_CITY_SLUGS),
        "external_cities": list(WP5_EXTERNAL_CITY_SLUGS),
        "regimes": {
            "E09000033_Westminster": ["within_city"],
            **{
                slug: ["zero_shot", "few_shot_500", "few_shot_2000", "few_shot_5000"]
                for slug in WP5_EXTERNAL_CITY_SLUGS
            },
        },
        "models": list(FOUNDATION_MODELS),
        "targets": list(TARGETS),
        "model_features": list(MODEL_FEATURES),
        "interval_alphas": list(INTERVAL_ALPHAS),
        "fewshot_budgets": list(WP5_FEWSHOT_BUDGETS),
        "fewshot_roles": list(WP5_FEWSHOT_ROLES),
        "fewshot_role_shares": dict(WP5_ROLE_SHARES),
        "bootstrap_replicates": 1_000,
        "final_explanation_rows_per_city": 250,
        "wp4_configuration_sha256": WP5_WP4_CONFIGURATION_SHA256,
        "city_split_counts": {
            slug: dict(counts) for slug, counts in city_counts.items()
        },
        "source_workbook_hashes": dict(sorted((source_workbook_hashes or {}).items())),
        "source_feature_hashes": dict(sorted((source_feature_hashes or {}).items())),
        "westminster_multicity_workbook_hashes": dict(
            sorted((westminster_multicity_workbook_hashes or {}).items())
        ),
        "westminster_multicity_feature_hashes": dict(
            sorted((westminster_multicity_feature_hashes or {}).items())
        ),
        "canonical_data_dir": str(Path(canonical_data_dir).resolve()),
        "multicity_data_dir": str(Path(multicity_root).resolve()),
        "output_root": str(Path(output_root).resolve()),
        "parent_hashes": dict(sorted(parent_hashes.items())),
        "test_sealed": True,
        "outcomes_sealed_after_registered_incident": True,
        "external_outcomes_accessed": False,
        "test_external_access_count": WP5_REGISTERED_PRIOR_OUTCOME_OPENS,
        "external_outcome_access_count": WP5_REGISTERED_PRIOR_EXTERNAL_OPENS,
        "pre_unsealing_incident_id": WP5_PRE_UNSEALING_INCIDENT_ID,
        "pre_unsealing_incident_amendment": (
            "docs/superpowers/specs/"
            "2026-08-15-wp5-pre-unsealing-access-amendment.md"
        ),
        "outcome_access_authorized": False,
        "final_claims_authorized": False,
    }


def wp5_output_schemas() -> dict[str, list[str]]:
    return {
        "city_registry": list(WP5_REGISTRY_COLUMNS),
        "fewshot_manifest": list(WP5_FEWSHOT_MANIFEST_COLUMNS),
        "reference_residual": list(WP5_REFERENCE_RESIDUAL_COLUMNS),
        "base_interval": list(WP5_BASE_INTERVAL_COLUMNS),
        "model_interval": list(WP5_MODEL_INTERVAL_COLUMNS),
        "per_model_score": list(WP5_PER_MODEL_SCORE_COLUMNS),
        "property_decision": list(WP5_PROPERTY_DECISION_COLUMNS),
        "strategy_output": list(STRATEGY_OUTPUT_COLUMNS),
        "selector_candidate_audit": list(SCORED_CANDIDATE_COLUMNS),
        "post_selection_interval": list(POST_SELECTION_INTERVAL_COLUMNS),
        "post_selection_score": list(POST_SELECTION_SCORE_COLUMNS),
        "property_gate_input": list(PROPERTY_GATE_INPUT_COLUMNS),
        "gate_split": list(GATE_SPLIT_COLUMNS),
        "access_ledger": list(WP5_ACCESS_LEDGER_KEYS),
        "access_event": list(WP5_ACCESS_EVENT_KEYS),
        "point_prediction": list(POINT_PREDICTION_COLUMNS),
        "point_metric": list(POINT_METRIC_COLUMNS),
        "interval_metric": list(INTERVAL_METRIC_COLUMNS),
        "selection_metric": list(SELECTION_METRIC_COLUMNS),
        "decision_metric": list(DECISION_METRIC_COLUMNS),
        "subgroup_metric": list(SUBGROUP_METRIC_COLUMNS),
        "bootstrap_interval": list(BOOTSTRAP_INTERVAL_COLUMNS),
        "interval_association": list(INTERVAL_ASSOCIATION_COLUMNS),
        "risk_coverage": list(RISK_COVERAGE_COLUMNS),
        "referral_reason": list(REFERRAL_REASON_COLUMNS),
        "explanation_metric": list(WP5_EXPLANATION_METRIC_COLUMNS),
        "final_explanation_sample": list(WP5_FINAL_EXPLANATION_SAMPLE_COLUMNS),
        "explanation_regime_state": list(
            WP5_EXPLANATION_REGIME_STATE_COLUMNS
        ),
    }


def prepare_wp5_protocol(
    *,
    multicity_root: Path = MULTICITY_DATA_DIR,
    canonical_data_dir: Path = CANONICAL_DATA_DIR,
    output_root: Path = FOUNDATION_OUTPUT_ROOT,
    formal: bool = True,
) -> WP5Preparation:
    multicity_root = _relative_or_absolute(multicity_root)
    canonical_data_dir = _relative_or_absolute(canonical_data_dir)
    output_root = _relative_or_absolute(output_root)
    final_root = output_root / "final_evaluation"
    protocol_dir = final_root / "protocol"
    if protocol_dir.exists():
        raise FileExistsError(f"WP5 protocol already exists: {protocol_dir}")
    if final_root.exists():
        raise FileExistsError(
            f"conflicting WP5 final-evaluation namespace exists: {final_root}"
        )
    if formal and (
        multicity_root != MULTICITY_DATA_DIR.resolve()
        or canonical_data_dir != CANONICAL_DATA_DIR.resolve()
        or output_root != FOUNDATION_OUTPUT_ROOT.resolve()
    ):
        raise ValueError("formal WP5 preparation requires canonical paths")
    parent_hashes = _verify_parent_success_files(output_root, formal=formal)
    root_hashes = _verify_multicity_checksum_tree(multicity_root, formal=formal)
    registries: dict[tuple[str, str], pd.DataFrame] = {}
    city_counts: dict[str, dict[str, int]] = {}
    source_workbook_hashes: dict[str, str] = {}
    source_feature_hashes: dict[str, str] = {}
    westminster_multicity_workbook_hashes: dict[str, str] = {}
    westminster_multicity_feature_hashes: dict[str, str] = {}
    fewshot: list[pd.DataFrame] = []
    for city in CITY_SPECS:
        city_dir = multicity_root / city.slug
        counts = _city_expected_rows(city_dir)
        city_counts[city.slug] = counts
        source_manifest = pd.read_csv(
            city_dir / "split_manifest.csv",
            usecols=[
                "certificate_number",
                "dwelling_key",
                "building_group_key",
                "split",
            ],
            dtype="string",
        )
        for split in ("train", "val", "test"):
            registries[(city.slug, split)] = build_city_registry(
                source_manifest,
                city=city,
                split=split,
                expected_rows=counts[split],
            )
            if formal:
                workbook = (
                    canonical_data_dir / f"{split}_set.xlsx"
                    if city.role == "source"
                    else city_dir / f"{split}_set.xlsx"
                )
                features = read_feature_only_workbook(workbook)
                if len(features) != counts[split]:
                    raise ValueError(
                        f"WP5 feature-only workbook row count mismatch: "
                        f"{city.slug}/{split}"
                    )
                source_workbook_hashes[f"{city.slug}/{split}"] = sha256_file(
                    workbook
                )
                source_feature_hashes[f"{city.slug}/{split}"] = (
                    feature_frame_sha256(features)
                )
                if city.role == "source":
                    multicity_workbook = city_dir / f"{split}_set.xlsx"
                    multicity_features = read_feature_only_workbook(
                        multicity_workbook
                    )
                    if not features.equals(multicity_features):
                        raise ValueError(
                            "WP5 canonical/multicity Westminster approved "
                            f"feature content mismatch: {split}"
                        )
                    westminster_multicity_workbook_hashes[split] = sha256_file(
                        multicity_workbook
                    )
                    westminster_multicity_feature_hashes[split] = (
                        feature_frame_sha256(multicity_features)
                    )
        if city.role == "external":
            fewshot.append(
                build_fewshot_manifest(
                    registries[(city.slug, "train")],
                    registries[(city.slug, "val")],
                    city=city,
                )
            )
    fewshot_manifest = pd.concat(fewshot, ignore_index=True).loc[
        :, list(WP5_FEWSHOT_MANIFEST_COLUMNS)
    ]
    configuration = wp5_configuration(
        parent_hashes=parent_hashes,
        multicity_root=multicity_root,
        canonical_data_dir=canonical_data_dir,
        output_root=output_root,
        city_counts=city_counts,
        source_workbook_hashes=source_workbook_hashes,
        source_feature_hashes=source_feature_hashes,
        westminster_multicity_workbook_hashes=(
            westminster_multicity_workbook_hashes
        ),
        westminster_multicity_feature_hashes=(
            westminster_multicity_feature_hashes
        ),
    )
    token = uuid4().hex
    temporary = final_root / f".protocol-{token}.tmp"
    if temporary.exists():
        raise FileExistsError(f"WP5 protocol staging path exists: {temporary}")
    temporary.mkdir(parents=True)
    try:
        registry_root = temporary / "city_registries"
        for (city_slug, split), registry in registries.items():
            directory = registry_root / city_slug
            directory.mkdir(parents=True, exist_ok=True)
            registry.to_csv(directory / f"{split}.csv", index=False)
        fewshot_manifest.to_csv(temporary / "fewshot_manifest.csv", index=False)
        _write_json(temporary / "wp5_configuration.json", configuration)
        _write_json(
            temporary / "metric_registry.json",
            {key: list(values) for key, values in WP5_METRIC_REGISTRY.items()},
        )
        _write_json(temporary / "output_schemas.json", wp5_output_schemas())
        input_hashes = {
            "multicity_checksums": sha256_file(multicity_root / "checksums.sha256"),
            "multicity_config": sha256_file(multicity_root / "multicity_config.json"),
            "multicity_summary": sha256_file(multicity_root / "multicity_summary.csv"),
            "fewshot_manifest": sha256_file(temporary / "fewshot_manifest.csv"),
            "source_workbooks": canonical_json_sha256(source_workbook_hashes),
            "source_features": canonical_json_sha256(source_feature_hashes),
            "westminster_multicity_workbooks": canonical_json_sha256(
                westminster_multicity_workbook_hashes
            ),
            "westminster_multicity_features": canonical_json_sha256(
                westminster_multicity_feature_hashes
            ),
        }
        manifest = {"configuration": configuration}
        manifest.update(
            artifact_provenance(
                input_hashes=input_hashes,
                configuration=configuration,
                seed=42,
                parent_artifact_hashes=parent_hashes,
                schema_version=FINAL_EVALUATION_VERSION,
            )
        )
        if formal and manifest["git_dirty"] is not False:
            raise RuntimeError("formal WP5 preparation requires a clean Git worktree")
        _write_json(temporary / "artifact_manifest.json", manifest)
        write_checksum_manifest(temporary)
        final_root.mkdir(parents=True, exist_ok=True)
        temporary.rename(protocol_dir)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        if final_root.exists() and not any(final_root.iterdir()):
            final_root.rmdir()
        raise
    return WP5Preparation(protocol_dir, configuration, fewshot_manifest, registries)
