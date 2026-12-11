from __future__ import annotations

from property_energy.config import PROJECT_ROOT

FOUNDATION_VERSION = "six_model_foundation_v1"
LOCAL_UNCERTAINTY_VERSION = "local_uncertainty_v1"
SAMPLE_SELECTION_VERSION = "sample_selection_v1"
PROPERTY_DECISION_GATE_VERSION = "property_decision_gate_v1"
EXPLAINABILITY_RELIABILITY_VERSION = "explainability_reliability_v1"
FINAL_EVALUATION_VERSION = "final_evaluation_v1_amendment1"
FOUNDATION_MODELS: tuple[str, ...] = (
    "ridge",
    "random_forest",
    "lightgbm",
    "xgboost",
    "catboost",
    "multimodal",
)
TRADITIONAL_GRIDS: dict[str, tuple[dict[str, float | int], ...]] = {
    "ridge": (
        {"alpha": 0.1},
        {"alpha": 1.0},
        {"alpha": 10.0},
    ),
    "random_forest": (
        {"n_estimators": 300, "min_samples_leaf": 1},
        {"n_estimators": 300, "min_samples_leaf": 2},
        {"n_estimators": 300, "min_samples_leaf": 5},
    ),
    "lightgbm": (
        {"num_leaves": 31, "min_child_samples": 20},
        {"num_leaves": 63, "min_child_samples": 20},
        {"num_leaves": 31, "min_child_samples": 50},
        {"num_leaves": 63, "min_child_samples": 50},
    ),
    "xgboost": (
        {"max_depth": 4, "min_child_weight": 1},
        {"max_depth": 4, "min_child_weight": 5},
        {"max_depth": 6, "min_child_weight": 1},
        {"max_depth": 6, "min_child_weight": 5},
    ),
    "catboost": (
        {"depth": 6, "l2_leaf_reg": 3.0},
        {"depth": 6, "l2_leaf_reg": 10.0},
        {"depth": 8, "l2_leaf_reg": 3.0},
        {"depth": 8, "l2_leaf_reg": 10.0},
    ),
}
MULTIMODAL_GRID: tuple[dict[str, float | int | str], ...] = (
    {
        "tokenizer_name": "distilbert-base-uncased",
        "max_length": 128,
        "learning_rate": 2e-5,
        "batch_size": 16,
        "dropout": 0.1,
        "weight_decay": 0.01,
        "max_epochs": 10,
        "patience": 2,
    },
    {
        "tokenizer_name": "distilbert-base-uncased",
        "max_length": 128,
        "learning_rate": 5e-5,
        "batch_size": 16,
        "dropout": 0.1,
        "weight_decay": 0.01,
        "max_epochs": 10,
        "patience": 2,
    },
    {
        "tokenizer_name": "distilbert-base-uncased",
        "max_length": 256,
        "learning_rate": 2e-5,
        "batch_size": 16,
        "dropout": 0.1,
        "weight_decay": 0.01,
        "max_epochs": 10,
        "patience": 2,
    },
    {
        "tokenizer_name": "distilbert-base-uncased",
        "max_length": 256,
        "learning_rate": 5e-5,
        "batch_size": 16,
        "dropout": 0.1,
        "weight_decay": 0.01,
        "max_epochs": 10,
        "patience": 2,
    },
)
VALIDATION_ROLES: tuple[str, ...] = (
    "model_knn_development",
    "per_model_interval_calibration",
    "selector_development",
    "post_selection_calibration",
    "gate_calibration",
)
VALIDATION_RATIOS: tuple[float, ...] = (0.30, 0.20, 0.20, 0.15, 0.15)
CROSSFIT_FOLDS: tuple[str, ...] = ("fold_0", "fold_1", "fold_2")
INTERVAL_ALPHAS: tuple[float, ...] = (0.10, 0.05)
KNN_CANDIDATES: tuple[int, ...] = (25, 50, 100, 200, 500)
KNN_WEIGHTINGS: tuple[str, ...] = ("uniform", "adaptive_gaussian")
WP2_MIN_CALIBRATION_ROWS = 20
SELECTOR_DEVELOPMENT_ROLE = "selector_development"
POST_SELECTION_CALIBRATION_ROLE = "post_selection_calibration"
SELECTOR_FOLDS: tuple[str, ...] = tuple(f"fold_{index}" for index in range(5))
SELECTOR_KAPPA_CANDIDATES: tuple[float, ...] = (10.0, 25.0, 50.0, 100.0)
SELECTOR_LAMBDA_CANDIDATES: tuple[float, ...] = (0.10, 0.25, 0.50, 1.00)
WP3_MIN_FOLD_SELECTABLE_ROWS = 20
WP3_MIN_CALIBRATION_ROWS = 20
WP3_DIAGNOSTIC_PARITY_RTOL = 1e-8
WP3_DIAGNOSTIC_PARITY_ATOL = 1e-12
WP3_STRATEGIES: tuple[str, ...] = (
    "auditable_selector",
    "lambda_zero_selector",
    "global_best",
    "meta_selector",
    "soft_ensemble",
)
GATE_CALIBRATION_ROLE = "gate_calibration"
GATE_THRESHOLD_DEVELOPMENT_ROLE = "gate_threshold_development"
GATE_RISK_CERTIFICATION_ROLE = "gate_risk_certification"
GATE_ROLES: tuple[str, ...] = (
    GATE_THRESHOLD_DEVELOPMENT_ROLE,
    GATE_RISK_CERTIFICATION_ROLE,
)
GATE_THRESHOLD_QUANTILES: tuple[float, ...] = (0.25, 0.50, 0.75, 0.90, 1.00)
GATE_BOOTSTRAP_REPLICATES = 2_000
GATE_CONFIDENCE_LEVEL = 0.95
GATE_MAX_SERIOUS_ERROR_RATE = 0.05
GATE_MIN_ACCEPTED_ROWS = 50
GATE_MIN_ACCEPTED_GROUPS = 10
GATE_SPLIT_RATIO_TOLERANCE = 0.005
GATE_SERIOUS_ERROR_THRESHOLD = 5.0
GATE_STRUCTURAL_REFERRAL_REASONS: tuple[str, ...] = (
    "input_validation_failure",
    "sap_selector_referral",
    "ei_selector_referral",
    "sap_fewer_than_two_eligible_models",
    "ei_fewer_than_two_eligible_models",
    "sap_candidate_output_failure",
    "ei_candidate_output_failure",
    "sap_invalid_gate_diagnostic",
    "ei_invalid_gate_diagnostic",
)
GATE_NUMERIC_REFERRAL_REASONS: tuple[str, ...] = (
    "sap_width_above_threshold",
    "ei_width_above_threshold",
    "sap_disagreement_above_threshold",
    "ei_disagreement_above_threshold",
)
GATE_OPERATIONAL_REFERRAL_REASON = "gate_not_certified"
GATE_DEVELOPMENT_NO_CANDIDATE_STATUS = "development_no_qualifying_candidate"
GATE_CERTIFICATION_FAILED_STATUS = "independent_certification_failed"
GATE_SERIALIZATION_AMENDMENT_ID = "gate_empty_text_roundtrip_v2"
GATE_SERIALIZATION_AMENDMENT_PARENT_COMMIT = "a11b499259de387250de85268c3941cda4a0b023"
GATE_SERIALIZATION_AMENDMENT_PREPARATION_SHA256 = (
    "aa518944767517ef8c33bb51b68c0245146a7f09ca685a41d709aa83d35fe8c8"
)
GATE_SERIALIZATION_AMENDMENT_DEVELOPMENT_SHA256 = (
    "980f7df6ed3158b02a16d41ff026a359ebe0b8df3846688940d38904a7f49aaf"
)
GATE_SERIALIZATION_AMENDMENT_PROPOSAL_SHA256 = (
    "d12785c60a9757e06126da3763476f09d24b30ba3b70a5e5878ac3548c302d18"
)
WP2_REGISTERED_DIRECTORIES: tuple[str, ...] = (
    "representations",
    "residual_banks",
    "calibration",
)
WP3_REGISTERED_DIRECTORIES: tuple[str, ...] = ("selection",)
CANONICAL_DATA_DIR = PROJECT_ROOT / "outputs" / "prepared_data" / "building_grouped_v1"
MULTICITY_DATA_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "prepared_data"
    / "multicity_building_grouped_v1"
)
FOUNDATION_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "uncertainty_aware_v1"
WESTMINSTER_CITY_CODE = "E09000033"

# Work Package 4: validation-only explainability reliability audit.  These
# values are protocol registrations, not performance-tuning defaults.
WP4_DEVELOPMENT_ROLE = SELECTOR_DEVELOPMENT_ROLE
WP4_SAMPLE_SIZE = 250
WP4_BACKGROUND_SIZE = 512
WP4_MULTIMODAL_BACKGROUND_DRAWS = 32
WP4_BUILDING_GROUP_CAP = 5
WP4_PERMUTATION_REPEATS = 30
WP4_FIDELITY_RANDOM_ORDERS = 100
WP4_BACKGROUND_REPLICATES = 20
WP4_STOCHASTIC_SEEDS: tuple[int, ...] = (42, 52, 62, 72, 82)
WP4_BACKGROUND_SEEDS: tuple[int, ...] = tuple(range(42, 233, 10))
WP4_STRESS_ROWS = 10_000
WP4_BOOTSTRAP_REPLICATES = 1_000
WP4_FDR_ALPHA = 0.05
WP4_SERIOUS_ERROR_THRESHOLD = 5.0
WP4_SIGN_ZERO_TOLERANCE = 1e-8
WP4_CPU_CUDA_ATOL = 1e-5
WP4_CPU_CUDA_RTOL = 1e-6
WP4_RF_PREDICTION_PARITY_ATOL = 1e-10
WP4_ADDITIVITY_TOLERANCES: dict[str, float | None] = {
    "ridge": 1e-8,
    "random_forest": None,
    "lightgbm": 2e-4,
    "xgboost": 5e-4,
    "catboost": 1e-8,
    "multimodal": None,
}
WP4_EXPLANATION_METHODS: dict[str, str] = {
    "ridge": "centered_linear_contributions",
    "random_forest": "marginal_field_replacement",
    "lightgbm": "interventional_treeshap",
    "xgboost": "interventional_treeshap",
    "catboost": "native_independent_treeshap",
    "multimodal": "marginal_field_replacement",
}
WP4_UNDEFINED_REASONS: tuple[str, ...] = (
    "nonadditive_marginal_replacement",
    "constant_rank_vector",
    "zero_vector_both",
    "zero_vector_left",
    "zero_vector_right",
    "no_comparable_nonzero_fields",
    "no_operational_acceptances",
    "insufficient_support_for_subgroup_inference",
    "no_common_support",
    "constant_parameter_randomization_output",
    "no_selected_model",
    "no_supported_models",
)
