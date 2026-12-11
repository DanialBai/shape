from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from property_energy.config import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERICAL_FEATURES,
    RANDOM_SEED,
    TEXT_FEATURES,
)
from property_energy.data_loading import add_text_sequence

TEXT_SEQUENCE = "text_sequence"
UNKNOWN_FILL_VALUE = "Unknown"
UNKNOWN_TOKEN = "<UNK>"


@dataclass(frozen=True)
class NumericalTabularState:
    medians: np.ndarray
    means: np.ndarray
    scales: np.ndarray


class SafeTruncatedSVD(BaseEstimator, TransformerMixin):
    def __init__(self, n_components: int = 64, random_state: int = RANDOM_SEED):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y=None):
        n_samples = X.shape[0]
        n_features = X.shape[1]
        self.n_features_in_ = n_features
        self.n_components_ = min(self.n_components, n_features)
        self.use_svd_ = (
            self.n_components_ >= 1
            and n_samples >= 2
            and n_features >= 2
            and _total_feature_variance(X) > 0.0
        )

        if self.use_svd_:
            self.svd_ = TruncatedSVD(
                n_components=self.n_components_,
                random_state=self.random_state,
            )
            self.svd_.fit(X)
        return self

    def transform(self, X):
        if self.use_svd_:
            return self.svd_.transform(X)
        return _dense_array(X)


def _one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def _categorical_text_features() -> list[str]:
    return list(CATEGORICAL_FEATURES) + list(TEXT_FEATURES)


def _categorical_imputer() -> SimpleImputer:
    return SimpleImputer(strategy="constant", fill_value=UNKNOWN_FILL_VALUE)


def _numerical_imputer() -> SimpleImputer:
    return SimpleImputer(strategy="median", keep_empty_features=True)


def build_one_hot_preprocessor(scale_numerical: bool = True) -> ColumnTransformer:
    numerical_steps: list[tuple[str, object]] = [
        ("imputer", _numerical_imputer()),
    ]
    if scale_numerical:
        numerical_steps.append(("scaler", StandardScaler()))

    numerical_pipeline = Pipeline(numerical_steps)
    categorical_pipeline = Pipeline(
        [
            ("imputer", _categorical_imputer()),
            ("one_hot", _one_hot_encoder()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, list(NUMERICAL_FEATURES)),
            ("categorical_text", categorical_pipeline, _categorical_text_features()),
        ],
        remainder="drop",
    )


def fitted_one_hot_feature_groups(
    preprocessor: ColumnTransformer,
) -> tuple[str, ...]:
    """Map each fitted one-hot output column back to its source input field."""
    groups: list[str] = list(NUMERICAL_FEATURES)
    categorical_pipeline = preprocessor.named_transformers_["categorical_text"]
    encoder = categorical_pipeline.named_steps["one_hot"]
    fields = (*CATEGORICAL_FEATURES, *TEXT_FEATURES)
    if len(fields) != len(encoder.categories_):
        raise ValueError("one-hot encoder fields do not match fitted categories")
    for feature, categories in zip(fields, encoder.categories_):
        groups.extend([feature] * len(categories))
    numerical_slice = preprocessor.output_indices_["numerical"]
    categorical_slice = preprocessor.output_indices_["categorical_text"]
    numerical_width = numerical_slice.stop - numerical_slice.start
    if numerical_width != len(NUMERICAL_FEATURES):
        raise ValueError("numerical transform width does not match features")
    transformed_count = categorical_slice.stop
    if len(groups) != transformed_count:
        raise ValueError("one-hot group mapping does not match transformed width")
    return tuple(groups)


def build_ordinal_preprocessor() -> ColumnTransformer:
    numerical_pipeline = Pipeline(
        [
            ("imputer", _numerical_imputer()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", _categorical_imputer()),
            (
                "ordinal",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, list(NUMERICAL_FEATURES)),
            ("categorical_text", categorical_pipeline, _categorical_text_features()),
        ],
        remainder="drop",
    )


def build_tfidf_svd_preprocessor(n_components: int = 64) -> ColumnTransformer:
    text_pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("svd", SafeTruncatedSVD(n_components=n_components)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("tabular", build_one_hot_preprocessor(), list(MODEL_FEATURES)),
            ("text_sequence", text_pipeline, TEXT_SEQUENCE),
        ],
        remainder="drop",
    )


def prepare_tfidf_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return add_text_sequence(frame)


def _string_category(value: object) -> str:
    if pd.isna(value):
        return UNKNOWN_FILL_VALUE

    text = str(value).strip()
    return text if text else UNKNOWN_FILL_VALUE


def _dense_array(values) -> np.ndarray:
    if hasattr(values, "toarray"):
        return values.toarray()
    return np.asarray(values)


def _total_feature_variance(values) -> float:
    if hasattr(values, "multiply"):
        means = np.asarray(values.mean(axis=0)).ravel()
        squared_means = np.asarray(values.multiply(values).mean(axis=0)).ravel()
        variances = squared_means - np.square(means)
    else:
        array = np.asarray(values)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        variances = np.var(array, axis=0)

    total = float(np.nansum(np.maximum(variances, 0.0)))
    return total if np.isfinite(total) else 0.0


def _coerce_numerical(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[:, list(NUMERICAL_FEATURES)].apply(pd.to_numeric, errors="coerce")


def build_numerical_tabular_state(frame: pd.DataFrame) -> NumericalTabularState:
    numerical = _coerce_numerical(frame)
    medians = numerical.median(axis=0, skipna=True).fillna(0.0)
    means = numerical.mean(axis=0, skipna=True).fillna(0.0)
    scales = numerical.std(axis=0, skipna=True, ddof=0).replace(0.0, np.nan).fillna(1.0)
    return NumericalTabularState(
        medians=medians.to_numpy(dtype=np.float64),
        means=means.to_numpy(dtype=np.float64),
        scales=scales.to_numpy(dtype=np.float64),
    )


def build_tabular_vocabularies(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    vocabs: dict[str, dict[str, int]] = {}
    for feature in _categorical_text_features():
        values = sorted({_string_category(value) for value in frame[feature].to_numpy()})
        vocab = {UNKNOWN_TOKEN: 0}
        for value in values:
            if value != UNKNOWN_TOKEN:
                vocab[value] = len(vocab)
        vocabs[feature] = vocab
    return vocabs


def build_categorical_vocabularies(
    frame: pd.DataFrame,
) -> dict[str, dict[str, int]]:
    """Fit categorical encodings on the training split only."""
    vocabs: dict[str, dict[str, int]] = {}
    for feature in CATEGORICAL_FEATURES:
        values = sorted({_string_category(value) for value in frame[feature]})
        vocab = {UNKNOWN_TOKEN: 0}
        for value in values:
            if value != UNKNOWN_TOKEN:
                vocab[value] = len(vocab)
        vocabs[feature] = vocab
    return vocabs


def _encode_feature(
    frame: pd.DataFrame,
    feature: str,
    vocabs: dict[str, dict[str, int]],
) -> np.ndarray:
    vocab = vocabs[feature]
    return (
        frame[feature]
        .map(lambda value: vocab.get(_string_category(value), 0))
        .to_numpy(dtype=np.int64)
    )


def _encode_feature_group(
    frame: pd.DataFrame,
    features: tuple[str, ...],
    vocabs: dict[str, dict[str, int]],
) -> np.ndarray:
    encoded_columns = [
        _encode_feature(frame=frame, feature=feature, vocabs=vocabs)
        for feature in features
    ]
    return np.column_stack(encoded_columns).astype(np.int64, copy=False)


def _numerical_array(
    frame: pd.DataFrame,
    numerical_state: NumericalTabularState,
) -> np.ndarray:
    numerical = _coerce_numerical(frame)
    medians = pd.Series(numerical_state.medians, index=NUMERICAL_FEATURES)
    imputed = numerical.fillna(medians)
    scaled = (imputed.to_numpy(dtype=np.float64) - numerical_state.means) / (
        numerical_state.scales
    )
    return scaled.astype(np.float32, copy=False)


def encode_multimodal_tabular(
    frame: pd.DataFrame,
    *,
    categorical_vocabs: dict[str, dict[str, int]],
    numerical_state: NumericalTabularState,
) -> dict[str, np.ndarray]:
    """Encode only the tabular inputs used by the spatial-free model."""
    return {
        "categorical": _encode_feature_group(
            frame,
            CATEGORICAL_FEATURES,
            categorical_vocabs,
        ),
        "numerical": _numerical_array(frame, numerical_state),
    }


def encode_tabular_for_torch(
    frame: pd.DataFrame,
    vocabs: dict[str, dict[str, int]],
    numerical_state: NumericalTabularState | None = None,
) -> dict[str, np.ndarray]:
    state = numerical_state or build_numerical_tabular_state(frame)
    return {
        "categorical": _encode_feature_group(frame, CATEGORICAL_FEATURES, vocabs),
        "text_categorical": _encode_feature_group(frame, TEXT_FEATURES, vocabs),
        "numerical": _numerical_array(frame, state),
    }
