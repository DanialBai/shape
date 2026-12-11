from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from property_energy.config import MODEL_FEATURES, TARGETS


class PhaseCapabilityError(RuntimeError):
    def __init__(self, capability: str, *, work_package: int):
        super().__init__(
            f"{capability} is unavailable until Work Package {work_package}"
        )


@dataclass(frozen=True)
class FitSummary:
    model_name: str
    target: str
    selected_params: dict[str, Any]
    development_mae: float
    train_seconds: float


@dataclass(frozen=True)
class PredictionBatch:
    row_ids: tuple[str, ...]
    raw: np.ndarray
    operational: np.ndarray
    out_of_range: np.ndarray

    def __post_init__(self) -> None:
        lengths = {
            len(self.row_ids),
            len(self.raw),
            len(self.operational),
            len(self.out_of_range),
        }
        if len(lengths) != 1:
            raise ValueError("prediction arrays and row_ids must have same row count")
        if len(set(self.row_ids)) != len(self.row_ids):
            raise ValueError("prediction row_ids must be unique")
        raw = np.asarray(self.raw)
        operational = np.asarray(self.operational)
        flags = np.asarray(self.out_of_range)
        if raw.ndim != 1 or operational.ndim != 1 or flags.ndim != 1:
            raise ValueError("prediction outputs must be one-dimensional")
        if not np.isfinite(raw).all():
            raise ValueError("raw predictions contain non-finite values")
        if not np.isfinite(operational).all():
            raise ValueError("operational predictions contain non-finite values")
        if not np.allclose(operational, np.clip(raw, 1.0, 100.0)):
            raise ValueError("operational predictions must be clipped raw predictions")
        if flags.dtype != np.bool_:
            raise ValueError("out_of_range flags must be boolean")
        expected_flags = (raw < 1.0) | (raw > 100.0)
        if not np.array_equal(flags, expected_flags):
            raise ValueError("out_of_range flags do not match raw predictions")


def clip_operational_predictions(
    raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(raw, dtype=float).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("raw predictions contain non-finite values")
    flags = (values < 1.0) | (values > 100.0)
    return np.clip(values, 1.0, 100.0), flags


def validate_model_frame(
    frame: pd.DataFrame,
    *,
    target: str,
    require_target: bool,
) -> pd.DataFrame:
    if target not in TARGETS:
        raise ValueError(f"unsupported target {target!r}")
    required = [*MODEL_FEATURES]
    if require_target:
        required.append(target)
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    return frame.loc[:, required].copy()


class ModelAdapter(ABC):
    model_name: str

    def __init__(self, *, target: str, seed: int = 42):
        if target not in TARGETS:
            raise ValueError(f"unsupported target {target!r}")
        self.target = target
        self.seed = seed

    @abstractmethod
    def fit(
        self,
        train: pd.DataFrame,
        development: pd.DataFrame,
    ) -> FitSummary:
        raise NotImplementedError

    @abstractmethod
    def predict(
        self,
        frame: pd.DataFrame,
        *,
        row_ids: tuple[str, ...],
    ) -> PredictionBatch:
        raise NotImplementedError

    @abstractmethod
    def representation(self, frame: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def save(self, path: Path) -> None:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> "ModelAdapter":
        raise NotImplementedError

    def diagnostics(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        return {}

    def explain(self, frame: pd.DataFrame) -> None:
        raise PhaseCapabilityError("explainability", work_package=4)
