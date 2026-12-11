from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from property_energy.config import MODEL_FEATURES, TARGETS, TEXT_FEATURES

TEXT_LABELS: dict[str, str] = {
    "WALLS_DESCRIPTION": "walls",
    "WINDOWS_DESCRIPTION": "windows",
    "FLOOR_DESCRIPTION": "floor",
    "ROOF_DESCRIPTION": "roof",
    "MAINHEAT_DESCRIPTION": "mainheat",
    "MAINHEATCONT_DESCRIPTION": "mainheat controls",
    "HOTWATER_DESCRIPTION": "hotwater",
    "LIGHTING_DESCRIPTION": "lighting",
}


def _clean_text_value(value: object) -> str:
    if pd.isna(value):
        return "Unknown"

    text = str(value).strip()
    return text if text else "Unknown"


def validate_required_columns(frame: pd.DataFrame, target: str | None = None) -> None:
    target_columns = TARGETS if target is None else (target,)
    required_columns = (*MODEL_FEATURES, *target_columns)
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def select_model_frame(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    if target not in TARGETS:
        expected = ", ".join(TARGETS)
        raise ValueError(f"unsupported target {target!r}; expected one of: {expected}")

    validate_required_columns(frame, target=target)
    selected = frame.loc[:, list(MODEL_FEATURES) + [target]].copy()
    for feature in TEXT_FEATURES:
        selected[feature] = selected[feature].map(_clean_text_value)
    return selected


def build_text_sequence(row: pd.Series) -> str:
    parts = [
        f"{label}: {_clean_text_value(row.get(feature))}"
        for feature, label in TEXT_LABELS.items()
    ]
    return " | ".join(parts)


def add_text_sequence(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for feature in TEXT_FEATURES:
        result[feature] = result[feature].map(_clean_text_value)
    result["text_sequence"] = result.apply(build_text_sequence, axis=1)
    return result


def load_excel_split(
    path: Path,
    target: str,
    sample_rows: int | None = None,
) -> pd.DataFrame:
    frame = pd.read_excel(path, sheet_name="Sheet1", nrows=sample_rows)
    return select_model_frame(frame, target=target)


@dataclass(frozen=True)
class FoundationFrames:
    train: pd.DataFrame
    validation: pd.DataFrame


def load_foundation_frames(
    data_dir: Path,
    target: str,
    sample_rows: int | None = None,
) -> FoundationFrames:
    root = Path(data_dir)
    return FoundationFrames(
        train=load_excel_split(
            root / "train_set.xlsx",
            target=target,
            sample_rows=sample_rows,
        ),
        validation=load_excel_split(
            root / "val_set.xlsx",
            target=target,
            sample_rows=sample_rows,
        ),
    )
