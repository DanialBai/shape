from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import shutil
from typing import Iterator

import pandas as pd

from property_energy.modeling.contracts import PredictionBatch


MODEL_TARGET_PREDICTION_COLUMNS = (
    "split_row_id",
    "allocation",
    "model",
    "target",
    "raw_prediction",
    "prediction",
    "prediction_out_of_range",
)

MODEL_TARGET_REQUIRED_FILES = (
    "fit_summary.json",
    "development_metrics.json",
    "validation_predictions.csv",
    "representation.json",
    "artifact_manifest.json",
)

FOUNDATION_DEVELOPMENT_METRIC_COLUMNS = (
    "model",
    "target",
    "split",
    "MAE",
    "RMSE",
    "R2",
)

MULTIMODAL_REQUIRED_FILES = (
    *MODEL_TARGET_REQUIRED_FILES,
    "routing_diagnostics.csv",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.txt",
)


def prediction_frame(
    batch: PredictionBatch,
    *,
    allocation: pd.Series,
    model_name: str,
    target: str,
) -> pd.DataFrame:
    if len(allocation) != len(batch.row_ids):
        raise ValueError("allocation and predictions must have same row count")
    result = pd.DataFrame(
        {
            "split_row_id": batch.row_ids,
            "allocation": allocation.astype(str).to_numpy(),
            "model": model_name,
            "target": target,
            "raw_prediction": batch.raw,
            "prediction": batch.operational,
            "prediction_out_of_range": batch.out_of_range,
        }
    )
    return result.loc[:, list(MODEL_TARGET_PREDICTION_COLUMNS)]


@contextmanager
def atomic_model_target_dir(final_dir: Path) -> Iterator[Path]:
    final = Path(final_dir)
    temporary = final.with_name(final.name + ".tmp")
    if final.exists() or temporary.exists():
        raise FileExistsError(f"model-target output already exists: {final}")
    temporary.mkdir(parents=True)
    try:
        yield temporary
        temporary.rename(final)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


def write_artifact_manifest(payload: dict, path: Path) -> str:
    encoded = (
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    path.write_bytes(encoded)
    return sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_target_checksums(directory: Path) -> dict[str, str]:
    root = Path(directory)
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.name != "checksums.sha256"
    )
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in files
    }


def write_checksum_manifest(directory: Path) -> None:
    checksums = model_target_checksums(directory)
    lines = [f"{digest}  {name}" for name, digest in checksums.items()]
    (Path(directory) / "checksums.sha256").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
