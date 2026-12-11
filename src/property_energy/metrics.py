from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    mse = mean_squared_error(true, pred)
    return {
        "MAE": float(mean_absolute_error(true, pred)),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(true, pred)),
    }


def metrics_row(
    *,
    model_name: str,
    target: str,
    split: str,
    y_true,
    y_pred,
    train_seconds: float,
    inference_seconds: float,
) -> dict[str, str | float]:
    row: dict[str, str | float] = {
        "model": model_name,
        "target": target,
        "split": split,
        "train_seconds": train_seconds,
        "inference_seconds": inference_seconds,
    }
    row.update(regression_metrics(y_true, y_pred))
    return row
