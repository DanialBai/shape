from __future__ import annotations

import copy
import math
import os
import random
import shutil
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

# CuBLAS requires this workspace configuration for deterministic CUDA linear
# algebra.  It must be set before CUDA is initialized.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, DistilBertConfig, DistilBertModel

from property_energy.config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES
from property_energy.metrics import regression_metrics
from property_energy.modeling.contracts import (
    FitSummary,
    ModelAdapter,
    PredictionBatch,
    clip_operational_predictions,
    validate_model_frame,
)
from property_energy.modeling.multimodal import GatedMultimodalRegressor
from property_energy.modeling.multimodal_data import MultimodalDataset
from property_energy.modeling.protocol import MULTIMODAL_GRID
from property_energy.preprocessing import (
    NumericalTabularState,
    build_categorical_vocabularies,
    build_numerical_tabular_state,
)


def load_tokenizer(name_or_path: str, *, local_files_only: bool = False):
    return AutoTokenizer.from_pretrained(
        name_or_path,
        local_files_only=local_files_only,
    )


def load_backbone(name: str):
    return AutoModel.from_pretrained(name)


def build_backbone_from_config(payload: dict):
    config = DistilBertConfig.from_dict(payload)
    return DistilBertModel(config)


@dataclass(frozen=True)
class MultimodalTrainingConfig:
    tokenizer_name: str
    max_length: int
    learning_rate: float
    batch_size: int
    dropout: float
    weight_decay: float
    max_epochs: int
    patience: int

    def __post_init__(self) -> None:
        if not isinstance(self.tokenizer_name, str) or not self.tokenizer_name.strip():
            raise ValueError("tokenizer_name must be a non-empty string")
        _positive_int("max_length", self.max_length)
        _positive_number("learning_rate", self.learning_rate)
        _positive_int("batch_size", self.batch_size)
        _finite_number("dropout", self.dropout)
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        _finite_number("weight_decay", self.weight_decay)
        if float(self.weight_decay) < 0.0:
            raise ValueError("weight_decay must be non-negative")
        _positive_int("max_epochs", self.max_epochs)
        _positive_int("patience", self.patience)


def _finite_number(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number")


def _positive_number(name: str, value: object) -> None:
    _finite_number(name, value)
    if float(value) <= 0.0:
        raise ValueError(f"{name} must be positive")


def _positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _config_from_mapping(candidate: dict[str, Any]) -> MultimodalTrainingConfig:
    try:
        return MultimodalTrainingConfig(**candidate)
    except TypeError as error:
        raise ValueError("invalid multimodal training candidate") from error


def _cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }


@dataclass(frozen=True)
class _PathOwnership:
    path: Path
    device: int
    inode: int
    nonce: str | None = None


@dataclass(frozen=True)
class _TokenizerOwnership:
    directory: _PathOwnership
    marker: _PathOwnership | None
    files: tuple[_PathOwnership, ...]


def _identity(path: Path) -> tuple[int, int]:
    status = path.stat()
    return status.st_dev, status.st_ino


class MultimodalAdapter(ModelAdapter):
    """Fine-tuned text-tabular regressor with CPU-only artifact inference."""

    model_name = "multimodal"

    def __init__(
        self,
        *,
        target: str,
        seed: int = 42,
        grid: tuple[dict[str, float | int | str], ...] | None = None,
    ):
        super().__init__(target=target, seed=seed)
        raw_grid = MULTIMODAL_GRID if grid is None else grid
        if not raw_grid:
            raise ValueError("grid must contain at least one candidate")
        self.grid = tuple(
            _config_from_mapping(dict(candidate)) for candidate in raw_grid
        )

    @staticmethod
    def _set_determinism(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True)

    @staticmethod
    def _device() -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _dataset(
        self,
        frame: pd.DataFrame,
        *,
        target: str | None,
        tokenizer,
        max_length: int,
    ) -> MultimodalDataset:
        return MultimodalDataset(
            frame,
            target=target,
            tokenizer=tokenizer,
            categorical_vocabs=self.categorical_vocabs_,
            numerical_state=self.numerical_state_,
            max_length=max_length,
        )

    def _build_model(self, backbone: nn.Module, config: MultimodalTrainingConfig):
        return GatedMultimodalRegressor(
            text_backbone=backbone,
            categorical_cardinalities=[
                len(self.categorical_vocabs_[name]) for name in CATEGORICAL_FEATURES
            ],
            numerical_dim=len(NUMERICAL_FEATURES),
            modal_dim=128,
            dropout=config.dropout,
        )

    @staticmethod
    def _forward(
        model: nn.Module, batch: dict[str, torch.Tensor], device: torch.device
    ):
        return model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            categorical=batch["categorical"].to(device),
            numerical=batch["numerical"].to(device),
        )

    def _evaluate_mae(
        self,
        model: nn.Module,
        loader: DataLoader,
        targets: np.ndarray,
        device: torch.device,
    ) -> float:
        was_training = model.training
        model.eval()
        raw_batches: list[np.ndarray] = []
        with torch.inference_mode():
            for batch in loader:
                output = self._forward(model, batch, device)
                raw_batches.append(output.prediction.detach().cpu().numpy())
        if was_training:
            model.train()
        raw = np.concatenate(raw_batches) if raw_batches else np.empty(0, dtype=float)
        operational, _ = clip_operational_predictions(raw)
        return regression_metrics(targets, operational)["MAE"]

    def fit(self, train: pd.DataFrame, development: pd.DataFrame) -> FitSummary:
        train_frame = validate_model_frame(
            train, target=self.target, require_target=True
        )
        development_frame = validate_model_frame(
            development,
            target=self.target,
            require_target=True,
        )
        self.categorical_vocabs_ = build_categorical_vocabularies(train_frame)
        self.numerical_state_ = build_numerical_tabular_state(train_frame)
        development_y = development_frame[self.target].to_numpy(dtype=float)
        started = perf_counter()
        selected: (
            tuple[
                tuple[float, int, float],
                MultimodalTrainingConfig,
                dict[str, torch.Tensor],
                nn.Module,
                object,
                int,
                float,
                str,
            ]
            | None
        ) = None

        for config in self.grid:
            self._set_determinism(self.seed)
            device = self._device()
            tokenizer = load_tokenizer(config.tokenizer_name)
            backbone = load_backbone(config.tokenizer_name)
            model = self._build_model(backbone, config).to(device)
            train_dataset = self._dataset(
                train_frame,
                target=self.target,
                tokenizer=tokenizer,
                max_length=config.max_length,
            )
            development_dataset = self._dataset(
                development_frame,
                target=self.target,
                tokenizer=tokenizer,
                max_length=config.max_length,
            )
            generator = torch.Generator().manual_seed(self.seed)
            train_loader = DataLoader(
                train_dataset,
                batch_size=config.batch_size,
                shuffle=True,
                generator=generator,
            )
            development_loader = DataLoader(
                development_dataset,
                batch_size=config.batch_size,
                shuffle=False,
            )
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )
            loss_function = nn.HuberLoss()
            best_state: dict[str, torch.Tensor] | None = None
            best_epoch = 0
            best_mae = float("inf")
            epochs_without_improvement = 0
            for epoch in range(1, config.max_epochs + 1):
                model.train()
                for batch in train_loader:
                    optimizer.zero_grad(set_to_none=True)
                    output = self._forward(model, batch, device)
                    loss = loss_function(
                        output.prediction,
                        batch["target"].to(device),
                    )
                    loss.backward()
                    optimizer.step()
                development_mae = self._evaluate_mae(
                    model,
                    development_loader,
                    development_y,
                    device,
                )
                if development_mae < best_mae:
                    best_state = _cpu_state_dict(model)
                    best_epoch = epoch
                    best_mae = development_mae
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= config.patience:
                        break
            if best_state is None:
                raise RuntimeError("multimodal candidate did not produce a checkpoint")
            tie_break = (best_mae, config.max_length, config.learning_rate)
            if selected is None or tie_break < selected[0]:
                selected = (
                    tie_break,
                    config,
                    best_state,
                    copy.deepcopy(model).cpu(),
                    tokenizer,
                    best_epoch,
                    best_mae,
                    str(device),
                )

        if selected is None:
            raise RuntimeError("no multimodal candidates fitted")
        (
            _,
            self.selected_config_,
            best_state,
            final_model,
            self.tokenizer_,
            self.best_epoch_,
            self.development_mae_,
            self.training_device_,
        ) = selected
        self.model_ = final_model.cpu()
        self.model_.load_state_dict(best_state)
        self.model_.eval()
        return FitSummary(
            model_name=self.model_name,
            target=self.target,
            selected_params=asdict(self.selected_config_),
            development_mae=self.development_mae_,
            train_seconds=perf_counter() - started,
        )

    def _require_fitted(self) -> None:
        required = (
            "model_",
            "tokenizer_",
            "categorical_vocabs_",
            "numerical_state_",
            "selected_config_",
        )
        if any(not hasattr(self, name) for name in required):
            raise RuntimeError("multimodal adapter must be fitted before inference")

    @contextmanager
    def _inference_model(self, device: str | torch.device):
        resolved = torch.device(device)
        if resolved.type not in {"cpu", "cuda"}:
            raise ValueError("multimodal inference device must be cpu or cuda")
        if resolved.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        self.model_.to(resolved)
        self.model_.eval()
        try:
            yield resolved
        finally:
            self.model_.cpu()
            self.model_.eval()

    def _inference(
        self,
        frame: pd.DataFrame,
        *,
        device: str | torch.device = "cpu",
        batch_size: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._require_fitted()
        resolved_batch_size = (
            self.selected_config_.batch_size if batch_size is None else batch_size
        )
        if not isinstance(resolved_batch_size, int) or resolved_batch_size < 1:
            raise ValueError("multimodal inference batch_size must be positive")
        selected = validate_model_frame(frame, target=self.target, require_target=False)
        dataset = self._dataset(
            selected,
            target=None,
            tokenizer=self.tokenizer_,
            max_length=self.selected_config_.max_length,
        )
        loader = DataLoader(
            dataset,
            batch_size=resolved_batch_size,
            shuffle=False,
        )
        raw_batches: list[np.ndarray] = []
        fusion_batches: list[np.ndarray] = []
        alpha_batches: list[np.ndarray] = []
        with self._inference_model(device) as resolved_device:
            with torch.inference_mode():
                for batch in loader:
                    output = self._forward(self.model_, batch, resolved_device)
                    norms = torch.linalg.vector_norm(output.z_fusion, ord=2, dim=1)
                    if torch.any(norms <= torch.finfo(output.z_fusion.dtype).eps):
                        raise ValueError("multimodal fusion embedding has zero norm")
                    normalized = F.normalize(output.z_fusion, p=2, dim=1)
                    raw_batches.append(output.prediction.detach().cpu().numpy())
                    fusion_batches.append(normalized.detach().cpu().numpy())
                    alpha_batches.append(output.alpha.detach().cpu().numpy())
        return (
            np.concatenate(raw_batches) if raw_batches else np.empty(0, dtype=float),
            np.concatenate(fusion_batches) if fusion_batches else np.empty((0, 128)),
            np.concatenate(alpha_batches) if alpha_batches else np.empty((0, 2)),
        )

    def predict(
        self,
        frame: pd.DataFrame,
        *,
        row_ids: tuple[str, ...],
    ) -> PredictionBatch:
        raw, _, _ = self._inference(frame)
        operational, flags = clip_operational_predictions(raw)
        return PredictionBatch(row_ids, raw, operational, flags)

    def representation(self, frame: pd.DataFrame) -> np.ndarray:
        _, representation, _ = self._inference(frame)
        return representation

    def diagnostics(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return fusion routing weights; these are not explanation values."""
        _, _, alpha = self._inference(frame)
        return {"alpha_tab": alpha[:, 0], "alpha_text": alpha[:, 1]}

    @staticmethod
    def _save_lock_path(checkpoint_path: Path) -> Path:
        return checkpoint_path.parent / f".{checkpoint_path.name}.save.lock"

    @staticmethod
    def _owns_path(ownership: _PathOwnership) -> bool:
        try:
            return _identity(ownership.path) == (ownership.device, ownership.inode)
        except FileNotFoundError:
            return False

    @classmethod
    def _owns_marker(cls, ownership: _PathOwnership) -> bool:
        if ownership.nonce is None or not cls._owns_path(ownership):
            return False
        try:
            return ownership.path.read_text(encoding="utf-8") == ownership.nonce
        except OSError:
            return False

    @classmethod
    def _acquire_save_lock(cls, checkpoint_path: Path) -> _PathOwnership:
        lock_path = cls._save_lock_path(checkpoint_path)
        nonce = uuid.uuid4().hex
        try:
            descriptor = os.open(
                lock_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            )
        except FileExistsError as error:
            raise FileExistsError(
                f"multimodal save lock already exists: {lock_path}"
            ) from error
        ownership: _PathOwnership | None = None
        try:
            status = os.fstat(descriptor)
            ownership = _PathOwnership(lock_path, status.st_dev, status.st_ino, nonce)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(nonce)
            return ownership
        except Exception:
            if ownership is not None and cls._owns_path(ownership):
                lock_path.unlink()
            raise

    @classmethod
    def _release_save_lock(cls, ownership: _PathOwnership) -> None:
        if ownership.nonce is None or not cls._owns_path(ownership):
            return
        try:
            if ownership.path.read_text(encoding="utf-8") == ownership.nonce:
                ownership.path.unlink()
        except FileNotFoundError:
            return

    @staticmethod
    def _cleanup_temporary_file(path: Path) -> None:
        try:
            path.unlink()
        except FileNotFoundError:
            return

    @staticmethod
    def _cleanup_temporary_directory(path: Path) -> None:
        if path.exists():
            shutil.rmtree(path)

    def _publish_tokenizer(
        self,
        temporary_tokenizer: Path,
        tokenizer_dir: Path,
        nonce: str,
    ) -> _TokenizerOwnership:
        os.mkdir(tokenizer_dir)
        device, inode = _identity(tokenizer_dir)
        directory = _PathOwnership(tokenizer_dir, device, inode)
        marker_ownership: _PathOwnership | None = None
        file_ownerships: list[_PathOwnership] = []
        try:
            marker = tokenizer_dir / ".multimodal-owner"
            descriptor = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(nonce)
            marker_device, marker_inode = _identity(marker)
            marker_ownership = _PathOwnership(
                marker,
                marker_device,
                marker_inode,
                nonce,
            )
            for source in temporary_tokenizer.iterdir():
                if source.is_dir():
                    raise ValueError("tokenizer artifacts must be regular files")
                if not self._owns_path(directory) or not self._owns_marker(
                    marker_ownership
                ):
                    raise RuntimeError("tokenizer publication lost ownership")
                destination = tokenizer_dir / source.name
                os.link(source, destination)
                file_device, file_inode = _identity(destination)
                file_ownerships.append(
                    _PathOwnership(destination, file_device, file_inode)
                )
            return _TokenizerOwnership(
                directory,
                marker_ownership,
                tuple(file_ownerships),
            )
        except Exception:
            self._rollback_tokenizer(
                _TokenizerOwnership(
                    directory,
                    marker_ownership,
                    tuple(file_ownerships),
                )
            )
            raise

    @staticmethod
    def _publish_checkpoint(
        temporary_checkpoint: Path,
        checkpoint_path: Path,
    ) -> _PathOwnership:
        os.link(temporary_checkpoint, checkpoint_path)
        device, inode = _identity(checkpoint_path)
        return _PathOwnership(checkpoint_path, device, inode)

    @classmethod
    def _rollback_tokenizer(cls, ownership: _TokenizerOwnership | None) -> None:
        if ownership is None:
            return
        for file_ownership in ownership.files:
            if cls._owns_path(file_ownership):
                file_ownership.path.unlink()
        if ownership.marker is not None and cls._owns_marker(ownership.marker):
            ownership.marker.path.unlink()
        if cls._owns_path(ownership.directory):
            try:
                ownership.directory.path.rmdir()
            except OSError:
                pass

    @classmethod
    def _finalize_tokenizer(cls, ownership: _TokenizerOwnership) -> None:
        marker = ownership.marker
        if marker is None or not cls._owns_path(ownership.directory):
            raise RuntimeError("tokenizer publication lost ownership")
        if not cls._owns_marker(marker):
            raise RuntimeError("tokenizer ownership marker was replaced")
        expected = {file_ownership.path.name for file_ownership in ownership.files}
        expected.add(marker.path.name)
        actual = {path.name for path in ownership.directory.path.iterdir()}
        if actual != expected or any(
            not cls._owns_path(file_ownership) for file_ownership in ownership.files
        ):
            raise RuntimeError("tokenizer publication contains foreign artifacts")
        if not cls._owns_marker(marker):
            raise RuntimeError("tokenizer ownership marker was replaced")
        marker.path.unlink()

    @classmethod
    def _rollback_checkpoint(cls, ownership: _PathOwnership | None) -> None:
        if ownership is not None and cls._owns_path(ownership):
            ownership.path.unlink()

    def save(self, path: Path) -> None:
        self._require_fitted()
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer_dir = checkpoint_path.parent / "tokenizer"
        lock = self._acquire_save_lock(checkpoint_path)
        temporary_tokenizer: Path | None = None
        temporary_checkpoint: Path | None = None
        tokenizer_ownership: _TokenizerOwnership | None = None
        checkpoint_ownership: _PathOwnership | None = None
        try:
            if checkpoint_path.exists():
                raise FileExistsError(
                    f"checkpoint artifact already exists: {checkpoint_path}"
                )
            if tokenizer_dir.exists():
                raise FileExistsError(
                    f"tokenizer artifact already exists: {tokenizer_dir}"
                )
            nonce = uuid.uuid4().hex
            # Keep the private staging name compact: deeply nested WP4 stress
            # bundles otherwise reach the legacy 260-character Windows path
            # boundary when transformers appends tokenizer filenames.
            temporary_tokenizer = checkpoint_path.parent / f".tok-{nonce}.tmp"
            temporary_checkpoint = checkpoint_path.parent / (
                f".{checkpoint_path.name}-{nonce}.tmp"
            )
            self.tokenizer_.save_pretrained(temporary_tokenizer)
            torch.save(
                {
                    "model_state_dict": _cpu_state_dict(self.model_),
                    "target": self.target,
                    "seed": self.seed,
                    "categorical_vocabs": self.categorical_vocabs_,
                    "numerical_state": {
                        "medians": self.numerical_state_.medians.tolist(),
                        "means": self.numerical_state_.means.tolist(),
                        "scales": self.numerical_state_.scales.tolist(),
                    },
                    "selected_config": asdict(self.selected_config_),
                    "backbone_config": self.model_.text_encoder.backbone.config.to_dict(),
                    "categorical_cardinalities": [
                        len(self.categorical_vocabs_[name])
                        for name in CATEGORICAL_FEATURES
                    ],
                    "numerical_dim": len(NUMERICAL_FEATURES),
                    "modal_dim": 128,
                    "backbone_frozen": False,
                    "training_device": self.training_device_,
                    "best_epoch": self.best_epoch_,
                    "development_mae": self.development_mae_,
                },
                temporary_checkpoint,
            )
            tokenizer_ownership = self._publish_tokenizer(
                temporary_tokenizer,
                tokenizer_dir,
                nonce,
            )
            checkpoint_ownership = self._publish_checkpoint(
                temporary_checkpoint,
                checkpoint_path,
            )
            self._finalize_tokenizer(tokenizer_ownership)
        except Exception:
            self._rollback_checkpoint(checkpoint_ownership)
            self._rollback_tokenizer(tokenizer_ownership)
            if temporary_checkpoint is not None:
                self._cleanup_temporary_file(temporary_checkpoint)
            if temporary_tokenizer is not None:
                self._cleanup_temporary_directory(temporary_tokenizer)
            raise
        else:
            self._cleanup_temporary_file(temporary_checkpoint)
            self._cleanup_temporary_directory(temporary_tokenizer)
        finally:
            self._release_save_lock(lock)

    @classmethod
    def load(cls, path: Path) -> "MultimodalAdapter":
        checkpoint_path = Path(path)
        tokenizer_dir = checkpoint_path.parent / "tokenizer"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"checkpoint artifact is missing: {checkpoint_path}"
            )
        if not tokenizer_dir.is_dir():
            raise FileNotFoundError(f"tokenizer artifact is missing: {tokenizer_dir}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        adapter = cls(
            target=checkpoint["target"],
            seed=int(checkpoint["seed"]),
            grid=(checkpoint["selected_config"],),
        )
        adapter.selected_config_ = _config_from_mapping(checkpoint["selected_config"])
        adapter.categorical_vocabs_ = checkpoint["categorical_vocabs"]
        numerical = checkpoint["numerical_state"]
        adapter.numerical_state_ = NumericalTabularState(
            medians=np.asarray(numerical["medians"], dtype=np.float64),
            means=np.asarray(numerical["means"], dtype=np.float64),
            scales=np.asarray(numerical["scales"], dtype=np.float64),
        )
        adapter.tokenizer_ = load_tokenizer(
            str(tokenizer_dir),
            local_files_only=True,
        )
        backbone = build_backbone_from_config(checkpoint["backbone_config"])
        adapter.model_ = GatedMultimodalRegressor(
            text_backbone=backbone,
            categorical_cardinalities=list(checkpoint["categorical_cardinalities"]),
            numerical_dim=int(checkpoint["numerical_dim"]),
            modal_dim=int(checkpoint["modal_dim"]),
            dropout=adapter.selected_config_.dropout,
        ).cpu()
        adapter.model_.load_state_dict(checkpoint["model_state_dict"])
        adapter.model_.eval()
        adapter.training_device_ = str(checkpoint["training_device"])
        adapter.best_epoch_ = int(checkpoint["best_epoch"])
        adapter.development_mae_ = float(checkpoint["development_mae"])
        return adapter
