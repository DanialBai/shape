from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class MultimodalOutput:
    prediction: torch.Tensor
    z_fusion: torch.Tensor
    alpha: torch.Tensor


class TabularEncoder(nn.Module):
    def __init__(
        self,
        categorical_cardinalities: list[int],
        numerical_dim: int,
        modal_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embeddings = nn.ModuleList(
            nn.Embedding(cardinality, 32, padding_idx=0)
            for cardinality in categorical_cardinalities
        )
        self.numerical_mlp = nn.Sequential(
            nn.Linear(numerical_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.projection = nn.Sequential(
            nn.Linear(32 * len(categorical_cardinalities) + 64, modal_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, categorical, numerical):
        embedded = torch.cat(
            [
                embedding(categorical[:, index])
                for index, embedding in enumerate(self.embeddings)
            ],
            dim=1,
        )
        return self.projection(
            torch.cat([embedded, self.numerical_mlp(numerical)], dim=1)
        )


class TextEncoder(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        modal_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.backbone = backbone
        self.projection = nn.Sequential(
            nn.Linear(int(backbone.config.hidden_size), modal_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, input_ids, attention_mask):
        hidden = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.projection(pooled)


class GatedMultimodalRegressor(nn.Module):
    def __init__(
        self,
        *,
        text_backbone: nn.Module,
        categorical_cardinalities: list[int],
        numerical_dim: int,
        modal_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.tabular_encoder = TabularEncoder(
            categorical_cardinalities,
            numerical_dim,
            modal_dim,
            dropout,
        )
        self.text_encoder = TextEncoder(text_backbone, modal_dim, dropout)
        self.gate = nn.Sequential(
            nn.Linear(modal_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )
        self.fusion = nn.Sequential(
            nn.Linear(modal_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, modal_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.regression_head = nn.Linear(modal_dim, 1)

    def forward(
        self,
        input_ids,
        attention_mask,
        categorical,
        numerical,
    ) -> MultimodalOutput:
        z_tab = self.tabular_encoder(categorical, numerical)
        z_text = self.text_encoder(input_ids, attention_mask)
        alpha = F.softmax(self.gate(torch.cat([z_tab, z_text], dim=1)), dim=1)
        weighted = torch.cat(
            [
                alpha[:, 0:1] * z_tab,
                alpha[:, 1:2] * z_text,
            ],
            dim=1,
        )
        z_fusion = self.fusion(weighted)
        prediction = self.regression_head(z_fusion).squeeze(-1)
        return MultimodalOutput(prediction, z_fusion, alpha)
