from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import Dataset

from property_energy.config import TEXT_FEATURES
from property_energy.preprocessing import (
    NumericalTabularState,
    encode_multimodal_tabular,
)


def clean_text_value(value: object) -> str:
    if pd.isna(value):
        return "Unknown"
    text = str(value).strip()
    return text if text else "Unknown"


def build_labeled_text_sequence(row: pd.Series) -> str:
    """Create one labelled sequence using the canonical text-field ordering."""
    return " [SEP] ".join(
        f"[{feature}] {clean_text_value(row.get(feature))}"
        for feature in TEXT_FEATURES
    )


class MultimodalDataset(Dataset):
    """Torch dataset for text and tabular data without spatial inputs."""

    def __init__(
        self,
        frame: pd.DataFrame,
        *,
        target: str | None,
        tokenizer,
        categorical_vocabs: dict[str, dict[str, int]],
        numerical_state: NumericalTabularState,
        max_length: int,
    ):
        tabular = encode_multimodal_tabular(
            frame,
            categorical_vocabs=categorical_vocabs,
            numerical_state=numerical_state,
        )
        tokenized = tokenizer(
            [build_labeled_text_sequence(row) for _, row in frame.iterrows()],
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.input_ids = tokenized["input_ids"].long()
        self.attention_mask = tokenized["attention_mask"].long()
        self.categorical = torch.as_tensor(tabular["categorical"], dtype=torch.long)
        self.numerical = torch.as_tensor(tabular["numerical"], dtype=torch.float32)
        self.targets = None
        if target is not None:
            self.targets = torch.as_tensor(
                frame[target].to_numpy(dtype="float32"),
                dtype=torch.float32,
            )

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {
            "input_ids": self.input_ids[index],
            "attention_mask": self.attention_mask[index],
            "categorical": self.categorical[index],
            "numerical": self.numerical[index],
        }
        if self.targets is not None:
            item["target"] = self.targets[index]
        return item
