from __future__ import annotations

from typing import Dict
import torch
import torch.nn as nn
from transformers import AutoModel


class MultitaskNLPModel(nn.Module):
    """
    Shared-encoder multitask NLP model.

    Tasks:
    - Intent classification
    - Sentiment classification
    - Churn prediction
    """

    def __init__(
        self,
        encoder_name: str,
        intent_classes: int,
        sentiment_classes: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden_size = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(dropout)

        self.intent_head = nn.Linear(hidden_size, intent_classes)
        self.sentiment_head = nn.Linear(hidden_size, sentiment_classes)
        self.churn_head = nn.Linear(hidden_size, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        pooled = outputs.last_hidden_state[:, 0]  # CLS
        pooled = self.dropout(pooled)

        return {
            "intent_logits": self.intent_head(pooled),
            "sentiment_logits": self.sentiment_head(pooled),
            "churn_logits": self.churn_head(pooled).squeeze(-1),
        }
