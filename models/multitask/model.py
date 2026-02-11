from __future__ import annotations

from typing import Dict
import torch
import torch.nn as nn
from transformers import AutoModel


class MultitaskModel(nn.Module):
    """
    Multitask NLP model with a shared Transformer encoder.

    Tasks:
      - Intent classification
      - Sentiment classification
      - Churn risk prediction
    """

    def __init__(
        self,
        encoder_name: str,
        num_intents: int,
        num_sentiments: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden_size = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(dropout)

        self.intent_head = nn.Linear(hidden_size, num_intents)
        self.sentiment_head = nn.Linear(hidden_size, num_sentiments)
        self.churn_head = nn.Linear(hidden_size, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Returns logits for each task.
        """
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        pooled = outputs.last_hidden_state[:, 0]  # CLS token
        pooled = self.dropout(pooled)

        return {
            "intent_logits": self.intent_head(pooled),
            "sentiment_logits": self.sentiment_head(pooled),
            "churn_logits": self.churn_head(pooled).squeeze(-1),
        }
