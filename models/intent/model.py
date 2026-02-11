from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


class IntentClassifier(nn.Module):
    """
    Transformer-based intent classification model.
    """

    def __init__(
        self,
        encoder_name: str,
        num_intents: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden_size = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_intents)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Returns:
            intent_logits: Tensor[batch_size, num_intents]
        """
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        pooled = outputs.last_hidden_state[:, 0]  # CLS
        pooled = self.dropout(pooled)

        return self.classifier(pooled)
