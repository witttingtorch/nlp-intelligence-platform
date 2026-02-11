from __future__ import annotations

from typing import Dict
import torch
from torch.cuda.amp import autocast, GradScaler
import torch.nn.functional as F


class SentimentTrainer:
    """
    Training loop for sentiment classification.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        label_smoothing: float = 0.0,
        use_amp: bool = True,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.label_smoothing = label_smoothing
        self.use_amp = use_amp
        self.scaler = GradScaler(enabled=use_amp)

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, float]:
        self.model.train()

        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        labels = batch["sentiment"].to(self.device)

        with autocast(enabled=self.use_amp):
            logits = self.model(input_ids, attention_mask)
            loss = F.cross_entropy(
                logits,
                labels,
                label_smoothing=self.label_smoothing,
            )

        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        return {
            "loss": loss.item(),
        }
