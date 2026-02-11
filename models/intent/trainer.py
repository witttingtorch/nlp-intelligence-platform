from __future__ import annotations

from typing import Dict
import torch
from torch.cuda.amp import autocast, GradScaler
from torch.nn import functional as F


class IntentTrainer:
    """
    Training loop for intent classification.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        class_weights: torch.Tensor | None = None,
        use_amp: bool = True,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.class_weights = (
            class_weights.to(device)
            if class_weights is not None
            else None
        )
        self.use_amp = use_amp
        self.scaler = GradScaler(enabled=use_amp)

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, float]:
        self.model.train()

        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        labels = batch["intent"].to(self.device)

        with autocast(enabled=self.use_amp):
            logits = self.model(input_ids, attention_mask)
            loss = F.cross_entropy(
                logits,
                labels,
                weight=self.class_weights,
            )

        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        return {
            "loss": loss.item(),
        }
