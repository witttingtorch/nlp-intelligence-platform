from __future__ import annotations

from typing import Dict
import torch
from torch.cuda.amp import autocast, GradScaler
import torch.nn.functional as F


class MultitaskTrainer:
    """
    Trainer for multitask NLP models.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        task_weights: Dict[str, float],
        use_amp: bool = True,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.task_weights = task_weights
        self.use_amp = use_amp
        self.scaler = GradScaler(enabled=use_amp)

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, float]:
        """
        Perform a single training step.
        """
        self.model.train()

        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)

        intent_labels = batch["intent"].to(self.device)
        sentiment_labels = batch["sentiment"].to(self.device)
        churn_labels = batch["churn"].to(self.device).float()

        with autocast(enabled=self.use_amp):
            outputs = self.model(input_ids, attention_mask)

            loss_intent = F.cross_entropy(
                outputs["intent_logits"], intent_labels
            )
            loss_sentiment = F.cross_entropy(
                outputs["sentiment_logits"], sentiment_labels
            )
            loss_churn = F.binary_cross_entropy_with_logits(
                outputs["churn_logits"], churn_labels
            )

            total_loss = (
                self.task_weights.get("intent", 1.0) * loss_intent
                + self.task_weights.get("sentiment", 1.0) * loss_sentiment
                + self.task_weights.get("churn", 1.0) * loss_churn
            )

        self.optimizer.zero_grad()
        self.scaler.scale(total_loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        return {
            "loss": total_loss.item(),
            "loss_intent": loss_intent.item(),
            "loss_sentiment": loss_sentiment.item(),
            "loss_churn": loss_churn.item(),
        }
