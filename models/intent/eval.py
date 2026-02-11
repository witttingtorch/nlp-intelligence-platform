from __future__ import annotations

from typing import Dict
import torch
import numpy as np
from sklearn.metrics import f1_score, accuracy_score


@torch.no_grad()
def evaluate_intent(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
) -> Dict[str, float]:
    """
    Evaluate intent classification performance.
    """
    model.eval()

    preds = []
    labels = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        logits = model(input_ids, attention_mask)

        preds.extend(
            logits.argmax(dim=1).cpu().tolist()
        )
        labels.extend(batch["intent"].tolist())

    return {
        "intent_accuracy": accuracy_score(labels, preds),
        "intent_f1_macro": f1_score(
            labels, preds, average="macro"
        ),
    }
