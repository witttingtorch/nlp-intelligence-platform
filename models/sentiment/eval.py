from __future__ import annotations

from typing import Dict
import torch
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix


@torch.no_grad()
def evaluate_sentiment(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
) -> Dict[str, float]:
    """
    Evaluate sentiment classification performance.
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
        labels.extend(batch["sentiment"].tolist())

    f1 = f1_score(labels, preds, average="macro")
    cm = confusion_matrix(labels, preds)

    return {
        "sentiment_f1_macro": f1,
        "confusion_matrix": cm.tolist(),
    }
