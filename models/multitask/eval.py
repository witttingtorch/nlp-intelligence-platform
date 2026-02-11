from __future__ import annotations

from typing import Dict
import torch
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


@torch.no_grad()
def evaluate_multitask(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
) -> Dict[str, float]:
    """
    Evaluate multitask model performance.
    """
    model.eval()

    intent_preds, intent_labels = [], []
    sentiment_preds, sentiment_labels = [], []
    churn_scores, churn_labels = [], []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        outputs = model(input_ids, attention_mask)

        intent_preds.extend(
            outputs["intent_logits"].argmax(dim=1).cpu().tolist()
        )
        intent_labels.extend(batch["intent"].tolist())

        sentiment_preds.extend(
            outputs["sentiment_logits"].argmax(dim=1).cpu().tolist()
        )
        sentiment_labels.extend(batch["sentiment"].tolist())

        churn_scores.extend(
            torch.sigmoid(outputs["churn_logits"]).cpu().tolist()
        )
        churn_labels.extend(batch["churn"].tolist())

    return {
        "intent_f1_macro": f1_score(
            intent_labels, intent_preds, average="macro"
        ),
        "sentiment_f1_macro": f1_score(
            sentiment_labels, sentiment_preds, average="macro"
        ),
        "churn_auc": roc_auc_score(
            churn_labels, churn_scores
        ),
    }
