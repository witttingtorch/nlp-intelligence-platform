from __future__ import annotations

import torch
from torch.optim import AdamW
from typing import List

from models.multitask.model import MultitaskModel
from models.multitask.trainer import MultitaskTrainer
from training.callbacks import Callback
from training.distributed import setup_distributed, cleanup_distributed


def train_multitask(
    train_loader,
    val_loader,
    *,
    encoder_name: str,
    num_intents: int,
    num_sentiments: int,
    task_weights: dict,
    epochs: int,
    lr: float,
    callbacks: List[Callback],
):
    """
    Full multitask training loop.
    """
    device = setup_distributed()

    model = MultitaskModel(
        encoder_name=encoder_name,
        num_intents=num_intents,
        num_sentiments=num_sentiments,
    )

    optimizer = AdamW(model.parameters(), lr=lr)

    trainer = MultitaskTrainer(
        model=model,
        optimizer=optimizer,
        device=device,
        task_weights=task_weights,
    )

    for epoch in range(epochs):
        for step, batch in enumerate(train_loader):
            metrics = trainer.train_step(batch)

            for cb in callbacks:
                cb.on_step_end(metrics, step)

        epoch_metrics = {
            **metrics,
            "model_state": model.state_dict(),
        }

        for cb in callbacks:
            cb.on_epoch_end(epoch_metrics, epoch)
            if getattr(cb, "should_stop", False):
                cleanup_distributed()
                return

    cleanup_distributed()
