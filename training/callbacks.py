from __future__ import annotations

from typing import Dict
from pathlib import Path
import torch


class Callback:
    def on_step_end(self, metrics: Dict[str, float], step: int):
        pass

    def on_epoch_end(self, metrics: Dict[str, float], epoch: int):
        pass


class CheckpointCallback(Callback):
    def __init__(self, output_dir: str, monitor: str = "loss"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        self.best = float("inf")

    def on_epoch_end(self, metrics: Dict[str, float], epoch: int):
        value = metrics.get(self.monitor)
        if value is None:
            return

        if value < self.best:
            self.best = value
            path = self.output_dir / "best_model.pt"
            torch.save(metrics["model_state"], path)


class EarlyStoppingCallback(Callback):
    def __init__(self, patience: int = 3):
        self.patience = patience
        self.counter = 0
        self.best = float("inf")
        self.should_stop = False

    def on_epoch_end(self, metrics: Dict[str, float], epoch: int):
        loss = metrics.get("loss")
        if loss is None:
            return

        if loss < self.best:
            self.best = loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
