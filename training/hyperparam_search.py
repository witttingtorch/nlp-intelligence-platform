from __future__ import annotations

from typing import Dict
import itertools
import random


def grid_search(space: Dict[str, list]) -> list[Dict]:
    """
    Deterministic grid search.
    """
    keys = space.keys()
    values = space.values()

    return [
        dict(zip(keys, combo))
        for combo in itertools.product(*values)
    ]


def random_search(
    space: Dict[str, list],
    num_trials: int,
    seed: int = 42,
) -> list[Dict]:
    """
    Random hyperparameter sampling.
    """
    random.seed(seed)
    trials = []

    for _ in range(num_trials):
        trials.append(
            {
                k: random.choice(v)
                for k, v in space.items()
            }
        )

    return trials
