from __future__ import annotations

from typing import List, Dict
import numpy as np


# ============================================================
# Embedding Drift
# ============================================================

def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute cosine distance between two vectors.
    """
    a_norm = a / (np.linalg.norm(a) + 1e-9)
    b_norm = b / (np.linalg.norm(b) + 1e-9)
    return float(1.0 - np.dot(a_norm, b_norm))


def embedding_drift_score(
    reference_embeddings: np.ndarray,
    current_embeddings: np.ndarray,
) -> float:
    """
    Compute mean cosine drift between reference and current embeddings.
    """
    assert reference_embeddings.shape == current_embeddings.shape

    distances = [
        cosine_distance(r, c)
        for r, c in zip(reference_embeddings, current_embeddings)
    ]

    return float(np.mean(distances))


# ============================================================
# Prediction Drift
# ============================================================

def distribution_shift(
    reference_probs: List[float],
    current_probs: List[float],
) -> float:
    """
    Jensen-Shannon divergence between two probability distributions.
    """
    ref = np.asarray(reference_probs) + 1e-9
    cur = np.asarray(current_probs) + 1e-9

    ref /= ref.sum()
    cur /= cur.sum()

    m = 0.5 * (ref + cur)

    js_div = 0.5 * (
        np.sum(ref * np.log(ref / m))
        + np.sum(cur * np.log(cur / m))
    )

    return float(js_div)


# ============================================================
# Drift Decision Logic
# ============================================================

def drift_detected(
    score: float,
    threshold: float,
) -> bool:
    """
    Simple threshold-based drift decision.
    """
    return score > threshold
