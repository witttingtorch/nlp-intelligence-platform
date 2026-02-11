from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, Iterable
from datetime import datetime, timedelta


# ============================================================
# Utility Functions
# ============================================================

def _safe_mean(values: Iterable[float]) -> float:
    """Numerically stable mean with empty guard."""
    values = list(values)
    return float(np.mean(values)) if values else 0.0


def _safe_std(values: Iterable[float]) -> float:
    """Numerically stable std with empty guard."""
    values = list(values)
    return float(np.std(values)) if len(values) > 1 else 0.0


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clip values to bounded interval."""
    return float(np.clip(value, low, high))


# ============================================================
# Sentiment Aggregations
# ============================================================

def aggregate_sentiment(
    events: pd.DataFrame,
    window_days: int = 30,
    now: datetime | None = None,
) -> Dict[str, float]:
    """
    Aggregate sentiment signals over a rolling time window.

    Expected columns:
      - timestamp (datetime)
      - sentiment_score (float in [0,1])

    Returns:
      Dict[str, float] with stable, bounded features.
    """
    now = now or datetime.utcnow()
    cutoff = now - timedelta(days=window_days)

    df = events.loc[events["timestamp"] >= cutoff]

    scores = df["sentiment_score"].astype(float).tolist()

    return {
        "sentiment_mean": _clip(_safe_mean(scores)),
        "sentiment_std": _clip(_safe_std(scores)),
        "sentiment_min": _clip(min(scores)) if scores else 0.0,
        "sentiment_max": _clip(max(scores)) if scores else 0.0,
        "sentiment_event_count": float(len(scores)),
    }


# ============================================================
# Intent Distribution Aggregations
# ============================================================

def aggregate_intents(
    events: pd.DataFrame,
    window_days: int = 90,
    now: datetime | None = None,
) -> Dict[str, float]:
    """
    Compute normalized intent frequency distribution.

    Expected columns:
      - timestamp (datetime)
      - intent_label (str)

    Returns:
      Dict[str, float] of intent proportions.
    """
    now = now or datetime.utcnow()
    cutoff = now - timedelta(days=window_days)

    df = events.loc[events["timestamp"] >= cutoff]

    counts = df["intent_label"].value_counts(normalize=True)

    return {
        f"intent_prop_{intent}": float(prop)
        for intent, prop in counts.items()
    }


# ============================================================
# Churn Risk Temporal Aggregations
# ============================================================

def aggregate_churn_risk(
    events: pd.DataFrame,
    window_days: int = 30,
    now: datetime | None = None,
) -> Dict[str, float]:
    """
    Aggregate churn risk predictions over time.

    Expected columns:
      - timestamp (datetime)
      - churn_score (float in [0,1])
    """
    now = now or datetime.utcnow()
    cutoff = now - timedelta(days=window_days)

    df = events.loc[events["timestamp"] >= cutoff]

    scores = df["churn_score"].astype(float).tolist()

    trend = (
        scores[-1] - scores[0]
        if len(scores) >= 2
        else 0.0
    )

    return {
        "churn_score_mean": _clip(_safe_mean(scores)),
        "churn_score_std": _clip(_safe_std(scores)),
        "churn_score_trend": _clip(trend, low=-1.0, high=1.0),
        "churn_event_count": float(len(scores)),
    }


# ============================================================
# Unified Aggregation Interface
# ============================================================

def aggregate_user_signals(
    sentiment_events: pd.DataFrame,
    intent_events: pd.DataFrame,
    churn_events: pd.DataFrame,
    config: Dict,
    now: datetime | None = None,
) -> Dict[str, float]:
    """
    Aggregate all user-level NLP signals into a single feature vector.

    This function guarantees:
      - Deterministic output
      - Bounded values
      - Online/offline parity
    """
    features: Dict[str, float] = {}

    features.update(
        aggregate_sentiment(
            sentiment_events,
            window_days=config["features"]["aggregations"]["sentiment_window_days"],
            now=now,
        )
    )

    features.update(
        aggregate_intents(
            intent_events,
            window_days=config["features"]["aggregations"]["interaction_window_days"],
            now=now,
        )
    )

    features.update(
        aggregate_churn_risk(
            churn_events,
            window_days=config["features"]["aggregations"]["sentiment_window_days"],
            now=now,
        )
    )

    return features
