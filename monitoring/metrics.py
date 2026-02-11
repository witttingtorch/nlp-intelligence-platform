from __future__ import annotations

from typing import Dict
from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
)


# ============================================================
# Service-Level Metrics
# ============================================================

REQUEST_COUNT = Counter(
    "nlp_requests_total",
    "Total number of inference requests",
    ["endpoint", "status"],
)

REQUEST_LATENCY = Histogram(
    "nlp_request_latency_ms",
    "Inference request latency",
    ["endpoint"],
    buckets=(10, 25, 50, 75, 100, 150, 200, 300, 500),
)

ERROR_COUNT = Counter(
    "nlp_errors_total",
    "Total number of inference errors",
    ["error_type"],
)


# ============================================================
# Model-Level Metrics
# ============================================================

PREDICTION_COUNT = Counter(
    "nlp_predictions_total",
    "Total predictions produced",
    ["task", "label"],
)

CHURN_SCORE_GAUGE = Gauge(
    "nlp_churn_score_mean",
    "Mean churn score over sliding window",
)

CONFIDENCE_ENTROPY = Gauge(
    "nlp_prediction_entropy",
    "Entropy of prediction confidence distribution",
)


# ============================================================
# Metric Update Helpers
# ============================================================

def record_request(
    endpoint: str,
    status: str,
    latency_ms: float,
) -> None:
    REQUEST_COUNT.labels(
        endpoint=endpoint, status=status
    ).inc()
    REQUEST_LATENCY.labels(
        endpoint=endpoint
    ).observe(latency_ms)


def record_error(error_type: str) -> None:
    ERROR_COUNT.labels(error_type=error_type).inc()


def record_predictions(
    predictions: Dict[str, str],
) -> None:
    """
    predictions: mapping task -> predicted label
    """
    for task, label in predictions.items():
        PREDICTION_COUNT.labels(
            task=task, label=label
        ).inc()
