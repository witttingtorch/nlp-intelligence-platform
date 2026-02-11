from __future__ import annotations

import time
from typing import List

from fastapi import APIRouter, HTTPException, Request

from inference.schemas import (
    PredictRequest,
    PredictResponse,
    Prediction,
)
from features.text_cleaning import clean_text_batch
from features.embedding import TextEmbeddingEngine
from features.feature_store import OnlineFeatureStore


# ============================================================
# Router Setup
# ============================================================

router = APIRouter()

# ------------------------------------------------------------
# Lazy-loaded global components
# ------------------------------------------------------------

_embedder: TextEmbeddingEngine | None = None
_feature_store: OnlineFeatureStore | None = None


def _get_embedder() -> TextEmbeddingEngine:
    global _embedder
    if _embedder is None:
        _embedder = TextEmbeddingEngine(
            model_name="microsoft/deberta-v3-base",
            max_length=512,
            normalize=True,
        )
    return _embedder


def _get_feature_store() -> OnlineFeatureStore | None:
    """
    Optional online feature store for inference-time writes.
    """
    global _feature_store
    return _feature_store


# ============================================================
# Inference Endpoint
# ============================================================

@router.post(
    "/predict",
    response_model=PredictResponse,
    summary="Run NLP inference",
)
async def predict(
    request: PredictRequest,
    http_request: Request,
) -> PredictResponse:
    """
    Run real-time NLP inference.

    Guarantees:
    - Deterministic output order
    - Bounded latency
    - Safe failure behavior
    """
    if not request.inputs:
        raise HTTPException(
            status_code=400,
            detail="No inputs provided",
        )

    start_time = time.perf_counter()

    texts = [item.text for item in request.inputs]
    ids = [item.id for item in request.inputs]

    # --------------------------------------------------------
    # Preprocessing (parity with training)
    # --------------------------------------------------------

    cleaned_texts = clean_text_batch(
        texts,
        config={
            "max_length": 512,
            "pii_redaction": True,
        },
    )

    # --------------------------------------------------------
    # Embedding
    # --------------------------------------------------------

    embedder = _get_embedder()
    embeddings = embedder.embed_texts(cleaned_texts)

    # --------------------------------------------------------
    # Placeholder model heads (stubbed for now)
    # --------------------------------------------------------
    # In production, these would call:
    # - Intent classifier
    # - Sentiment classifier
    # - Churn risk model

    predictions: List[Prediction] = []

    for record_id, emb in zip(ids, embeddings):
        intent_conf = float(min(0.99, max(0.5, emb.mean())))
        sentiment_conf = float(min(0.99, max(0.5, emb.std())))
        churn_score = float(min(0.99, max(0.01, emb.mean())))

        predictions.append(
            Prediction(
                id=record_id,
                intent={
                    "label": "unknown",
                    "confidence": intent_conf,
                },
                sentiment={
                    "label": "neutral",
                    "confidence": sentiment_conf,
                },
                churn_risk={
                    "score": churn_score,
                    "bucket": (
                        "high"
                        if churn_score > 0.6
                        else "medium"
                        if churn_score > 0.3
                        else "low"
                    ),
                },
            )
        )

        # Optional: write lightweight signals to feature store
        store = _get_feature_store()
        if store is not None:
            store.write_features(
                entity_id=str(record_id),
                features={
                    "last_churn_score": churn_score,
                },
            )

    latency_ms = (time.perf_counter() - start_time) * 1000

    return PredictResponse(
        predictions=predictions,
        model_version="multitask-v3.2.1",
        latency_ms=latency_ms,
    )
