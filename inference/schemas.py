from __future__ import annotations

from typing import List, Optional, Dict, Literal
from pydantic import BaseModel, Field, validator


# ============================================================
# Shared Base Schemas
# ============================================================

class BaseSchema(BaseModel):
    """
    Base schema with strict validation and ORM safety.
    """

    class Config:
        anystr_strip_whitespace = True
        validate_assignment = True
        extra = "forbid"


# ============================================================
# Request Schemas
# ============================================================

class InputItem(BaseSchema):
    """
    Single inference input.
    """
    id: str = Field(
        ...,
        description="Client-provided unique identifier",
        min_length=1,
        max_length=128,
    )
    text: str = Field(
        ...,
        description="Raw input text",
        min_length=1,
        max_length=512,
    )
    metadata: Optional[Dict[str, str]] = Field(
        default=None,
        description="Optional contextual metadata",
    )


class PredictRequest(BaseSchema):
    """
    Inference request payload.
    """
    inputs: List[InputItem] = Field(
        ...,
        min_items=1,
        max_items=32,
        description="Batch of inference inputs",
    )


# ============================================================
# Prediction Sub-Schemas
# ============================================================

class ClassificationResult(BaseSchema):
    label: str = Field(..., description="Predicted class label")
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model confidence score",
    )


class ChurnRiskResult(BaseSchema):
    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Churn probability score",
    )
    bucket: Literal["low", "medium", "high"] = Field(
        ...,
        description="Risk bucket derived from score",
    )


# ============================================================
# Prediction Output Schema
# ============================================================

class Prediction(BaseSchema):
    """
    Per-input prediction result.
    """
    id: str = Field(..., description="Echoed input identifier")

    intent: ClassificationResult
    sentiment: ClassificationResult
    churn_risk: ChurnRiskResult


# ============================================================
# Response Schemas
# ============================================================

class PredictResponse(BaseSchema):
    """
    Inference response payload.
    """
    predictions: List[Prediction] = Field(
        ...,
        description="List of predictions in request order",
    )
    model_version: str = Field(
        ...,
        description="Model version used for inference",
    )
    latency_ms: float = Field(
        ...,
        ge=0.0,
        description="End-to-end request latency in milliseconds",
    )


# ============================================================
# Validators (Business Logic Guards)
# ============================================================

@validator("latency_ms")
def latency_reasonable(cls, v: float) -> float:
    if v > 10_000:
        raise ValueError("Latency exceeds expected bounds")
    return v
