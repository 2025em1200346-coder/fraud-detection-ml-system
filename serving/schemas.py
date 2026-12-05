"""Pydantic v2 input/output contracts for the fraud detection REST API."""

from __future__ import annotations

import math
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TransactionPayload(BaseModel):
    """Strict schema for a single real-time card transaction scoring request."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(..., min_length=1, max_length=128, description="Unique transaction identifier")
    Time: float = Field(..., ge=0.0, description="Elapsed seconds for diurnal hour encoding")
    Amount: float = Field(..., ge=0.0, description="Transaction amount in EUR (non-negative finite float)")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

    @field_validator("transaction_id")
    @classmethod
    def validate_transaction_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("transaction_id must not be blank")
        return stripped

    @field_validator(
        "Time",
        "Amount",
        "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10",
        "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19", "V20",
        "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28",
    )
    @classmethod
    def validate_finite_float(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("numeric features must be finite (NaN/Inf rejected)")
        return float(value)


class PredictionResponse(BaseModel):
    """Structured fraud scoring response."""

    transaction_id: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    is_fraud: bool
    risk_tier: Literal["LOW", "MEDIUM", "HIGH"]
    threshold_used: float
    model_version: str
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    latency_ms: float = Field(..., ge=0.0)


class HealthResponse(BaseModel):
    """Service readiness and loaded artifact metadata."""

    status: Literal["healthy", "degraded"]
    model_loaded: bool
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    optimal_threshold: Optional[float] = None
    uptime_seconds: float
