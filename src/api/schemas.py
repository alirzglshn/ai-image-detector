"""Pydantic schemas for API requests and responses."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response body for GET /health."""

    status: str = Field(..., examples=["ok"])


class PredictionResponse(BaseModel):
    """Response body for POST /predict."""

    prediction: str = Field(..., examples=["ai"], description="'ai' or 'real'")
    confidence: float = Field(
        ..., ge=0.0, le=1.0, examples=[0.92], description="Confidence of the predicted class"
    )


class ErrorResponse(BaseModel):
    """Standard error body returned for every handled failure."""

    detail: str
