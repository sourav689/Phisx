from __future__ import annotations

from typing import Dict

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """All 30 dataset feature values keyed by the real feature names."""

    features: Dict[str, int] = Field(..., description="Feature name -> integer value")


class PredictionResponse(BaseModel):
    status: str
    predictions: Dict[str, str]
    final_prediction: str
