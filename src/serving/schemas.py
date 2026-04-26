
from pydantic import BaseModel, field_validator
from typing import Dict


class FlowRecord(BaseModel):
    features: Dict[str, float]

    @field_validator("features")
    @classmethod
    def must_not_be_empty(cls, v: dict) -> dict:
        if not v:
            raise ValueError("features dict must not be empty")
        return v


class Prediction(BaseModel):
    predicted_class: str
    probabilities: Dict[str, float]
    alert: bool
    confidence: float


class HealthResponse(BaseModel):
    status: str
    model_version: str
    feature_count: int