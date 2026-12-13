from datetime import datetime

from pydantic import BaseModel, Field


class ModelDataItem(BaseModel):
    name: str = Field(..., title="Model name")
    description: str = Field(..., title="Model description")


class HistoryItem(BaseModel):
    model_name: str = Field(..., title="Model name")
    timestamp: datetime = Field(..., title="Timestamp")
    result: list[int] = Field(
        ..., title="Prediction result", min_length=5, max_length=5
    )
    tag: str | None = Field(None, title="Tag")
