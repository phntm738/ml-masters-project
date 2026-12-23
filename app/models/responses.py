from datetime import datetime
from typing import Literal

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


class StatusResponse(BaseModel):
    start_time: datetime = Field(..., title="Start time")
    uptime: float = Field(..., title="Uptime")
    db_ping: Literal["OK", "Fail"] = Field(..., title="DB Ping")
    models_ping: Literal["OK", "Fail"] = Field(..., title="Models Ping")
