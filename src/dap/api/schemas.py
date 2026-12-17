import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field

Arm = Literal["cheap", "mid", "strong", "auto"]


class RunCreate(BaseModel):
    task: str = Field(min_length=1, max_length=20_000)
    arm: Arm
    tools: list[str] | None = None
    sql_db: str | None = None
    budget_usd: Decimal | None = Field(default=None, ge=0)
    max_turns: int | None = Field(default=None, ge=1, le=50)


class ArmOut(BaseModel):
    name: str
    model: str | None  # None for "auto": the router picks


class Options(BaseModel):
    arms: list[ArmOut]
    runs_per_day: int | None  # this caller's daily cap; None = no personal cap


class RunOut(BaseModel):
    id: uuid.UUID
    status: str
    arm: str | None
    result: dict[str, Any] | None
    error: str | None
    created_at: datetime
    updated_at: datetime
    llm_calls: int
    cost_usd: float
    shadow_cost_usd: float


class EventOut(BaseModel):
    id: int
    type: str
    step_id: uuid.UUID | None
    payload: dict[str, Any]
    created_at: datetime


class Health(BaseModel):
    status: Literal["ok"]
    database: Literal["ok"]


class FeedbackCreate(BaseModel):
    message: str = Field(min_length=1, max_length=4_000)
    run_id: uuid.UUID | None = None  # optional: the run the feedback is about (must be yours)


class FeedbackOut(BaseModel):
    id: int
    created_at: datetime
