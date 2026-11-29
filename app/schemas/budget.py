from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field

MONTH_PATTERN = r"^\d{4}-(0[1-9]|1[0-2])$"


class BudgetUpsert(BaseModel):
    periode_bulan: str = Field(..., pattern=MONTH_PATTERN, examples=["2026-11"])
    monthly_budget: float = Field(..., ge=0, description="Batas anggaran bulanan (Rp)")


class BudgetUpdate(BaseModel):
    monthly_budget: float = Field(..., ge=0, description="Batas anggaran bulanan (Rp)")


class BudgetPredictionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    periode_bulan: str
    monthly_budget: float
    current_expense: float
    ml_predicted_expense: float
    category_predictions: dict[str, Any]
    real_remaining_budget: float
    projected_end_balance: float
    risk_status: Literal["safe", "warning", "overbudget"]
    spending_cluster: str | None = None
    ml_confidence: float | None = None
    updated_at: datetime | None = None

