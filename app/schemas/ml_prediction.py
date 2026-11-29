from typing import Literal, Optional
from pydantic import BaseModel, Field

MONTH_PATTERN = r"^\d{4}-(0[1-9]|1[0-2])$"


class MLPredictRequest(BaseModel):
    target_month: Optional[str] = Field(default=None, pattern=MONTH_PATTERN)


class CategoryPredictionItem(BaseModel):
    kategori: str
    actual_expense: float
    predicted_expense: float
    share_percent: float


class ClusterAnalysis(BaseModel):
    cluster_id: int
    cluster_label: str
    description: str
    recommendation: str
    weekend_spend_ratio: float
    discretionary_ratio: float
    tx_frequency_per_week: float
    budget_utilization_ratio: float


class MLPredictionResponse(BaseModel):
    periode_bulan: str
    model_mode: str
    algorithm: str = "RandomForestRegressor + KMeans"
    training_samples: int
    ml_confidence: float
    monthly_budget: float
    current_expense: float
    ml_predicted_expense: float
    real_remaining_budget: float
    projected_end_balance: float
    risk_status: Literal["safe", "warning", "overbudget"]
    category_predictions: list[CategoryPredictionItem]
    cluster_analysis: ClusterAnalysis

