from typing import Literal
from pydantic import BaseModel

from app.schemas.ml_prediction import CategoryPredictionItem, ClusterAnalysis
from app.schemas.transaction import TransactionOut


class DailyTrendPoint(BaseModel):
    day: int
    date: str
    daily_expense: float
    cumulative_actual: float
    cumulative_projected: float


class DashboardSummaryResponse(BaseModel):
    target_month: str
    total_income: float
    raw_transaction_income: float = 0.0
    income_source: Literal["transaksi", "anggaran", "kosong"] = "transaksi"
    current_expense: float
    net_cashflow: float
    monthly_budget: float
    real_remaining_budget: float
    ml_predicted_expense: float
    projected_end_balance: float
    actual_utilization_pct: float
    projected_utilization_pct: float
    risk_status: Literal["safe", "warning", "overbudget"]
    spending_cluster: str
    ml_confidence: float
    ml_mode: str
    category_breakdown: list[CategoryPredictionItem]
    daily_trend: list[DailyTrendPoint]
    cluster_analysis: ClusterAnalysis
    recent_transactions: list[TransactionOut]


class StudentRiskRow(BaseModel):
    user_id: int
    nim: str
    nama: str
    monthly_budget: float
    current_expense: float
    ml_predicted_expense: float
    real_remaining_budget: float
    projected_end_balance: float
    risk_status: Literal["safe", "warning", "overbudget"]
    spending_cluster: str | None = None


class AdminDashboardSummaryResponse(BaseModel):
    target_month: str
    total_users: int
    total_mahasiswa: int
    total_admin: int
    total_transactions_month: int
    total_volume_month: float
    risk_counts: dict[str, int]
    student_monitor: list[StudentRiskRow]

