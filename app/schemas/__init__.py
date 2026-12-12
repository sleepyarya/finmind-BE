from app.schemas.auth import LoginRequest, LoginResponse, UserCreate, UserOut
from app.schemas.budget import BudgetPredictionOut, BudgetUpdate, BudgetUpsert
from app.schemas.category import CategoryCreate, CategoryOut, CategoryUpdate
from app.schemas.dashboard import (
    AdminDashboardSummaryResponse,
    DailyTrendPoint,
    DashboardSummaryResponse,
    StudentRiskRow,
)
from app.schemas.ml_prediction import (
    CategoryPredictionItem,
    MLPredictionResponse,
    MLPredictRequest,
)
from app.schemas.spending_pattern import SpendingPatternResponse
from app.schemas.transaction import (
    TransactionCreate,
    TransactionOut,
    TransactionUpdate,
)

__all__ = [
    "LoginRequest",
    "LoginResponse",
    "UserCreate",
    "UserOut",
    "CategoryCreate",
    "CategoryUpdate",
    "CategoryOut",
    "TransactionCreate",
    "TransactionUpdate",
    "TransactionOut",
    "BudgetUpsert",
    "BudgetUpdate",
    "BudgetPredictionOut",
    "MLPredictRequest",
    "CategoryPredictionItem",
    "MLPredictionResponse",
    "DailyTrendPoint",
    "DashboardSummaryResponse",
    "StudentRiskRow",
    "AdminDashboardSummaryResponse",
    "SpendingPatternResponse",
]

