from enum import Enum
from sqlalchemy import (
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    Numeric,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import relationship

from app.database import Base


class RiskStatus(str, Enum):
    SAFE = "safe"
    WARNING = "warning"
    OVERBUDGET = "overbudget"


class BudgetPrediction(Base):
    __tablename__ = "budgets_predictions"
    __table_args__ = (
        UniqueConstraint("user_id", "periode_bulan", name="uq_budget_user_month"),
        CheckConstraint(
            "risk_status IN ('safe', 'warning', 'overbudget')",
            name="ck_budgets_risk_status",
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    periode_bulan = Column(String(7), nullable=False, index=True)
    monthly_budget = Column(Numeric(14, 2), nullable=False, default=0)
    current_expense = Column(Numeric(14, 2), nullable=False, default=0)
    ml_predicted_expense = Column(Numeric(14, 2), nullable=False, default=0)
    category_predictions = Column(JSON, nullable=False, default=dict)
    real_remaining_budget = Column(Numeric(14, 2), nullable=False, default=0)
    projected_end_balance = Column(Numeric(14, 2), nullable=False, default=0)
    risk_status = Column(String(20), nullable=False, default=RiskStatus.SAFE.value)
    spending_cluster = Column(String(100), nullable=True)
    ml_confidence = Column(Float, nullable=True)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    user = relationship("User", back_populates="budgets_predictions")

