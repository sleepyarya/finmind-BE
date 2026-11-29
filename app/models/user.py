from enum import Enum
from sqlalchemy import CheckConstraint, Column, DateTime, Integer, String, func
from sqlalchemy.orm import relationship

from app.database import Base


class UserRole(str, Enum):
    ADMIN = "admin"
    MAHASISWA = "mahasiswa"


class User(Base):
    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint("role IN ('admin', 'mahasiswa')", name="ck_users_role"),
    )

    id = Column(Integer, primary_key=True, index=True)
    nim = Column(String(50), unique=True, nullable=False, index=True)
    password_hash = Column("password", String, nullable=False)
    nama = Column(String(120), nullable=False)
    role = Column(String(20), nullable=False, default=UserRole.MAHASISWA.value)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    transactions = relationship(
        "Transaction", back_populates="user", cascade="all, delete-orphan"
    )
    budgets_predictions = relationship(
        "BudgetPrediction", back_populates="user", cascade="all, delete-orphan"
    )
    categories = relationship(
        "Category", back_populates="user", cascade="all, delete-orphan"
    )

