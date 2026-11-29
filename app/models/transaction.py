from enum import Enum
from sqlalchemy import (
    CheckConstraint,
    Column,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    Numeric,
    String,
    func,
)
from sqlalchemy.orm import relationship

from app.database import Base


class TransactionType(str, Enum):
    PEMASUKAN = "pemasukan"
    PENGELUARAN = "pengeluaran"


class Transaction(Base):
    __tablename__ = "transactions"
    __table_args__ = (
        CheckConstraint(
            "jenis IN ('pemasukan', 'pengeluaran')", name="ck_transactions_jenis"
        ),
        CheckConstraint("nominal > 0", name="ck_transactions_nominal_positive"),
    )

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    category_id = Column(
        Integer, ForeignKey("categories.id", ondelete="SET NULL"), nullable=True
    )
    kategori = Column(String(100), nullable=False, index=True)
    nominal = Column(Numeric(14, 2), nullable=False)
    tanggal = Column(Date, nullable=False, index=True)
    jenis = Column(String(20), nullable=False, index=True)
    catatan = Column(String(255), nullable=True, default="")
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    user = relationship("User", back_populates="transactions")
    category = relationship("Category", back_populates="transactions")

