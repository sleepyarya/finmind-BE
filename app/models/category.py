from sqlalchemy import CheckConstraint, Column, DateTime, ForeignKey, Integer, String, func
from sqlalchemy.orm import relationship

from app.database import Base


class Category(Base):
    __tablename__ = "categories"
    __table_args__ = (
        CheckConstraint(
            "jenis IN ('pemasukan', 'pengeluaran')", name="ck_categories_jenis"
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    nama = Column(String(100), nullable=False)
    jenis = Column(String(20), nullable=False, index=True)
    ikon = Column(String(30), nullable=False, default="tag")
    warna = Column(String(20), nullable=False, default="#10b981")
    user_id = Column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    user = relationship("User", back_populates="categories")
    transactions = relationship("Transaction", back_populates="category")

