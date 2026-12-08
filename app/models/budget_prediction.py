from enum import Enum
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    Date,
    DateTime,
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


class PredictionState(str, Enum):
    """Kesegaran snapshot prediksi relatif terhadap basis datanya.

    - ``NEVER`` — belum pernah ada prediksi valid yang tersimpan.
    - ``FRESH`` — prediksi terakhir dibuat dari basis data yang masih sama.
    - ``STALE`` — ada perubahan basis (transaksi/anggaran) setelah prediksi
      dibuat, sehingga angkanya tidak lagi mencerminkan kondisi terbaru.

    State ini **disimpan**, bukan diturunkan saat baca: perubahan kategori atau
    tanggal transaksi dapat mengubah fitur ML tanpa mengubah total pengeluaran,
    sehingga perbandingan nominal saja tidak cukup untuk menyimpulkan kesegaran.
    """

    NEVER = "never"
    FRESH = "fresh"
    STALE = "stale"


class BudgetPrediction(Base):
    __tablename__ = "budgets_predictions"
    __table_args__ = (
        UniqueConstraint("user_id", "periode_bulan", name="uq_budget_user_month"),
        CheckConstraint(
            "risk_status IN ('safe', 'warning', 'overbudget')",
            name="ck_budgets_risk_status",
        ),
        CheckConstraint(
            "prediction_state IN ('never', 'fresh', 'stale')",
            name="ck_budgets_prediction_state",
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
    #: Proyeksi 7 hari dari FinMind-ML; ``None`` bila riwayat < 28 hari
    #: (``INSUFFICIENT_HISTORY``). ``ml_predicted_expense`` tetap dipakai untuk
    #: estimasi akhir bulan sehingga Dashboard tidak perlu berubah total.
    projected_7d_expense = Column(Numeric(14, 2), nullable=True)
    lower_bound = Column(Numeric(14, 2), nullable=True)
    upper_bound = Column(Numeric(14, 2), nullable=True)
    tolerance = Column(Numeric(14, 2), nullable=True)
    #: ``OK`` atau ``INSUFFICIENT_HISTORY`` dari FinMind-ML.
    model_status = Column(String(30), nullable=True)
    #: Peringatan resmi artefak (``ml_beats_baseline=false``), ditampilkan ke UI.
    usage_warning = Column(String(255), nullable=True)
    #: Tanggal acuan prediksi (``as_of``) dan jumlah hari riwayat yang dikirim.
    as_of_date = Column(Date, nullable=True)
    history_days = Column(Integer, nullable=True)
    #: Jumlah transaksi yang benar-benar dikirim ke FinMind-ML beserta hasil
    #: audit total nominalnya. Disimpan agar proyeksi lama tetap dapat
    #: dipertanggungjawabkan setelah data transaksi berubah.
    transaction_count = Column(Integer, nullable=True)
    amounts_consistent = Column(Boolean, nullable=True)
    #: Konteks klasifikasi: ``level`` (mis. ``SEJALAN_DENGAN_RATA_RATA_28D``)
    #: beserta ``level_rule`` dan ``rules_version`` yang mendasarinya. Label
    #: tanpa aturan tidak dapat dijelaskan ke pengguna, jadi ketiganya disimpan
    #: bersama. Semuanya ``NULL`` pada fallback — di sana tidak ada aturan.
    level = Column(String(60), nullable=True)
    level_rule = Column(String(500), nullable=True)
    rules_version = Column(String(50), nullable=True)
    #: Rincian per kategori hasil realisasi SQL (bukan keluaran per kategori
    #: FinMind-ML, yang hanya memproyeksikan total 7 hari).
    #:
    #: Isinya **objek** ``{month, total_actual, total_projected, breakdown,
    #: by_category}`` dari ``finance_sync._build_category_breakdown``; daftar per
    #: kategori ada di kunci ``breakdown``. Tipe kolomnya ``JSON`` (bukan
    #: ``dict`` wajib) semata-mata agar baris warisan yang tersimpan sebagai
    #: daftar atau ``NULL`` tetap dapat dibaca — bukan karena bentuk normalnya
    #: berupa daftar. ``BudgetPredictionOut`` menormalkannya saat serialisasi.
    category_predictions = Column(JSON, nullable=True, default=dict)
    real_remaining_budget = Column(Numeric(14, 2), nullable=False, default=0)
    projected_end_balance = Column(Numeric(14, 2), nullable=False, default=0)
    #: Risiko berdasarkan **snapshot prediksi** (``projected_end_balance`` /
    #: ``ml_predicted_expense``). Namanya dipertahankan demi kompatibilitas;
    #: arti eksplisitnya diekspos sebagai ``predicted_risk_status`` di API.
    #: Nilainya bisa berasal dari prediksi yang sudah STALE — klien wajib
    #: memeriksa ``prediction_state`` sebelum memperlakukannya sebagai terbaru.
    risk_status = Column(String(20), nullable=False, default=RiskStatus.SAFE.value)
    #: Kesegaran snapshot prediksi. Lihat :class:`PredictionState`.
    prediction_state = Column(
        String(10),
        nullable=False,
        default=PredictionState.NEVER.value,
        server_default=PredictionState.NEVER.value,
    )
    #: Basis data saat prediksi terakhir berhasil disimpan. Disimpan agar selisih
    #: terhadap kondisi sekarang dapat diaudit, bukan hanya disimpulkan dari flag.
    prediction_basis_expense = Column(Numeric(14, 2), nullable=True)
    prediction_basis_budget = Column(Numeric(14, 2), nullable=True)
    #: Waktu prediksi berhasil dipersistensi. Berbeda dari ``updated_at`` yang
    #: ikut berubah pada setiap penulisan realisasi (tanpa prediksi baru).
    prediction_synced_at = Column(DateTime(timezone=True), nullable=True)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    user = relationship("User", back_populates="budgets_predictions")

