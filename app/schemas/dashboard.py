from typing import Literal
from pydantic import BaseModel, Field

from app.schemas.ml_prediction import CategoryPredictionItem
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
    projected_7d_expense: float | None = None
    prediction_horizon_days: int = 7
    prediction_as_of: str | None = None
    projected_end_balance: float
    actual_utilization_pct: float
    projected_utilization_pct: float
    risk_status: Literal["safe", "warning", "overbudget"]
    #: Kesegaran snapshot prediksi: ``never`` | ``fresh`` | ``stale``.
    #: Klien **wajib** memeriksa ini sebelum memperlakukan ``projected_end_balance``
    #: atau ``predicted_risk_status`` sebagai hasil terbaru.
    prediction_state: Literal["never", "fresh", "stale"] = "never"
    #: Basis data saat snapshot prediksi dibuat (untuk audit selisih).
    prediction_basis_expense: float | None = None
    prediction_basis_budget: float | None = None
    prediction_synced_at: str | None = None
    #: Alias eksplisit untuk ``risk_status``: risiko dari **snapshot prediksi**.
    predicted_risk_status: Literal["safe", "warning", "overbudget"] | None = None
    #: Risiko dari **realisasi terbaru** saja, tanpa estimasi ML. Tidak pernah
    #: basi karena dihitung saat baca.
    real_risk_status: Literal["safe", "warning", "overbudget"] | None = None
    ml_mode: str
    #: Status artefak ML: ``OK`` atau kondisi kegagalan yang harus ditampilkan.
    model_status: str = "OK"
    usage_warning: str | None = None
    history_days: int = 0
    #: Proyeksi 7 hari beserta rentangnya. ``lower_bound``/``upper_bound``
    #: ``None`` berarti artefak tidak menerbitkan interval, sehingga UI wajib
    #: menandainya alih-alih menampilkan titik estimasi sebagai angka pasti.
    projected_7d_expense: float | None = None
    lower_bound: float | None = None
    upper_bound: float | None = None
    tolerance: float | None = None
    #: Jumlah transaksi yang dikirim ke FinMind-ML dan hasil audit nominalnya.
    transaction_count: int = 0
    amounts_consistent: bool = True
    #: Klasifikasi laju 28 hari dari FinMind-ML beserta aturan yang mendasarinya.
    prediction_level: str | None = None
    level_rule: str | None = None
    category_breakdown: list[CategoryPredictionItem]
    daily_trend: list[DailyTrendPoint]
    recent_transactions: list[TransactionOut]


class StudentRiskRow(BaseModel):
    user_id: int
    #: Email login pemilik baris. Ditampilkan di tabel monitoring admin karena
    #: inilah identitas yang dipakai pengguna untuk masuk.
    email: str
    #: NIM akademik; ``None`` untuk akun tanpa NIM (mis. admin).
    nim: str | None = None
    nama: str
    monthly_budget: float
    current_expense: float
    ml_predicted_expense: float
    real_remaining_budget: float
    projected_end_balance: float
    risk_status: Literal["safe", "warning", "overbudget"]
    #: Kesegaran snapshot prediksi baris ini (``never`` | ``fresh`` | ``stale``).
    prediction_state: Literal["never", "fresh", "stale"] = "never"
    prediction_basis_expense: float | None = None
    prediction_basis_budget: float | None = None
    prediction_synced_at: str | None = None
    #: Alias eksplisit ``risk_status`` (risiko snapshot prediksi).
    predicted_risk_status: Literal["safe", "warning", "overbudget"] | None = None
    #: Risiko dari realisasi terbaru saja; tidak pernah basi.
    real_risk_status: Literal["safe", "warning", "overbudget"] | None = None


class AdminDashboardSummaryResponse(BaseModel):
    target_month: str
    total_users: int
    total_mahasiswa: int
    total_admin: int
    total_transactions_month: int
    total_volume_month: float
    #: Agregat bulan berjalan untuk KPI admin. ``total_budget_month`` hanya
    #: menjumlahkan baris yang benar-benar punya anggaran, sedangkan
    #: ``total_expense_month`` adalah realisasi aktual seluruh mahasiswa (termasuk
    #: yang belum punya anggaran) sehingga keduanya tidak saling menutupi.
    total_budget_month: float = 0.0
    total_expense_month: float = 0.0
    #: ``total_budget_month - total_expense_month``; negatif berarti bersama-sama
    #: sudah melampaui anggaran.
    total_real_remaining_month: float = 0.0
    #: Distribusi risiko **aktual** mahasiswa (dari realisasi terbaru).
    #: Kunci: ``safe`` | ``warning`` | ``overbudget`` | ``unrated``.
    #:
    #: ``unrated`` berarti risikonya **tidak dapat dihitung** — saat ini karena
    #: tidak ada anggaran bulanan sebagai pembanding. Bucket ini sengaja tidak
    #: digabung ke ``safe``: "belum dinilai" bukan "dinilai aman".
    #:
    #: Estimasi ML **tidak** ikut menentukan bucket di sini. Risiko prediksi
    #: tersedia terpisah lewat ``prediction_state_counts`` dan
    #: ``StudentRiskRow.predicted_risk_status``.
    risk_counts: dict[str, int]
    #: Distribusi kesegaran snapshot prediksi: ``never`` | ``fresh`` | ``stale``.
    #: Jumlahnya selalu sama dengan ``total_mahasiswa``.
    prediction_state_counts: dict[str, int] = Field(default_factory=dict)
    student_monitor: list[StudentRiskRow]

