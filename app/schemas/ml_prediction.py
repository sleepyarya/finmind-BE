from typing import Literal, Optional
from pydantic import BaseModel, Field

MONTH_PATTERN = r"^\d{4}-(0[1-9]|1[0-2])$"


class MLPredictRequest(BaseModel):
    target_month: Optional[str] = Field(default=None, pattern=MONTH_PATTERN)


class CategoryPredictionItem(BaseModel):
    """Rincian per kategori dari realisasi SQL.

    ``predicted_expense`` adalah **estimasi turunan** (realisasi dikali laju
    menuju akhir bulan), bukan keluaran model per kategori, karena FinMind-ML
    hanya memproyeksikan total 7 hari.
    """

    kategori: str
    actual_expense: float
    predicted_expense: float
    share_percent: float


class MLPredictionResponse(BaseModel):
    """Respons prediksi untuk klien API.

    Skema ini hanya memuat bidang yang benar-benar dihasilkan FinMind-ML
    (Random Forest Regressor). Segmentasi perilaku (K-Means) dan skor keyakinan
    milik forecaster lama sudah dihapus: keduanya tidak pernah diterbitkan oleh
    model saat ini, sehingga menyertakannya berarti mengarang angka.

    ``algorithm`` diambil dari ``model.name`` pada respons FinMind-ML, bukan
    ditulis tetap di sini. Nilai bawaan hanya dipakai bila respons tidak
    menyertakan nama model (mis. fallback ``ML_UNAVAILABLE``).
    """

    periode_bulan: str
    model_mode: str
    algorithm: str = ""
    training_samples: int

    monthly_budget: float
    current_expense: float
    #: Estimasi akhir bulan (proyeksi 7 hari diskalakan ke sisa hari).
    ml_predicted_expense: float
    #: Proyeksi murni 7 hari dari model; ``None`` bila riwayat < 28 hari.
    projected_7d_expense: Optional[float] = None
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None
    tolerance: Optional[float] = None
    recent_weekly_pace: Optional[float] = None
    deviation_pct: Optional[float] = None
    level: Optional[str] = None
    #: Aturan klasifikasi ``level`` dari blok ``rules`` FinMind-ML. ``level``
    #: tanpa konteks ini tidak dapat dipertanggungjawabkan ke pengguna.
    level_rule: Optional[str] = None
    #: Panjang jendela pembanding laju (28 hari) dari blok ``rules``.
    recent_window_days: Optional[int] = None
    #: Versi aturan rekomendasi yang berlaku saat angka ini dihasilkan.
    rules_version: Optional[str] = None

    real_remaining_budget: float
    projected_end_balance: float
    risk_status: Literal["safe", "warning", "overbudget"]
    #: Kesegaran snapshot prediksi tepat setelah respons ini dibuat.
    #: ``stale`` berarti angka di atas berasal dari snapshot lama: transaksi atau
    #: anggaran berubah setelah prediksi disimpan.
    prediction_state: Literal["never", "fresh", "stale"] = "never"
    prediction_basis_expense: Optional[float] = None
    prediction_basis_budget: Optional[float] = None
    prediction_synced_at: Optional[str] = None
    #: Alias eksplisit untuk ``risk_status``: risiko dari **snapshot prediksi**.
    predicted_risk_status: Literal["safe", "warning", "overbudget"] | None = None
    #: Risiko dari realisasi terbaru saja, tanpa estimasi ML.
    real_risk_status: Literal["safe", "warning", "overbudget"] | None = None

    #: ``OK`` | ``INSUFFICIENT_HISTORY`` | ``ML_UNAVAILABLE`` | ``ML_DISABLED``
    #: | ``ML_INVALID_INPUT``.
    model_status: str
    #: Peringatan resmi artefak (``ml_beats_baseline=false``). Wajib ditampilkan.
    usage_warning: Optional[str] = None
    as_of_date: Optional[str] = None
    history_days: int = 0
    #: Jumlah transaksi yang benar-benar dikirim ke FinMind-ML.
    transaction_count: int = 0
    #: ``False`` bila total nominal kiriman tidak sama dengan total di database.
    amounts_consistent: bool = True

    #: Rincian per kategori turunan SQL. Boleh kosong: FinMind-ML tidak
    #: menerbitkan proyeksi per kategori, jadi ini pelengkap, bukan keluaran inti.
    category_predictions: list[CategoryPredictionItem] = Field(default_factory=list)



