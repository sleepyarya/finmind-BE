from datetime import date, datetime
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

MONTH_PATTERN = r"^\d{4}-(0[1-9]|1[0-2])$"


def _normalize_category_payload(value: Any) -> dict[str, Any]:
    """Samakan bentuk ``category_predictions`` menjadi objek.

    Kolomnya bertipe ``JSON``, sehingga isinya bergantung pada versi kode yang
    menulisnya. Fungsi ini menerima semua bentuk historis agar satu baris lama
    tidak pernah menggagalkan seluruh respons:

    - ``dict`` — bentuk normal (``_build_category_breakdown``). Dikembalikan apa
      adanya supaya isi JSON tidak diubah.
    - ``list`` — pernah tersimpan sebagai daftar saja. Dibungkus menjadi
      ``{"breakdown": [...]}``; isinya tidak diubah, hanya diberi kunci.
    - ``None``/kosong — objek kosong (``{}``).

    Normalisasi terjadi **saat serialisasi**, bukan di database: data lama
    dibiarkan utuh.
    """
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        return {"breakdown": value} if value else {}
    return {}


class BudgetUpsert(BaseModel):
    periode_bulan: str = Field(..., pattern=MONTH_PATTERN, examples=["2026-11"])
    monthly_budget: float = Field(..., ge=0, description="Batas anggaran bulanan (Rp)")


class BudgetUpdate(BaseModel):
    monthly_budget: float = Field(..., ge=0, description="Batas anggaran bulanan (Rp)")


class BudgetPredictionOut(BaseModel):
    """Hasil prediksi tersimpan, sesuai keluaran FinMind-ML (Random Forest Regressor).

    Skema ini hanya memuat bidang yang benar-benar diterbitkan layanan ML.
    Segmentasi perilaku dan skor keyakinan milik forecaster lama sudah tidak
    menjadi bagian kontrak, sehingga tidak disertakan di sini.
    """

    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    periode_bulan: str
    monthly_budget: float
    current_expense: float
    ml_predicted_expense: float
    #: Proyeksi murni 7 hari; ``None`` bila riwayat < 28 hari.
    projected_7d_expense: float | None = None
    lower_bound: float | None = None
    upper_bound: float | None = None
    tolerance: float | None = None
    #: ``OK`` | ``INSUFFICIENT_HISTORY`` | ``ML_UNAVAILABLE`` | ``ML_DISABLED``.
    model_status: str | None = None
    usage_warning: str | None = None
    as_of_date: date | None = None
    history_days: int | None = None
    #: Jejak audit input: jumlah transaksi yang dikirim & kesesuaian nominalnya.
    transaction_count: int | None = None
    amounts_consistent: bool | None = None
    #: Klasifikasi laju 28 hari beserta aturan dan versi aturannya.
    level: str | None = None
    level_rule: str | None = None
    rules_version: str | None = None
    #: Rincian realisasi per kategori (turunan SQL, bukan keluaran model).
    #:
    #: Bentuknya **objek** ``{month, total_actual, total_projected, breakdown,
    #: by_category}`` — persis seperti yang dihasilkan
    #: ``finance_sync._build_category_breakdown`` dan yang disimpan di kolom
    #: ``category_predictions``. Daftar per kategori ada di dalamnya
    #: (``breakdown``); konsumen yang memetakan baris tabel memakai kunci itu,
    #: bukan objek ini.
    category_predictions: dict[str, Any] = Field(default_factory=dict)
    real_remaining_budget: float
    projected_end_balance: float
    risk_status: Literal["safe", "warning", "overbudget"]
    #: Kesegaran snapshot prediksi: ``never`` | ``fresh`` | ``stale``.
    #: ``stale`` berarti ada perubahan transaksi/anggaran setelah prediksi
    #: dibuat, sehingga ``projected_end_balance`` dan ``predicted_risk_status``
    #: tidak lagi mencerminkan kondisi terbaru. Nilai snapshot sendiri tetap
    #: dikirim apa adanya (tidak dihapus/dinihilkan).
    prediction_state: Literal["never", "fresh", "stale"] = "never"
    #: Basis data saat snapshot prediksi dibuat (anggaran & realisasi).
    prediction_basis_expense: float | None = None
    prediction_basis_budget: float | None = None
    prediction_synced_at: datetime | None = None
    #: Alias eksplisit untuk ``risk_status``: risiko dari **snapshot prediksi**.
    predicted_risk_status: Literal["safe", "warning", "overbudget"] | None = None
    #: Risiko dari realisasi terbaru saja. Tidak tersimpan di baris ini (dihitung
    #: saat baca oleh endpoint yang menyediakannya), sehingga ``None`` bila
    #: tidak tersedia — jangan diasumsikan ``safe``.
    real_risk_status: Literal["safe", "warning", "overbudget"] | None = None
    updated_at: datetime | None = None

    @field_validator("category_predictions", mode="before")
    @classmethod
    def _coerce_category_predictions(cls, value: Any) -> dict[str, Any]:
        """Terima bentuk lama tanpa menggagalkan respons.

        Endpoint ``/api/budgets*`` sempat mengembalikan HTTP 500 karena skema
        menuntut ``list`` sementara kolomnya berisi objek. Validator ini membuat
        kontraknya tahan terhadap semua bentuk yang pernah tersimpan, sehingga
        baris lama tidak dapat lagi menjatuhkan seluruh endpoint.
        """
        return _normalize_category_payload(value)

