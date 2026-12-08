"""Sinkronisasi realisasi transaksi dengan proyeksi FinMind-ML.

Modul ini adalah satu-satunya tempat Backend berbicara dengan layanan ML.
Alur kerjanya:

1. Realisasi bulan berjalan dihitung **dengan SQL** (bukan dari objek forecast),
   karena FinMind-ML memproyeksikan 7 hari ke depan dan tidak menyediakan angka
   realisasi bulanan.
2. Riwayat pengeluaran 180 hari terakhir dikirim ke ``POST /recommend``.
3. Proyeksi 7 hari diskalakan linier ke akhir bulan sebelum dibandingkan dengan
   anggaran bulanan. Tanpa penskalaan ini, perbandingan 7 hari melawan anggaran
   30 hari akan selalu menghasilkan status ``safe`` yang menyesatkan.
4. Hasilnya disimpan ke ``budgets_predictions`` dan dikembalikan sebagai
   :class:`MLForecastView` untuk kebutuhan tampilan.
"""

import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Optional

from fastapi import HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session, joinedload

from app.config import settings
from app.models.budget_prediction import BudgetPrediction, PredictionState, RiskStatus
from app.models.transaction import Transaction, TransactionType
from app.models.user import User
from app.services import ml_client
from app.services.ml_adapter import (
    MLAdapterError,
    build_ml_payload,
    history_window_start,
)
from app.services.ml_client import (
    METHOD_ML,
    MLServiceTimeout,
    MLServiceUnavailable,
    MLUnexpectedResponse,
    MLValidationError,
)
from app.utils.month import parse_month_bounds

logger = logging.getLogger("finmind.finance_sync")

MONTH_REGEX = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")

#: Label untuk kolom ``budgets_predictions.model_status``.
MODEL_STATUS_OK = "OK"
MODEL_STATUS_INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"
MODEL_STATUS_UNAVAILABLE = "ML_UNAVAILABLE"
MODEL_STATUS_DISABLED = "ML_DISABLED"
MODEL_STATUS_INVALID_INPUT = "ML_INVALID_INPUT"

#: Pengeluaran tidak pernah negatif.
MIN_EXPENSE = 0.0


class _SystemDateFallback:
    """Penanda eksplisit bahwa tanggal sistem **terpaksa** dipakai.

    Sengaja bukan fungsi biasa: seluruh modul ini diuji dengan mengganti
    ``finance_sync.date`` menjadi kelas tiruan (lihat
    ``tests/test_finance_sync_ml.py``), dan pemakaian ``date.today()`` di sini
    akan membuat hasil bergantung pada jam mesin.

    Objek ini hanya dievaluasi ketika FinMind-ML mengirim angka proyeksi
    **tanpa** ``as_of`` — kondisi kontrak yang tidak lengkap. Dengan begitu
    tanggal sistem tidak pernah ikut terpakai secara diam-diam pada snapshot
    historis.
    """

    def today(self) -> date:
        return date.today()


#: Sentinel sekali pakai untuk fallback di atas. Dibuat satu kali agar mudah
#: dicari dan diganti bila kelak kontrak ML berubah.
_SYSTEM_DATE_SENTINEL = _SystemDateFallback()


def get_default_month() -> str:
    """Return current year-month formatted as YYYY-MM."""
    return date.today().strftime("%Y-%m")


def validate_target_month(target_month: Optional[str]) -> str:
    """Validate YYYY-MM format or default to current month."""
    if not target_month:
        return get_default_month()
    cleaned = target_month.strip()
    if not MONTH_REGEX.match(cleaned):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Format target_month harus YYYY-MM (contoh: 2026-11).",
        )
    return cleaned


def compute_risk_status(
    monthly_budget: float,
    current_expense: float,
    ml_predicted_expense: float,
    projected_expense: Optional[float] = None,
) -> str:
    """
    Determine financial risk status from amounts that share the same basis.

    Args:
        monthly_budget: Budget for the whole month (Rupiah).
        current_expense: Realisasi for the whole month (Rupiah).
        ml_predicted_expense: Month-end estimate (Rupiah). Kept for backward
            compatibility; used only when ``projected_expense`` is ``None``.
        projected_expense: Explicit month-end estimate. Pass it whenever the
            forecast horizon is shorter than a month, so a 7-day projection is
            never compared to a 30-day budget.

    Returns:
        ``safe`` | ``warning`` | ``overbudget``.
    """
    projected = (
        round(float(projected_expense), 2)
        if projected_expense is not None
        else round(float(ml_predicted_expense), 2)
    )

    if monthly_budget <= 0:
        if current_expense > 0:
            return RiskStatus.WARNING.value
        return RiskStatus.SAFE.value

    if current_expense > monthly_budget or projected > monthly_budget:
        return RiskStatus.OVERBUDGET.value

    if current_expense >= 0.80 * monthly_budget or projected >= 0.80 * monthly_budget:
        return RiskStatus.WARNING.value

    return RiskStatus.SAFE.value


def compute_real_risk_status(monthly_budget: float, current_expense: float) -> str:
    """Risiko berdasarkan **realisasi terbaru saja**, tanpa estimasi ML.

    Memakai rumus dan ambang yang sama dengan :func:`compute_risk_status` — tidak
    ada aturan risiko baru di sini. Bedanya hanya pada basis: estimasi akhir bulan
    dilewatkan sama dengan realisasi, sehingga komponen "proyeksi" tidak dapat
    mendorong status.

    Dipakai agar status risiko tetap bermakna ketika snapshot prediksi ``STALE``
    atau ``NEVER``. Selalu dihitung saat baca (tidak disimpan), jadi tidak mungkin
    ikut menjadi basi.
    """
    realised = round(float(current_expense or 0), 2)
    return compute_risk_status(
        monthly_budget=float(monthly_budget or 0),
        current_expense=realised,
        ml_predicted_expense=realised,
        projected_expense=realised,
    )


#: Jumlah hari horizon proyeksi FinMind-ML (``preprocessing.HORIZON_DAYS = 7``).
#: Proyeksi ``predicted_total_expense_7d`` selalu mencakup ``as_of + 1`` sampai
#: ``as_of + 7``.
ML_HORIZON_DAYS = 7


def project_month_end_expense(
    current_expense: float,
    projected_7d_expense: Optional[float],
    as_of: Optional[date],
    last_day_of_month: date,
) -> float:
    """Rentang proyeksi 7 hari ke estimasi akhir bulan.

    ``akhir_bulan = realisasi + laju_harian * sisa_hari``

    **Makna ``as_of`` (dikonfirmasi dari sumber FinMind-ML):** ``as_of`` adalah
    *tanggal acuan prediksi* — hari observasi terakhir yang dipakai model —
    **bukan** tanggal target dan bukan "hari ini". Bukti dari
    ``findmind-ml/src/finmind_ml/preprocessing.py``:

    - ``build_inference_features`` menyaring ``history["date"] <= as_of_date``,
      jadi ``as_of`` adalah hari terakhir yang datanya sudah diketahui;
    - ``window_start = as_of + 1`` dan ``window_end = as_of + HORIZON_DAYS``,
      jadi ketujuh hari proyeksi dimulai **sehari setelah** ``as_of``;
    - bila ``as_of`` tidak dikirim, ML memakai ``history["date"].max()``.

    Karena ``projected_7d_expense`` mencakup ``as_of + 1 .. as_of + 7``,
    sisa hari yang belum tercakup proyeksi adalah ``last_day - as_of - 7``,
    dan total hari yang dicakup model adalah 7. Dengan begitu estimasi akhir
    bulan **tidak pernah** menghitung hari yang sudah ada di dalam proyeksi
    dua kali, dan bulan yang sudah tutup bernilai tepat sama dengan realisasi.

    Bila ``as_of`` sudah melewati akhir bulan, hasilnya sama dengan realisasi.
    Bila proyeksi tidak tersedia (``INSUFFICIENT_HISTORY``), realisasi dipakai
    apa adanya supaya status tidak pernah lebih optimistis dari kenyataan.
    """
    actual = round(max(MIN_EXPENSE, float(current_expense or 0)), 2)

    if projected_7d_expense is None or as_of is None:
        return actual

    # ``as_of`` adalah hari terakhir yang tercakup realisasi, sehingga hari yang
    # masih harus diestimasi adalah setelah ``as_of`` — dan 7 hari pertama sudah
    # diwakili proyeksi itu sendiri.
    remaining_days = (last_day_of_month - as_of).days
    if remaining_days <= 0:
        return actual

    daily_pace = max(0.0, float(projected_7d_expense)) / ML_HORIZON_DAYS
    uncovered_days = max(0, remaining_days - ML_HORIZON_DAYS)
    return round(actual + daily_pace * uncovered_days, 2)


def resolve_effective_income(
    raw_income: float, monthly_budget: float
) -> tuple[float, str]:
    """
    Resolve primary fund source for a month:
    use actual income transactions if > 0, otherwise fall back to monthly_budget.
    """
    if raw_income > 0:
        return round(float(raw_income), 2), "transaksi"
    if monthly_budget > 0:
        return round(float(monthly_budget), 2), "anggaran"
    return 0.0, "kosong"


@dataclass
class MLForecastView:
    """Kondisi hasil integrasi ML untuk ditampilkan di template.

    Menggantikan ``ForecastOutput`` lama. ``available`` membedakan "model punya
    angka" dari "model belum bisa", sehingga template tidak pernah menampilkan
    Rp 0 seolah-olah itu proyeksi asli.
    """

    periode_bulan: str
    available: bool
    model_status: str
    model_name: str = ""
    #: Nama algoritma yang ditampilkan ke UI. Diturunkan dari ``model_name``
    #: (``model.name`` pada respons FinMind-ML) di :func:`sync_budget_and_prediction`,
    #: bukan ditulis tetap, supaya penggantian artefak tidak meninggalkan label
    #: lama di layar. Kosong bila respons tidak menyertakan nama model.
    algorithm: str = ""
    horizon_days: int = 7
    as_of: Optional[date] = None
    predicted_7d_expense: Optional[float] = None
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None
    tolerance: Optional[float] = None
    recent_weekly_pace: Optional[float] = None
    deviation_pct: Optional[float] = None
    level: Optional[str] = None
    #: Konteks klasifikasi dari blok ``rules`` FinMind-ML. Tanpa ini, ``level``
    #: hanyalah label tanpa dasar aturan yang dapat ditunjukkan ke pengguna.
    level_rule: Optional[str] = None
    recent_window_days: Optional[int] = None
    rules_version: Optional[str] = None
    usage_warning: Optional[str] = None
    history_days: int = 0
    transaction_count: int = 0
    amounts_consistent: bool = True
    fallback_categories: tuple[str, ...] = ()
    category_predictions: list[dict[str, Any]] = field(default_factory=list)
    daily_trend: list[dict[str, Any]] = field(default_factory=list)
    category_predictions_map: dict[str, Any] = field(default_factory=dict)
    projected_month_end: float = 0.0
    training_samples: int = 0
    model_mode: str = MODEL_STATUS_DISABLED
    error_message: Optional[str] = None

    @property
    def is_ml_backed(self) -> bool:
        """True bila proyeksi berasal dari FinMind-ML (bukan fallback)."""
        return self.available

    @property
    def notes(self) -> list[str]:
        """Pesan yang wajib terlihat pengguna pada halaman prediksi."""
        messages: list[str] = []

        if self.model_status == MODEL_STATUS_INSUFFICIENT_HISTORY:
            messages.append(
                f"Riwayat {self.history_days} hari belum mencapai minimum 28 hari, "
                "sehingga proyeksi 7 hari belum dapat dibuat."
            )
        elif self.model_status in {
            MODEL_STATUS_UNAVAILABLE,
            MODEL_STATUS_INVALID_INPUT,
        }:
            messages.append(
                self.error_message
                or "Layanan prediksi ML sedang tidak dapat dihubungi."
            )
        elif self.model_status == MODEL_STATUS_DISABLED:
            messages.append(
                "Integrasi FinMind-ML belum diaktifkan (ML_SERVICE_ENABLED=false)."
            )

        if self.usage_warning:
            messages.append(self.usage_warning)
        if not self.amounts_consistent:
            messages.append(
                "Total nominal yang dikirim tidak sama dengan total di database; "
                "proyeksi berpotensi under-estimate."
            )
        if self.fallback_categories:
            messages.append(
                "Kategori berikut dipetakan ke kategori penampung ML: "
                + ", ".join(self.fallback_categories)
                + "."
            )
        return messages


def _as_float(value: Any) -> float:
    try:
        return round(float(value or 0), 2)
    except (TypeError, ValueError):
        return 0.0


def _fetch_month_expense_totals(
    db: Session, user_id: int, first_day: date, last_day: date
) -> tuple[float, dict[str, float]]:
    """Total realisasi bulan berjalan: keseluruhan dan per kategori.

    Dihitung dengan SQL, **bukan** dari objek forecast, karena FinMind-ML
    memproyeksikan 7 hari ke depan sehingga tidak menyediakan angka realisasi
    bulanan. Tanpa sumber ini ``current_expense`` akan menjadi 0.
    """
    rows = (
        db.query(
            Transaction.kategori,
            func.coalesce(func.sum(Transaction.nominal), 0),
        )
        .filter(
            Transaction.user_id == user_id,
            Transaction.jenis == TransactionType.PENGELUARAN.value,
            Transaction.tanggal >= first_day,
            Transaction.tanggal <= last_day,
        )
        .group_by(Transaction.kategori)
        .all()
    )

    per_category = {
        str(kategori): round(float(total or 0), 2) for kategori, total in rows
    }
    return round(sum(per_category.values()), 2), per_category


def _fetch_prediction_history(
    db: Session, user_id: int, as_of: date
) -> list[Transaction]:
    """Ambil riwayat pengeluaran dalam jendela histori untuk dikirim ke ML."""
    window_start = history_window_start(as_of)
    return (
        db.query(Transaction)
        .options(joinedload(Transaction.user))
        .filter(
            Transaction.user_id == user_id,
            Transaction.jenis == TransactionType.PENGELUARAN.value,
            Transaction.tanggal >= window_start,
            Transaction.tanggal <= as_of,
        )
        .order_by(Transaction.tanggal.asc(), Transaction.id.asc())
        .all()
    )


def _build_category_breakdown(
    expense_per_category: dict[str, float],
    current_expense: float,
    projected_month_end: float,
    month: int,
) -> dict[str, Any]:
    """Susun rincian per kategori dari realisasi SQL.

    FinMind-ML tidak mengirim prediksi per kategori. Yang dapat disajikan
    dengan jujur adalah: realisasi per kategori (dari database) dan estimasi
    akhir bulan yang diperoleh dengan mempertahankan porsi tiap kategori pada
    total realisasi. Nilai ini **estimasi turunan**, bukan keluaran model
    per kategori, dan diberi label demikian di UI.
    """
    total = sum(expense_per_category.values())
    growth = (projected_month_end / total) if total > 0 else 0.0

    breakdown: list[dict[str, Any]] = []
    for kategori, actual in sorted(
        expense_per_category.items(), key=lambda item: item[1], reverse=True
    ):
        share = round((actual / total) * 100.0, 1) if total > 0 else 0.0
        breakdown.append(
            {
                "kategori": kategori,
                "actual_expense": round(actual, 2),
                "predicted_expense": round(actual * growth, 2),
                "share_percent": share,
            }
        )

    return {
        "month": month,
        "total_actual": round(current_expense, 2),
        "total_projected": round(projected_month_end, 2),
        "breakdown": breakdown,
        "by_category": {
            item["kategori"]: item["predicted_expense"] for item in breakdown
        },
    }


def _build_daily_trend(
    per_category_month: dict[str, float],
    days_in_month: int,
    today: date,
    is_current_month: bool,
) -> list[dict[str, Any]]:
    """Bangun deret harian kumulatif sebagai estimasi tampilan.

    Realisasi harian tidak dikirim FinMind-ML, jadi kurva disusun dari
    rata-rata linear: realisasi bulanan disebar merata sampai hari ini.
    """
    actual_total = round(sum(per_category_month.values()), 2)
    elapsed = today.day if is_current_month else days_in_month
    elapsed = max(1, min(elapsed, days_in_month))
    daily_average = actual_total / elapsed if days_in_month else 0.0

    trend: list[dict[str, Any]] = []
    for day in range(1, days_in_month + 1):
        reached = min(day, elapsed)
        cumulative = round(daily_average * reached, 2)
        trend.append(
            {
                "day": day,
                "date": f"{today.year:04d}-{today.month:02d}-{day:02d}",
                "daily_expense": round(daily_average, 2),
                "cumulative_actual": cumulative,
                "cumulative_projected": cumulative,
            }
        )
    return trend


def _resolve_ml_projection(
    db: Session,
    user: User,
    method: str = METHOD_ML,
) -> tuple[
    Optional[ml_client.MLPrediction],
    str,
    Optional[str],
    Any,
    dict[str, Any],
]:
    """Panggil FinMind-ML dan kembalikan (prediksi, status, pesan, audit, rules).

    Kebijakan kegagalan:

    - ``422`` (data tidak sesuai kontrak) **tidak** di-fallback; status menjadi
      ``ML_INVALID_INPUT`` dan pesan ditampilkan agar bug pemetaan terlihat.
    - ``503``/timeout/koneksi putus boleh fallback; status ``ML_UNAVAILABLE``.
    - ``INSUFFICIENT_HISTORY`` bukan galat; proyeksi dibiarkan ``None``.

    Blok ``rules`` diteruskan apa adanya supaya label ``level`` dapat dijelaskan
    (``level_rule``) di UI/API. Blok ini kosong bila respons gagal diterima.
    """
    as_of = date.today()

    if not settings.ML_SERVICE_ENABLED:
        return None, MODEL_STATUS_DISABLED, None, None, {}

    history = _fetch_prediction_history(db, user.id, as_of)
    try:
        bundle = build_ml_payload(user, history, as_of=as_of)
    except MLAdapterError as error:
        logger.warning("Data tidak dapat dikirim ke FinMind-ML: %s", error)
        return None, MODEL_STATUS_INSUFFICIENT_HISTORY, str(error), None, {}

    try:
        response = ml_client.recommend(
            student=bundle.student,
            transactions=bundle.transactions,
            as_of=bundle.as_of,
            method=method,
        )
    except MLValidationError as error:
        logger.error(
            "FinMind-ML menolak data (422). Periksa pemetaan kategori: %s", error
        )
        return None, MODEL_STATUS_INVALID_INPUT, str(error), bundle.audit, {}
    except (MLServiceUnavailable, MLServiceTimeout) as error:
        logger.warning("FinMind-ML tidak tersedia, memakai fallback: %s", error)
        return None, MODEL_STATUS_UNAVAILABLE, str(error), bundle.audit, {}
    except MLUnexpectedResponse as error:
        logger.error("Respons FinMind-ML tidak dikenali: %s", error)
        return None, MODEL_STATUS_UNAVAILABLE, str(error), bundle.audit, {}

    rules = dict(response.rules or {})
    prediction = response.prediction
    if not prediction.has_prediction:
        return (
            prediction,
            MODEL_STATUS_INSUFFICIENT_HISTORY,
            None,
            bundle.audit,
            rules,
        )
    return prediction, MODEL_STATUS_OK, None, bundle.audit, rules


def _realisation_values(
    monthly_budget: float,
    current_expense: float,
    real_remaining_budget: float,
    category_payload: dict[str, Any],
) -> dict[str, Any]:
    """Kolom yang **selalu** ditulis, baik prediksi dipanggil maupun tidak.

    Semuanya berasal dari realisasi SQL dan anggaran, **tanpa** menyentuh
    FinMind-ML sama sekali:

    - ``monthly_budget`` / ``current_expense`` — masukan mentah.
    - ``real_remaining_budget = monthly_budget - current_expense`` — satu-satunya
      saldo yang tidak pernah basi, karena tidak bergantung pada prediksi.
    - ``category_predictions`` — rincian realisasi per kategori dari SQL.

    ``ml_predicted_expense`` **tidak** ada di sini (lihat
    :func:`_prediction_values`), dan ``projected_end_balance`` /
    ``risk_status`` juga tidak: keduanya diturunkan dari estimasi akhir bulan,
    sehingga termasuk :func:`_derived_prediction_values`.

    Sebelumnya ``projected_end_balance`` dan ``risk_status`` ikut di sini dan
    dihitung ulang setiap jalur tulis dari **anggaran sekarang** dengan
    **estimasi tersimpan yang mungkin basi**. Akibatnya
    ``projected_end_balance`` berhenti sama dengan
    ``anggaran - ml_predicted_expense`` dan ``risk_status`` mengklaim risiko
    prediksi terbaru padahal prediksinya sudah tidak sinkron.
    """
    return {
        "monthly_budget": monthly_budget,
        "current_expense": current_expense,
        "real_remaining_budget": real_remaining_budget,
        "category_predictions": category_payload,
    }


def _prediction_values(
    view: MLForecastView,
    predicted_7d: Optional[float],
    projected_month_end: float,
    as_of: Optional[date],
) -> dict[str, Any]:
    """Kolom hasil FinMind-ML beserta seluruh metadata prediksinya.

    Dipisahkan dari :func:`_realisation_values` supaya pemanggil dapat memilih
    untuk **tidak menyentuhnya sama sekali** ketika ML sengaja tidak dipanggil
    (``include_prediction=False``). Menulis ``None`` ke kolom-kolom ini akan
    menghapus proyeksi terakhir yang masih sah.
    """
    return {
        # ``ml_predicted_expense`` tetap berarti "estimasi akhir bulan" supaya
        # Dashboard dan laporan lama tidak berubah arti.
        "ml_predicted_expense": projected_month_end,
        "projected_7d_expense": predicted_7d,
        "lower_bound": view.lower_bound,
        "upper_bound": view.upper_bound,
        "tolerance": view.tolerance,
        "model_status": view.model_status,
        "usage_warning": view.usage_warning,
        "as_of_date": as_of,
        "history_days": view.history_days,
        "transaction_count": view.transaction_count,
        "amounts_consistent": view.amounts_consistent,
        "level": view.level,
        "level_rule": view.level_rule,
        "rules_version": view.rules_version,
    }


def _derived_prediction_values(
    monthly_budget: float,
    projected_month_end: float,
    current_expense: float,
) -> dict[str, Any]:
    """Kolom yang **diturunkan dari prediksi**, bukan dari realisasi murni.

    Keduanya hanya bermakna bersama ``ml_predicted_expense``; karenanya harus
    ditulis dan dibekukan bersama-sama, tidak pernah dihitung ulang sendiri.

    Definisi (dijaga invariannya):

    - ``projected_end_balance = monthly_budget - projected_month_end``
    - ``risk_status = compute_risk_status(budget, realisasi, projected)``

    ``monthly_budget`` di sini adalah **anggaran pada saat prediksi ditulis**,
    bukan anggaran yang kebetulan sedang diminta pemanggil. Inilah yang membuat
    ``projected_end_balance == monthly_budget - ml_predicted_expense`` selalu
    berlaku untuk pasangan (anggaran, estimasi) yang tersimpan bersamaan.

    Pemanggil **wajib** meneruskan anggaran yang sama dengan yang dipakai saat
    ``ml_predicted_expense`` dihitung. Bila anggaran berubah tanpa pemanggilan
    ML, kedua kolom ini sengaja **tidak** dihitung ulang (lihat
    :func:`_persist_budget_row`): snapshot prediksi lama tetap utuh, dan selisih
    anggaran akan terlihat pada ``real_remaining_budget`` yang selalu segar.
    """
    projected = round(float(projected_month_end or 0), 2)
    budget = round(float(monthly_budget or 0), 2)
    return {
        "projected_end_balance": round(budget - projected, 2),
        "risk_status": compute_risk_status(
            monthly_budget=budget,
            current_expense=current_expense,
            ml_predicted_expense=projected,
            projected_expense=projected,
        ),
    }


def _prediction_basis_values(
    monthly_budget: float,
    current_expense: float,
    synced_at: Optional[datetime] = None,
) -> dict[str, Any]:
    """Jejak basis snapshot prediksi: anggaran & realisasi saat prediksi dibuat.

    Disimpan agar kesegaran dapat **diaudit**, bukan hanya dipercaya dari flag.
    ``prediction_state`` di sini di-set ``FRESH`` karena fungsi ini hanya
    dipanggil ketika snapshot prediksi benar-benar ditulis.
    """
    return {
        "prediction_state": PredictionState.FRESH.value,
        "prediction_basis_expense": round(float(current_expense or 0), 2),
        "prediction_basis_budget": round(float(monthly_budget or 0), 2),
        "prediction_synced_at": synced_at or datetime.now(timezone.utc),
    }


def _stale_marker() -> dict[str, Any]:
    """Tandai snapshot sebagai STALE tanpa menyentuh nilai prediksinya.

    Hanya state yang berubah. ``ml_predicted_expense``, ``projected_7d_expense``,
    ``projected_end_balance``, ``risk_status``, dan basis tersimpan **tidak**
    disentuh: prediksi lama tetap dapat dipertanggungjawabkan, sementara klien
    diberi tahu bahwa angkanya tidak lagi mencerminkan data terbaru.

    ``NEVER`` sengaja tidak diubah menjadi ``STALE``: bila belum pernah ada
    snapshot, tidak ada yang bisa menjadi basi.
    """
    return {"prediction_state": PredictionState.STALE.value}


def _state_values(
    *,
    is_new_row: bool,
    write_prediction: bool,
    prediction_valid: bool,
    previous_state: Optional[str],
    monthly_budget: float,
    current_expense: float,
) -> dict[str, Any]:
    """Tentukan ``prediction_state`` beserta jejak basisnya untuk satu penulisan.

    Seluruh aturan transisi terkumpul di sini supaya tidak ada jalur tulis yang
    diam-diam melewatkannya. ``_persist_budget_row`` adalah satu-satunya tempat
    ``budgets_predictions`` ditulis, dan semua jalur create/update/delete
    transaksi maupun perubahan anggaran melewatinya.

    Aturan (lihat tabel di README §7):

    ==================================== =========================================
    Kejadian                             Hasil
    ==================================== =========================================
    Baris baru tanpa prediksi            ``never`` (tidak ada basis)
    Prediksi berhasil dipersistensi      ``fresh`` + basis + ``synced_at``
    Penulisan realisasi pada baris yang  ``stale`` bila sudah ada snapshot;
    sudah punya snapshot                 ``never`` tetap ``never``
    ==================================== =========================================

    Mengapa ``stale`` dipicu oleh **setiap** penulisan realisasi, bukan hanya
    saat nominal berubah: fitur ML dibangun dari kategori, tanggal, dan jumlah
    transaksi. Mengubah kategori atau tanggal, menambah, atau menghapus transaksi
    dapat menggeser proyeksi meski total pengeluaran tetap sama. Karena itu
    kesegaran tidak boleh disimpulkan dari perbandingan nominal saja — penanda
    harus datang dari jalur tulisnya.

    ``never`` dipertahankan (tidak dinaikkan ke ``stale``) karena belum pernah
    ada snapshot yang bisa menjadi basi; tidak ada nilai lama yang hilang.

    ``write_prediction`` saja **tidak cukup** untuk menyimpulkan ``fresh``:
    baris baru selalu menulis kolom prediksi (agar baris valid), termasuk saat
    ML tidak dipanggil atau gagal. ``prediction_valid`` (``view.available``)
    memastikan angka yang benar-benar tersimpan berasal dari model, bukan
    placeholder. Tanpa pemisahan ini baris baru tanpa ML akan salah ditandai
    ``fresh`` padahal ``ml_predicted_expense`` hanya mengikuti realisasi.
    """
    if write_prediction and prediction_valid:
        # Snapshot prediksi sungguhan ditulis oleh pemanggil. State menjadi
        # ``fresh`` hanya setelah nilai ini tersimpan.
        return _prediction_basis_values(
            monthly_budget=monthly_budget,
            current_expense=current_expense,
        )

    if is_new_row:
        # Baris baru tanpa prediksi valid: belum ada snapshot yang bisa basi.
        # Termasuk saat ML gagal / nonaktif — jangan klaim ``fresh``.
        return {"prediction_state": PredictionState.NEVER.value}

    has_snapshot = (
        previous_state == PredictionState.FRESH.value
        or previous_state == PredictionState.STALE.value
    )
    if has_snapshot:
        return _stale_marker()

    # ``never`` (atau baris lama tanpa state): tetap ``never``.
    return {"prediction_state": PredictionState.NEVER.value}


def _persist_budget_row(
    db: Session,
    budget_row: Optional[BudgetPrediction],
    user_id: int,
    target_month: str,
    monthly_budget: float,
    current_expense: float,
    predicted_7d: Optional[float],
    projected_month_end: float,
    category_payload: dict[str, Any],
    real_remaining_budget: float,
    view: MLForecastView,
    as_of: Optional[date],
    include_prediction: bool = True,
    previous_budget: Optional[float] = None,
) -> BudgetPrediction:
    """Simpan hasil sinkronisasi ke ``budgets_predictions`` (insert/update).

    Kolom dikelompokkan menurut **dependensinya**, bukan menurut kenyamanan
    penulisan:

    - :func:`_realisation_values` — selalu ditulis; murni anggaran + realisasi.
    - :func:`_prediction_values` — hasil FinMind-ML beserta metadatanya.
    - :func:`_derived_prediction_values` — ``projected_end_balance`` dan
      ``risk_status``; **ditulis dan dibekukan bersama kolom prediksi**, karena
      keduanya diturunkan dari estimasi akhir bulan.
    - :func:`_state_values` — ``prediction_state`` + jejak basis. Ditulis pada
      **setiap** pemanggilan (bukan hanya saat prediksi baru) sebab penulisan
      realisasi saja sudah membuat snapshot lama tidak lagi akurat.

    Aturan penulisan:

    - ``include_prediction=True`` — ketiga kelompok ditulis. Snapshot prediksi
      baru terbentuk: estimasi, saldo proyeksi, dan risiko berasal dari
      anggaran & realisasi yang sama pada pemanggilan ini.
    - ``include_prediction=False`` — hanya kelompok realisasi yang ditulis.
      Kolom prediksi **dan turunannya** tidak disentuh, sehingga proyeksi
      terakhir tetap utuh dan ``projected_end_balance`` tetap sama dengan
      ``anggaran_snapshot - ml_predicted_expense``.
    - Baris **baru** tanpa prediksi — kelompok prediksi diisi ``None``/
      ``ML_DISABLED`` (memang belum pernah diminta). Turunannya diturunkan dari
      estimasi 0 agar baris tetap valid: saldo = anggaran penuh, risiko
      dihitung dari realisasi nyata.

    ``previous_budget`` adalah anggaran yang **menyertai** ``ml_predicted_expense``
    yang masih tersimpan. Dipakai agar snapshot yang dipertahankan tetap
    konsisten: bila anggaran berubah tanpa prediksi baru, proyeksi tetap
    dihitung dari anggaran lama — anggaran saat prediksi dibuat, bukan anggaran
    sekarang. Tanpa itu, menaikkan anggaran akan "memperbaiki" saldo proyeksi
    secara diam-diam.

    Kolom warisan forecaster lama (segmentasi K-Means + skor keyakinan) sudah
    di-drop dari model: FinMind-ML tidak pernah menerbitkannya, dan menyimpan
    angka karangan lebih buruk daripada tidak menyimpan apa pun.
    """
    is_new_row = budget_row is None

    values = _realisation_values(
        monthly_budget=monthly_budget,
        current_expense=current_expense,
        real_remaining_budget=real_remaining_budget,
        category_payload=category_payload,
    )

    # Snapshot prediksi ditulis bila diminta, atau bila baris belum punya satu
    # pun (tidak ada nilai lama yang perlu dilindungi).
    write_prediction = include_prediction or is_new_row

    prediction_values = _prediction_values(
        view=view,
        predicted_7d=predicted_7d,
        projected_month_end=projected_month_end,
        as_of=as_of,
    )

    # Anggaran yang mendasari snapshot: anggaran pemanggilan ini bila snapshot
    # baru, atau anggaran yang tersimpan bersama estimasi lama bila snapshot
    # dipertahankan. ``previous_budget`` hanya bermakna untuk baris lama.
    snapshot_budget = (
        monthly_budget
        if (write_prediction or previous_budget is None)
        else previous_budget
    )
    derived_values = _derived_prediction_values(
        monthly_budget=snapshot_budget,
        projected_month_end=projected_month_end,
        current_expense=current_expense,
    )

    if is_new_row:
        # Baris baru: anggaran, realisasi, dan snapshot prediksi ditulis sekaligus.
        budget_row = BudgetPrediction(
            user_id=user_id,
            periode_bulan=target_month,
            **values,
            **prediction_values,
            **derived_values,
            **_state_values(
                is_new_row=True,
                write_prediction=write_prediction,
                prediction_valid=view.available,
                previous_state=None,
                monthly_budget=snapshot_budget,
                current_expense=current_expense,
            ),
        )
        db.add(budget_row)
    else:
        for column, value in values.items():
            setattr(budget_row, column, value)
        if write_prediction:
            for column, value in prediction_values.items():
                setattr(budget_row, column, value)
            for column, value in derived_values.items():
                setattr(budget_row, column, value)
        # State ditulis di luar kedua cabang: penulisan realisasi saja pun harus
        # menandai snapshot sebagai STALE, dan penulisan prediksi harus
        # mengembalikannya ke FRESH.
        for column, value in _state_values(
            is_new_row=False,
            write_prediction=write_prediction,
            prediction_valid=view.available,
            previous_state=budget_row.prediction_state,
            monthly_budget=snapshot_budget,
            current_expense=current_expense,
        ).items():
            setattr(budget_row, column, value)

    db.commit()
    db.refresh(budget_row)
    return budget_row


def sync_budget_and_prediction(
    db: Session,
    user_id: int,
    target_month: str,
    monthly_budget_override: Optional[float] = None,
    include_prediction: bool = True,
) -> tuple[BudgetPrediction, MLForecastView, float]:
    """
    Synchronize actual realisasi, FinMind-ML projection, and budget metrics
    into the budgets_predictions table.

    Args:
        include_prediction: Call FinMind-ML. Pass ``False`` on write paths
            (create/update/delete transaction) so a slow or down ML service
            never blocks a data change; the projection refreshes on the next
            read of the dashboard or predictions page. With ``False``, the
            realisation columns are still recomputed, but the previously
            stored prediction columns are left untouched instead of being
            overwritten with ``NULL``/``ML_DISABLED``.

    Returns:
        ``(budget_row, view, total_income)`` — ``view`` adalah
        :class:`MLForecastView`, bukan lagi ``ForecastOutput``.
    """
    target_month = validate_target_month(target_month)
    first_day, last_day, _ = parse_month_bounds(target_month)
    as_of = date.today()

    budget_row = (
        db.query(BudgetPrediction)
        .filter(
            BudgetPrediction.user_id == user_id,
            BudgetPrediction.periode_bulan == target_month,
        )
        .first()
    )

    #: Snapshot prediksi yang sudah tersimpan tidak boleh ditimpa oleh realisasi.
    #: ``as_of = date.today()`` membuat ``project_month_end_expense``
    #: mengembalikan **realisasi apa adanya** untuk periode yang sudah lewat
    #: (``remaining_days <= 0``), sehingga membuka dashboard bulan lalu akan
    #: menulis realisasi ke ``ml_predicted_expense`` dan menghapus estimasi
    #: model. Karena itu prediksi hanya ditulis ulang bila:
    #:   * pemanggil memang meminta (``include_prediction``), dan
    #:   * baris ini belum punya snapshot, atau bulan target masih berjalan
    #:     (masih ada sisa hari yang bisa diproyeksikan).
    has_snapshot = (
        budget_row is not None
        and budget_row.prediction_state
        in {PredictionState.FRESH.value, PredictionState.STALE.value}
    )
    month_still_open = as_of <= last_day
    write_prediction = include_prediction and (
        not has_snapshot or month_still_open
    )

    if monthly_budget_override is not None:
        monthly_budget = round(float(monthly_budget_override), 2)
    elif budget_row is not None:
        monthly_budget = round(float(budget_row.monthly_budget or 0), 2)
    else:
        monthly_budget = 0.0

    # Anggaran yang menyertai snapshot prediksi yang masih tersimpan. Diambil
    # **sebelum** ``monthly_budget`` dipakai menulis ulang baris, supaya snapshot
    # lama dapat dipertahankan dengan basis anggarannya sendiri (lihat
    # :func:`_derived_prediction_values`).
    previous_budget = (
        round(float(budget_row.monthly_budget or 0), 2)
        if budget_row is not None
        else None
    )

    income_sum = (
        db.query(func.coalesce(func.sum(Transaction.nominal), 0))
        .filter(
            Transaction.user_id == user_id,
            Transaction.jenis == TransactionType.PEMASUKAN.value,
            Transaction.tanggal >= first_day,
            Transaction.tanggal <= last_day,
        )
        .scalar()
    )
    total_income = round(float(income_sum or 0), 2)

    current_expense, expense_per_category = _fetch_month_expense_totals(
        db, user_id, first_day, last_day
    )

    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Pengguna tidak ditemukan."
        )

    if write_prediction:
        prediction, model_status, error_message, audit, rules = _resolve_ml_projection(
            db, user
        )
    else:
        prediction, model_status, error_message, audit, rules = (
            None,
            MODEL_STATUS_DISABLED,
            None,
            None,
            {},
        )

    predicted_7d = (
        _as_float(prediction.predicted_total_expense_7d)
        if prediction is not None and prediction.has_prediction
        else None
    )

    # Basis tanggal untuk menghitung sisa hari proyeksi.
    #
    # ``as_of`` **wajib** berasal dari respons ML karena maknanya adalah tanggal
    # acuan prediksi (hari observasi terakhir), bukan tanggal hari ini. Memakai
    # ``date.today()`` membuat snapshot bulan lampau dihitung seolah-olah
    # diprediksi hari ini — persis kebocoran "tanggal sistem" yang harus
    # dihindari.
    #
    # Fallback eksplisit: hanya bila model benar-benar memberikan angka proyeksi
    # tetapi tidak menyertakan ``as_of`` (kontrak tidak lengkap). Kondisi itu
    # dicatat di log supaya tidak lolos diam-diam. Ketika tidak ada proyeksi,
    # ``as_of`` menjadi ``None`` dan ``project_month_end_expense`` mengembalikan
    # realisasi apa adanya — tidak ada tanggal yang dikarang.
    if predicted_7d is None:
        projection_as_of: Optional[date] = None
    elif prediction is not None and prediction.as_of is not None:
        projection_as_of = prediction.as_of
    else:
        projection_as_of = _SYSTEM_DATE_SENTINEL.today()
        logger.warning(
            "FinMind-ML mengirim proyeksi 7 hari tanpa 'as_of' untuk user_id=%s "
            "periode=%s; sisa hari dihitung dari tanggal sistem (%s). Ini "
            "kondisi kontrak tidak lengkap, bukan perilaku normal.",
            user_id,
            target_month,
            projection_as_of,
        )

    projected_month_end = project_month_end_expense(
        current_expense=current_expense,
        projected_7d_expense=predicted_7d,
        as_of=projection_as_of,
        last_day_of_month=last_day,
    )

    real_remaining_budget = round(monthly_budget - current_expense, 2)

    category_payload = _build_category_breakdown(
        expense_per_category=expense_per_category,
        current_expense=current_expense,
        projected_month_end=projected_month_end,
        month=first_day.month,
    )

    view = MLForecastView(
        periode_bulan=target_month,
        available=predicted_7d is not None,
        model_status=model_status,
        model_name=prediction.model_name if prediction else "",
        # Label algoritma mengikuti artefak yang benar-benar menjawab. Saat
        # fallback tidak ada nama model, jadi dibiarkan kosong daripada
        # menampilkan label yang tidak dapat dibuktikan.
        algorithm=prediction.model_name if prediction else "",
        horizon_days=prediction.horizon_days if prediction else 7,
        as_of=projection_as_of,
        predicted_7d_expense=predicted_7d,
        lower_bound=prediction.lower_bound if prediction else None,
        upper_bound=prediction.upper_bound if prediction else None,
        tolerance=prediction.tolerance if prediction else None,
        recent_weekly_pace=prediction.recent_weekly_pace if prediction else None,
        deviation_pct=prediction.deviation_pct if prediction else None,
        level=prediction.level if prediction else None,
        # ``level`` hanya bermakna bila aturannya ikut disertakan. Blok ``rules``
        # hilang pada fallback, dan itu memang benar: tanpa respons ML tidak ada
        # aturan yang dapat dikutip.
        level_rule=rules.get("level_rule"),
        recent_window_days=(
            rules.get("recent_window_days")
            if rules.get("recent_window_days") is not None
            else (prediction.recent_window_days if prediction else None)
        ),
        rules_version=rules.get("version"),
        usage_warning=prediction.usage_warning if prediction else None,
        history_days=(
            prediction.history_days
            if prediction is not None
            else (audit.history_days_available if audit else 0)
        ),
        transaction_count=audit.transaction_count if audit else 0,
        amounts_consistent=audit.amounts_match if audit else True,
        fallback_categories=audit.fallback_categories if audit else (),
        category_predictions=category_payload["breakdown"],
        category_predictions_map=category_payload["by_category"],
        projected_month_end=projected_month_end,
        daily_trend=_build_daily_trend(
            per_category_month=expense_per_category,
            days_in_month=last_day.day,
            today=as_of,
            is_current_month=(target_month == as_of.strftime("%Y-%m")),
        ),
        training_samples=audit.history_days_available if audit else 0,
        model_mode=model_status,
        error_message=error_message,
    )

    budget_row = _persist_budget_row(
        db=db,
        budget_row=budget_row,
        user_id=user_id,
        target_month=target_month,
        monthly_budget=monthly_budget,
        current_expense=current_expense,
        predicted_7d=predicted_7d,
        projected_month_end=projected_month_end,
        category_payload=category_payload,
        real_remaining_budget=real_remaining_budget,
        view=view,
        as_of=projection_as_of,
        include_prediction=write_prediction,
        previous_budget=previous_budget,
    )

    return budget_row, view, total_income


def project_stored_snapshot(
    ml_predicted_expense: float,
    current_expense: float,
) -> dict[str, float]:
    """Nilai tampilan dari **snapshot prediksi tersimpan** (tanpa menulis apa pun).

    ``build_dashboard_summary`` memanggil ``sync_budget_and_prediction`` yang
    sengaja menandai setiap baris yang sudah punya snapshot sebagai ``STALE``
    (fitur ML bergantung pada kategori/tanggal, bukan hanya total). Akibatnya
    ``ml_predicted_expense`` di baris lama tidak lagi sama dengan angka yang
    diterbitkan model.

    Fungsi ini mengembalikan angka yang **tersimpan** apa adanya, supaya
    dashboard mahasiswa dan dashboard admin menampilkan nilai yang identik:

    - ``ml_predicted_expense`` — estimasi akhir bulan dari model (atau realisasi
      bila belum pernah ada prediksi), tidak pernah ``max(realisasi, prediksi)``.
    - ``projected_end_balance`` — ``predicted - realised``: selisih terhadap
      anggaran yang **sama** dengan saat snapshot dibuat, karena keduanya
      berasal dari baris yang sama. Bukan anggaran terbaru dikurangi prediksi
      lama, yang mencampur dua basis berbeda.

    Sengaja hanya membaca argumen: tidak ada query, tidak ada penulisan, jadi
    aman dipanggil dari jalur render mana pun.
    """
    predicted = round(float(ml_predicted_expense or 0), 2)
    realised = round(float(current_expense or 0), 2)
    return {
        "ml_predicted_expense": predicted,
        "projected_end_balance": round(predicted - realised, 2),
    }


def build_dashboard_summary(
    db: Session,
    user_id: int,
    target_month: str,
) -> dict[str, Any]:
    """Assemble synchronized dashboard summary combining actuals and ML projections."""
    target_month = validate_target_month(target_month)
    first_day, last_day, _ = parse_month_bounds(target_month)

    budget_row, view, total_income = sync_budget_and_prediction(
        db=db,
        user_id=user_id,
        target_month=target_month,
    )

    recent_transactions = (
        db.query(Transaction)
        .filter(
            Transaction.user_id == user_id,
            Transaction.tanggal >= first_day,
            Transaction.tanggal <= last_day,
        )
        .order_by(Transaction.tanggal.desc(), Transaction.id.desc())
        .limit(8)
        .all()
    )

    monthly_budget = round(float(budget_row.monthly_budget or 0), 2)
    current_expense = round(float(budget_row.current_expense or 0), 2)

    # Angka prediksi yang **ditampilkan** harus berasal dari snapshot tersimpan,
    # bukan dari hasil sinkronisasi barusan. ``sync_budget_and_prediction``
    # menulis ulang kolom realisasi setiap dipanggil dan menandai baris yang
    # sudah punya snapshot sebagai STALE; pada jalur itu ``ml_predicted_expense``
    # dapat tertimpa realisasi. Memakai nilai tersimpan membuat dashboard
    # mahasiswa dan admin menampilkan angka yang identik.
    snapshot = project_stored_snapshot(
        ml_predicted_expense=budget_row.ml_predicted_expense,
        current_expense=current_expense,
    )
    ml_predicted = snapshot["ml_predicted_expense"]
    projected_end_balance = snapshot["projected_end_balance"]

    # Fallback: use monthly_budget as primary fund source if no separate income transactions exist
    effective_income, income_source = resolve_effective_income(
        total_income, monthly_budget
    )

    actual_pct = (
        round((current_expense / monthly_budget) * 100.0, 1)
        if monthly_budget > 0
        else 0.0
    )
    projected_pct = (
        round((ml_predicted / monthly_budget) * 100.0, 1)
        if monthly_budget > 0
        else 0.0
    )

    return {
        "target_month": target_month,
        "total_income": effective_income,
        "raw_transaction_income": total_income,
        "income_source": income_source,
        "current_expense": current_expense,
        "net_cashflow": round(effective_income - current_expense, 2),
        "monthly_budget": monthly_budget,
        "real_remaining_budget": round(float(budget_row.real_remaining_budget or 0), 2),
        "ml_predicted_expense": ml_predicted,
        "projected_end_balance": projected_end_balance,
        "actual_utilization_pct": actual_pct,
        "projected_utilization_pct": projected_pct,
        "risk_status": budget_row.risk_status,
        # Kesegaran snapshot prediksi beserta jejak basisnya.
        "prediction_state": budget_row.prediction_state,
        "prediction_basis_expense": (
            round(float(budget_row.prediction_basis_expense), 2)
            if budget_row.prediction_basis_expense is not None
            else None
        ),
        "prediction_basis_budget": (
            round(float(budget_row.prediction_basis_budget), 2)
            if budget_row.prediction_basis_budget is not None
            else None
        ),
        "prediction_synced_at": (
            budget_row.prediction_synced_at.isoformat()
            if budget_row.prediction_synced_at
            else None
        ),
        # ``risk_status`` di atas adalah risiko **snapshot prediksi** sehingga bisa
        # berasal dari angka yang sudah STALE. Nama eksplisitnya dikirim di
        # ``predicted_risk_status``; ``real_risk_status`` selalu dihitung dari
        # realisasi terbaru agar klien punya rujukan yang tidak pernah basi.
        "predicted_risk_status": budget_row.risk_status,
        "real_risk_status": compute_real_risk_status(
            monthly_budget=monthly_budget,
            current_expense=current_expense,
        ),
        "ml_mode": view.model_status,
        "model_status": view.model_status,
        # Nama algoritma dari artefak ML, agar template tidak perlu menulis
        # label sendiri (dan tidak tertinggal saat artefak diganti).
        "model_name": view.model_name,
        "algorithm": view.algorithm,
        "usage_warning": view.usage_warning,
        "projected_7d_expense": view.predicted_7d_expense,
        # Batas bawah/atas dan tolerance ikut dikirim agar Dashboard dapat
        # menampilkan rentang, bukan hanya titik estimasi. ``tolerance`` adalah
        # lebar interval dari artefak model, bukan angka pasti.
        "lower_bound": view.lower_bound,
        "upper_bound": view.upper_bound,
        "tolerance": view.tolerance,
        "transaction_count": view.transaction_count,
        "amounts_consistent": view.amounts_consistent,
        "prediction_horizon_days": view.horizon_days,
        "prediction_as_of": view.as_of.isoformat() if view.as_of else None,
        "history_days": view.history_days,
        "training_samples": view.training_samples,
        "prediction_level": view.level,
        "level_rule": view.level_rule,
        "category_breakdown": view.category_predictions,
        "daily_trend": view.daily_trend,
        # Segmentasi perilaku dan skor keyakinan dari forecaster lama tidak lagi
        # dikirim: FinMind-ML (Random Forest Regressor) tidak menghasilkannya,
        # sehingga menampilkannya hanya akan menyajikan angka kosong sebagai
        # hasil model.
        "recent_transactions": recent_transactions,
    }
