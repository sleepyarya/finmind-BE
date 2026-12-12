"""Klien HTTP untuk FinMind-ML.

Lapisan ini **hanya transport**: membentuk payload, mengirim request, lalu
menerjemahkan status HTTP menjadi hasil atau exception milik Backend. Ia tidak
tahu apa pun tentang ORM, tabel, atau penyimpanan.

Kontrak yang dilayani (dari ``api/main.py`` dan ``api/schemas.py`` FinMind-ML):

``GET /health``
    Kesiapan artefak. **Membalas 503 bila artefak tidak termuat**, jadi
    endpoint ini bukan ping murah.

``POST /predict``
    Proyeksi 7 hari: ``schema_version``, ``model``, ``input``, ``predictions[]``.

``POST /recommend``
    Proyeksi + pembanding laju 28 hari + klasifikasi:
    ``schema_version``, ``model``, ``input``, ``rules``, ``recommendations[]``.

Kode status yang ditangani:

``200`` + ``status: "OK"``
    Berhasil.

``200`` + ``status: "INSUFFICIENT_HISTORY"``
    Keadaan normal, bukan galat: riwayat < 28 hari, ``as_of``/``window_*``
    berupa string kosong dan ``predicted_total_expense_7d`` bernilai ``null``.
    Klien menormalkan string kosong menjadi ``None``.

``422``
    Permintaan tidak memenuhi kontrak, atau transaksi kiriman tidak valid
    (kategori tak dikenal, nominal negatif, field berlebih). Diterjemahkan
    menjadi :class:`MLValidationError` **tanpa** fallback, supaya data yang
    salah tidak ditutupi.

``503``
    Artefak model tidak dapat dibaca. Diterjemahkan menjadi
    :class:`MLServiceUnavailable`.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Iterable, Optional

import httpx

from app.config import settings

logger = logging.getLogger("finmind.ml_client")

#: Endpoint relatif pada FinMind-ML.
HEALTH_PATH = "/health"
PREDICT_PATH = "/predict"
RECOMMEND_PATH = "/recommend"

#: Label status pada kontrak FinMind-ML.
STATUS_OK = "OK"
STATUS_INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"

#: Metode prediksi yang didukung FinMind-ML.
METHOD_ML = "ml"
METHOD_BASELINE = "baseline_global_mean"

#: Kolom yang wajib ada pada satu transaksi kiriman (``extra="forbid"`` di ML).
ML_TRANSACTION_COLUMNS = ("date", "student", "category", "amount")


# =============================================================================
# Exception
# =============================================================================
class MLError(Exception):
    """Induk seluruh kegagalan komunikasi dengan FinMind-ML."""


class MLServiceUnavailable(MLError):
    """Layanan ML tidak dapat diakses atau artefaknya tidak siap (503).

    Pemanggil **boleh** melakukan fallback: kondisinya bukan disebabkan data
    yang salah.
    """


class MLServiceTimeout(MLError):
    """Permintaan melewati batas waktu.

    Pemanggil boleh fallback; angkanya tidak dapat ditunggu lebih lama.
    """


class MLValidationError(MLError):
    """Permintaan ditolak dengan ``422``.

    Ini menandakan data Backend tidak sesuai kontrak (kategori tidak dikenal,
    nominal negatif, atau nama field salah). **Jangan** melakukan fallback:
    fallback akan menyembunyikan bug pemetaan.
    """

    def __init__(self, message: str, detail: Any = None) -> None:
        super().__init__(message)
        self.detail = detail


class MLUnexpectedResponse(MLError):
    """Respons tidak sesuai kontrak (JSON rusak, blok wajib tidak ada, 5xx)."""


# =============================================================================
# Hasil
# =============================================================================
@dataclass(frozen=True)
class MLHealthResult:
    """Ringkasan ``GET /health``.

    ``ready`` bernilai ``False`` bila artefak tidak termuat (ML membalas 503);
    kondisi itu **tidak** dilempar sebagai exception agar pemanggil dapat
    menampilkan status tanpa menangkap galat.
    """

    ready: bool
    status: str
    schema_version: Optional[str] = None
    model_name: Optional[str] = None
    model_status: Optional[str] = None
    tolerance_nominal: Optional[float] = None
    ml_beats_baseline: Optional[bool] = None
    usage_warning: Optional[str] = None
    error: Optional[str] = None


@dataclass(frozen=True)
class MLPrediction:
    """Satu entri ``predictions[]``/``recommendations[]`` yang sudah dinormalkan.

    ``as_of``/``window_start``/``window_end`` bertipe ``date``/``None`` — string
    kosong dari respons ``INSUFFICIENT_HISTORY`` sudah diubah menjadi ``None``
    agar pemanggil tidak memanggil ``date.fromisoformat("")``.
    """

    student: str
    status: str
    as_of: Optional[date]
    window_start: Optional[date]
    window_end: Optional[date]
    horizon_days: int
    method: str
    model_name: str
    predicted_total_expense_7d: Optional[float]
    lower_bound: Optional[float]
    upper_bound: Optional[float]
    tolerance: Optional[float]
    model_status: Optional[str]
    usage_warning: Optional[str]
    clipped: bool
    history_days: int
    target_column: Optional[str] = None
    recent_window_days: Optional[int] = None
    recent_weekly_pace: Optional[float] = None
    deviation_nominal: Optional[float] = None
    deviation_pct: Optional[float] = None
    level: Optional[str] = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def has_prediction(self) -> bool:
        """True bila angka proyeksi tersedia (riwayat mencukupi)."""
        return self.status == STATUS_OK and self.predicted_total_expense_7d is not None


@dataclass(frozen=True)
class MLResponse:
    """Dokumen respons ML yang sudah diringkas untuk kebutuhan Backend."""

    schema_version: str
    predictions: tuple[MLPrediction, ...]
    model_info: dict[str, Any]
    input_info: dict[str, Any] = field(default_factory=dict)
    rules: dict[str, Any] = field(default_factory=dict)

    @property
    def prediction(self) -> MLPrediction:
        """Entri tunggal; ML selalu mengembalikan tepat satu mahasiswa."""
        if not self.predictions:
            raise MLUnexpectedResponse(
                "Respons ML tidak memuat entri prediksi/rekomendasi."
            )
        return self.predictions[0]


# =============================================================================
# Pembentukan payload
# =============================================================================
def build_payload(
    student: str,
    transactions: Iterable[dict[str, Any]],
    as_of: Optional[date] = None,
    method: str = METHOD_ML,
) -> dict[str, Any]:
    """Menyusun body permintaan sesuai ``api/schemas.ForecastRequest``.

    ``transactions`` **wajib** diisi: bila ``None``/kosong dikirim, FinMind-ML
    akan membaca ``data/raw/expenses.csv`` miliknya sendiri dan membalas ``200``
    dengan angka milik mahasiswa lain. Karena itu kasus ini ditolak di sini.

    Raises:
        MLValidationError: ``student`` kosong atau ``transactions`` kosong.
    """
    student_id = str(student or "").strip()
    if not student_id:
        raise MLValidationError("Identitas mahasiswa (NIM) kosong.")

    rows = list(transactions)
    if not rows:
        raise MLValidationError(
            "Riwayat transaksi kosong; permintaan tidak dikirim agar ML tidak "
            "memakai berkas data bawaan miliknya."
        )

    payload: dict[str, Any] = {
        "student": student_id,
        "transactions": rows,
    }
    if as_of is not None:
        payload["as_of"] = as_of.isoformat()
    if method:
        payload["method"] = method
    return payload


# =============================================================================
# Normalisasi respons
# =============================================================================
def _as_date(value: Any) -> Optional[date]:
    """Ubah ``"YYYY-MM-DD"`` menjadi ``date``; string kosong menjadi ``None``."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _as_float(value: Any) -> Optional[float]:
    """Ubah angka menjadi ``float`` dua desimal; ``None``/kosong tetap ``None``."""
    if value is None or value == "":
        return None
    try:
        result = round(float(value), 2)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _as_int(value: Any, default: int = 0) -> Optional[int]:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _to_prediction(entry: dict[str, Any]) -> MLPrediction:
    """Petakan satu entri JSON ML menjadi :class:`MLPrediction`."""
    raw_notes = entry.get("notes") or ()
    if not isinstance(raw_notes, (list, tuple)):
        raw_notes = ()

    return MLPrediction(
        student=str(entry.get("student") or ""),
        status=str(entry.get("status") or STATUS_INSUFFICIENT_HISTORY),
        as_of=_as_date(entry.get("as_of")),
        window_start=_as_date(entry.get("window_start")),
        window_end=_as_date(entry.get("window_end")),
        horizon_days=_as_int(entry.get("horizon_days")) or 0,
        method=str(entry.get("method") or METHOD_ML),
        model_name=str(entry.get("model_name") or ""),
        target_column=entry.get("target_column"),
        predicted_total_expense_7d=_as_float(entry.get("predicted_total_expense_7d")),
        lower_bound=_as_float(entry.get("lower_bound")),
        upper_bound=_as_float(entry.get("upper_bound")),
        tolerance=_as_float(entry.get("tolerance")),
        recent_window_days=_as_int(entry.get("recent_window_days")),
        recent_weekly_pace=_as_float(entry.get("recent_weekly_pace")),
        deviation_nominal=_as_float(entry.get("deviation_nominal")),
        deviation_pct=_as_float(entry.get("deviation_pct")),
        level=entry.get("level"),
        model_status=entry.get("model_status"),
        usage_warning=entry.get("usage_warning"),
        clipped=bool(entry.get("clipped")),
        notes=tuple(str(note) for note in raw_notes),
        history_days=_as_int(entry.get("history_days")) or 0,
    )


def _parse_response(payload: Any, list_key: str) -> MLResponse:
    """Validasi bentuk dokumen respons lalu petakan entri-entrinya."""
    if not isinstance(payload, dict):
        raise MLUnexpectedResponse("Respons ML bukan objek JSON.")

    entries = payload.get(list_key)
    if not isinstance(entries, list):
        raise MLUnexpectedResponse(f"Respons ML tidak memuat daftar '{list_key}'.")

    model_info = payload.get("model")
    if not isinstance(model_info, dict):
        raise MLUnexpectedResponse("Respons ML tidak memuat blok 'model'.")

    return MLResponse(
        schema_version=str(payload.get("schema_version") or ""),
        predictions=tuple(
            _to_prediction(entry) for entry in entries if isinstance(entry, dict)
        ),
        model_info=model_info,
        input_info=(
            payload.get("input") if isinstance(payload.get("input"), dict) else {}
        ),
        rules=payload.get("rules") if isinstance(payload.get("rules"), dict) else {},
    )


# =============================================================================
# Transport
# =============================================================================
def _timeout() -> httpx.Timeout:
    """Batas waktu berlapis.

    ``connect`` dipisah agar layanan yang mati gagal cepat (2 dtk), bukan
    menunggu batas baca penuh.
    """
    return httpx.Timeout(
        connect=settings.ML_SERVICE_CONNECT_TIMEOUT,
        read=settings.ML_SERVICE_TIMEOUT,
        write=settings.ML_SERVICE_TIMEOUT,
        pool=settings.ML_SERVICE_CONNECT_TIMEOUT,
    )


def _url(path: str) -> str:
    return f"{settings.ml_service_base_url}{path}"


def _extract_detail(response: httpx.Response) -> Any:
    """Ambil ``detail`` dari badan galat FastAPI; teruskan apa adanya."""
    try:
        body = response.json()
    except ValueError:
        return response.text
    if isinstance(body, dict):
        return body.get("detail", body)
    return body


def _raise_for_status(response: httpx.Response) -> None:
    """Terjemahkan kode status HTTP menjadi exception milik Backend."""
    status_code = response.status_code
    if 200 <= status_code < 300:
        return

    detail = _extract_detail(response)

    if status_code == 422:
        logger.warning("FinMind-ML menolak permintaan (422): %s", detail)
        raise MLValidationError(
            f"FinMind-ML menolak data transaksi: {detail}", detail=detail
        )

    if status_code == 503:
        raise MLServiceUnavailable(f"FinMind-ML belum siap (503): {detail}")

    if 400 <= status_code < 500:
        raise MLValidationError(
            f"Permintaan ditolak FinMind-ML ({status_code}): {detail}", detail=detail
        )

    raise MLUnexpectedResponse(
        f"FinMind-ML gagal memproses permintaan ({status_code}): {detail}"
    )


def _request(
    method: str,
    path: str,
    json_body: Optional[dict[str, Any]] = None,
) -> httpx.Response:
    """Kirim satu permintaan dengan retry terbatas untuk kegagalan koneksi.

    Retry **hanya** dilakukan untuk ``ConnectError``/``ConnectTimeout``, yaitu
    saat layanan mungkin baru dinyalakan. ``422`` dan ``503`` tidak diulang
    karena bukan kondisi sementara.
    """
    attempts = max(1, int(settings.ML_SERVICE_MAX_RETRIES) + 1)
    last_error: Optional[Exception] = None

    for attempt in range(1, attempts + 1):
        try:
            with httpx.Client(timeout=_timeout()) as client:
                return client.request(method, _url(path), json=json_body)
        except (httpx.ConnectError, httpx.ConnectTimeout) as error:
            last_error = error
            if attempt < attempts:
                logger.warning(
                    "Gagal terhubung ke FinMind-ML (%s %s), percobaan %d/%d: %s",
                    method,
                    path,
                    attempt,
                    attempts,
                    error,
                )
                continue
            raise MLServiceUnavailable(
                "FinMind-ML tidak dapat diakses pada "
                f"{settings.ml_service_base_url}: {error}"
            ) from error
        except httpx.TimeoutException as error:
            raise MLServiceTimeout(
                "Permintaan ke FinMind-ML melewati batas waktu "
                f"{settings.ML_SERVICE_TIMEOUT:.0f} detik."
            ) from error
        except httpx.HTTPError as error:
            raise MLServiceUnavailable(
                f"Komunikasi dengan FinMind-ML gagal: {error}"
            ) from error

    raise MLServiceUnavailable(f"FinMind-ML tidak dapat diakses: {last_error}")


# =============================================================================
# API publik
# =============================================================================
def health() -> MLHealthResult:
    """Periksa kesiapan FinMind-ML.

    ``503`` (artefak tidak termuat) **tidak** dilempar agar pemanggil dapat
    menampilkan status tanpa blok ``try``.
    """
    try:
        response = _request("GET", HEALTH_PATH)
    except (MLServiceUnavailable, MLServiceTimeout) as error:
        return MLHealthResult(ready=False, status="unreachable", error=str(error))

    if response.status_code == 503:
        return MLHealthResult(
            ready=False,
            status="artifact_unavailable",
            error=str(_extract_detail(response)),
        )

    _raise_for_status(response)

    try:
        body = response.json()
    except ValueError as error:
        raise MLUnexpectedResponse("Respons /health bukan JSON.") from error
    if not isinstance(body, dict):
        raise MLUnexpectedResponse("Respons /health bukan objek JSON.")

    model = body.get("model") if isinstance(body.get("model"), dict) else {}
    return MLHealthResult(
        ready=True,
        status=str(body.get("status") or ""),
        schema_version=body.get("schema_version"),
        model_name=model.get("name"),
        model_status=model.get("status"),
        tolerance_nominal=_as_float(model.get("tolerance_nominal")),
        ml_beats_baseline=model.get("ml_beats_baseline"),
        usage_warning=model.get("usage_warning"),
    )


def predict(
    student: str,
    transactions: Iterable[dict[str, Any]],
    as_of: Optional[date] = None,
    method: str = METHOD_ML,
) -> MLResponse:
    """Minta proyeksi 7 hari murni dari ``POST /predict``."""
    payload = build_payload(student, transactions, as_of=as_of, method=method)
    response = _request("POST", PREDICT_PATH, json_body=payload)
    _raise_for_status(response)
    try:
        body = response.json()
    except ValueError as error:
        raise MLUnexpectedResponse("Respons /predict bukan JSON.") from error
    return _parse_response(body, "predictions")


def recommend(
    student: str,
    transactions: Iterable[dict[str, Any]],
    as_of: Optional[date] = None,
    method: str = METHOD_ML,
) -> MLResponse:
    """Minta proyeksi + rekomendasi dari ``POST /recommend``.

    Endpoint ini adalah **superset** ``/predict`` (menambah
    ``recent_weekly_pace``, ``deviation_pct``, dan ``level``), sehingga Backend
    memakai endpoint ini untuk seluruh kebutuhan tampilan.
    """
    payload = build_payload(student, transactions, as_of=as_of, method=method)
    response = _request("POST", RECOMMEND_PATH, json_body=payload)
    _raise_for_status(response)
    try:
        body = response.json()
    except ValueError as error:
        raise MLUnexpectedResponse("Respons /recommend bukan JSON.") from error
    return _parse_response(body, "recommendations")
