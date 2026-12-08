"""Uji **penanganan kondisi kegagalan** pada sambungan Backend ↔ FinMind-ML.

Empat kondisi yang wajib ditangani, sesuai pembagian tanggung jawab yang
ditetapkan di ``ml_client``:

===============  ======================  =============================
Kondisi          Diterjemahkan menjadi    Boleh fallback?
===============  ======================  =============================
layanan mati     ``MLServiceUnavailable`` ya — angkanya tidak ada
timeout          ``MLServiceTimeout``     ya
``422``          ``MLValidationError``    **tidak** — bug pemetaan harus terlihat
``503``          ``MLServiceUnavailable`` ya — artefak belum siap
===============  ======================  =============================

Selain itu diuji juga ``INSUFFICIENT_HISTORY``, yang **bukan** kegagalan:
riwayat < 28 hari adalah keadaan normal dan harus menghasilkan ``None``
yang eksplisit, bukan angka nol yang menyamar sebagai prediksi.

Jalankan: ``python -m tests.integration.test_integration_failures``
"""

import os
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault(
    "DATABASE_URL", f"sqlite:///{tempfile.gettempdir()}/finmind_integration_fail.db"
)
os.environ["ML_SERVICE_ENABLED"] = "true"
os.environ["ML_SERVICE_BASE_URL"] = "http://127.0.0.1:8001"
os.environ["ML_SERVICE_MAX_RETRIES"] = "0"

import httpx  # noqa: E402

from app.services import ml_client  # noqa: E402
from tests.integration import ml_fixtures as fx  # noqa: E402

STUDENT = "2210512001"
AS_OF = date(2026, 11, 29)


def _transactions(student: str = STUDENT) -> list[dict]:
    return fx.canonical_payload_transactions(student=student, as_of=AS_OF)


def _recommend_expecting_error(handler) -> Exception:
    """Panggil ``recommend``; kembalikan exception yang muncul."""
    restore = fx.install_transport(fx.make_transport(handler=handler))
    try:
        try:
            ml_client.recommend(
                student=STUDENT, transactions=_transactions(), as_of=AS_OF
            )
        except Exception as error:  # noqa: BLE001 - memang menguji exception
            return error
        raise AssertionError("permintaan seharusnya gagal, tetapi berhasil")
    finally:
        restore()


def _call_health(handler) -> ml_client.MLHealthResult:
    """Panggil ``health()`` dengan transport tiruan."""
    restore = fx.install_transport(fx.make_transport(handler=handler))
    try:
        return ml_client.health()
    finally:
        restore()


# =============================================================================
# 1. Layanan ML tidak aktif
# =============================================================================
def test_service_down_is_unavailable() -> None:
    """Koneksi ditolak → ``MLServiceUnavailable`` (boleh fallback)."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("koneksi ditolak", request=request)

    error = _recommend_expecting_error(handler)
    assert isinstance(error, ml_client.MLServiceUnavailable), type(error).__name__
    assert "tidak dapat diakses" in str(error), error
    print(f"OK layanan mati -> {type(error).__name__}")


def test_timeout_is_timeout() -> None:
    """Batas waktu lewat → ``MLServiceTimeout``, bukan exception mentah."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulasi timeout", request=request)

    error = _recommend_expecting_error(handler)
    assert isinstance(error, ml_client.MLServiceTimeout), type(error).__name__
    print(f"OK timeout -> {type(error).__name__}")


def test_health_reports_unreachable_without_raising() -> None:
    """``health()`` mengembalikan ``ready=False``, tidak melempar exception.

    ``/health`` dipakai untuk menampilkan status; kegagalan koneksi adalah
    jawaban yang sah, bukan galat yang perlu ditangkap pemanggil.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("koneksi ditolak", request=request)

    result = _call_health(handler)

    assert result.ready is False, result
    assert result.status == "unreachable", result.status
    assert result.error, "alasan ketidaksiapan harus dilaporkan"
    print(f"OK health: ready={result.ready}, status={result.status}")


# =============================================================================
# 2. Model / artefak tidak tersedia (503)
# =============================================================================
def test_artifact_unavailable_is_503() -> None:
    """``503`` (artefak tidak termuat) → ``MLServiceUnavailable``."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503, json={"detail": "Artefak model tidak dapat dimuat: berkas hilang"}
        )

    error = _recommend_expecting_error(handler)
    assert isinstance(error, ml_client.MLServiceUnavailable), type(error).__name__
    assert "503" in str(error), error
    print(f"OK 503 artefak -> {type(error).__name__}")


def test_health_reports_artifact_unavailable() -> None:
    """``health()`` pada ``503`` memberi ``artifact_unavailable`` tanpa naik."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "Artefak tidak dapat dibaca"})

    result = _call_health(handler)

    assert result.ready is False, result
    assert result.status == "artifact_unavailable", result.status
    assert "tidak dapat dibaca" in (result.error or ""), result.error
    print(f"OK health 503: ready=False, status={result.status}")


def test_health_ready_maps_model_block() -> None:
    """``health()`` pada ``200`` meneruskan status dan peringatan model."""
    body = fx.health_body()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    result = _call_health(handler)

    expected = fx.example_model_block()
    assert result.ready is True, result
    assert result.model_name == expected["name"], result.model_name
    assert result.model_status == expected["status"], result.model_status
    assert result.tolerance_nominal == expected["tolerance_nominal"]
    assert result.ml_beats_baseline is expected["ml_beats_baseline"]
    assert result.usage_warning, "usage_warning artefak harus terbaca"
    print(
        f"OK health siap: {result.model_name}, toleransi={result.tolerance_nominal}"
    )


# =============================================================================
# 3. Input tidak valid (422) — tidak boleh di-fallback
# =============================================================================
def test_invalid_input_raises_validation_error() -> None:
    """``422`` → ``MLValidationError`` dengan ``detail`` asli dari ML."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            json={
                "detail": "Kategori tidak dikenal: 'Groceries'. "
                "Gunakan salah satu dari: Food, Transport, ..."
            },
        )

    error = _recommend_expecting_error(handler)
    assert isinstance(error, ml_client.MLValidationError), type(error).__name__
    assert "Kategori tidak dikenal" in str(error), error
    assert error.detail, "detail mentah harus disimpan untuk diagnosis"
    print(f"OK 422 -> {type(error).__name__}")


def test_validation_error_is_not_a_fallback_signal() -> None:
    """``MLValidationError`` bukan subclass ``MLServiceUnavailable``.

    Ini penting: pemanggil yang menangkap ``MLServiceUnavailable`` untuk
    fallback **tidak** akan ikut menelan ``422``, sehingga bug pemetaan
    kategori terlihat alih-alih tertutupi angka fallback.
    """
    assert issubclass(ml_client.MLValidationError, ml_client.MLError)
    assert not issubclass(
        ml_client.MLValidationError, ml_client.MLServiceUnavailable
    ), "422 tidak boleh diperlakukan sebagai layanan tidak tersedia"
    print("OK 422 terpisah dari MLServiceUnavailable (tidak ikut fallback)")


def test_other_4xx_is_validation_error() -> None:
    """``4xx`` lain (mis. 400) tetap dianggap penolakan permintaan."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"detail": "student wajib diisi"})

    error = _recommend_expecting_error(handler)
    assert isinstance(error, ml_client.MLValidationError), type(error).__name__
    print(f"OK 400 -> {type(error).__name__}")


# =============================================================================
# 4. Respons rusak / tidak sesuai kontrak
# =============================================================================
def test_server_error_is_unexpected_response() -> None:
    """``5xx`` selain 503 → ``MLUnexpectedResponse``."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"detail": "internal error"})

    error = _recommend_expecting_error(handler)
    assert isinstance(error, ml_client.MLUnexpectedResponse), type(error).__name__
    print(f"OK 500 -> {type(error).__name__}")


def test_broken_json_is_unexpected_response() -> None:
    """Badan bukan JSON → ``MLUnexpectedResponse``, bukan ``ValueError`` mentah."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>bukan json</html>")

    error = _recommend_expecting_error(handler)
    assert isinstance(error, ml_client.MLUnexpectedResponse), type(error).__name__
    print(f"OK JSON rusak -> {type(error).__name__}")


def test_missing_list_block_is_unexpected_response() -> None:
    """Dokumen tanpa ``recommendations`` → ``MLUnexpectedResponse``."""
    body = fx.recommend_body(student=STUDENT, as_of=AS_OF)
    body.pop("recommendations")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    error = _recommend_expecting_error(handler)
    assert isinstance(error, ml_client.MLUnexpectedResponse), type(error).__name__
    assert "recommendations" in str(error), error
    print(f"OK blok wajib hilang -> {type(error).__name__}")


def test_missing_model_block_is_unexpected_response() -> None:
    """Dokumen tanpa blok ``model`` → ``MLUnexpectedResponse``.

    Blok ini memuat ``model_status`` dan ``usage_warning``; tanpa keduanya
    angka tidak boleh ditampilkan sebagai hasil yang dapat dipercaya.
    """
    body = fx.recommend_body(student=STUDENT, as_of=AS_OF)
    body.pop("model")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    error = _recommend_expecting_error(handler)
    assert isinstance(error, ml_client.MLUnexpectedResponse), type(error).__name__
    print(f"OK blok model hilang -> {type(error).__name__}")


# =============================================================================
# 5. Riwayat belum mencukupi — keadaan normal, bukan kegagalan
# =============================================================================
def test_insufficient_history_is_not_an_error() -> None:
    """``200 + INSUFFICIENT_HISTORY`` diterima sebagai hasil yang sah."""
    body = fx.insufficient_history_body(student=STUDENT, history_days=12)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    restore = fx.install_transport(fx.make_transport(handler=handler))
    try:
        response = ml_client.recommend(
            student=STUDENT, transactions=_transactions(), as_of=AS_OF
        )
    finally:
        restore()

    prediction = response.prediction
    assert prediction.status == ml_client.STATUS_INSUFFICIENT_HISTORY, prediction.status
    assert prediction.has_prediction is False, "tidak boleh dianggap punya angka"
    print(f"OK riwayat kurang: status={prediction.status}, bukan exception")


def test_insufficient_history_nulls_are_normalised() -> None:
    """String kosong pada ``as_of``/``window_*`` menjadi ``None``, bukan galat.

    ``rejected_entry`` di sisi ML mengirim ``""`` untuk ketiga tanggal itu.
    Tanpa normalisasi, ``date.fromisoformat("")`` akan melempar ``ValueError``
    dan satu mahasiswa tanpa riwayat cukup dapat mematahkan seluruh halaman.
    """
    body = fx.insufficient_history_body(student=STUDENT, history_days=12)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    restore = fx.install_transport(fx.make_transport(handler=handler))
    try:
        response = ml_client.recommend(
            student=STUDENT, transactions=_transactions(), as_of=AS_OF
        )
    finally:
        restore()

    prediction = response.prediction
    assert prediction.as_of is None, prediction.as_of
    assert prediction.window_start is None, prediction.window_start
    assert prediction.window_end is None, prediction.window_end
    assert prediction.predicted_total_expense_7d is None
    assert prediction.lower_bound is None
    assert prediction.upper_bound is None
    assert prediction.history_days == 12, prediction.history_days
    print(
        f"OK normalisasi: as_of/window_* = None, "
        f"history_days={prediction.history_days}"
    )


def test_insufficient_history_keeps_tolerance_and_warning() -> None:
    """Meski tanpa angka, toleransi dan peringatan tetap terbaca.

    Keduanya menjelaskan model, bukan angkanya, sehingga tetap berguna saat
    proyeksi belum dapat dibuat.
    """
    body = fx.insufficient_history_body(student=STUDENT, history_days=5)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    restore = fx.install_transport(fx.make_transport(handler=handler))
    try:
        response = ml_client.recommend(
            student=STUDENT, transactions=_transactions(), as_of=AS_OF
        )
    finally:
        restore()

    prediction = response.prediction
    assert prediction.tolerance is not None, "toleransi artefak tetap dilaporkan"
    assert prediction.usage_warning, "peringatan penyajian tetap dilaporkan"
    assert prediction.model_status, "model_status tetap dilaporkan"
    print(
        f"OK tanpa angka: toleransi={prediction.tolerance}, peringatan tetap ada"
    )


if __name__ == "__main__":
    test_service_down_is_unavailable()
    test_timeout_is_timeout()
    test_health_reports_unreachable_without_raising()
    test_artifact_unavailable_is_503()
    test_health_reports_artifact_unavailable()
    test_health_ready_maps_model_block()
    test_invalid_input_raises_validation_error()
    test_validation_error_is_not_a_fallback_signal()
    test_other_4xx_is_validation_error()
    test_server_error_is_unexpected_response()
    test_broken_json_is_unexpected_response()
    test_missing_list_block_is_unexpected_response()
    test_missing_model_block_is_unexpected_response()
    test_insufficient_history_is_not_an_error()
    test_insufficient_history_nulls_are_normalised()
    test_insufficient_history_keeps_tolerance_and_warning()
    print("\nSEMUA UJI KEGAGALAN INTEGRASI LULUS")
