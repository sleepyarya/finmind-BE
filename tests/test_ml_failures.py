"""Uji jalur kegagalan klien ML dan aritmetika risiko.

Transport diuji dengan ``httpx.MockTransport`` sehingga tidak perlu jaringan.
``DATABASE_URL`` diset ke SQLite sementara karena ``finance_sync`` mengimpor
model yang membangun engine saat modul dimuat.

Jalankan: ``python -m tests.test_ml_failures``
"""

import os
import tempfile
from datetime import date

os.environ.setdefault("DATABASE_URL", f"sqlite:///{tempfile.gettempdir()}/finmind_failures.db")

import httpx  # noqa: E402

from app.services import ml_client  # noqa: E402
from app.services.finance_sync import (  # noqa: E402
    compute_risk_status,
    project_month_end_expense,
)


_ORIGINAL_CLIENT = httpx.Client


def _patch_transport(handler) -> None:
    """Arahkan ``httpx.Client`` ke transport tiruan selama satu uji."""

    class _Client(_ORIGINAL_CLIENT):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    ml_client.httpx.Client = _Client


def _restore_transport() -> None:
    """Kembalikan ``httpx.Client`` asli setelah uji selesai."""
    ml_client.httpx.Client = _ORIGINAL_CLIENT


def test_422_raises_validation_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            json={"detail": [{"loc": ["body", "transactions", 0, "category"],
                              "msg": "Kategori tidak dikenal"}]},
        )

    _patch_transport(handler)
    try:
        ml_client.recommend(
            "2210512001",
            [{"date": "2026-11-01", "student": "2210512001",
              "category": "Food", "amount": 1000.0}],
            as_of=date(2026, 11, 29),
        )
    except ml_client.MLValidationError as error:
        assert "Kategori tidak dikenal" in str(error), error
        print("OK 422 -> MLValidationError (tanpa fallback)")
        return
    finally:
        _restore_transport()
    raise AssertionError("422 seharusnya memunculkan MLValidationError")


def test_503_raises_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "Artifact tidak dapat dibaca"})

    _patch_transport(handler)
    try:
        ml_client.recommend(
            "2210512001",
            [{"date": "2026-11-01", "student": "2210512001",
              "category": "Food", "amount": 1000.0}],
        )
    except ml_client.MLServiceUnavailable as error:
        assert "503" in str(error), error
        print("OK 503 -> MLServiceUnavailable")
        return
    finally:
        _restore_transport()
    raise AssertionError("503 seharusnya memunculkan MLServiceUnavailable")


def test_timeout_raises_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulasi timeout", request=request)

    _patch_transport(handler)
    try:
        ml_client.recommend(
            "2210512001",
            [{"date": "2026-11-01", "student": "2210512001",
              "category": "Food", "amount": 1000.0}],
        )
    except ml_client.MLServiceTimeout:
        print("OK timeout -> MLServiceTimeout")
        return
    finally:
        _restore_transport()
    raise AssertionError("timeout seharusnya memunculkan MLServiceTimeout")


def test_empty_transactions_never_sent() -> None:
    """Riwayat kosong ditolak sebelum request agar ML tidak memakai CSV-nya."""
    try:
        ml_client.recommend("2210512001", [])
    except ml_client.MLValidationError as error:
        print(f"OK riwayat kosong ditolak lokal: {error}")
        return
    raise AssertionError("riwayat kosong seharusnya ditolak sebelum dikirim")


def test_month_end_projection() -> None:
    """Proyeksi hanya menambah hari yang **belum** dicakup horizon 7 hari.

    ``as_of`` adalah tanggal acuan prediksi (hari observasi terakhir), dan
    ``predicted_total_expense_7d`` mencakup ``as_of + 1 .. as_of + 7``. Jadi
    hari yang perlu ditambahkan hanyalah ``last_day - as_of - 7``.

    Kasus ``as_of = 25 Nov``, akhir bulan ``30 Nov``: horizon 7 hari sudah
    mencapai 2 Des, artinya **seluruh** sisa bulan sudah terwakili proyeksi.
    Menambahkan 5 hari lagi akan menghitung 25 Nov-2 Des dua kali.
    """
    last_day = date(2026, 11, 30)

    # Seluruh sisa bulan tercakup horizon 7 hari -> tidak ada hari tambahan.
    projected_covered = project_month_end_expense(
        current_expense=1000.0,
        projected_7d_expense=700.0,
        as_of=date(2026, 11, 25),
        last_day_of_month=last_day,
    )
    assert projected_covered == 1000.0, projected_covered

    # Acuan lebih awal: sisa 20 hari, 7 hari sudah dicakup -> 13 hari tambahan.
    # Laju 700/7 = 100/hari -> 1000 + 100*13 = 2300.
    projected_extra = project_month_end_expense(
        current_expense=1000.0,
        projected_7d_expense=700.0,
        as_of=date(2026, 11, 10),
        last_day_of_month=last_day,
    )
    assert projected_extra == 2300.0, projected_extra

    # Snapshot 5 Nov dihitung dengan basis 5 Nov, bukan tanggal sistem.
    # Sisa 25 hari, 7 sudah dicakup -> 18 hari tambahan -> 1000 + 100*18 = 2800.
    projected_nov5 = project_month_end_expense(
        current_expense=1000.0,
        projected_7d_expense=700.0,
        as_of=date(2026, 11, 5),
        last_day_of_month=last_day,
    )
    assert projected_nov5 == 2800.0, projected_nov5

    # Acuan sudah melewati akhir bulan -> realisasi apa adanya.
    assert (
        project_month_end_expense(
            current_expense=1000.0,
            projected_7d_expense=700.0,
            as_of=date(2026, 12, 10),
            last_day_of_month=last_day,
        )
        == 1000.0
    )

    # Tanpa proyeksi, realisasi dipakai apa adanya (tidak over-optimistis).
    assert project_month_end_expense(1000.0, None, None, last_day) == 1000.0
    print("OK proyeksi 7 hari diskalakan ke akhir bulan tanpa double-count")


def test_risk_uses_same_basis() -> None:
    # Proyeksi 7 hari kecil vs anggaran bulanan besar bukan dasar 'safe'.
    status_low = compute_risk_status(
        monthly_budget=1_000_000,
        current_expense=200_000,
        ml_predicted_expense=150_000,
        projected_expense=950_000,
    )
    assert status_low == "warning", status_low

    status_over = compute_risk_status(
        monthly_budget=1_000_000,
        current_expense=200_000,
        ml_predicted_expense=0,
        projected_expense=1_200_000,
    )
    assert status_over == "overbudget", status_over

    status_safe = compute_risk_status(1_000_000, 100_000, 0, projected_expense=400_000)
    assert status_safe == "safe", status_safe
    print("OK risk status memakai basis akhir bulan")


if __name__ == "__main__":
    test_422_raises_validation_error()
    test_503_raises_unavailable()
    test_timeout_raises_timeout()
    test_empty_transactions_never_sent()
    test_month_end_projection()
    test_risk_uses_same_basis()
    print("\nSEMUA UJI KEGAGALAN LULUS")
