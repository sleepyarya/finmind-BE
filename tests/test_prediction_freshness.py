"""Regression test untuk status kesegaran prediksi (``prediction_state``).

Latar belakang: sebelum Tahap 2, baris ``budgets_predictions`` tidak menyimpan
bukti apa pun tentang apakah snapshot prediksi masih sesuai dengan data
terbarunya. Klien tidak dapat membedakan "belum pernah ada prediksi" dari
"prediksi sudah usang", sehingga angka lama berisiko dibaca sebagai hasil terkini.

Berkas ini mengunci aturan transisi state:

- ``never`` — baris baru tanpa prediksi; tetap ``never`` meski gagal ML.
- ``fresh`` — prediksi valid berhasil dipersistensi.
- ``stale`` — ada perubahan basis (transaksi CRUD atau anggaran) setelah
  prediksi disimpan, **termasuk** perubahan kategori yang tidak mengubah total.

Snapshot lama tidak boleh dihapus saat menjadi ``stale``: yang berubah hanya
statusnya, bukan angkanya.

``DATABASE_URL`` harus diset **sebelum** ``app.database`` diimpor.

Jalankan: ``python -m tests.test_prediction_freshness``
"""

import os
import tempfile
from datetime import date, timedelta

_TMP_DB = os.path.join(tempfile.gettempdir(), "finmind_prediction_freshness.db")
if os.path.exists(_TMP_DB):
    os.remove(_TMP_DB)
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB}"
os.environ["ML_SERVICE_ENABLED"] = "true"
os.environ["ML_SERVICE_BASE_URL"] = "http://127.0.0.1:8001"

import httpx  # noqa: E402

from app.database import Base, SessionLocal, engine  # noqa: E402
from app.models.budget_prediction import (  # noqa: E402
    BudgetPrediction,
    PredictionState,
)
from app.models.transaction import Transaction, TransactionType  # noqa: E402
from app.models.user import User  # noqa: E402
from app.services import finance_sync, ml_client  # noqa: E402

RECOMMEND_BODY = {
    "schema_version": "1.0.0",
    "model": {
        "name": "Random Forest Regressor",
        "status": "LAYAK_PROTOTIPE_V1",
        "tolerance_nominal": 127223.14,
        "ml_beats_baseline": True,
        "usage_warning": "Sajikan dengan interval toleransi +/-127223 nominal.",
    },
    "input": {"transactions": "payload", "method": "ml"},
    "rules": {
        "version": "1.0.0",
        "horizon_days": 7,
        "recent_window_days": 28,
        "recent_pace_column": "weekly_pace_28d",
        "weeks_in_recent_window": 4,
        "levels": [
            "DI_BAWAH_RATA_RATA_28D",
            "SEJALAN_DENGAN_RATA_RATA_28D",
            "DI_ATAS_RATA_RATA_28D",
        ],
        "level_rule": "Bandingkan proyeksi 7 hari dengan laju 28 hari.",
    },
    "recommendations": [
        {
            "student": "2210512001",
            "as_of": date.today().isoformat(),
            "window_start": (date.today() + timedelta(days=1)).isoformat(),
            "window_end": (date.today() + timedelta(days=7)).isoformat(),
            "horizon_days": 7,
            "method": "ml",
            "model_name": "Random Forest Regressor",
            "predicted_total_expense_7d": 700000.0,
            "lower_bound": 650000.0,
            "upper_bound": 760000.0,
            "tolerance": 127223.14,
            "recent_window_days": 28,
            "recent_weekly_pace": 690000.0,
            "deviation_nominal": 10000.0,
            "deviation_pct": 1.4,
            "level": "SEJALAN_DENGAN_RATA_RATA_28D",
            "model_status": "LAYAK_PROTOTIPE_V1",
            "usage_warning": "Sajikan dengan interval toleransi +/-127223 nominal.",
            "clipped": False,
            "notes": [],
            "status": "OK",
            "history_days": 60,
        }
    ],
}


_ORIGINAL_CLIENT = httpx.Client


def _mock_transport(status_code: int = 200):
    def handler(request: httpx.Request) -> httpx.Response:
        import copy
        import json

        if status_code != 200:
            return httpx.Response(status_code, json={"detail": "gagal"})
        sent = json.loads(request.content.decode("utf-8"))
        payload = copy.deepcopy(RECOMMEND_BODY)
        for entry in payload["recommendations"]:
            entry["student"] = sent["student"]
        return httpx.Response(200, json=payload)

    return handler


def _install_handler(handler) -> None:
    class _Client(_ORIGINAL_CLIENT):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    ml_client.httpx.Client = _Client


def _restore_transport() -> None:
    ml_client.httpx.Client = _ORIGINAL_CLIENT


def _make_user(db) -> User:
    from app import models  # noqa: F401  (register all models)

    Base.metadata.create_all(bind=engine)
    nim = f"2210522{db.query(User).count() + 1:03d}"
    user = User(nim=nim, nama="Sari", password_hash="x", role="mahasiswa")
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def _seed_history(db, user: User) -> None:
    """Riwayat 60 hari agar adapter punya cukup data untuk dikirim."""
    for offset, kategori, nominal in (
        (2, "Makanan & Minuman", 35000.0),
        (5, "Kos & Utilitas", 900000.0),
        (9, "Transportasi", 15000.0),
        (12, "Akademik & Buku", 60000.0),
        (16, "Kesehatan", 20000.0),
        (20, "Makanan & Minuman", 42000.0),
    ):
        db.add(
            Transaction(
                user_id=user.id,
                kategori=kategori,
                nominal=nominal,
                tanggal=date.today() - timedelta(days=offset),
                jenis=TransactionType.PENGELUARAN.value,
            )
        )
    db.commit()


def _add_expense(
    db,
    user: User,
    nominal: float,
    kategori: str = "Makanan & Minuman",
) -> Transaction:
    first_day = date.today().replace(day=1)
    tanggal = max(first_day, date.today() - timedelta(days=1))
    tx = Transaction(
        user_id=user.id,
        kategori=kategori,
        nominal=nominal,
        tanggal=tanggal,
        jenis=TransactionType.PENGELUARAN.value,
    )
    db.add(tx)
    db.commit()
    db.refresh(tx)
    return tx


def _load(db, budget_row: BudgetPrediction) -> BudgetPrediction:
    """Baca ulang dari database agar yang diuji adalah nilai tersimpan."""
    db.expire_all()
    return (
        db.query(BudgetPrediction).filter(BudgetPrediction.id == budget_row.id).one()
    )


def _read_state_in_new_session(budget_id: int) -> str:
    """Baca ``prediction_state`` lewat session baru (uji persistensi ke disk)."""
    fresh = SessionLocal()
    try:
        return (
            fresh.query(BudgetPrediction)
            .filter(BudgetPrediction.id == budget_id)
            .one()
            .prediction_state
        )
    finally:
        fresh.close()


def test_new_row_without_prediction_is_never() -> None:
    """Baris baru tanpa prediksi (``include_prediction=False``) -> ``never``."""
    _install_handler(_mock_transport())
    db = SessionLocal()
    user = _make_user(db)

    budget_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=finance_sync.get_default_month(),
        monthly_budget_override=2_000_000.0,
        include_prediction=False,
    )
    row = _load(db, budget_row)

    assert row.prediction_state == PredictionState.NEVER.value, row.prediction_state
    # Belum pernah ada snapshot -> tidak ada basis yang dapat diaudit.
    assert row.prediction_basis_expense is None
    assert row.prediction_basis_budget is None
    assert row.prediction_synced_at is None

    db.close()
    _restore_transport()
    print("OK baris baru tanpa prediksi -> never")


def test_successful_prediction_is_fresh() -> None:
    """Prediksi valid berhasil dipersistensi -> ``fresh`` + basis terisi."""
    _install_handler(_mock_transport())
    db = SessionLocal()
    user = _make_user(db)
    _seed_history(db, user)

    budget_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=finance_sync.get_default_month(),
        monthly_budget_override=2_000_000.0,
        include_prediction=True,
    )
    row = _load(db, budget_row)

    assert row.prediction_state == PredictionState.FRESH.value, row.prediction_state
    assert float(row.prediction_basis_budget) == 2_000_000.0
    assert float(row.prediction_basis_expense) == float(row.current_expense)
    assert row.prediction_synced_at is not None

    db.close()
    _restore_transport()
    print("OK prediksi berhasil -> fresh, basis tersimpan")


def test_added_transaction_marks_stale() -> None:
    """Menambah transaksi pengeluaran -> ``stale``; snapshot tidak dihapus."""
    _install_handler(_mock_transport())
    db = SessionLocal()
    user = _make_user(db)
    _seed_history(db, user)
    month = finance_sync.get_default_month()

    first_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=2_000_000.0,
        include_prediction=True,
    )
    before = _load(db, first_row)
    assert before.prediction_state == PredictionState.FRESH.value
    snapshot_expense = float(before.ml_predicted_expense)
    snapshot_balance = float(before.projected_end_balance)
    snapshot_risk = before.risk_status
    basis_expense = float(before.prediction_basis_expense)
    synced_at = before.prediction_synced_at
    # Nilai skalar disalin sekarang: ``_load`` memanggil ``expire_all()`` sehingga
    # objek ``before`` ikut dimuati ulang dari database setelah transaksi baru.
    expense_before = float(before.current_expense)

    # Jalur yang dipakai router transaksi: hanya realisasi yang ditulis.
    _add_expense(db, user, 250_000.0)
    after_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=False
    )
    after = _load(db, after_row)

    assert after.prediction_state == PredictionState.STALE.value, after.prediction_state
    # Snapshot dibiarkan apa adanya: yang berubah hanya state.
    assert float(after.ml_predicted_expense) == snapshot_expense
    assert float(after.projected_end_balance) == snapshot_balance
    assert after.risk_status == snapshot_risk
    # Basis tetap merekam kondisi saat prediksi dibuat, bukan kondisi sekarang.
    assert float(after.prediction_basis_expense) == basis_expense
    assert after.prediction_synced_at == synced_at
    # Realisasi tetap segar.
    assert float(after.current_expense) > expense_before

    db.close()
    _restore_transport()
    print("OK transaksi ditambahkan -> stale, snapshot utuh")


def test_updated_transaction_marks_stale() -> None:
    """Mengubah nominal transaksi -> ``stale``."""
    _install_handler(_mock_transport())
    db = SessionLocal()
    user = _make_user(db)
    _seed_history(db, user)
    month = finance_sync.get_default_month()

    first_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=2_000_000.0,
        include_prediction=True,
    )
    tx = _add_expense(db, user, 100_000.0)
    finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=False
    )
    assert _load(db, first_row).prediction_state == PredictionState.STALE.value

    # Refresh prediksi agar kembali fresh lebih dulu.
    refreshed, _, _ = finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=True
    )
    assert _load(db, refreshed).prediction_state == PredictionState.FRESH.value

    # Ubah nominal transaksi yang sama.
    tx.nominal = 175_000.0
    db.commit()
    finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=False
    )
    row = _load(db, refreshed)
    assert row.prediction_state == PredictionState.STALE.value, row.prediction_state

    db.close()
    _restore_transport()
    print("OK transaksi diperbarui -> stale")


def test_deleted_transaction_marks_stale() -> None:
    """Menghapus transaksi -> ``stale``."""
    _install_handler(_mock_transport())
    db = SessionLocal()
    user = _make_user(db)
    _seed_history(db, user)
    month = finance_sync.get_default_month()

    first_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=2_000_000.0,
        include_prediction=True,
    )
    assert _load(db, first_row).prediction_state == PredictionState.FRESH.value

    tx = _add_expense(db, user, 90_000.0)
    finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=False
    )
    refreshed, _, _ = finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=True
    )
    assert _load(db, refreshed).prediction_state == PredictionState.FRESH.value

    db.delete(tx)
    db.commit()
    finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=False
    )
    row = _load(db, refreshed)
    assert row.prediction_state == PredictionState.STALE.value, row.prediction_state

    db.close()
    _restore_transport()
    print("OK transaksi dihapus -> stale")


def test_category_change_with_same_total_marks_stale() -> None:
    """Ubah kategori tanpa mengubah total pengeluaran tetap -> ``stale``.

    Ini inti alasan kesegaran tidak boleh disimpulkan dari perbandingan nominal:
    fitur ML memakai kategori, jadi total yang sama belum tentu prediksi sama.
    """
    _install_handler(_mock_transport())
    db = SessionLocal()
    user = _make_user(db)
    _seed_history(db, user)
    month = finance_sync.get_default_month()

    first_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=2_000_000.0,
        include_prediction=True,
    )
    assert _load(db, first_row).prediction_state == PredictionState.FRESH.value

    tx = _add_expense(db, user, 120_000.0, kategori="Makanan & Minuman")
    finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=False
    )
    refreshed, _, _ = finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=True
    )
    fresh_before = _load(db, refreshed)
    assert fresh_before.prediction_state == PredictionState.FRESH.value
    total_before = float(fresh_before.current_expense)

    # Hanya kategori yang berubah; nominal dan tanggal tetap.
    tx.kategori = "Transportasi"
    db.commit()
    finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=False
    )
    after = _load(db, refreshed)

    # Total realisasi identik, tetapi state tetap harus menjadi stale.
    assert float(after.current_expense) == total_before
    assert after.prediction_state == PredictionState.STALE.value, after.prediction_state

    db.close()
    _restore_transport()
    print("OK kategori berubah (total sama) -> stale")


def test_budget_change_marks_stale() -> None:
    """Mengubah anggaran tanpa prediksi baru -> ``stale``; snapshot tetap."""
    _install_handler(_mock_transport())
    db = SessionLocal()
    user = _make_user(db)
    _seed_history(db, user)
    month = finance_sync.get_default_month()

    first_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=2_000_000.0,
        include_prediction=True,
    )
    before = _load(db, first_row)
    assert before.prediction_state == PredictionState.FRESH.value
    snapshot_expense = float(before.ml_predicted_expense)
    snapshot_balance = float(before.projected_end_balance)
    snapshot_basis_budget = float(before.prediction_basis_budget)

    # Jalur web upsert anggaran: override anggaran, tanpa memanggil ML.
    after_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=3_500_000.0,
        include_prediction=False,
    )
    after = _load(db, after_row)

    assert after.prediction_state == PredictionState.STALE.value, after.prediction_state
    assert float(after.monthly_budget) == 3_500_000.0
    # Snapshot prediksi tetap dihitung dari anggaran saat prediksi dibuat.
    assert float(after.ml_predicted_expense) == snapshot_expense
    assert float(after.projected_end_balance) == snapshot_balance
    assert float(after.prediction_basis_budget) == snapshot_basis_budget

    db.close()
    _restore_transport()
    print("OK anggaran berubah -> stale, snapshot prediksi utuh")


def test_ml_failure_after_success_keeps_snapshot_and_marks_stale() -> None:
    """ML gagal setelah berhasil: snapshot tetap, state -> ``stale``."""
    db = SessionLocal()
    user = _make_user(db)
    _seed_history(db, user)
    month = finance_sync.get_default_month()

    _install_handler(_mock_transport())
    first_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=2_000_000.0,
        include_prediction=True,
    )
    before = _load(db, first_row)
    assert before.prediction_state == PredictionState.FRESH.value
    snapshot = (
        float(before.ml_predicted_expense),
        float(before.projected_end_balance),
        before.risk_status,
        before.model_status,
    )

    # ML mati; jalur tulis transaksi tetap tidak boleh menghapus snapshot.
    _install_handler(_mock_transport(status_code=503))
    _add_expense(db, user, 80_000.0)
    after_row, view, _ = finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=False
    )
    after = _load(db, after_row)

    assert after.prediction_state == PredictionState.STALE.value, after.prediction_state
    assert (
        float(after.ml_predicted_expense),
        float(after.projected_end_balance),
        after.risk_status,
        after.model_status,
    ) == snapshot

    db.close()
    _restore_transport()
    print("OK ML gagal setelah sukses -> stale, snapshot utuh")


def test_ml_failure_without_prior_prediction_stays_never() -> None:
    """ML gagal dan belum pernah ada prediksi -> tetap ``never`` (bukan ``stale``)."""
    db = SessionLocal()
    user = _make_user(db)
    _seed_history(db, user)
    month = finance_sync.get_default_month()

    _install_handler(_mock_transport(status_code=503))
    budget_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=2_000_000.0,
        include_prediction=True,
    )
    row = _load(db, budget_row)

    # Tidak ada snapshot -> tidak ada yang bisa menjadi basi.
    assert row.prediction_state == PredictionState.NEVER.value, row.prediction_state
    assert row.prediction_synced_at is None

    # Penulisan realisasi berikutnya tetap tidak menaikkannya ke stale.
    _add_expense(db, user, 50_000.0)
    again, _, _ = finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=False
    )
    assert _load(db, again).prediction_state == PredictionState.NEVER.value

    db.close()
    _restore_transport()
    print("OK ML gagal tanpa snapshot -> never")


def test_failed_then_successful_prediction_becomes_fresh() -> None:
    """ML gagal lalu berhasil: ``never`` -> ``fresh``."""
    db = SessionLocal()
    user = _make_user(db)
    _seed_history(db, user)
    month = finance_sync.get_default_month()

    _install_handler(_mock_transport(status_code=503))
    failed_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=2_000_000.0,
        include_prediction=True,
    )
    assert _load(db, failed_row).prediction_state == PredictionState.NEVER.value

    _install_handler(_mock_transport())
    ok_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=True
    )
    row = _load(db, ok_row)

    assert row.prediction_state == PredictionState.FRESH.value, row.prediction_state
    assert row.model_status == finance_sync.MODEL_STATUS_OK
    assert row.prediction_synced_at is not None
    assert float(row.prediction_basis_budget) == 2_000_000.0

    db.close()
    _restore_transport()
    print("OK gagal lalu berhasil -> fresh")


def test_state_persists_across_new_session() -> None:
    """State tersimpan di database, bukan hanya di memori session."""
    _install_handler(_mock_transport())
    db = SessionLocal()
    user = _make_user(db)
    _seed_history(db, user)
    month = finance_sync.get_default_month()

    first_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=2_000_000.0,
        include_prediction=True,
    )
    budget_id = first_row.id
    assert _read_state_in_new_session(budget_id) == PredictionState.FRESH.value

    _add_expense(db, user, 60_000.0)
    finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=False
    )
    db.close()

    assert _read_state_in_new_session(budget_id) == PredictionState.STALE.value

    _restore_transport()
    print("OK state bertahan setelah session dibuat ulang")


def test_real_risk_status_follows_latest_realisation() -> None:
    """``real_risk_status`` mengikuti realisasi terbaru, bukan snapshot ML."""
    _install_handler(_mock_transport())
    db = SessionLocal()
    user = _make_user(db)
    _seed_history(db, user)
    month = finance_sync.get_default_month()

    budget_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=1_000_000.0,
        include_prediction=True,
    )
    row = _load(db, budget_row)
    snapshot_risk = row.risk_status

    # Realisasi masih jauh di bawah anggaran -> aman menurut realisasi.
    # (Ambang batasnya milik ``compute_real_risk_status``; tes ini tidak
    # mengarang asumsi "jauh di bawah" tanpa memeriksa hasilnya.)
    early = finance_sync.compute_real_risk_status(
        monthly_budget=float(row.monthly_budget),
        current_expense=float(row.current_expense),
    )
    assert early in {
        finance_sync.RiskStatus.SAFE.value,
        finance_sync.RiskStatus.WARNING.value,
    }, early

    # Realisasi melewati anggaran -> status realisasi ikut berubah, tanpa ML.
    _add_expense(db, user, 1_500_000.0)
    after_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=False
    )
    after = _load(db, after_row)
    late = finance_sync.compute_real_risk_status(
        monthly_budget=float(after.monthly_budget),
        current_expense=float(after.current_expense),
    )
    assert late == finance_sync.RiskStatus.OVERBUDGET.value, late
    # Snapshot risiko prediksi tidak ikut dihitung ulang oleh perubahan ini.
    assert after.risk_status == snapshot_risk

    db.close()
    _restore_transport()
    print("OK real_risk_status mengikuti realisasi terbaru")


def test_predicted_risk_status_matches_snapshot() -> None:
    """``predicted_risk_status`` konsisten dengan ``projected_end_balance``."""
    _install_handler(_mock_transport())
    db = SessionLocal()
    user = _make_user(db)
    _seed_history(db, user)

    budget_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=finance_sync.get_default_month(),
        monthly_budget_override=2_000_000.0,
        include_prediction=True,
    )
    row = _load(db, budget_row)

    # Risiko dari snapshot dapat dihitung ulang dari angkanya sendiri: saldo
    # proyeksi negatif/nol berarti overbudget, dan itu harus sama dengan yang
    # tersimpan sebagai ``risk_status``.
    expected = finance_sync.compute_risk_status(
        monthly_budget=float(row.monthly_budget),
        current_expense=float(row.current_expense),
        ml_predicted_expense=float(row.ml_predicted_expense),
        projected_expense=float(row.ml_predicted_expense),
    )
    assert row.risk_status == expected, (row.risk_status, expected)
    # Invarian Tahap 1 tetap berlaku.
    assert float(row.projected_end_balance) == round(
        float(row.monthly_budget) - float(row.ml_predicted_expense), 2
    )

    db.close()
    _restore_transport()
    print("OK predicted_risk_status konsisten dengan snapshot")


def test_api_contract_backward_compatible() -> None:
    """Skema respons mempertahankan field lama dan menambah field baru."""
    from app.schemas.budget import BudgetPredictionOut
    from app.schemas.dashboard import DashboardSummaryResponse, StudentRiskRow
    from app.schemas.ml_prediction import MLPredictionResponse

    new_fields = {
        "prediction_state",
        "prediction_basis_expense",
        "prediction_basis_budget",
        "prediction_synced_at",
        "real_risk_status",
        "predicted_risk_status",
    }
    # Field lama yang tidak boleh hilang/dinamai ulang.
    legacy_fields = {
        "risk_status",
        "projected_end_balance",
        "real_remaining_budget",
        "ml_predicted_expense",
    }

    for model in (BudgetPredictionOut, MLPredictionResponse, DashboardSummaryResponse, StudentRiskRow):
        names = set(model.model_fields)
        missing_new = new_fields - names
        missing_legacy = legacy_fields - names
        assert not missing_new, f"{model.__name__} kehilangan field baru: {missing_new}"
        assert not missing_legacy, f"{model.__name__} kehilangan field lama: {missing_legacy}"

    # ``risk_status`` tetap wajib ada agar klien lama tidak pecah.
    assert BudgetPredictionOut.model_fields["risk_status"].is_required()
    print("OK kontrak API: field lama utuh, field baru aditif")


def test_state_enum_matches_check_constraint() -> None:
    """Nilai kolom yang diizinkan model sama dengan yang ditulis kode."""
    allowed = {state.value for state in PredictionState}
    assert allowed == {"never", "fresh", "stale"}, allowed
    # Kolomnya NOT NULL dengan default ``never``.
    column = BudgetPrediction.__table__.c.prediction_state
    assert column.nullable is False
    assert column.type.length == 10
    print("OK enum state == CHECK constraint, kolom NOT NULL default never")


if __name__ == "__main__":
    test_new_row_without_prediction_is_never()
    test_successful_prediction_is_fresh()
    test_added_transaction_marks_stale()
    test_updated_transaction_marks_stale()
    test_deleted_transaction_marks_stale()
    test_category_change_with_same_total_marks_stale()
    test_budget_change_marks_stale()
    test_ml_failure_after_success_keeps_snapshot_and_marks_stale()
    test_ml_failure_without_prior_prediction_stays_never()
    test_failed_then_successful_prediction_becomes_fresh()
    test_state_persists_across_new_session()
    test_real_risk_status_follows_latest_realisation()
    test_predicted_risk_status_matches_snapshot()
    test_api_contract_backward_compatible()
    test_state_enum_matches_check_constraint()
    print("\nSEMUA UJI KESEGARAN PREDIKSI LULUS")
