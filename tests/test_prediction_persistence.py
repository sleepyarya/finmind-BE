"""Regression test untuk bug persistensi prediksi (temuan P0).

Latar belakang: ``sync_budget_and_prediction(include_prediction=False)`` dipanggil
di seluruh jalur tulis transaksi (create/update/delete). Dulu fungsi ini tetap
menulis **seluruh** kolom prediksi dengan ``None`` dan
``model_status="ML_DISABLED"``, sehingga setiap perubahan transaksi menghapus
proyeksi ML yang baru saja disimpan.

Berkas ini mengunci perilaku yang benar:

- ``include_prediction=True``  -> kolom prediksi diperbarui dari hasil ML.
- ``include_prediction=False`` -> hanya kolom realisasi/anggaran yang diperbarui;
  seluruh kolom prediksi dipertahankan apa adanya.
- Baris baru dengan ``include_prediction=False`` tetap valid (semua kolom
  prediksi ``nullable``, ``ml_predicted_expense`` memakai default ``0``).

``DATABASE_URL`` harus diset **sebelum** ``app.database`` diimpor, karena
engine dibuat saat modul dimuat.

Jalankan: ``python -m tests.test_prediction_persistence``
"""

import os
import tempfile
from datetime import date, timedelta

_TMP_DB = os.path.join(tempfile.gettempdir(), "finmind_prediction_persistence.db")
if os.path.exists(_TMP_DB):
    os.remove(_TMP_DB)
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB}"
os.environ["ML_SERVICE_ENABLED"] = "true"
os.environ["ML_SERVICE_BASE_URL"] = "http://127.0.0.1:8001"

import httpx  # noqa: E402

from app.database import Base, SessionLocal, engine  # noqa: E402
from app.models.budget_prediction import BudgetPrediction  # noqa: E402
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

#: Seluruh kolom prediksi yang **tidak boleh** berubah saat
#: ``include_prediction=False``.
PREDICTION_COLUMNS = (
    "ml_predicted_expense",
    "projected_7d_expense",
    "lower_bound",
    "upper_bound",
    "tolerance",
    "model_status",
    "usage_warning",
    "as_of_date",
    "history_days",
    "transaction_count",
    "amounts_consistent",
    "level",
    "level_rule",
    "rules_version",
)

_ORIGINAL_CLIENT = httpx.Client


def _mock_transport(status_code: int = 200):
    def handler(request: httpx.Request) -> httpx.Response:
        import copy
        import json

        sent = json.loads(request.content.decode("utf-8"))
        if status_code != 200:
            return httpx.Response(status_code, json={"detail": "gagal"})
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
    nim = f"2210512{db.query(User).count() + 1:03d}"
    user = User(nim=nim, nama="Budi", password_hash="x", role="mahasiswa")
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def _add_expense(db, user: User, nominal: float, days_ago: int = 1) -> Transaction:
    """Tambahkan satu pengeluaran pada bulan berjalan."""
    first_day = date.today().replace(day=1)
    tanggal = max(first_day, date.today() - timedelta(days=days_ago))
    tx = Transaction(
        user_id=user.id,
        kategori="Makanan & Minuman",
        nominal=nominal,
        tanggal=tanggal,
        jenis=TransactionType.PENGELUARAN.value,
    )
    db.add(tx)
    db.commit()
    db.refresh(tx)
    return tx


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


def _snapshot(budget_row: BudgetPrediction) -> dict:
    """Ambil nilai seluruh kolom prediksi untuk dibandingkan sebelum/sesudah."""
    return {column: getattr(budget_row, column) for column in PREDICTION_COLUMNS}


def _refresh(db, budget_row: BudgetPrediction) -> BudgetPrediction:
    """Baca ulang dari database agar yang diuji adalah nilai tersimpan."""
    db.expire_all()
    return (
        db.query(BudgetPrediction)
        .filter(BudgetPrediction.id == budget_row.id)
        .one()
    )


def test_true_persists_prediction() -> None:
    """``include_prediction=True`` harus menyimpan seluruh hasil ML."""
    _install_handler(_mock_transport())
    db = SessionLocal()
    user = _make_user(db)
    _seed_history(db, user)

    budget_row, view, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=finance_sync.get_default_month(),
        monthly_budget_override=2_000_000.0,
        include_prediction=True,
    )
    row = _refresh(db, budget_row)

    assert row.model_status == finance_sync.MODEL_STATUS_OK, row.model_status
    assert float(row.projected_7d_expense) == 700000.0
    assert float(row.lower_bound) == 650000.0
    assert float(row.upper_bound) == 760000.0
    assert float(row.tolerance) == 127223.14
    assert row.usage_warning and "toleransi" in row.usage_warning
    assert row.level == "SEJALAN_DENGAN_RATA_RATA_28D"
    assert row.level_rule == "Bandingkan proyeksi 7 hari dengan laju 28 hari."
    assert row.rules_version == "1.0.0"
    assert row.history_days == 60
    assert row.transaction_count == 6
    assert row.amounts_consistent is True
    assert row.as_of_date is not None
    assert view.available is True

    db.close()
    print("OK true: prediksi tersimpan lengkap")


def test_false_preserves_every_prediction_column() -> None:
    """``include_prediction=False`` tidak boleh menyentuh satu pun kolom prediksi."""
    _install_handler(_mock_transport())
    db = SessionLocal()
    user = _make_user(db)
    _seed_history(db, user)

    month = finance_sync.get_default_month()

    # 1. Simpan prediksi yang sah.
    first_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=2_000_000.0,
        include_prediction=True,
    )
    before = _snapshot(_refresh(db, first_row))
    assert before["projected_7d_expense"] is not None
    assert before["lower_bound"] is not None
    assert before["upper_bound"] is not None
    assert before["tolerance"] is not None
    assert before["model_status"] == finance_sync.MODEL_STATUS_OK

    # 2. Realisasi bertambah, lalu sinkronkan tanpa memanggil ML.
    _add_expense(db, user, 125_000.0, days_ago=1)
    second_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        include_prediction=False,
    )
    row = _refresh(db, second_row)
    after = _snapshot(row)

    # 3. Seluruh kolom prediksi identik dengan sebelumnya.
    for column in PREDICTION_COLUMNS:
        assert after[column] == before[column], (
            f"kolom prediksi {column!r} berubah: {before[column]!r} -> {after[column]!r}"
        )

    # 4. Secara eksplisit: bukan None dan bukan ML_DISABLED.
    assert after["projected_7d_expense"] is not None
    assert float(after["projected_7d_expense"]) == 700000.0
    assert float(after["lower_bound"]) == 650000.0
    assert float(after["upper_bound"]) == 760000.0
    assert float(after["tolerance"]) == 127223.14
    assert after["model_status"] == finance_sync.MODEL_STATUS_OK
    assert after["model_status"] != finance_sync.MODEL_STATUS_DISABLED

    # 5. Kolom realisasi tetap diperbarui.
    assert float(row.current_expense) >= 125_000.0
    assert float(row.monthly_budget) == 2_000_000.0

    db.close()


def test_new_row_without_prediction_is_valid() -> None:
    """Baris baru + ``include_prediction=False`` harus valid, tanpa status menyesatkan."""
    _install_handler(_mock_transport())
    db = SessionLocal()
    user = _make_user(db)
    _seed_history(db, user)

    month = finance_sync.get_default_month()
    assert (
        db.query(BudgetPrediction)
        .filter(
            BudgetPrediction.user_id == user.id,
            BudgetPrediction.periode_bulan == month,
        )
        .first()
        is None
    ), "prasyarat: baris anggaran belum ada"

    budget_row, view, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=1_500_000.0,
        include_prediction=False,
    )
    row = _refresh(db, budget_row)

    # Kolom NOT NULL tetap terisi sehingga INSERT tidak gagal.
    assert float(row.monthly_budget) == 1_500_000.0
    assert float(row.current_expense) > 0
    assert float(row.ml_predicted_expense) == float(row.current_expense)
    assert row.risk_status in {"safe", "warning", "overbudget"}

    # Kolom prediksi nullable dan memang belum ada nilainya.
    assert row.projected_7d_expense is None
    assert row.lower_bound is None
    assert row.upper_bound is None
    assert row.tolerance is None
    assert row.level is None
    assert row.level_rule is None
    assert row.rules_version is None
    assert row.usage_warning is None

    # Prediksi belum pernah diminta: ML_DISABLED di sini benar dan bukan
    # menimpa hasil yang ada. View juga tidak mengaku punya angka.
    assert row.model_status == finance_sync.MODEL_STATUS_DISABLED
    assert view.available is False
    assert view.predicted_7d_expense is None

    db.close()
    print("OK row baru: insert valid, kolom prediksi NULL, status ML_DISABLED")


def test_repeated_false_calls_are_idempotent() -> None:
    """Jalur tulis boleh memanggil berkali-kali tanpa menggerus prediksi."""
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
    before = _snapshot(_refresh(db, first_row))

    for _ in range(5):
        finance_sync.sync_budget_and_prediction(
            db=db,
            user_id=user.id,
            target_month=month,
            include_prediction=False,
        )

    after = _snapshot(_refresh(db, first_row))
    assert after == before, "pemanggilan berulang mengubah kolom prediksi"

    db.close()
    print("OK idempoten: 5x include_prediction=False tidak mengubah prediksi")



def test_write_paths_create_update_delete_preserve_prediction() -> None:
    """Simulasi jalur nyata: create -> update -> delete transaksi."""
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
    before = _snapshot(_refresh(db, first_row))
    assert before["model_status"] == finance_sync.MODEL_STATUS_OK

    # --- CREATE: pola app/routers/transactions.py:232 ---
    tx = _add_expense(db, user, 50_000.0, days_ago=1)
    finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=False
    )
    assert _snapshot(_refresh(db, first_row)) == before, "CREATE menghapus prediksi"

    # --- UPDATE: pola transactions.py:291 ---
    tx.nominal = 75_000.0
    db.commit()
    finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=False
    )
    assert _snapshot(_refresh(db, first_row)) == before, "UPDATE menghapus prediksi"

    # --- DELETE: pola transactions.py:325 ---
    db.delete(tx)
    db.commit()
    finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=False
    )
    assert _snapshot(_refresh(db, first_row)) == before, "DELETE menghapus prediksi"

    db.close()
    print("OK jalur tulis: create/update/delete mempertahankan prediksi")


def test_budget_override_preserves_prediction() -> None:
    """``web_upsert_budget`` (budgets.py:93) hanya boleh mengubah anggaran."""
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
    before = _snapshot(_refresh(db, first_row))

    row_after, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=3_500_000.0,
        include_prediction=False,
    )
    row = _refresh(db, row_after)

    assert float(row.monthly_budget) == 3_500_000.0
    assert _snapshot(row) == before, "upsert anggaran menghapus prediksi"

    db.close()
    print("OK upsert anggaran: monthly_budget berubah, prediksi tetap")


def test_failure_after_success_keeps_old_prediction() -> None:
    """``include_prediction=False`` tetap mempertahankan proyeksi walau ML mati."""
    db = SessionLocal()
    user = _make_user(db)
    _seed_history(db, user)

    month = finance_sync.get_default_month()

    # Prediksi sah lebih dulu.
    _install_handler(_mock_transport(200))
    first_row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=2_000_000.0,
        include_prediction=True,
    )
    before = _snapshot(_refresh(db, first_row))

    # ML mati, tetapi jalur tulis tidak meminta prediksi.
    _install_handler(_mock_transport(503))
    row_after, _, _ = finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=False
    )
    assert _snapshot(_refresh(db, row_after)) == before, (
        "ML mati + include_prediction=False menghapus prediksi lama"
    )

    db.close()
    print("OK 503 + include_prediction=False: prediksi lama utuh")


def test_projected_balance_matches_prediction_snapshot() -> None:
    """``projected_end_balance`` wajib sama dengan ``anggaran - ml_predicted_expense``.

    Inilah invarian yang dulu rusak: saldo proyeksi dihitung ulang tiap jalur
    tulis dari **anggaran sekarang** dengan **estimasi tersimpan**, sehingga dua
    kolom bercerita berbeda tentang hal yang sama.
    """
    _install_handler(_mock_transport())
    db = SessionLocal()
    user = _make_user(db)
    _seed_history(db, user)

    month = finance_sync.get_default_month()
    row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=2_000_000.0,
        include_prediction=True,
    )
    row = _refresh(db, row)

    budget = float(row.monthly_budget)
    estimated = float(row.ml_predicted_expense)
    assert float(row.projected_end_balance) == round(budget - estimated, 2), (
        float(row.projected_end_balance),
        round(budget - estimated, 2),
    )

    db.close()
    print("OK saldo proyeksi == anggaran - estimasi (snapshot konsisten)")


def test_risk_status_matches_stored_prediction() -> None:
    """``risk_status`` harus diturunkan dari **estimasi tersimpan**, bukan hitung ulang.

    Dulu risiko dihitung dari realisasi baru + estimasi lama, sehingga bisa
    melaporkan ``overbudget`` padahal prediksinya sudah tidak sinkron.
    """
    _install_handler(_mock_transport())
    db = SessionLocal()
    user = _make_user(db)
    _seed_history(db, user)

    month = finance_sync.get_default_month()
    row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=2_000_000.0,
        include_prediction=True,
    )
    row = _refresh(db, row)

    estimated = float(row.ml_predicted_expense)
    expected = finance_sync.compute_risk_status(
        monthly_budget=float(row.monthly_budget),
        current_expense=float(row.current_expense),
        ml_predicted_expense=estimated,
        projected_expense=estimated,
    )
    assert row.risk_status == expected, (row.risk_status, expected)

    db.close()
    print(f"OK risiko prediksi konsisten dengan snapshot ({expected})")


def test_transaction_does_not_rewrite_prediction_derived_values() -> None:
    """Transaksi baru tanpa ML tidak boleh menggeser saldo/risiko proyeksi."""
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
    first = _refresh(db, first_row)
    before = _snapshot(first)
    before_balance = float(first.projected_end_balance)
    before_risk = first.risk_status
    before_expense = float(first.current_expense)

    _add_expense(db, user, 250_000.0, days_ago=0)
    db.commit()

    row_after, _, _ = finance_sync.sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=month, include_prediction=False
    )
    row = _refresh(db, row_after)

    # Realisasi wajib ikut transaksi terbaru...
    assert float(row.current_expense) > before_expense
    assert float(row.real_remaining_budget) == round(
        float(row.monthly_budget) - float(row.current_expense), 2
    )
    # ...tetapi snapshot prediksi tidak boleh tersentuh.
    assert _snapshot(row) == before, "transaksi mengubah kolom prediksi"
    assert float(row.projected_end_balance) == before_balance
    assert row.risk_status == before_risk

    db.close()
    print("OK transaksi: realisasi segar, snapshot prediksi beku")


def test_budget_change_does_not_recompute_prediction_snapshot() -> None:
    """Menaikkan anggaran tanpa ML tidak boleh 'memperbaiki' saldo proyeksi.

    Snapshot prediksi terikat pada anggaran saat prediksi dibuat. Menghitung
    ulang dengan anggaran baru akan menyamarkan perubahan anggaran seolah-olah
    prediksi ikut diperbarui.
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
    first = _refresh(db, first_row)
    before = _snapshot(first)
    before_balance = float(first.projected_end_balance)
    before_risk = first.risk_status

    row_after, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=3_500_000.0,
        include_prediction=False,
    )
    row = _refresh(db, row_after)

    assert float(row.monthly_budget) == 3_500_000.0
    assert _snapshot(row) == before, "perubahan anggaran menulis ulang prediksi"
    assert float(row.projected_end_balance) == before_balance, (
        "saldo proyeksi dihitung ulang dengan anggaran baru"
    )
    assert row.risk_status == before_risk, (
        "risiko prediksi dihitung ulang dengan anggaran baru"
    )
    # Saldo realisasi tetap mengikuti anggaran terbaru — inilah yang segar.
    assert float(row.real_remaining_budget) == round(
        3_500_000.0 - float(row.current_expense), 2
    )

    db.close()
    print("OK anggaran berubah: snapshot prediksi tetap, saldo realisasi segar")


def test_new_row_derived_values_are_valid() -> None:
    """Baris baru tanpa prediksi tetap punya saldo & risiko yang masuk akal."""
    db = SessionLocal()
    user = _make_user(db)
    _add_expense(db, user, 100_000.0, days_ago=0)
    db.commit()

    month = finance_sync.get_default_month()
    row, _, _ = finance_sync.sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=month,
        monthly_budget_override=1_000_000.0,
        include_prediction=False,
    )
    row = _refresh(db, row)

    # Tanpa proyeksi 7 hari, ``project_month_end_expense`` mengembalikan
    # realisasi apa adanya (bukan nol) — perilaku lama yang dipertahankan.
    current = float(row.current_expense)
    assert float(row.ml_predicted_expense) == current, (
        float(row.ml_predicted_expense),
        current,
    )
    assert row.model_status == finance_sync.MODEL_STATUS_DISABLED
    # Saldo proyeksi = anggaran - estimasi, tetap konsisten dengan invarian.
    assert float(row.projected_end_balance) == round(1_000_000.0 - current, 2)
    assert row.risk_status == finance_sync.compute_risk_status(
        monthly_budget=1_000_000.0,
        current_expense=current,
        ml_predicted_expense=current,
        projected_expense=current,
    )
    assert float(row.real_remaining_budget) == round(
        1_000_000.0 - float(row.current_expense), 2
    )

    db.close()
    print("OK baris baru tanpa prediksi: saldo & risiko tetap valid")


if __name__ == "__main__":
    test_true_persists_prediction()
    test_false_preserves_every_prediction_column()
    test_new_row_without_prediction_is_valid()
    test_repeated_false_calls_are_idempotent()
    test_write_paths_create_update_delete_preserve_prediction()
    test_budget_override_preserves_prediction()
    test_failure_after_success_keeps_old_prediction()
    test_projected_balance_matches_prediction_snapshot()
    test_risk_status_matches_stored_prediction()
    test_transaction_does_not_rewrite_prediction_derived_values()
    test_budget_change_does_not_recompute_prediction_snapshot()
    test_new_row_derived_values_are_valid()
    print("\nSEMUA UJI REGRESI PERSISTENSI PREDIKSI LULUS")

    print("OK false: 14 kolom prediksi dipertahankan, realisasi diperbarui")
