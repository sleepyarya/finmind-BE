"""Regression test Tahap 3.1 — basis tanggal proyeksi & semantik ``risk_counts``.

Dua hal yang dikunci di sini:

**A. Basis tanggal proyeksi akhir bulan.**
``as_of`` dari FinMind-ML adalah *tanggal acuan prediksi* (hari observasi
terakhir yang dipakai model), bukan tanggal target dan bukan tanggal sistem.
Karena ``predicted_total_expense_7d`` mencakup ``as_of + 1 .. as_of + 7``,
hari yang masih perlu diestimasi adalah ``last_day - as_of - 7``.

**B. Semantik ``risk_counts`` pada dashboard admin.**
``risk_counts`` mencerminkan risiko **aktual** mahasiswa (``real_risk_status``),
tidak mencampurnya dengan estimasi ML. Mahasiswa tanpa anggaran masuk
``unrated`` — bukan ``safe``. Distribusi kesegaran prediksi punya metrik sendiri
(``prediction_state_counts``).

``DATABASE_URL`` wajib diset **sebelum** ``app.database`` diimpor, dan
mengarah ke SQLite sementara. PostgreSQL FinMind tidak pernah disentuh.

Jalankan: ``python -m tests.test_projection_basis_and_risk_counts``
"""

import os
import tempfile
from datetime import date, datetime, timedelta, timezone

_TMP_DB = os.path.join(tempfile.gettempdir(), "finmind_projection_basis.db")
if os.path.exists(_TMP_DB):
    os.remove(_TMP_DB)

os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB}"
# ML tetap nonaktif: seluruh uji harus lulus tanpa memanggil layanan ML.
os.environ["ML_SERVICE_ENABLED"] = "false"
os.environ.pop("ML_SERVICE_BASE_URL", None)

import pytest  # noqa: E402

from app.database import Base, SessionLocal, engine  # noqa: E402
from app.models.budget_prediction import BudgetPrediction, PredictionState  # noqa: E402
from app.models.transaction import Transaction, TransactionType  # noqa: E402
from app.models.user import User, UserRole  # noqa: E402
from app.routers.dashboard import _build_admin_overview  # noqa: E402
from app.security import hash_password  # noqa: E402
from app.services import finance_sync  # noqa: E402
from app.services.finance_sync import (  # noqa: E402
    ML_HORIZON_DAYS,
    project_month_end_expense,
)

TARGET_MONTH = "2026-11"
LAST_DAY = date(2026, 11, 30)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module", autouse=True)
def _schema():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


@pytest.fixture()
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def _reset(db) -> None:
    db.query(Transaction).delete()
    db.query(BudgetPrediction).delete()
    db.query(User).delete()
    db.commit()


def _user(db, nim: str, nama: str, role: str = UserRole.MAHASISWA.value) -> User:
    user = User(
        nim=nim,
        nama=nama,
        password_hash=hash_password("rahasia123"),
        role=role,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def _expense(db, user: User, nominal: float, day: int = 5) -> None:
    db.add(
        Transaction(
            user_id=user.id,
            jenis=TransactionType.PENGELUARAN.value,
            kategori="Makanan & Minuman",
            nominal=nominal,
            tanggal=date(2026, 11, day),
        )
    )
    db.commit()


def _snapshot(
    db,
    user: User,
    *,
    monthly_budget: float,
    current_expense: float,
    ml_predicted_expense: float,
    prediction_state: str,
    as_of: date = date(2026, 11, 5),
    projected_7d_expense: float | None = 600_000.0,
) -> BudgetPrediction:
    """Tulis snapshot langsung, tanpa lewat ``finance_sync``."""
    projected = round(float(ml_predicted_expense), 2)
    realised = round(float(current_expense), 2)
    budget = round(float(monthly_budget), 2)
    row = BudgetPrediction(
        user_id=user.id,
        periode_bulan=TARGET_MONTH,
        monthly_budget=budget,
        current_expense=realised,
        ml_predicted_expense=projected,
        projected_7d_expense=projected_7d_expense,
        as_of_date=as_of,
        real_remaining_budget=round(budget - realised, 2),
        projected_end_balance=round(budget - projected, 2),
        risk_status=finance_sync.compute_risk_status(
            monthly_budget=budget,
            current_expense=realised,
            ml_predicted_expense=projected,
            projected_expense=projected,
        ),
        prediction_state=prediction_state,
        prediction_synced_at=datetime.now(timezone.utc) - timedelta(days=3),
        prediction_basis_expense=realised,
        prediction_basis_budget=budget,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def _row_for(summary, user: User):
    for row in summary.student_monitor:
        if row.user_id == user.id:
            return row
    raise AssertionError(f"baris monitor untuk {user.nim} tidak ditemukan")


# ---------------------------------------------------------------------------
# A. Basis tanggal proyeksi
# ---------------------------------------------------------------------------
def test_as_of_is_prediction_reference_not_system_date() -> None:
    """``as_of`` = hari observasi terakhir; horizon 7 hari mulai ``as_of + 1``.

    Deterministik: seluruh tanggal dipatok, tidak memakai ``date.today()``.
    """
    # 5 Nov -> sisa 25 hari; 7 hari sudah dicakup proyeksi -> 18 hari tambahan.
    # Laju 700.000/7 = 100.000/hari -> 1.000.000 + 100.000*18 = 2.800.000.
    assert project_month_end_expense(
        current_expense=1_000_000.0,
        projected_7d_expense=700_000.0,
        as_of=date(2026, 11, 5),
        last_day_of_month=LAST_DAY,
    ) == 2_800_000.0

    # 24 Nov -> sisa 6 hari, seluruhnya tercakup horizon 7 hari.
    # Tidak ada hari tambahan: estimasi = realisasi (tidak double-count).
    assert project_month_end_expense(
        current_expense=1_000_000.0,
        projected_7d_expense=700_000.0,
        as_of=date(2026, 11, 24),
        last_day_of_month=LAST_DAY,
    ) == 1_000_000.0
    print("OK as_of = tanggal acuan prediksi, horizon 7 hari tidak dihitung dua kali")


def test_november_snapshot_uses_november_basis() -> None:
    """Snapshot tanggal 5 November dihitung dengan basis 5 November.

    Nilainya harus sama berapa pun tanggal sistem saat fungsi dipanggil —
    tidak ada ketergantungan pada jam mesin.
    """
    results = {
        project_month_end_expense(
            current_expense=1_072_000.0,
            projected_7d_expense=700_000.0,
            as_of=date(2026, 11, 5),
            last_day_of_month=LAST_DAY,
        )
        for _ in range(3)
    }
    assert results == {2_872_000.0}, results

    # Basis yang berbeda menghasilkan angka yang berbeda: bukti bahwa tanggal
    # acuan benar-benar dipakai, bukan diabaikan.
    other = project_month_end_expense(
        current_expense=1_072_000.0,
        projected_7d_expense=700_000.0,
        as_of=date(2026, 11, 12),
        last_day_of_month=LAST_DAY,
    )
    assert other == 2_172_000.0, other
    assert other != results.pop()
    print("OK snapshot 5 Nov memakai basis 5 Nov (deterministik)")


def test_historical_month_returns_realisation_untouched() -> None:
    """``as_of`` melewati akhir bulan -> estimasi = realisasi, bukan proyeksi."""
    assert project_month_end_expense(
        current_expense=900_000.0,
        projected_7d_expense=700_000.0,
        as_of=date(2026, 12, 3),
        last_day_of_month=LAST_DAY,
    ) == 900_000.0
    print("OK periode lampau: estimasi = realisasi apa adanya")


def test_missing_as_of_never_invents_a_date() -> None:
    """Tanpa ``as_of`` atau tanpa proyeksi, realisasi dipakai apa adanya."""
    assert project_month_end_expense(750_000.0, 700_000.0, None, LAST_DAY) == 750_000.0
    assert (
        project_month_end_expense(750_000.0, None, date(2026, 11, 5), LAST_DAY)
        == 750_000.0
    )
    print("OK tanpa as_of/proyeksi: realisasi apa adanya, tidak mengarang tanggal")


def test_sync_keeps_ml_as_of_and_stored_projection(db) -> None:
    """``sync_budget_and_prediction`` tidak menimpa ``as_of`` snapshot lama.

    ML nonaktif, jadi tidak ada snapshot baru; yang diuji adalah bahwa baris
    yang sudah punya snapshot **tidak** ditimpa dan ``as_of_date`` lamanya
    tetap utuh meskipun dashboard dibuka lagi.
    """
    _reset(db)
    mhs = _user(db, "2210512101", "Snapshot November")
    _expense(db, mhs, 1_072_000.0)
    row = _snapshot(
        db,
        mhs,
        monthly_budget=2_000_000.0,
        current_expense=1_072_000.0,
        ml_predicted_expense=1_872_000.0,
        prediction_state=PredictionState.FRESH.value,
        as_of=date(2026, 11, 5),
    )

    # Buka dashboard periode November: guard harus menahan penulisan prediksi.
    finance_sync.build_dashboard_summary(
        db=db, user_id=mhs.id, target_month=TARGET_MONTH
    )

    db.refresh(row)
    assert row.as_of_date == date(2026, 11, 5), row.as_of_date
    assert float(row.ml_predicted_expense) == 1_872_000.0, (
        "snapshot tidak boleh tertimpa realisasi"
    )
    assert float(row.projected_7d_expense) == 600_000.0, (
        "proyeksi 7 hari tersimpan tidak boleh dihapus"
    )
    assert row.prediction_state == PredictionState.STALE.value
    print("OK as_of snapshot dipertahankan; proyeksi tersimpan tidak terhapus")


def test_opening_december_does_not_change_november_snapshot(db) -> None:
    """Membuka dashboard Desember tidak mengubah snapshot November."""
    _reset(db)
    mhs = _user(db, "2210512102", "Lintas Bulan")
    _expense(db, mhs, 1_072_000.0)
    row = _snapshot(
        db,
        mhs,
        monthly_budget=2_000_000.0,
        current_expense=1_072_000.0,
        ml_predicted_expense=1_872_000.0,
        prediction_state=PredictionState.FRESH.value,
        as_of=date(2026, 11, 5),
    )
    baseline = (
        float(row.ml_predicted_expense),
        float(row.projected_end_balance),
        float(row.projected_7d_expense),
        row.as_of_date,
    )

    # Periode berikutnya dibuka. Tidak ada transaksi Desember, jadi realisasi 0.
    finance_sync.build_dashboard_summary(
        db=db, user_id=mhs.id, target_month="2026-12"
    )

    db.refresh(row)
    assert (
        float(row.ml_predicted_expense),
        float(row.projected_end_balance),
        float(row.projected_7d_expense),
        row.as_of_date,
    ) == baseline, "snapshot November berubah hanya karena Desember dibuka"
    print("OK membuka dashboard Desember tidak mengubah snapshot November")


def test_current_month_projection_uses_reference_date() -> None:
    """Prediksi bulan berjalan memakai tanggal acuan, bukan tanggal sistem."""
    expected = project_month_end_expense(
        current_expense=1_072_000.0,
        projected_7d_expense=700_000.0,
        as_of=date(2026, 11, 5),
        last_day_of_month=LAST_DAY,
    )
    # Sisa 25 hari - 7 hari horizon = 18 hari * 100.000 = 1.800.000.
    assert expected == 2_872_000.0, expected
    assert ML_HORIZON_DAYS == 7
    print("OK prediksi bulan berjalan memakai tanggal acuan (bukan hari ini)")


# ---------------------------------------------------------------------------
# B. Semantik risk_counts
# ---------------------------------------------------------------------------
def test_never_with_actual_warning_counts_as_warning(db) -> None:
    """NEVER + risiko aktual warning -> ``warning``, bukan ``unrated``."""
    _reset(db)
    mhs = _user(db, "2210512201", "Never Warning")
    # Anggaran 1.000.000, realisasi 850.000 (85%) -> warning menurut realisasi.
    _expense(db, mhs, 850_000.0)
    _snapshot(
        db,
        mhs,
        monthly_budget=1_000_000.0,
        current_expense=850_000.0,
        ml_predicted_expense=850_000.0,
        prediction_state=PredictionState.NEVER.value,
        projected_7d_expense=None,
    )

    summary = _build_admin_overview(db=db, target_month=TARGET_MONTH)
    row = _row_for(summary, mhs)

    assert row.prediction_state == PredictionState.NEVER.value
    assert row.real_risk_status == "warning"
    assert summary.risk_counts["warning"] == 1, summary.risk_counts
    assert summary.risk_counts["unrated"] == 0, "NEVER bukan alasan unrated"
    print("OK NEVER + realisasi warning -> warning (bukan unrated)")


def test_never_with_actual_safe_counts_as_safe(db) -> None:
    """NEVER + risiko aktual safe -> ``safe`` (punya dasar perhitungan)."""
    _reset(db)
    mhs = _user(db, "2210512202", "Never Safe")
    # Anggaran 1.000.000, realisasi 150.000 (15%) -> safe.
    _expense(db, mhs, 150_000.0)
    _snapshot(
        db,
        mhs,
        monthly_budget=1_000_000.0,
        current_expense=150_000.0,
        ml_predicted_expense=150_000.0,
        prediction_state=PredictionState.NEVER.value,
        projected_7d_expense=None,
    )

    summary = _build_admin_overview(db=db, target_month=TARGET_MONTH)
    row = _row_for(summary, mhs)

    assert row.prediction_state == PredictionState.NEVER.value
    assert row.real_risk_status == "safe"
    assert summary.risk_counts["safe"] == 1, summary.risk_counts
    assert summary.risk_counts["unrated"] == 0
    print("OK NEVER + realisasi safe -> safe (punya dasar perhitungan)")


def test_stale_with_actual_overbudget_counts_as_overbudget(db) -> None:
    """STALE + risiko aktual overbudget -> ``overbudget``.

    Snapshot prediksi sengaja dibuat terlihat aman (estimasi < anggaran) supaya
    terbukti bahwa bucket **tidak** diambil dari angka prediksi.
    """
    _reset(db)
    mhs = _user(db, "2210512203", "Stale Overbudget")
    # Anggaran 1.000.000, realisasi 1.200.000 -> overbudget menurut realisasi.
    _expense(db, mhs, 1_200_000.0)
    _snapshot(
        db,
        mhs,
        monthly_budget=1_000_000.0,
        current_expense=1_200_000.0,
        # Estimasi snapshot rendah (optimistis) -> risiko prediksi bukan
        # overbudget. Bucket harus tetap overbudget dari realisasi.
        ml_predicted_expense=900_000.0,
        prediction_state=PredictionState.STALE.value,
    )

    summary = _build_admin_overview(db=db, target_month=TARGET_MONTH)
    row = _row_for(summary, mhs)

    assert row.prediction_state == PredictionState.STALE.value
    assert row.real_risk_status == "overbudget"
    assert summary.risk_counts["overbudget"] == 1, summary.risk_counts
    assert summary.risk_counts["safe"] == 0, "prediksi optimistis tidak boleh aman"
    print("OK STALE + realisasi overbudget -> overbudget (prediksi tidak menimpa)")


def test_fresh_counts_by_actual_risk(db) -> None:
    """FRESH dihitung dari risiko aktual untuk ringkasan risiko utama."""
    _reset(db)
    mhs = _user(db, "2210512204", "Fresh Overbudget")
    _expense(db, mhs, 1_500_000.0)
    _snapshot(
        db,
        mhs,
        monthly_budget=1_000_000.0,
        current_expense=1_500_000.0,
        ml_predicted_expense=1_100_000.0,
        prediction_state=PredictionState.FRESH.value,
    )

    summary = _build_admin_overview(db=db, target_month=TARGET_MONTH)
    row = _row_for(summary, mhs)

    assert row.prediction_state == PredictionState.FRESH.value
    assert summary.risk_counts["overbudget"] == 1, summary.risk_counts
    assert summary.prediction_state_counts["fresh"] == 1
    print("OK FRESH dihitung dari risiko aktual")


def test_without_budget_is_unrated_not_safe(db) -> None:
    """Tanpa dasar perhitungan (anggaran 0) -> ``unrated``, bukan ``safe``."""
    _reset(db)
    mhs = _user(db, "2210512205", "Tanpa Dasar")
    _expense(db, mhs, 400_000.0)

    summary = _build_admin_overview(db=db, target_month=TARGET_MONTH)
    row = _row_for(summary, mhs)

    assert row.monthly_budget == 0.0
    assert summary.risk_counts["unrated"] == 1, summary.risk_counts
    assert summary.risk_counts["safe"] == 0
    assert summary.risk_counts["warning"] == 0
    assert summary.risk_counts["overbudget"] == 0
    print("OK tanpa anggaran -> unrated (bukan safe/warning)")


def test_counts_sum_matches_student_total(db) -> None:
    """Jumlah seluruh bucket == jumlah mahasiswa; state_counts pun konsisten."""
    _reset(db)
    cases = [
        ("2210512301", 850_000.0, 1_000_000.0, PredictionState.NEVER.value),
        ("2210512302", 150_000.0, 1_000_000.0, PredictionState.NEVER.value),
        ("2210512303", 1_200_000.0, 1_000_000.0, PredictionState.STALE.value),
        ("2210512304", 1_500_000.0, 1_000_000.0, PredictionState.FRESH.value),
    ]
    for nim, expense, budget, state in cases:
        user = _user(db, nim, f"Mhs {nim}")
        _expense(db, user, expense)
        _snapshot(
            db,
            user,
            monthly_budget=budget,
            current_expense=expense,
            ml_predicted_expense=expense,
            prediction_state=state,
        )
    # Satu mahasiswa tanpa anggaran sama sekali (tidak punya baris snapshot).
    _user(db, "2210512305", "Mhs Tanpa Baris")

    summary = _build_admin_overview(db=db, target_month=TARGET_MONTH)

    total_risk = sum(summary.risk_counts.values())
    total_states = sum(summary.prediction_state_counts.values())
    assert total_risk == summary.total_mahasiswa, (
        total_risk,
        summary.total_mahasiswa,
    )
    assert total_states == summary.total_mahasiswa, (
        total_states,
        summary.total_mahasiswa,
    )

    # Tidak ada bucket tak dikenal.
    assert set(summary.risk_counts) == {"safe", "warning", "overbudget", "unrated"}
    assert set(summary.prediction_state_counts) == {"never", "fresh", "stale"}

    # Rincian yang diharapkan dari fixture di atas.
    assert summary.risk_counts == {
        "safe": 1,
        "warning": 1,
        "overbudget": 2,
        "unrated": 1,
    }, summary.risk_counts
    assert summary.prediction_state_counts == {
        "never": 3,  # dua NEVER + satu tanpa baris
        "fresh": 1,
        "stale": 1,
    }, summary.prediction_state_counts
    print("OK jumlah risk_counts & prediction_state_counts konsisten")


def test_prediction_risk_is_separate_metric(db) -> None:
    """Risiko prediksi tetap tersedia terpisah, tidak dicampur ke risk_counts."""
    _reset(db)
    mhs = _user(db, "2210512401", "Dua Risiko")
    _expense(db, mhs, 300_000.0)
    _snapshot(
        db,
        mhs,
        monthly_budget=1_000_000.0,
        current_expense=300_000.0,
        # Estimasi snapshot tinggi -> risiko prediksi overbudget,
        # sementara realisasi baru 30% -> risiko aktual safe.
        ml_predicted_expense=1_100_000.0,
        prediction_state=PredictionState.STALE.value,
    )

    summary = _build_admin_overview(db=db, target_month=TARGET_MONTH)
    row = _row_for(summary, mhs)

    assert row.real_risk_status == "safe"
    assert row.predicted_risk_status == "overbudget"
    assert summary.risk_counts["safe"] == 1, "risk_counts memakai risiko aktual"
    assert summary.risk_counts["overbudget"] == 0, "risiko prediksi tidak masuk sini"
    print("OK risiko prediksi terpisah dari risk_counts")


def test_ml_still_disabled() -> None:
    """ML harus tetap nonaktif selama seluruh uji ini berjalan."""
    from app.config import settings

    assert settings.ML_SERVICE_ENABLED is False
    print("OK ML_SERVICE_ENABLED tetap false")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "--no-header"]))
