"""Regression test untuk Dashboard Web (mahasiswa & admin) pasca Tahap 2.7.

Yang dikunci di sini adalah **kejujuran angka**, bukan tampilan:

1. Admin memakai ``ml_predicted_expense`` apa adanya dari snapshot, bukan
   ``max(realisasi, prediksi)``. Nilai prediksi admin harus identik dengan
   dashboard mahasiswa untuk mahasiswa & periode yang sama.
2. ``projected_end_balance`` dibaca dari kolom tersimpan, bukan dihitung ulang
   dengan anggaran terbaru.
3. ``real_risk_status`` (realisasi) terpisah dari ``predicted_risk_status``
   (snapshot prediksi) dan boleh berbeda.
4. Status ``never`` / ``fresh`` / ``stale`` tampil di kedua dashboard.
5. Mahasiswa tanpa anggaran tidak boleh dianggap otomatis aman.
6. Dashboard tetap render saat ``ML_SERVICE_ENABLED=false``.
7. Otorisasi admin/mahasiswa tetap benar.

``DATABASE_URL`` wajib diset **sebelum** ``app.database`` diimpor, dan
mengarah ke SQLite sementara di ``tempfile.gettempdir()`` -- PostgreSQL FinMind
tidak pernah disentuh.

Jalankan: ``python -m tests.test_dashboard_web``
"""

import os
import tempfile
from datetime import date, datetime, timedelta, timezone

_TMP_DB = os.path.join(tempfile.gettempdir(), "finmind_dashboard_web.db")
if os.path.exists(_TMP_DB):
    os.remove(_TMP_DB)

os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB}"
# ML tetap nonaktif: dashboard harus utuh tanpa memanggil layanan ML.
os.environ["ML_SERVICE_ENABLED"] = "false"
os.environ.pop("ML_SERVICE_BASE_URL", None)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.config import settings  # noqa: E402
from app.database import Base, SessionLocal, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.models.budget_prediction import BudgetPrediction, PredictionState  # noqa: E402
from app.models.transaction import Transaction, TransactionType  # noqa: E402
from app.models.user import User, UserRole  # noqa: E402
from app.routers.dashboard import _build_admin_overview  # noqa: E402
from app.security import create_access_token, hash_password  # noqa: E402
from app.templating import templates  # noqa: E402

TARGET_MONTH = "2026-11"
#: Tanggal acuan snapshot prediksi pada fixture (di dalam periode target).
FIRST_DAY = date(2026, 11, 5)


# ---------------------------------------------------------------------------
# Fixtures & helper
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module", autouse=True)
def _schema():
    """Bangun skema bersih di SQLite sementara, lalu bersihkan setelah selesai."""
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


def _reset_tables(db) -> None:
    db.query(Transaction).delete()
    db.query(BudgetPrediction).delete()
    db.query(User).delete()
    db.commit()


def _make_user(db, nim: str, nama: str, role: str = UserRole.MAHASISWA.value) -> User:
    user = User(
        nim=nim,
        # Email adalah kredensial login, jadi setiap akun uji wajib punya.
        email=f"{nim.strip().lower()}@finmind.app",
        nama=nama,
        password_hash=hash_password("rahasia123"),
        role=role,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def _make_admin(db) -> User:
    existing = db.query(User).filter(User.role == UserRole.ADMIN.value).first()
    if existing:
        return existing
    return _make_user(db, "admin001", "Admin FinMind", UserRole.ADMIN.value)


def _make_expense(db, user: User, nominal: float, day: int = 5) -> None:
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


def _make_prediction(
    db,
    user: User,
    *,
    monthly_budget: float,
    current_expense: float,
    ml_predicted_expense: float,
    projected_end_balance: float,
    real_remaining_budget: float,
    risk_status: str,
    prediction_state: str,
    synced_days_ago: int | None = 0,
    basis_expense: float | None = None,
    basis_budget: float | None = None,
    projected_7d_expense: float | None = None,
    as_of_date: date | None = None,
) -> BudgetPrediction:
    """Simpan snapshot prediksi apa adanya, tanpa lewat ``finance_sync``.

    ``finance_sync.sync_budget_and_prediction`` dipanggil pada setiap render
    dashboard dan **selalu** menulis ulang ``ml_predicted_expense``. Untuk
    menguji "dashboard menampilkan nilai tersimpan", snapshot harus ditulis
    langsung ke tabel seperti yang dilakukan migrasi/backfill.
    """
    synced_at = (
        datetime.now(timezone.utc) - timedelta(days=synced_days_ago)
        if synced_days_ago is not None
        else None
    )
    row = BudgetPrediction(
        user_id=user.id,
        periode_bulan=TARGET_MONTH,
        monthly_budget=monthly_budget,
        current_expense=current_expense,
        ml_predicted_expense=ml_predicted_expense,
        projected_7d_expense=projected_7d_expense,
        as_of_date=as_of_date or FIRST_DAY,
        real_remaining_budget=real_remaining_budget,
        projected_end_balance=projected_end_balance,
        risk_status=risk_status,
        prediction_state=prediction_state,
        prediction_synced_at=synced_at,
        prediction_basis_expense=(
            current_expense if basis_expense is None else basis_expense
        ),
        prediction_basis_budget=(
            monthly_budget if basis_budget is None else basis_budget
        ),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def _client_for(user: User) -> TestClient:
    client = TestClient(app)
    token = create_access_token(subject=user.nim, role=user.role, user_id=user.id)
    client.cookies.set(settings.AUTH_COOKIE_NAME, token)
    return client


def _row_for(summary, user: User):
    for row in summary.student_monitor:
        if row.user_id == user.id:
            return row
    raise AssertionError(f"baris monitor untuk {user.nim} tidak ditemukan")


def _dump_student_summary(db, user: User) -> dict:
    from app.services.finance_sync import build_dashboard_summary

    return build_dashboard_summary(
        db=db, user_id=user.id, target_month=TARGET_MONTH
    )


# ---------------------------------------------------------------------------
# 1. Admin memakai snapshot prediksi asli (bukan max(realisasi, prediksi))
# ---------------------------------------------------------------------------
def test_admin_uses_stored_prediction_not_max(db) -> None:
    """Realisasi > prediksi: ``ml_predicted_expense`` tetap nilai snapshot."""
    _reset_tables(db)
    mhs = _make_user(db, "2210512001", "Budi")
    _make_expense(db, mhs, 1_500_000.0)
    _make_prediction(
        db,
        mhs,
        monthly_budget=2_000_000.0,
        current_expense=1_500_000.0,
        ml_predicted_expense=1_200_000.0,  # snapshot < realisasi
        projected_end_balance=800_000.0,
        real_remaining_budget=500_000.0,
        risk_status="warning",
        prediction_state=PredictionState.FRESH.value,
    )

    summary = _build_admin_overview(db=db, target_month=TARGET_MONTH)
    row = _row_for(summary, mhs)

    assert row.ml_predicted_expense == 1_200_000.0, (
        "prediksi ML tidak boleh ditimpa realisasi (max())"
    )
    assert row.current_expense == 1_500_000.0, "realisasi harus apa adanya"
    assert row.real_remaining_budget == 500_000.0, "sisa = anggaran - realisasi"
    print("OK admin: ml_predicted_expense memakai snapshot, bukan max()")


# ---------------------------------------------------------------------------
# 2. Nilai prediksi admin == dashboard mahasiswa
# ---------------------------------------------------------------------------
def test_admin_prediction_matches_student_dashboard(db) -> None:
    _reset_tables(db)
    mhs = _make_user(db, "2210512002", "Sari")
    _make_expense(db, mhs, 900_000.0)
    _make_prediction(
        db,
        mhs,
        monthly_budget=2_000_000.0,
        current_expense=900_000.0,
        ml_predicted_expense=1_150_000.0,
        projected_end_balance=250_000.0,
        real_remaining_budget=1_100_000.0,
        risk_status="safe",
        prediction_state=PredictionState.FRESH.value,
        projected_7d_expense=520_000.0,
    )

    admin_row = _row_for(_build_admin_overview(db=db, target_month=TARGET_MONTH), mhs)
    student = _dump_student_summary(db, mhs)

    # Angka admin dan mahasiswa harus berasal dari snapshot yang sama.
    assert admin_row.ml_predicted_expense == 1_150_000.0
    assert student["ml_predicted_expense"] == admin_row.ml_predicted_expense, (
        "dashboard mahasiswa & admin wajib menampilkan prediksi yang identik"
    )
    assert (
        student["projected_end_balance"] == admin_row.projected_end_balance
    ), "proyeksi akhir juga wajib identik"

    html = _client_for(mhs).get(
        f"/mahasiswa/dashboard?target_month={TARGET_MONTH}"
    ).text
    assert "Rp 1.150.000" in html, (
        "angka prediksi di dashboard mahasiswa harus sama dengan snapshot"
    )
    print("OK konsistensi: prediksi admin == prediksi dashboard mahasiswa")


# ---------------------------------------------------------------------------
# 3. projected_end_balance memakai nilai tersimpan
# ---------------------------------------------------------------------------
def test_projected_end_balance_uses_stored_snapshot(db) -> None:
    """Anggaran dinaikkan setelah snapshot: proyeksi akhir tidak dihitung ulang."""
    _reset_tables(db)
    mhs = _make_user(db, "2210512003", "Tono")
    _make_expense(db, mhs, 500_000.0)
    _make_prediction(
        db,
        mhs,
        monthly_budget=1_000_000.0,
        current_expense=500_000.0,
        ml_predicted_expense=1_100_000.0,
        projected_end_balance=-100_000.0,  # snapshot: 1.000.000 - 1.100.000
        real_remaining_budget=500_000.0,
        risk_status="overbudget",
        prediction_state=PredictionState.STALE.value,
        synced_days_ago=5,
        basis_budget=1_000_000.0,
    )
    # Anggaran naik setelah snapshot: 1.000.000 -> 3.000.000.
    stored = (
        db.query(BudgetPrediction).filter(BudgetPrediction.user_id == mhs.id).one()
    )
    stored.monthly_budget = 3_000_000.0
    stored.real_remaining_budget = 2_500_000.0
    db.commit()

    summary = _build_admin_overview(db=db, target_month=TARGET_MONTH)
    monitor = _row_for(summary, mhs)

    assert monitor.projected_end_balance == -100_000.0, (
        "proyeksi akhir harus nilai snapshot, bukan anggaran terbaru - prediksi"
    )
    assert monitor.real_remaining_budget == 2_500_000.0
    assert monitor.ml_predicted_expense == 1_100_000.0
    assert monitor.prediction_state == PredictionState.STALE.value
    print("OK snapshot: projected_end_balance tidak dihitung ulang")


# ---------------------------------------------------------------------------
# 4. Risiko aktual berbeda dari risiko prediksi
# ---------------------------------------------------------------------------
def test_real_risk_differs_from_predicted_risk(db) -> None:
    """Realisasi aman, snapshot prediksi overbudget."""
    _reset_tables(db)
    mhs = _make_user(db, "2210512004", "Rina")
    _make_expense(db, mhs, 300_000.0)
    _make_prediction(
        db,
        mhs,
        monthly_budget=2_000_000.0,
        current_expense=300_000.0,
        ml_predicted_expense=2_500_000.0,
        projected_end_balance=-500_000.0,
        real_remaining_budget=1_700_000.0,
        risk_status="overbudget",  # risiko snapshot prediksi
        prediction_state=PredictionState.STALE.value,
        synced_days_ago=9,
    )

    monitor = _row_for(_build_admin_overview(db=db, target_month=TARGET_MONTH), mhs)

    assert monitor.real_risk_status == "safe", "realisasi 15% -> aman"
    assert monitor.predicted_risk_status == "overbudget", (
        "risiko snapshot prediksi tetap overbudget"
    )
    assert monitor.real_risk_status != monitor.predicted_risk_status
    print("OK risiko: realisasi (safe) != prediksi (overbudget)")


# ---------------------------------------------------------------------------
# 5. NEVER tampil dengan benar
# ---------------------------------------------------------------------------
def test_never_state_admin_and_template(db) -> None:
    _reset_tables(db)
    mhs = _make_user(db, "2210512005", "Dewi")
    _make_expense(db, mhs, 250_000.0)
    # Tanpa BudgetPrediction sama sekali: baris belum pernah ada.

    monitor = _row_for(_build_admin_overview(db=db, target_month=TARGET_MONTH), mhs)

    assert monitor.prediction_state == PredictionState.NEVER.value
    assert monitor.current_expense == 250_000.0, "realisasi tetap tampil"
    assert monitor.monthly_budget == 0.0
    assert monitor.prediction_synced_at is None

    html = _client_for(mhs).get(
        f"/mahasiswa/dashboard?target_month={TARGET_MONTH}"
    ).text
    assert "Belum Ada Prediksi" in html, "status NEVER wajib berlabel jelas"
    assert "belum pernah" in html.lower(), (
        "NEVER harus menyatakan bahwa belum ada prediksi, bukan menampilkan 0"
    )
    # Prediksi tidak boleh dikarang: tidak ada "Risiko Proyeksi" bernilai.
    assert "Risiko Proyeksi" in html
    assert "Rp 0" not in html.split("Risiko Proyeksi")[1][:600], (
        "NEVER tidak boleh menampilkan angka prediksi palsu"
    )

    admin_html = _client_for(_make_admin(db)).get(
        f"/admin/dashboard?target_month={TARGET_MONTH}"
    ).text
    assert "never" in admin_html.lower()
    print("OK NEVER: realisasi tampil, prediksi tidak dikarang")


# ---------------------------------------------------------------------------
# 6. FRESH tampil dengan benar
# ---------------------------------------------------------------------------
def test_fresh_state_admin_and_template(db) -> None:
    """FRESH: badge hijau + waktu sinkronisasi, angka snapshot apa adanya."""
    _reset_tables(db)
    mhs = _make_user(db, "2210512006", "Agus")
    _make_expense(db, mhs, 700_000.0)
    _make_prediction(
        db,
        mhs,
        monthly_budget=2_000_000.0,
        current_expense=700_000.0,
        ml_predicted_expense=1_300_000.0,
        projected_end_balance=600_000.0,
        real_remaining_budget=1_300_000.0,
        risk_status="safe",
        prediction_state=PredictionState.FRESH.value,
        projected_7d_expense=600_000.0,
    )

    monitor = _row_for(_build_admin_overview(db=db, target_month=TARGET_MONTH), mhs)
    assert monitor.prediction_state == PredictionState.FRESH.value
    assert monitor.prediction_synced_at is not None
    assert monitor.ml_predicted_expense == 1_300_000.0

    # Render langsung template agar state FRESH yang tersimpan diuji apa adanya
    # (lihat test_dashboard_read_does_not_overwrite_snapshot untuk alasan).
    summary = _dump_student_summary(db, mhs)
    html = templates.env.get_template("mahasiswa/dashboard.html").render(
        app_name="FinMind",
        user=mhs,
        active_page="dashboard",
        target_month=TARGET_MONTH,
        summary={**summary, "prediction_state": PredictionState.FRESH.value},
        categories=[],
        today_iso="2026-11-05",
        ml_enabled=False,
        flash_msg=None,
        flash_err=None,
    )
    assert "Prediksi Terbaru" in html, "badge FRESH wajib hijau & berlabel"
    assert "Prediksi Belum Diperbarui" not in html
    assert "Rp 1.300.000" in html, "angka snapshot tampil apa adanya"
    print("OK FRESH: badge 'Prediksi Terbaru' + waktu sinkronisasi tampil")


# ---------------------------------------------------------------------------
# 6b. Membaca dashboard tidak boleh menimpa snapshot prediksi
# ---------------------------------------------------------------------------
def test_dashboard_read_does_not_overwrite_snapshot(db) -> None:
    """Bug nyata: membuka dashboard menimpa ``ml_predicted_expense``.

    ``sync_budget_and_prediction`` memakai ``as_of = date.today()`` dan
    ``project_month_end_expense`` mengembalikan **realisasi apa adanya** ketika
    ``as_of`` sudah melewati akhir bulan target. Untuk periode lampau itu berarti
    estimasi model tertimpa realisasi hanya karena halaman dibuka, sehingga
    dashboard mahasiswa dan admin menampilkan angka yang berbeda.
    """
    _reset_tables(db)
    mhs = _make_user(db, "2210512017", "Snapshot Aman")
    _make_expense(db, mhs, 900_000.0)
    _make_prediction(
        db,
        mhs,
        monthly_budget=2_000_000.0,
        current_expense=900_000.0,
        ml_predicted_expense=1_150_000.0,
        projected_end_balance=250_000.0,
        real_remaining_budget=1_100_000.0,
        risk_status="safe",
        prediction_state=PredictionState.FRESH.value,
        projected_7d_expense=520_000.0,
    )

    before = _dump_student_summary(db, mhs)
    assert before["ml_predicted_expense"] == 1_150_000.0, (
        "snapshot awal harus terbaca apa adanya"
    )

    # Buka halaman: inilah yang dulu menimpa snapshot.
    assert _client_for(mhs).get(
        f"/mahasiswa/dashboard?target_month={TARGET_MONTH}"
    ).status_code == 200

    stored = (
        db.query(BudgetPrediction).filter(BudgetPrediction.user_id == mhs.id).one()
    )
    assert float(stored.ml_predicted_expense) == 1_150_000.0, (
        "membuka dashboard tidak boleh menimpa estimasi ML dengan realisasi"
    )
    assert float(stored.projected_7d_expense) == 520_000.0, (
        "proyeksi 7 hari tersimpan juga tidak boleh dihapus"
    )
    print("OK snapshot aman: render dashboard tidak menimpa angka prediksi")


# ---------------------------------------------------------------------------
# 7. STALE tampil dengan benar
# ---------------------------------------------------------------------------
def test_stale_state_admin_and_template(db) -> None:
    _reset_tables(db)
    mhs = _make_user(db, "2210512007", "Lina")
    _make_expense(db, mhs, 400_000.0)
    _make_prediction(
        db,
        mhs,
        monthly_budget=2_000_000.0,
        current_expense=400_000.0,
        ml_predicted_expense=1_500_000.0,
        projected_end_balance=500_000.0,
        real_remaining_budget=1_600_000.0,
        risk_status="warning",
        prediction_state=PredictionState.STALE.value,
        synced_days_ago=12,
        projected_7d_expense=480_000.0,
    )

    monitor = _row_for(_build_admin_overview(db=db, target_month=TARGET_MONTH), mhs)
    assert monitor.prediction_state == PredictionState.STALE.value

    html = _client_for(mhs).get(
        f"/mahasiswa/dashboard?target_month={TARGET_MONTH}"
    ).text
    assert "Prediksi Belum Diperbarui" in html, "banner STALE wajib tampil"
    assert "Prediksi Terbaru" not in html
    assert "Rp 1.500.000" in html, "angka snapshot dipertahankan (dengan label basi)"
    assert "angka basi" in html.lower(), "angka lama wajib dilabeli basi"
    assert "Risiko Realisasi" in html, "risiko realisasi jadi informasi utama"
    print("OK STALE: banner peringatan + snapshot lama tetap berlabel basi")


# ---------------------------------------------------------------------------
# 8. Mahasiswa tanpa anggaran tidak otomatis aman
# ---------------------------------------------------------------------------
def test_no_budget_is_not_counted_as_safe(db) -> None:
    _reset_tables(db)
    mhs = _make_user(db, "2210512008", "Tanpa Anggaran")
    _make_expense(db, mhs, 150_000.0)

    summary = _build_admin_overview(db=db, target_month=TARGET_MONTH)
    monitor = _row_for(summary, mhs)

    assert monitor.monthly_budget == 0.0
    assert monitor.real_risk_status == "warning", (
        "belanja tanpa anggaran tidak boleh dianggap aman"
    )
    assert monitor.prediction_state == PredictionState.NEVER.value

    # ``risk_counts`` kini memakai risiko AKTUAL dan menambahkan ``unrated``.
    # Mahasiswa tanpa anggaran tidak punya dasar pembanding, jadi masuk
    # ``unrated`` meski ``real_risk_status``-nya ``warning`` (belanja tanpa
    # anggaran tidak boleh dianggap aman).
    assert set(summary.risk_counts) == {
        "safe",
        "warning",
        "overbudget",
        "unrated",
    }
    assert summary.risk_counts["unrated"] == 1
    assert summary.risk_counts["safe"] == 0, "tanpa anggaran bukan safe"
    print("OK tanpa anggaran: masuk unrated (bukan safe), realisasi tetap dinilai warning")


# ---------------------------------------------------------------------------
# 9. Admin dashboard menampilkan agregat dengan benar
# ---------------------------------------------------------------------------
def test_admin_dashboard_aggregates(db) -> None:
    _reset_tables(db)
    mhs_a = _make_user(db, "2210512009", "Ani")
    mhs_b = _make_user(db, "2210512010", "Bayu")
    _make_admin(db)

    _make_expense(db, mhs_a, 400_000.0)
    _make_expense(db, mhs_b, 600_000.0)
    _make_prediction(
        db,
        mhs_a,
        monthly_budget=1_500_000.0,
        current_expense=400_000.0,
        ml_predicted_expense=900_000.0,
        projected_end_balance=600_000.0,
        real_remaining_budget=1_100_000.0,
        risk_status="safe",
        prediction_state=PredictionState.FRESH.value,
    )

    summary = _build_admin_overview(db=db, target_month=TARGET_MONTH)

    assert summary.total_mahasiswa == 2
    assert summary.total_admin == 1
    assert summary.total_transactions_month == 2
    assert summary.total_budget_month == 1_500_000.0, (
        "total anggaran hanya menjumlah baris yang benar-benar punya anggaran"
    )
    assert summary.total_expense_month == 1_000_000.0, (
        "total pengeluaran aktual = seluruh realisasi mahasiswa"
    )
    assert summary.total_real_remaining_month == 500_000.0, (
        "total sisa = total anggaran - total realisasi"
    )

    html = _client_for(_make_admin(db)).get(
        f"/admin/dashboard?target_month={TARGET_MONTH}"
    ).text
    assert "Total Anggaran Bulan Ini" in html
    assert "Total Pengeluaran Aktual" in html
    assert "Total Sisa Anggaran" in html
    print("OK agregat admin: mahasiswa, transaksi, anggaran, realisasi, sisa")


# ---------------------------------------------------------------------------
# 10. Dashboard tetap render saat ML nonaktif
# ---------------------------------------------------------------------------
def test_dashboard_renders_with_ml_disabled(db) -> None:
    _reset_tables(db)
    assert settings.ML_SERVICE_ENABLED is False, "ML harus tetap nonaktif"

    mhs = _make_user(db, "2210512011", "ML Off")
    _make_expense(db, mhs, 200_000.0)

    response = _client_for(mhs).get(
        f"/mahasiswa/dashboard?target_month={TARGET_MONTH}"
    )
    assert response.status_code == 200
    html = response.text
    assert "Rp 200.000" in html, "realisasi tetap tampil walau ML nonaktif"
    assert "Belum Ada Prediksi" in html
    # Tombol yang pasti gagal karena ML nonaktif tidak boleh tampil aktif.
    assert "/mahasiswa/predictions/run" not in html, (
        "tombol Perbarui Prediksi tidak boleh aktif saat ML nonaktif"
    )
    assert "nonaktif" in html.lower()
    print("OK ML nonaktif: dashboard utuh, tombol prediksi tidak menyesatkan")


# ---------------------------------------------------------------------------
# 11. Otorisasi admin & mahasiswa tetap benar
# ---------------------------------------------------------------------------
def test_authorization_is_preserved(db) -> None:
    _reset_tables(db)
    mhs = _make_user(db, "2210512012", "Mahasiswa")
    admin = _make_admin(db)

    # Tanpa kredensial: dialihkan ke /login, bukan 500.
    anon_resp = TestClient(app).get("/mahasiswa/dashboard", follow_redirects=False)
    assert anon_resp.status_code in (302, 303, 307)
    assert "/login" in anon_resp.headers.get("location", "")

    # Mahasiswa membuka dashboard admin -> dialihkan ke dashboard mahasiswa.
    mhs_resp = _client_for(mhs).get("/admin/dashboard", follow_redirects=False)
    assert mhs_resp.status_code in (302, 303, 307)
    assert "/mahasiswa/dashboard" in mhs_resp.headers.get("location", "")

    # Admin membuka dashboard mahasiswa -> dialihkan ke dashboard admin.
    admin_resp = _client_for(admin).get(
        "/mahasiswa/dashboard", follow_redirects=False
    )
    assert admin_resp.status_code in (302, 303, 307)
    assert "/admin/dashboard" in admin_resp.headers.get("location", "")

    # Masing-masing tetap dapat membuka halamannya sendiri.
    assert _client_for(mhs).get("/mahasiswa/dashboard").status_code == 200
    assert _client_for(admin).get("/admin/dashboard").status_code == 200
    print("OK otorisasi: redirect peran & halaman sendiri tetap berfungsi")


# ---------------------------------------------------------------------------
# 12. Tidak ada UndefinedColumn / ValidationError
# ---------------------------------------------------------------------------
def test_no_undefined_column_or_validation_error(db) -> None:
    """Membaca kolom baru + validasi skema tidak boleh melempar error."""
    _reset_tables(db)
    mhs = _make_user(db, "2210512013", "Kolom Baru")
    _make_prediction(
        db,
        mhs,
        monthly_budget=1_000_000.0,
        current_expense=100_000.0,
        ml_predicted_expense=400_000.0,
        projected_end_balance=600_000.0,
        real_remaining_budget=900_000.0,
        risk_status="safe",
        prediction_state=PredictionState.FRESH.value,
    )

    stored = (
        db.query(BudgetPrediction).filter(BudgetPrediction.user_id == mhs.id).one()
    )
    # Empat kolom hasil migrasi 001 harus terbaca.
    assert stored.prediction_state == PredictionState.FRESH.value
    assert float(stored.prediction_basis_expense) == 100_000.0
    assert float(stored.prediction_basis_budget) == 1_000_000.0
    assert stored.prediction_synced_at is not None

    summary = _build_admin_overview(db=db, target_month=TARGET_MONTH)
    payload = summary.model_dump()
    assert payload["student_monitor"][0]["prediction_state"] == "fresh"

    for field in (
        "total_budget_month",
        "total_expense_month",
        "total_real_remaining_month",
    ):
        assert field in payload, f"{field} belum diekspos di respons admin"

    response = _client_for(_make_admin(db)).get(
        f"/api/dashboard/admin/summary?target_month={TARGET_MONTH}"
    )
    assert response.status_code == 200, response.text
    print("OK kolom baru: terbaca tanpa UndefinedColumn/ValidationError")


# ---------------------------------------------------------------------------
# Render langsung template admin untuk kasus campuran state
# ---------------------------------------------------------------------------
def test_admin_template_renders_mixed_states(db) -> None:
    _reset_tables(db)
    fresh = _make_user(db, "2210512014", "Fresh")
    stale = _make_user(db, "2210512015", "Stale")
    never = _make_user(db, "2210512016", "Never")

    _make_expense(db, fresh, 100_000.0)
    _make_expense(db, stale, 200_000.0)
    _make_expense(db, never, 50_000.0)

    _make_prediction(
        db,
        fresh,
        monthly_budget=1_000_000.0,
        current_expense=100_000.0,
        ml_predicted_expense=500_000.0,
        projected_end_balance=500_000.0,
        real_remaining_budget=900_000.0,
        risk_status="safe",
        prediction_state=PredictionState.FRESH.value,
    )
    _make_prediction(
        db,
        stale,
        monthly_budget=1_000_000.0,
        current_expense=200_000.0,
        ml_predicted_expense=1_200_000.0,
        projected_end_balance=-200_000.0,
        real_remaining_budget=800_000.0,
        risk_status="overbudget",
        prediction_state=PredictionState.STALE.value,
        synced_days_ago=20,
    )

    summary = _build_admin_overview(db=db, target_month=TARGET_MONTH)
    admin = _make_admin(db)
    html = templates.env.get_template("admin/dashboard.html").render(
        app_name="FinMind",
        user=admin,
        active_page="admin_dashboard",
        target_month=TARGET_MONTH,
        admin_summary=summary,
        all_users=[fresh, stale, never, admin],
        flash_msg=None,
        flash_err=None,
    )

    assert "2210512014" in html and "2210512015" in html and "2210512016" in html
    assert "fresh" in html and "stale" in html and "never" in html
    assert "None" not in html, "nilai None tidak boleh bocor ke HTML admin"
    print("OK template admin: campuran fresh/stale/never render bersih")


# ---------------------------------------------------------------------------
# 13. Tabel monitoring admin memakai email (kredensial login), bukan NIM
# ---------------------------------------------------------------------------
def test_admin_monitor_shows_login_email(db) -> None:
    """Kolom identitas pada tabel admin harus email.

    Pendaftaran akun memakai email, jadi tabel monitoring yang hanya menampilkan
    NIM menyembunyikan identitas yang benar-benar dipakai pengguna untuk masuk.
    """
    _reset_tables(db)
    mhs = _make_user(db, "2210512018", "Email Login")

    summary = _build_admin_overview(db=db, target_month=TARGET_MONTH)
    row = _row_for(summary, mhs)

    assert row.email == "2210512018@finmind.app", row.email
    assert row.nim == "2210512018", "NIM tetap tersimpan sebagai identitas akademik"

    html = _client_for(_make_admin(db)).get(
        f"/admin/dashboard?target_month={TARGET_MONTH}"
    ).text
    assert "2210512018@finmind.app" in html, "email login wajib tampil di tabel admin"
    assert "Nama Lengkap" in html and 'name="email"' in html, (
        "form tambah akun harus meminta email"
    )
    print("OK tabel admin: email login tampil, NIM tetap tersimpan")


# ---------------------------------------------------------------------------
# 14. Ringkasan dashboard: transaction_count dari realisasi, bukan audit ML
# ---------------------------------------------------------------------------
def test_dashboard_transaction_count_from_realisation(db) -> None:
    """``transaction_count`` harus menghitung transaksi pengeluaran bulan itu.

    Sebelumnya nilainya diambil dari audit payload FinMind-ML, sehingga menjadi
    0 saat ML nonaktif / riwayat kurang / layanan mati — padahal realisasinya
    ada dan ``current_expense`` terisi. Klien memakainya untuk memastikan
    transaksi baru benar-benar tercatat.
    """
    from app.services.finance_sync import build_dashboard_summary

    _reset_tables(db)
    mhs = _make_user(db, "2210512019", "Hitung Transaksi")

    empty = build_dashboard_summary(
        db=db, user_id=mhs.id, target_month=TARGET_MONTH
    )
    assert empty["transaction_count"] == 0, empty["transaction_count"]

    _make_expense(db, mhs, 40_000.0, day=6)
    _make_expense(db, mhs, 60_000.0, day=7)
    # Pemasukan tidak ikut dihitung sebagai transaksi pengeluaran.
    db.add(
        Transaction(
            user_id=mhs.id,
            jenis=TransactionType.PEMASUKAN.value,
            kategori="Beasiswa",
            nominal=1_000_000.0,
            tanggal=date(2026, 11, 8),
        )
    )
    db.commit()

    filled = build_dashboard_summary(
        db=db, user_id=mhs.id, target_month=TARGET_MONTH
    )
    assert filled["transaction_count"] == 2, filled["transaction_count"]
    assert filled["current_expense"] == 100_000.0, filled["current_expense"]
    print("OK dashboard: transaction_count mengikuti realisasi, bukan audit ML")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
