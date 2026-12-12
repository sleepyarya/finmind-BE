"""Test fitur Analisis Pola Konsumsi (statistik deskriptif, bukan ML).

Yang dijaga di sini:

**A. Kebenaran perhitungan.** Total, rata-rata, median, simpangan baku,
distribusi kategori, frekuensi, bucket nominal, pola waktu, dan momentum diuji
dengan angka yang dihitung tangan -- bukan sekadar "tidak error".

**B. Isolasi data.** Transaksi pengguna lain, transaksi ``pemasukan``, dan
transaksi di luar periode **tidak boleh** ikut terhitung.

**C. Kejujuran saat data tidak ada.** Tanpa transaksi, endpoint tetap 200,
``sample_size_sufficient=false``, dan satu-satunya indikator adalah ``NO_DATA``
(tidak ada pola palsu).

**D. Kontrak respons.** Tidak ada kunci ``clusters``/``centroid``/``silhouette``/
``iterations``, karena fitur ini bukan K-Means.

``DATABASE_URL`` wajib diset **sebelum** ``app.database`` diimpor dan mengarah ke
SQLite sementara. PostgreSQL FinMind tidak pernah disentuh.

Jalankan: ``python -m tests.test_spending_pattern``
"""

import os
import tempfile
from datetime import date

_TMP_DB = os.path.join(tempfile.gettempdir(), "finmind_spending_pattern.db")
if os.path.exists(_TMP_DB):
    os.remove(_TMP_DB)

os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB}"
# ML tetap nonaktif: analisis ini tidak boleh memanggil layanan ML sama sekali.
os.environ["ML_SERVICE_ENABLED"] = "false"
os.environ.pop("ML_SERVICE_BASE_URL", None)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import app.models  # noqa: E402,F401 - daftarkan seluruh model pada Base.metadata
from app.database import Base, SessionLocal, engine  # noqa: E402
from app.main import app as fastapi_app  # noqa: E402
from app.models.transaction import Transaction, TransactionType  # noqa: E402
from app.models.user import User, UserRole  # noqa: E402
from app.security import create_access_token, hash_password  # noqa: E402
from app.services import spending_pattern as sp  # noqa: E402

#: Bulan uji dipatok agar tidak ada hasil yang bergantung pada jam mesin.
TARGET_MONTH = "2026-11"
PREVIOUS_MONTH = "2026-10"
#: ``today`` dipatok setelah bulan target supaya ``days_elapsed`` = 30 penuh.
FROZEN_TODAY = date(2026, 12, 5)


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
    db.query(User).delete()
    db.commit()


@pytest.fixture()
def client():
    with TestClient(fastapi_app) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# Helper data
# ---------------------------------------------------------------------------
def _user(db, email: str, nama: str = "Mahasiswa Uji") -> User:
    user = User(
        email=email,
        nama=nama,
        password_hash=hash_password("rahasia123"),
        role=UserRole.MAHASISWA.value,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def _tx(
    db,
    user: User,
    nominal: float,
    *,
    day: int = 5,
    month: str = TARGET_MONTH,
    kategori: str = "Makanan & Minuman",
    jenis: str = TransactionType.PENGELUARAN.value,
) -> Transaction:
    year, month_number = (int(part) for part in month.split("-"))
    row = Transaction(
        user_id=user.id,
        jenis=jenis,
        kategori=kategori,
        nominal=nominal,
        tanggal=date(year, month_number, day),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def _build(db, user: User) -> dict:
    """Panggil service dengan tanggal acuan yang dipatok."""
    return sp.build_spending_pattern(db, user.id, TARGET_MONTH, today=FROZEN_TODAY)


def _codes(payload: dict) -> list[str]:
    return [indicator["code"] for indicator in payload["indicators"]]


def _auth(user: User) -> dict[str, str]:
    token = create_access_token(
        subject=user.nim or user.email or "", role=user.role, user_id=user.id
    )
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------------------
# A. Ringkasan: total, rata-rata, median, simpangan baku
# ---------------------------------------------------------------------------
def test_summary_totals_and_averages(db) -> None:
    """Total/rata-rata/median/simpangan baku dihitung dari transaksi nyata."""
    _reset(db)
    user = _user(db, "ringkasan@finmind.test")
    for nominal in (10_000, 20_000, 30_000, 40_000):
        _tx(db, user, nominal)

    summary = _build(db, user)["summary"]

    assert summary["total_expense"] == 100_000.0
    assert summary["transaction_count"] == 4
    assert summary["avg_per_transaction"] == 25_000.0
    assert summary["median_transaction"] == 25_000.0
    assert summary["max_transaction"] == 40_000.0
    assert summary["min_transaction"] == 10_000.0
    # statistics.stdev([10k,20k,30k,40k]) = 12909.9444...
    assert summary["std_dev_transaction"] == 12_909.94
    # Keempat transaksi jatuh pada tanggal yang sama (default day=5).
    assert summary["active_days"] == 1
    assert summary["avg_per_active_day"] == 100_000.0
    # November punya 30 hari dan sudah berlalu -> pembagi 30.
    assert summary["avg_per_day"] == round(100_000 / 30, 2)


def test_single_transaction_has_zero_std_dev(db) -> None:
    """Satu transaksi: simpangan baku 0 (bukan error pembagian nol)."""
    _reset(db)
    user = _user(db, "satu@finmind.test")
    _tx(db, user, 50_000)

    payload = _build(db, user)

    assert payload["summary"]["std_dev_transaction"] == 0.0
    assert payload["summary"]["avg_per_transaction"] == 50_000.0
    assert payload["sample_size_sufficient"] is False
    # Sampel < MIN_SAMPLE_FOR_OUTLIERS -> tidak ada anomali, tetapi ada alasannya.
    assert payload["outliers"] == []
    assert payload["outliers_note"] is not None


def test_income_is_not_counted_as_expense(db) -> None:
    """Pemasukan hanya jadi pembanding; tidak menambah total pengeluaran."""
    _reset(db)
    user = _user(db, "pemasukan@finmind.test")
    _tx(db, user, 100_000, kategori="Makanan")
    _tx(
        db, user, 5_000_000, kategori="Gaji", jenis=TransactionType.PEMASUKAN.value
    )

    summary = _build(db, user)["summary"]

    assert summary["total_expense"] == 100_000.0
    assert summary["transaction_count"] == 1
    assert summary["total_income"] == 5_000_000.0
    assert summary["expense_share_of_income"] == 0.02


def test_expense_share_is_null_without_income(db) -> None:
    """Pemasukan 0 -> rasio ``None``, bukan 1.0 atau pembagian nol."""
    _reset(db)
    user = _user(db, "tanpa-pemasukan@finmind.test")
    _tx(db, user, 75_000)

    summary = _build(db, user)["summary"]

    assert summary["total_income"] == 0.0
    assert summary["expense_share_of_income"] is None


def test_transactions_outside_period_are_excluded(db) -> None:
    """Batas tanggal inklusif: transaksi bulan lain tidak boleh ikut."""
    _reset(db)
    user = _user(db, "periode@finmind.test")
    _tx(db, user, 100_000, day=1)
    _tx(db, user, 100_000, day=30)
    _tx(db, user, 999_000, month=PREVIOUS_MONTH, day=15)
    _tx(db, user, 999_000, month="2026-12", day=1)

    summary = _build(db, user)["summary"]

    assert summary["total_expense"] == 200_000.0
    assert summary["transaction_count"] == 2


# ---------------------------------------------------------------------------
# B. Distribusi kategori & frekuensi
# ---------------------------------------------------------------------------
def test_category_distribution_totals_shares_and_frequency(db) -> None:
    """Total, persentase, dan frekuensi per kategori sesuai hitungan tangan."""
    _reset(db)
    user = _user(db, "kategori@finmind.test")
    _tx(db, user, 50_000, kategori="Makanan")
    _tx(db, user, 30_000, kategori="Makanan")
    _tx(db, user, 20_000, kategori="Transportasi")

    payload = _build(db, user)
    distribution = payload["category_distribution"]

    assert [row["kategori"] for row in distribution] == ["Makanan", "Transportasi"]

    makanan, transportasi = distribution
    assert makanan["rank"] == 1
    assert makanan["total"] == 80_000.0
    assert makanan["share_percent"] == 80.0
    assert makanan["transaction_count"] == 2
    assert makanan["avg_nominal"] == 40_000.0
    assert makanan["max_nominal"] == 50_000.0

    assert transportasi["rank"] == 2
    assert transportasi["total"] == 20_000.0
    assert transportasi["share_percent"] == 20.0
    assert transportasi["transaction_count"] == 1

    # top_category adalah baris peringkat pertama.
    assert payload["top_category"]["kategori"] == "Makanan"


def test_category_shares_sum_to_one_hundred(db) -> None:
    """Persentase seluruh kategori berjumlah 100% (toleransi pembulatan)."""
    _reset(db)
    user = _user(db, "share@finmind.test")
    for kategori, nominal in (
        ("Makanan", 33_333),
        ("Transportasi", 33_333),
        ("Hiburan", 33_334),
    ):
        _tx(db, user, nominal, kategori=kategori)

    distribution = _build(db, user)["category_distribution"]

    total_share = sum(row["share_percent"] for row in distribution)
    assert abs(total_share - 100.0) < 0.05


def test_missing_category_becomes_tanpa_kategori(db) -> None:
    """Kategori kosong dikelompokkan sebagai 'Tanpa Kategori', bukan error."""
    _reset(db)
    user = _user(db, "tanpa-kategori@finmind.test")
    # Kolom kategori NOT NULL di model, jadi yang mungkin adalah string kosong.
    _tx(db, user, 15_000, kategori="   ")
    _tx(db, user, 15_000, kategori="")

    distribution = _build(db, user)["category_distribution"]

    assert len(distribution) == 1
    assert distribution[0]["kategori"] == sp.UNCATEGORIZED_LABEL
    assert distribution[0]["total"] == 30_000.0
    assert distribution[0]["transaction_count"] == 2


# ---------------------------------------------------------------------------
# C. Bucket nominal & batasnya
# ---------------------------------------------------------------------------
def test_bucket_boundaries_are_inclusive(db) -> None:
    """25.000 masuk ``mikro``; 25.001 masuk ``menengah``; 100.001 masuk ``besar``."""
    _reset(db)
    user = _user(db, "bucket@finmind.test")
    _tx(db, user, 25_000)      # tepat batas atas mikro
    _tx(db, user, 25_001)      # satu rupiah di atas -> menengah
    _tx(db, user, 100_000)     # tepat batas atas menengah
    _tx(db, user, 100_001)     # satu rupiah di atas -> besar

    buckets = {row["key"]: row for row in _build(db, user)["amount_buckets"]}

    assert buckets["mikro"]["count"] == 1
    assert buckets["menengah"]["count"] == 2
    assert buckets["besar"]["count"] == 1

    assert buckets["mikro"]["total"] == 25_000.0
    assert buckets["menengah"]["total"] == 125_001.0
    assert buckets["besar"]["total"] == 100_001.0


def test_all_three_buckets_always_present(db) -> None:
    """Bucket kosong tetap dikirim agar klien dapat menggambar ketiganya."""
    _reset(db)
    user = _user(db, "bucket-kosong@finmind.test")
    _tx(db, user, 10_000)

    buckets = _build(db, user)["amount_buckets"]

    assert [row["key"] for row in buckets] == ["mikro", "menengah", "besar"]
    assert buckets[1]["count"] == 0
    assert buckets[1]["total"] == 0.0
    assert buckets[1]["avg_nominal"] == 0.0
    assert buckets[1]["sample_kategori"] == []


def test_buckets_definition_matches_constants(db) -> None:
    """Definisi bucket di respons identik dengan konstanta service."""
    _reset(db)
    user = _user(db, "definisi@finmind.test")
    _tx(db, user, 10_000)

    definitions = _build(db, user)["buckets_definition"]

    assert definitions == [bucket.as_definition() for bucket in sp.SPENDING_BUCKETS]
    assert definitions[0]["max_nominal"] == 25_000.0
    assert definitions[1]["min_nominal"] == 25_000.0
    assert definitions[2]["max_nominal"] is None


# ---------------------------------------------------------------------------
# D. Pola waktu
# ---------------------------------------------------------------------------
def test_weekday_series_always_has_seven_entries(db) -> None:
    """``per_weekday`` selalu tujuh entri walau hanya satu hari bertransaksi."""
    _reset(db)
    user = _user(db, "weekday@finmind.test")
    # 2026-11-02 adalah hari Senin (ISO 1).
    _tx(db, user, 60_000, day=2)

    per_weekday = _build(db, user)["per_weekday"]

    assert [row["weekday"] for row in per_weekday] == [1, 2, 3, 4, 5, 6, 7]
    assert [row["label"] for row in per_weekday] == list(sp.WEEKDAY_LABELS)
    assert per_weekday[0]["total"] == 60_000.0
    assert per_weekday[0]["count"] == 1
    assert per_weekday[0]["avg"] == 60_000.0
    for row in per_weekday[1:]:
        assert row["total"] == 0.0
        assert row["count"] == 0


def test_weekend_split_separates_saturday_and_sunday(db) -> None:
    """Akhir pekan (Sabtu+Minggu) dipisah dari hari kerja (Senin-Jumat)."""
    _reset(db)
    user = _user(db, "weekend@finmind.test")
    _tx(db, user, 100_000, day=2)   # Senin -> hari kerja
    _tx(db, user, 300_000, day=7)   # Sabtu -> akhir pekan

    split = _build(db, user)["weekend_vs_weekday"]

    assert split["weekday_total"] == 100_000.0
    assert split["weekend_total"] == 300_000.0
    assert split["weekend_share_percent"] == 75.0


def test_busiest_weekday_and_weekly_series(db) -> None:
    """Hari tersibuk dan agregat per minggu kalender dihitung dengan benar."""
    _reset(db)
    user = _user(db, "mingguan@finmind.test")
    _tx(db, user, 40_000, day=3)   # Selasa, minggu ke-1
    _tx(db, user, 90_000, day=8)   # Minggu,  minggu ke-2
    _tx(db, user, 10_000, day=9)   # Senin,  minggu ke-2

    payload = _build(db, user)

    # Minggu (ISO 7) punya total terbesar, yaitu 90.000.
    assert payload["busiest_weekday"]["weekday"] == 7
    assert payload["busiest_weekday"]["total"] == 90_000.0

    weeks = {row["week"]: row for row in payload["per_week_of_month"]}
    assert weeks[1]["total"] == 40_000.0
    assert weeks[1]["start_day"] == 1
    assert weeks[1]["end_day"] == 7
    assert weeks[2]["total"] == 100_000.0
    assert weeks[2]["start_day"] == 8
    assert weeks[2]["end_day"] == 14

    assert payload["per_day"][0] == {
        "date": "2026-11-03",
        "total": 40_000.0,
        "count": 1,
    }


# ---------------------------------------------------------------------------
# E. Momentum periode sebelumnya
# ---------------------------------------------------------------------------
def test_momentum_with_previous_month_data(db) -> None:
    """Kenaikan/penurunan persen dihitung dari bulan sebelumnya."""
    _reset(db)
    user = _user(db, "momentum@finmind.test")
    _tx(db, user, 800_000, month=PREVIOUS_MONTH)
    _tx(db, user, 1_000_000)

    momentum = _build(db, user)["momentum"]

    assert momentum["previous_month"] == PREVIOUS_MONTH
    assert momentum["previous_total"] == 800_000.0
    assert momentum["change_nominal"] == 200_000.0
    assert momentum["change_percent"] == 25.0
    assert momentum["direction"] == "up"


def test_momentum_is_unknown_without_previous_data(db) -> None:
    """Bulan sebelumnya kosong -> ``None``/``unknown``, bukan +100%."""
    _reset(db)
    user = _user(db, "momentum-kosong@finmind.test")
    _tx(db, user, 500_000)

    momentum = _build(db, user)["momentum"]

    assert momentum["previous_total"] == 0.0
    assert momentum["change_percent"] is None
    assert momentum["direction"] == "unknown"
    assert momentum["change_nominal"] == 500_000.0


def test_momentum_down_and_flat_directions(db) -> None:
    """Arah ``down`` dan ``flat`` dibedakan dengan benar."""
    _reset(db)
    user = _user(db, "momentum-arah@finmind.test")
    _tx(db, user, 1_000_000, month=PREVIOUS_MONTH)
    _tx(db, user, 500_000)

    momentum_down = _build(db, user)["momentum"]
    assert momentum_down["change_percent"] == -50.0
    assert momentum_down["direction"] == "down"

    # Tambah 500.000 lagi -> total kembali 1.000.000, sama seperti bulan lalu.
    _tx(db, user, 500_000)
    momentum_flat = _build(db, user)["momentum"]
    assert momentum_flat["previous_total"] == 1_000_000.0
    assert momentum_flat["change_nominal"] == 0.0
    assert momentum_flat["change_percent"] == 0.0
    assert momentum_flat["direction"] == "flat"


# ---------------------------------------------------------------------------
# F. Indikator otomatis (aturan)
# ---------------------------------------------------------------------------
def test_no_data_returns_single_honest_indicator(db) -> None:
    """Tanpa transaksi: hanya ``NO_DATA``, semua statistik 0/None."""
    _reset(db)
    user = _user(db, "kosong@finmind.test")

    payload = _build(db, user)

    assert _codes(payload) == ["NO_DATA"]
    assert payload["summary"]["total_expense"] == 0.0
    assert payload["summary"]["transaction_count"] == 0
    assert payload["summary"]["avg_per_transaction"] == 0.0
    assert payload["summary"]["expense_share_of_income"] is None
    assert payload["category_distribution"] == []
    assert payload["top_category"] is None
    assert payload["busiest_weekday"] is None
    assert payload["outliers"] == []
    assert payload["sample_size_sufficient"] is False
    assert payload["has_any_transaction"] is False
    # Struktur tetap lengkap walau kosong.
    assert len(payload["per_weekday"]) == 7
    assert len(payload["amount_buckets"]) == 3


def test_dominant_category_indicator_uses_real_numbers(db) -> None:
    """Kategori > 40% memicu ``DOMINANT_CATEGORY`` dengan angka aktual."""
    _reset(db)
    user = _user(db, "dominan@finmind.test")
    _tx(db, user, 90_000, kategori="Hiburan")
    _tx(db, user, 10_000, kategori="Makanan")

    payload = _build(db, user)
    dominant = next(i for i in payload["indicators"] if i["code"] == "DOMINANT_CATEGORY")

    assert dominant["severity"] == "attention"
    assert dominant["metric_value"] == 90.0
    assert dominant["metric_unit"] == "percent"
    # Angka nyata muncul di kalimat, bukan hardcoded.
    assert "90.00%" in dominant["description"]
    assert "Rp90.000" in dominant["description"]


def test_top_category_indicator_when_share_is_moderate(db) -> None:
    """Kategori <= 40% memakai ``TOP_CATEGORY`` (bukan 'dominan')."""
    _reset(db)
    user = _user(db, "topkategori@finmind.test")
    _tx(db, user, 35_000, kategori="A")
    _tx(db, user, 35_000, kategori="B")
    _tx(db, user, 30_000, kategori="C")

    codes = _codes(_build(db, user))

    assert "TOP_CATEGORY" in codes
    assert "DOMINANT_CATEGORY" not in codes


def test_dominant_requires_strictly_above_threshold(db) -> None:
    """Tepat di ambang 40% belum "dominan"; satu rupiah di atas sudah.

    Batas inklusif/eksklusif dikunci agar label tidak berubah hanya karena
    pembulatan persentase.
    """
    _reset(db)
    user = _user(db, "ambang@finmind.test")
    # A adalah kategori TERBESAR dengan tepat 40% -> belum "dominan".
    _tx(db, user, 40_000, kategori="A")
    _tx(db, user, 30_000, kategori="B")
    _tx(db, user, 30_000, kategori="C")

    codes = _codes(_build(db, user))
    assert "TOP_CATEGORY" in codes
    assert "DOMINANT_CATEGORY" not in codes

    _reset(db)
    user = _user(db, "ambang2@finmind.test")
    # A kini 41% -> melewati ambang.
    _tx(db, user, 41_000, kategori="A")
    _tx(db, user, 59_000, kategori="B")

    assert "DOMINANT_CATEGORY" in _codes(_build(db, user))


def test_low_sample_indicator_below_threshold(db) -> None:
    """Sampel < 10 transaksi memunculkan ``LOW_SAMPLE`` dan flag sufficient False."""
    _reset(db)
    user = _user(db, "sampel@finmind.test")
    for _ in range(sp.MIN_SAMPLE_FOR_PATTERN - 1):
        _tx(db, user, 10_000)

    payload = _build(db, user)

    assert "LOW_SAMPLE" in _codes(payload)
    assert payload["sample_size_sufficient"] is False


def test_sample_size_sufficient_at_threshold(db) -> None:
    """Tepat 10 transaksi -> pola dianggap layak disimpulkan."""
    _reset(db)
    user = _user(db, "sampel-cukup@finmind.test")
    for index in range(sp.MIN_SAMPLE_FOR_PATTERN):
        _tx(db, user, 20_000, day=index + 1)

    payload = _build(db, user)

    assert payload["sample_size_sufficient"] is True
    assert "LOW_SAMPLE" not in _codes(payload)


def test_spending_up_and_down_indicators(db) -> None:
    """Tren signifikan (>= 15%) memunculkan ``SPENDING_UP``/``SPENDING_DOWN``."""
    _reset(db)
    user = _user(db, "tren@finmind.test")
    _tx(db, user, 100_000, month=PREVIOUS_MONTH)
    _tx(db, user, 200_000)  # +100%

    assert "SPENDING_UP" in _codes(_build(db, user))

    _reset(db)
    user = _user(db, "tren2@finmind.test")
    _tx(db, user, 200_000, month=PREVIOUS_MONTH)
    _tx(db, user, 100_000)  # -50%

    assert "SPENDING_DOWN" in _codes(_build(db, user))


def test_no_previous_data_indicator(db) -> None:
    """Bulan sebelumnya kosong memunculkan ``NO_PREVIOUS_DATA`` yang eksplisit."""
    _reset(db)
    user = _user(db, "tanpa-pembanding@finmind.test")
    _tx(db, user, 100_000)

    codes = _codes(_build(db, user))

    assert "NO_PREVIOUS_DATA" in codes
    assert "SPENDING_DOWN" not in codes  # tidak diklaim turun 100%


# ---------------------------------------------------------------------------
# G. Deteksi anomali (IQR)
# ---------------------------------------------------------------------------
def test_outliers_require_minimum_sample(db) -> None:
    """Di bawah ambang, anomali tidak dicari dan alasannya dijelaskan."""
    _reset(db)
    user = _user(db, "anomali-kecil@finmind.test")
    # Sengaja berhenti satu transaksi di bawah ambang.
    for index in range(sp.MIN_SAMPLE_FOR_OUTLIERS - 2):
        _tx(db, user, 1_000, day=index + 1)
    _tx(db, user, 10_000_000, day=20)

    payload = _build(db, user)

    assert payload["outliers"] == []
    assert str(sp.MIN_SAMPLE_FOR_OUTLIERS) in payload["outliers_note"]


def test_outlier_detected_with_enough_samples(db) -> None:
    """Dengan cukup sampel, nominal ekstrem terdeteksi lewat pagar IQR."""
    _reset(db)
    user = _user(db, "anomali@finmind.test")
    for index in range(sp.MIN_SAMPLE_FOR_OUTLIERS):
        _tx(db, user, 10_000, day=index + 1, kategori="Harian")
    extreme = _tx(db, user, 5_000_000, day=20, kategori="Gadget")

    outliers = _build(db, user)["outliers"]

    assert len(outliers) == 1
    assert outliers[0]["transaction_id"] == extreme.id
    assert outliers[0]["nominal"] == 5_000_000.0
    assert outliers[0]["kategori"] == "Gadget"
    assert outliers[0]["tanggal"] == "2026-11-20"
    # 5.000.000 / median 10.000 = 500x
    assert outliers[0]["ratio_to_median"] == 500.0


def test_uniform_amounts_produce_no_outliers(db) -> None:
    """Semua nominal identik (IQR = 0, tanpa nilai ekstrem) -> tidak ada anomali."""
    _reset(db)
    user = _user(db, "seragam@finmind.test")
    for index in range(sp.MIN_SAMPLE_FOR_OUTLIERS):
        _tx(db, user, 15_000, day=index + 1)

    payload = _build(db, user)

    assert payload["outliers"] == []
    assert payload["outliers_note"] is not None
    assert "Q3 + 1,5 x IQR" in payload["outliers_note"]


def test_zero_iqr_still_catches_extreme_value(db) -> None:
    """IQR nol tidak boleh membutakan deteksi: nilai jauh di atas Q3 tetap anomali.

    Regresi: sebelumnya ``IQR == 0`` membuat fungsi berhenti lebih awal sehingga
    justru anomali paling nyata lolos tanpa terdeteksi.
    """
    _reset(db)
    user = _user(db, "iqr-nol@finmind.test")
    for index in range(sp.MIN_SAMPLE_FOR_OUTLIERS):
        _tx(db, user, 1_000, day=index + 1)
    extreme = _tx(db, user, 10_000_000, day=25)

    outliers = _build(db, user)["outliers"]

    assert len(outliers) == 1
    assert outliers[0]["transaction_id"] == extreme.id
    assert outliers[0]["ratio_to_median"] == 10_000.0


# ---------------------------------------------------------------------------
# H. Endpoint HTTP: kontrak, autentikasi, validasi, isolasi
# ---------------------------------------------------------------------------
ENDPOINT = "/api/analysis/spending-pattern"


def test_endpoint_requires_authentication(client) -> None:
    """Tanpa token: 401, bukan data pengguna lain."""
    response = client.get(ENDPOINT, params={"target_month": TARGET_MONTH})

    assert response.status_code == 401


def test_endpoint_rejects_invalid_month(client, db) -> None:
    """Format bulan salah -> 400, bukan 500."""
    _reset(db)
    user = _user(db, "validasi@finmind.test")

    for invalid in ("2026-13", "2026-1", "13-2026", "2026/11", "bukan-bulan"):
        response = client.get(
            ENDPOINT, params={"target_month": invalid}, headers=_auth(user)
        )
        assert response.status_code == 400, invalid


def test_endpoint_returns_expected_shape(client, db) -> None:
    """Respons JSON memuat seluruh kunci kontrak dan tidak memuat kunci ML."""
    _reset(db)
    user = _user(db, "kontrak@finmind.test")
    _tx(db, user, 45_000, day=3, kategori="Makanan")

    response = client.get(
        ENDPOINT, params={"target_month": TARGET_MONTH}, headers=_auth(user)
    )

    assert response.status_code == 200
    body = response.json()

    for key in (
        "target_month",
        "period_start",
        "period_end",
        "days_in_month",
        "days_elapsed",
        "is_current_month",
        "method",
        "method_note",
        "buckets_definition",
        "summary",
        "category_distribution",
        "amount_buckets",
        "per_weekday",
        "per_week_of_month",
        "per_day",
        "weekend_vs_weekday",
        "busiest_weekday",
        "top_category",
        "momentum",
        "indicators",
        "outliers",
        "outliers_note",
        "sample_size_sufficient",
        "has_any_transaction",
    ):
        assert key in body, key

    assert body["method"] == "rule_based_descriptive_statistics"
    assert body["target_month"] == TARGET_MONTH
    assert body["period_start"] == "2026-11-01"
    assert body["period_end"] == "2026-11-30"
    assert body["summary"]["total_expense"] == 45_000.0

    # Fitur ini bukan K-Means: kunci klasterisasi tidak boleh ada sama sekali.
    # Diperiksa lewat nama kunci, bukan pencarian substring, karena
    # ``method_note`` justru *menyebut* algoritma tersebut untuk menegaskan
    # bahwa fitur ini tidak memakainya.
    def _collect_keys(node) -> set[str]:
        keys: set[str] = set()
        if isinstance(node, dict):
            for key, value in node.items():
                keys.add(key.lower())
                keys |= _collect_keys(value)
        elif isinstance(node, list):
            for value in node:
                keys |= _collect_keys(value)
        return keys

    present_keys = _collect_keys(body)
    for forbidden in ("clusters", "cluster", "centroid", "silhouette", "iterations"):
        assert forbidden not in present_keys, forbidden


def test_endpoint_is_isolated_between_users(client, db) -> None:
    """Pengguna hanya melihat agregat transaksinya sendiri."""
    _reset(db)
    pemilik = _user(db, "pemilik@finmind.test")
    penyusup = _user(db, "penyusup@finmind.test")
    _tx(db, pemilik, 500_000, kategori="Rahasia")

    response = client.get(
        ENDPOINT, params={"target_month": TARGET_MONTH}, headers=_auth(penyusup)
    )

    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["total_expense"] == 0.0
    assert body["summary"]["transaction_count"] == 0
    assert body["category_distribution"] == []
    assert [indicator["code"] for indicator in body["indicators"]] == ["NO_DATA"]


def test_endpoint_no_data_is_still_200(client, db) -> None:
    """Pengguna tanpa transaksi: HTTP 200 dengan ``NO_DATA``, bukan 404."""
    _reset(db)
    user = _user(db, "baru@finmind.test")

    response = client.get(
        ENDPOINT, params={"target_month": TARGET_MONTH}, headers=_auth(user)
    )

    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["transaction_count"] == 0
    assert body["sample_size_sufficient"] is False
    assert [indicator["code"] for indicator in body["indicators"]] == ["NO_DATA"]


def test_endpoint_defaults_to_current_month(client, db) -> None:
    """Tanpa ``target_month``, periode jatuh ke bulan berjalan."""
    _reset(db)
    user = _user(db, "default-bulan@finmind.test")

    response = client.get(ENDPOINT, headers=_auth(user))

    assert response.status_code == 200
    assert response.json()["is_current_month"] is True


# ---------------------------------------------------------------------------
# I. Helper murni
# ---------------------------------------------------------------------------
def test_share_and_ratio_guard_against_zero() -> None:
    """Pembagian dengan nol mengembalikan 0.0/None, bukan exception."""
    assert sp._share(10, 0) == 0.0
    assert sp._share(50, 200) == 25.0
    assert sp._ratio(10, 0) is None
    assert sp._ratio(50, 200) == 0.25


def test_resolve_period_parses_and_rejects() -> None:
    """``resolve_period`` memvalidasi format dan menghitung hari berjalan."""
    window = sp.resolve_period("2026-02", today=date(2026, 3, 1))

    assert window.first_day == date(2026, 2, 1)
    assert window.last_day == date(2026, 2, 28)  # 2026 bukan tahun kabisat
    assert window.days_in_month == 28
    assert window.days_elapsed == 28
    assert window.is_current_month is False
    assert window.previous_month == "2026-01"

    with pytest.raises(sp.InvalidPeriodError):
        sp.resolve_period("2026-13", today=date(2026, 3, 1))


def test_previous_month_crosses_year_boundary() -> None:
    """Januari -> Desember tahun sebelumnya."""
    window = sp.resolve_period("2026-01", today=date(2026, 2, 1))

    assert window.previous_month == "2025-12"


def test_bucket_lookup_is_consistent_on_boundaries() -> None:
    """Pencarian bucket konsisten pada batas dan nilai ekstrem."""
    assert sp._bucket_of(0.01).key == "mikro"
    assert sp._bucket_of(25_000).key == "mikro"
    assert sp._bucket_of(25_000.01).key == "menengah"
    assert sp._bucket_of(100_000).key == "menengah"
    assert sp._bucket_of(100_000.01).key == "besar"
    assert sp._bucket_of(999_999_999).key == "besar"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
