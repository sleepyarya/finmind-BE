"""Uji integrasi end-to-end ``finance_sync`` dengan SQLite sementara.

Menguji jalur nyata: query SQL, adapter, pemanggilan ``/recommend`` (ditiru
dengan ``httpx.MockTransport``), penskalaan proyeksi ke akhir bulan, dan
penyimpanan ke ``budgets_predictions``.

**Tanggal acuan dipatok (fixed date).** Seluruh fixture memakai
:data:`FIXED_TODAY`, dan ``finance_sync.date`` diganti kelas tiruan yang
mengembalikan tanggal itu. Tanpa ini, uji bergantung pada tanggal sistem:

- transaksi ``today - 14 hari`` bisa jatuh di bulan sebelumnya, sehingga
  ``current_expense`` tidak lagi sama dengan total fixture;
- ``days_left`` berubah setiap hari, sehingga estimasi akhir bulan bergeser.

Produksi tidak diubah: hanya referensi ``date`` di dalam modul ``finance_sync``
yang dialihkan selama uji, dan pemulihannya dijamin oleh ``finally``.

``DATABASE_URL`` harus diset **sebelum** ``app.database`` diimpor, karena
engine dibuat saat modul dimuat.

Jalankan: ``python -m tests.test_finance_sync_ml``
"""

import os
import tempfile
from datetime import date, timedelta

_TMP_DB = os.path.join(tempfile.gettempdir(), "finmind_ml_integration.db")
if os.path.exists(_TMP_DB):
    os.remove(_TMP_DB)
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB}"
os.environ["ML_SERVICE_ENABLED"] = "true"
os.environ["ML_SERVICE_BASE_URL"] = "http://127.0.0.1:8001"

import httpx  # noqa: E402

from app.database import Base, SessionLocal, engine  # noqa: E402
from app.models.transaction import Transaction, TransactionType  # noqa: E402
from app.models.user import User  # noqa: E402
from app.services import finance_sync, ml_client  # noqa: E402

#: Tanggal acuan tetap. Dipilih di pertengahan bulan (15) supaya transaksi
#: ``FIXED_TODAY - 14 hari`` masih berada di bulan yang sama, dan sisa hari
#: menuju akhir bulan tidak pernah nol.
FIXED_TODAY = date(2026, 11, 15)


class _FixedDate(date):
    """``date`` yang ``today()``-nya selalu :data:`FIXED_TODAY`."""

    @classmethod
    def today(cls) -> date:
        return FIXED_TODAY


class _PinnedToday:
    """Alihkan ``finance_sync.date`` ke :class:`_FixedDate` selama blok ``with``.

    Hanya modul ``finance_sync`` yang disentuh; ``date`` global tidak diubah,
    sehingga modul lain (dan produksi) tidak terpengaruh.
    """

    def __enter__(self) -> None:
        self._original = finance_sync.date
        finance_sync.date = _FixedDate

    def __exit__(self, exc_type, exc, tb) -> None:
        finance_sync.date = self._original


def _last_day_of_fixed_month() -> date:
    """Akhir bulan :data:`FIXED_TODAY`, dihitung tanpa pustaka tambahan."""
    return (
        FIXED_TODAY.replace(day=1) + timedelta(days=32)
    ).replace(day=1) - timedelta(days=1)


def _fixed_month() -> str:
    return FIXED_TODAY.strftime("%Y-%m")

#: Metadata artefak FinMind-ML yang berlaku. Dikumpulkan di satu tempat agar
#: penggantian artefak hanya mengubah satu blok, bukan belasan literal tersebar.
#: Nilai mengikuti ``models/forecast_metadata.json`` repo ML
#: (``model.name``, ``selection.status``, ``selection.ml_beats_baseline``,
#: ``prediction.tolerance_nominal``).
MODEL_NAME = "Random Forest Regressor"
MODEL_STATUS = "LAYAK_PROTOTIPE_V1"
MODEL_TOLERANCE = 127223.14
MODEL_BEATS_BASELINE = True
MODEL_USAGE_WARNING = (
    "Sajikan dengan interval toleransi +/-127223 nominal (1.5 x MAE) "
    "beserta peringatan variabilitas anggaran."
)

#: Proyeksi 7 hari yang dikembalikan tiruan. Batas bawah/atas diturunkan dari
#: toleransi artefak supaya angka tetap konsisten satu sama lain.
PREDICTED_7D = 700_000.0
LOWER_BOUND = round(PREDICTED_7D - MODEL_TOLERANCE, 2)
UPPER_BOUND = round(PREDICTED_7D + MODEL_TOLERANCE, 2)

RECOMMEND_BODY = {
    "schema_version": "1.0.0",
    "model": {
        "name": MODEL_NAME,
        "status": MODEL_STATUS,
        "tolerance_nominal": MODEL_TOLERANCE,
        "ml_beats_baseline": MODEL_BEATS_BASELINE,
        "usage_warning": MODEL_USAGE_WARNING,
    },
    "input": {"transactions": "payload", "method": "ml"},
    "rules": {
        # ``rules.version`` adalah versi *aturan rekomendasi* (blok ``rules``),
        # bukan versi artefak model. Keduanya boleh bergerak sendiri-sendiri:
        # artefak dapat dilatih ulang tanpa mengubah ambang ``level``.
        "version": "1.0.0",
        "horizon_days": 7,
        "recent_window_days": 28,
        "recent_pace_column": "weekly_pace_28d",
        "weeks_in_recent_window": 4,
        "levels": ["DI_BAWAH_RATA_RATA_28D", "SEJALAN_DENGAN_RATA_RATA_28D",
                   "DI_ATAS_RATA_RATA_28D"],
        "level_rule": "Bandingkan proyeksi 7 hari dengan laju 28 hari.",
    },
    "recommendations": [
        {
            "student": "2210512001",
            "as_of": FIXED_TODAY.isoformat(),
            "window_start": (FIXED_TODAY + timedelta(days=1)).isoformat(),
            "window_end": (FIXED_TODAY + timedelta(days=7)).isoformat(),
            "horizon_days": 7,
            "method": "ml",
            "model_name": MODEL_NAME,
            "predicted_total_expense_7d": PREDICTED_7D,
            "lower_bound": LOWER_BOUND,
            "upper_bound": UPPER_BOUND,
            "tolerance": MODEL_TOLERANCE,
            "recent_window_days": 28,
            "recent_weekly_pace": 690000.0,
            "deviation_nominal": 10000.0,
            "deviation_pct": 1.4,
            "level": "SEJALAN_DENGAN_RATA_RATA_28D",
            "model_status": MODEL_STATUS,
            "usage_warning": MODEL_USAGE_WARNING,
            "clipped": False,
            "notes": [],
            "status": "OK",
            "history_days": 60,
        }
    ],
}

_captured: dict = {}


def _last_day_of_current_month() -> date:
    """Akhir bulan acuan uji (:data:`FIXED_TODAY`), bukan bulan sistem."""
    return _last_day_of_fixed_month()


def _mock_transport(monkeypatch_status: int = 200, body: dict = None):
    def handler(request: httpx.Request) -> httpx.Response:
        import copy
        import json

        sent = json.loads(request.content.decode("utf-8"))
        _captured["url"] = str(request.url)
        _captured["json"] = sent

        if monkeypatch_status != 200:
            return httpx.Response(monkeypatch_status, json={"detail": "gagal"})

        payload = copy.deepcopy(body) if body is not None else copy.deepcopy(RECOMMEND_BODY)
        # ML selalu mengembalikan mahasiswa yang diminta; tiru perilaku itu.
        for entry in payload["recommendations"]:
            entry["student"] = sent["student"]
        return httpx.Response(200, json=payload)

    return handler


_ORIGINAL_CLIENT = httpx.Client


def _install_handler(handler) -> None:
    class _Client(_ORIGINAL_CLIENT):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    ml_client.httpx.Client = _Client


def _restore_transport() -> None:
    """Kembalikan ``httpx.Client`` asli tanpa memuat ulang modul."""
    ml_client.httpx.Client = _ORIGINAL_CLIENT


def _make_session_fixture():
    from app import models  # noqa: F401  (register all models)

    Base.metadata.create_all(bind=engine)
    db = SessionLocal()

    # NIM unik per pemanggilan agar satu proses dapat menjalankan banyak uji.
    nim = f"2210512{db.query(User).count() + 1:03d}"
    user = User(nim=nim, nama="Budi", password_hash="x", role="mahasiswa")
    db.add(user)
    db.commit()
    db.refresh(user)

    today = FIXED_TODAY
    samples = [
        (2, "Makanan & Minuman", 35000.0),
        (3, "Transportasi", 15000.0),
        (5, "Kos & Utilitas", 900000.0),
        (8, "Akademik & Buku", 60000.0),
        (11, "Lainnya", 20000.0),
        (14, "Makanan & Minuman", 42000.0),
    ]
    for offset, kategori, nominal in samples:
        db.add(
            Transaction(
                user_id=user.id,
                kategori=kategori,
                nominal=nominal,
                tanggal=today - timedelta(days=offset),
                jenis=TransactionType.PENGELUARAN.value,
            )
        )
    db.commit()
    return db, user, round(sum(s[2] for s in samples), 2)


def test_happy_path() -> None:
    _install_handler(_mock_transport())
    db, user, expected_month_total = _make_session_fixture()

    with _PinnedToday():
        budget_row, view, total_income = finance_sync.sync_budget_and_prediction(
            db=db,
            user_id=user.id,
            target_month=_fixed_month(),
            monthly_budget_override=2_000_000.0,
        )

    # 1. Payload yang dikirim memakai nim dan nominal Rupiah penuh.
    sent = _captured["json"]
    assert sent["student"] == "2210512001", sent
    assert len(sent["transactions"]) == 6, sent
    assert round(sum(t["amount"] for t in sent["transactions"]), 2) == expected_month_total
    assert {t["category"] for t in sent["transactions"]} <= {
        "Food", "Transport", "Clothing", "Utilities",
        "Entertainment", "Medical", "Stationery",
    }

    # 2. Realisasi bulan berjalan berasal dari SQL, bukan dari objek forecast.
    assert float(budget_row.current_expense) == expected_month_total

    # 3. Proyeksi 7 hari tersimpan apa adanya.
    assert float(budget_row.projected_7d_expense) == PREDICTED_7D
    assert float(budget_row.lower_bound) == LOWER_BOUND
    assert float(budget_row.upper_bound) == UPPER_BOUND
    assert budget_row.model_status == finance_sync.MODEL_STATUS_OK
    assert budget_row.history_days == 60

    # 4. Estimasi akhir bulan = realisasi + laju harian * sisa hari yang BELUM
    #    dicakup horizon 7 hari. ``as_of`` dari ML adalah hari observasi terakhir
    #    dan proyeksi mencakup ``as_of + 1 .. as_of + 7``, jadi hari tambahan
    #    adalah ``sisa_hari - 7`` (lihat ``project_month_end_expense``).
    days_left = (_last_day_of_fixed_month() - FIXED_TODAY).days
    uncovered_days = max(0, days_left - finance_sync.ML_HORIZON_DAYS)
    expected_projection = round(
        expected_month_total + (PREDICTED_7D / 7.0) * uncovered_days, 2
    )
    assert float(budget_row.ml_predicted_expense) == expected_projection, (
        float(budget_row.ml_predicted_expense),
        expected_projection,
    )

    # 4b. Snapshot memakai tanggal acuan ML, bukan tanggal sistem.
    assert budget_row.as_of_date == FIXED_TODAY, budget_row.as_of_date

    # 5. Status risiko dihitung dari estimasi akhir bulan (bukan proyeksi 7 hari).
    expected_status = finance_sync.compute_risk_status(
        monthly_budget=2_000_000.0,
        current_expense=expected_month_total,
        ml_predicted_expense=expected_projection,
        projected_expense=expected_projection,
    )
    assert budget_row.risk_status == expected_status, (
        budget_row.risk_status,
        expected_status,
    )

    # 6. Peringatan artefak ikut tersimpan untuk ditampilkan di UI.
    assert view.usage_warning and "toleransi" in view.usage_warning
    assert view.amounts_consistent is True

    # 7. Blok ``rules`` diteruskan: label ``level`` wajib punya dasar aturan.
    assert view.level == "SEJALAN_DENGAN_RATA_RATA_28D"
    assert view.level_rule == "Bandingkan proyeksi 7 hari dengan laju 28 hari."
    assert view.recent_window_days == 28
    assert view.rules_version == "1.0.0"
    # 8. Jumlah transaksi kiriman terekspos agar integritas input dapat diaudit.
    assert view.transaction_count == 6

    # 9. Label algoritma diambil dari ``model.name`` respons ML, bukan ditulis
    #    tetap di Backend — inilah yang mencegah label artefak lama tertinggal.
    assert view.model_name == MODEL_NAME, view.model_name
    assert view.algorithm == MODEL_NAME, view.algorithm

    db.close()
    print(f"OK happy path: current={expected_month_total:,} proj7d=700,000 "
          f"month_end={expected_projection:,} risk={budget_row.risk_status}")


def test_fallback_on_503() -> None:
    _install_handler(_mock_transport(monkeypatch_status=503))
    db, user, expected_month_total = _make_session_fixture()

    with _PinnedToday():
        budget_row, view, _ = finance_sync.sync_budget_and_prediction(
            db=db,
            user_id=user.id,
            target_month=_fixed_month(),
            monthly_budget_override=2_000_000.0,
        )

    assert budget_row.model_status == finance_sync.MODEL_STATUS_UNAVAILABLE
    assert budget_row.projected_7d_expense is None
    # Fallback tidak boleh menghapus realisasi yang sudah benar.
    assert float(budget_row.current_expense) == expected_month_total
    # Tanpa proyeksi, estimasi akhir bulan = realisasi, dan statusnya tetap aman
    # untuk ditampilkan (bukan 'overbudget' palsu).
    assert float(budget_row.ml_predicted_expense) == expected_month_total
    assert view.available is False
    assert view.notes, "pesan kegagalan harus tersedia untuk UI"

    db.close()
    print("OK fallback 503: realisasi tetap benar, model_status ML_UNAVAILABLE")


def test_422_is_not_silently_swallowed() -> None:
    _install_handler(_mock_transport(monkeypatch_status=422))
    db, user, _ = _make_session_fixture()

    with _PinnedToday():
        budget_row, view, _ = finance_sync.sync_budget_and_prediction(
            db=db,
            user_id=user.id,
            target_month=_fixed_month(),
            monthly_budget_override=2_000_000.0,
        )

    assert budget_row.model_status == finance_sync.MODEL_STATUS_INVALID_INPUT, (
        budget_row.model_status
    )
    assert view.model_status == finance_sync.MODEL_STATUS_INVALID_INPUT
    assert any("menolak" in note.lower() or "gagal" in note.lower() for note in view.notes)

    db.close()
    print("OK 422: ditandai ML_INVALID_INPUT, tidak ditutupi fallback")


if __name__ == "__main__":
    test_happy_path()
    test_fallback_on_503()
    test_422_is_not_silently_swallowed()
    print("\nSEMUA UJI INTEGRASI FINANCE_SYNC LULUS")
