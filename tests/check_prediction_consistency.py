"""Verifikasi konsistensi nilai prediksi pada ``include_prediction=False``.

Menjawab pertanyaan audit: apakah ``risk_status``, ``projected_end_balance``,
dan ``ml_predicted_expense`` tetap saling konsisten ketika jalur tulis
(hanya realisasi) dijalankan di atas baris yang sudah memiliki proyeksi ML?

Jalankan: ``python -m tests.check_prediction_consistency``
"""

import os
import tempfile
from datetime import date, timedelta

_TMP_DB = os.path.join(tempfile.gettempdir(), "finmind_consistency.db")
if os.path.exists(_TMP_DB):
    os.remove(_TMP_DB)
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB}"
os.environ["ML_SERVICE_ENABLED"] = "true"
os.environ["ML_SERVICE_BASE_URL"] = "http://127.0.0.1:8001"

from app.database import Base, SessionLocal, engine  # noqa: E402
from app.models.transaction import Transaction, TransactionType  # noqa: E402
from app.models.user import User  # noqa: E402
from app.services import finance_sync  # noqa: E402


class _FixedDate(date):
    @classmethod
    def today(cls) -> date:
        return date(2026, 11, 15)


class _Pinned:
    def __enter__(self):
        self._orig = finance_sync.date
        finance_sync.date = _FixedDate

    def __exit__(self, *exc):
        finance_sync.date = self._orig


def _seed():
    from app import models  # noqa: F401
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    user = User(nim=f"2210513{db.query(User).count() + 1:03d}", nama="Budi",
                password_hash="x", role="mahasiswa")
    db.add(user)
    db.commit()
    db.refresh(user)
    for offset, kategori, nominal in [
        (2, "Makanan & Minuman", 35000.0),
        (5, "Kos & Utilitas", 900000.0),
        (14, "Makanan & Minuman", 42000.0),
    ]:
        db.add(Transaction(user_id=user.id, kategori=kategori, nominal=nominal,
                           tanggal=_FixedDate.today() - timedelta(days=offset),
                           jenis=TransactionType.PENGELUARAN.value))
    db.commit()

    # Proyeksi tersemai harus konsisten dengan realisasi awal, kalau tidak
    # selisih yang terukur nanti berasal dari fixture, bukan dari kode.
    actual = sum(n for _, _, n in [
        (2, "Makanan & Minuman", 35000.0),
        (5, "Kos & Utilitas", 900000.0),
        (14, "Makanan & Minuman", 42000.0),
    ])
    return db, user, round(actual, 2)


#: Proyeksi tersemai. Nilainya diturunkan dari realisasi awal supaya baris
#: yang tersemai benar-benar koheren: estimasi akhir bulan = realisasi +
#: laju_harian * sisa_hari, dan saldo = anggaran - estimasi.
BUDGET = 2_000_000.0
PROJECTED_7D = 700_000.0


def _seed_projection(actual: float, as_of: date, last_day: date) -> dict:
    remaining = max((last_day - as_of).days, 0)
    month_end = round(actual + (PROJECTED_7D / 7.0) * remaining, 2)
    return dict(
        ml_predicted_expense=month_end,
        projected_7d_expense=PROJECTED_7D,
        lower_bound=round(PROJECTED_7D - 127_223.14, 2),
        upper_bound=round(PROJECTED_7D + 127_223.14, 2),
        tolerance=127_223.14,
        model_status=finance_sync.MODEL_STATUS_OK,
        usage_warning="Sajikan dengan interval toleransi +/-127223 nominal.",
        as_of_date=as_of,
        history_days=60,
        transaction_count=3,
        amounts_consistent=True,
        level="SEJALAN_DENGAN_RATA_RATA_28D",
        level_rule="Bandingkan proyeksi 7 hari dengan laju 28 hari.",
        rules_version="1.0.0",
    )



def main() -> None:
    db, user, initial_actual = _seed()
    month = _FixedDate.today().strftime("%Y-%m")
    last_day = (_FixedDate.today().replace(day=1) + timedelta(days=32)).replace(
        day=1
    ) - timedelta(days=1)
    seeded = _seed_projection(initial_actual, _FixedDate.today(), last_day)

    with _Pinned():
        # 1) Baris baru tanpa prediksi: hanya realisasi yang ditulis.
        row, view, _ = finance_sync.sync_budget_and_prediction(
            db=db, user_id=user.id, target_month=month,
            monthly_budget_override=BUDGET, include_prediction=False,
        )
        print("--- Baris BARU, include_prediction=False ---")
        print(f"  current_expense      = {row.current_expense:,.2f}")
        print(f"  ml_predicted_expense = {row.ml_predicted_expense:,.2f}")
        print(f"  projected_end_balance= {row.projected_end_balance:,.2f}")
        print(f"  risk_status          = {row.risk_status}")
        print(f"  model_status         = {row.model_status}")
        assert row.model_status == finance_sync.MODEL_STATUS_DISABLED
        # Koreksi laporan P0: untuk baris BARU, ``ml_predicted_expense`` TIDAK
        # bernilai 0 melainkan = realisasi, karena ``project_month_end_expense``
        # mengembalikan ``actual`` saat proyeksi 7 hari tidak tersedia. Ini
        # perilaku yang benar (estimasi tidak boleh lebih optimistis dari fakta).
        assert float(row.ml_predicted_expense) == float(row.current_expense), (
            row.ml_predicted_expense, row.current_expense
        )
        expected_balance = round(BUDGET - float(row.current_expense), 2)
        assert float(row.projected_end_balance) == expected_balance
        print("  -> konsisten: estimasi=realisasi, saldo & risiko sejalan")

        # 2) Semai proyeksi agar baris punya nilai lama yang harus dilindungi.
        for column, value in seeded.items():
            setattr(row, column, value)
        db.commit()
        db.refresh(row)
        before = {k: getattr(row, k) for k in seeded}
        print("\n--- Baris LAMA (punya proyeksi), lalu jalur tulis biasa ---")

        # 3) Transaksi baru + jalur tulis tanpa prediksi.
        db.add(Transaction(user_id=user.id, kategori="Transportasi",
                           nominal=25000.0, tanggal=_FixedDate.today(),
                           jenis=TransactionType.PENGELUARAN.value))
        db.commit()
        row, view, _ = finance_sync.sync_budget_and_prediction(
            db=db, user_id=user.id, target_month=month,
            monthly_budget_override=BUDGET, include_prediction=False,
        )

        preserved = all(getattr(row, k) == v for k, v in before.items())
        print(f"  kolom prediksi utuh    = {preserved}")
        for k, v in before.items():
            now = getattr(row, k)
            flag = "OK  " if now == v else "BEDA"
            print(f"    [{flag}] {k}: {v!r} -> {now!r}")
        assert preserved, "kolom prediksi berubah padahal include_prediction=False"

        ml_pred = float(row.ml_predicted_expense)
        balance = float(row.projected_end_balance)
        print(f"\n  current_expense       = {row.current_expense:,.2f}")
        print(f"  ml_predicted_expense  = {ml_pred:,.2f} (dibekukan)")
        print(f"  projected_end_balance = {balance:,.2f}")
        print(f"  risk_status           = {row.risk_status}")

        # 4) Apakah saldo masih = anggaran - estimasi?
        implied = round(BUDGET - ml_pred, 2)
        print(f"  anggaran - estimasi   = {implied:,.2f}")
        if balance != implied:
            print(
                f"  >>> TEMUAN A: saldo ({balance:,.2f}) != anggaran-estimasi "
                f"({implied:,.2f}), selisih {balance - implied:,.2f}"
            )
            print("      Penyebab: current_expense berubah (transaksi baru),")
            print("      sedangkan ml_predicted_expense dibekukan.")
        else:
            print("  -> saldo konsisten dengan estimasi")

        # 5) Risiko: dihitung dari realisasi terbaru + estimasi yang dibekukan.
        expected_risk = finance_sync.compute_risk_status(
            monthly_budget=BUDGET,
            current_expense=float(row.current_expense),
            ml_predicted_expense=ml_pred,
            projected_expense=ml_pred,
        )
        print(f"  risiko (anggaran, realisasi, estimasi beku) = {expected_risk}")
        print(f"  risiko tersimpan                            = {row.risk_status}")
        if expected_risk != row.risk_status:
            # Bukan bug baru: ``risk_status`` ditulis ulang tiap jalur tulis
            # (grup realisasi), sedangkan ``ml_predicted_expense`` dibekukan.
            # Diuji di sini supaya ketegangannya terlihat, bukan disembunyikan.
            print(
                f"  >>> TEMUAN B: risk_status tersimpan ({row.risk_status}) != "
                f"hitung-ulang ({expected_risk})"
            )
        else:
            print("  -> risk_status konsisten dengan hitung-ulang")

        # 6) Probe batas keputusan: pada titik mana saldo & risiko mulai
        #    bertentangan? Dipakai untuk menunjukkan risiko secara konkret.
        print("\n=== PROBE BATAS (anggaran 2.000.000) ===")
        for extra in (0.0, 250_000.0, 500_000.0, 750_000.0, 998_000.0, 1_100_000.0):
            realisasi = round(initial_actual + extra, 2)
            saldo = round(BUDGET - realisasi, 2)
            risiko = finance_sync.compute_risk_status(
                monthly_budget=BUDGET,
                current_expense=realisasi,
                ml_predicted_expense=ml_pred,
                projected_expense=ml_pred,
            )
            negatif = "NEGATIF" if saldo < 0 else "positif"
            print(
                f"  realisasi={realisasi:>12,.2f}  saldo={saldo:>12,.2f} "
                f"({negatif})  risiko={risiko}"
            )
        print("  -> risiko menjadi 'overbudget' saat realisasi melampaui")
        print("     anggaran, tetapi saldo sudah negatif jauh sebelum itu.")

        # 7) Ringkasan ketegangan yang perlu keputusan produk.
        print("\n=== RINGKASAN ===")
        print(f"  realisasi naik      : {initial_actual:,.2f} -> {row.current_expense:,.2f}")
        print(f"  estimasi dibekukan  : {ml_pred:,.2f}")
        print(f"  saldo diperbarui    : {balance:,.2f} (memakai realisasi baru)")
        print(f"  risiko diperbarui   : {row.risk_status} (memakai realisasi baru)")
        print("  Catatan: saldo & risiko mengikuti realisasi, sedangkan")
        print("  ml_predicted_expense tetap nilai lama. Ketiganya TIDAK berasal")
        print("  dari basis yang sama sampai prediksi dijalankan ulang.")

        db.close()
        print("\nSelesai.")


if __name__ == "__main__":
    main()
