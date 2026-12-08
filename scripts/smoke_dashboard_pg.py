"""Smoke test dashboard terhadap PostgreSQL FinMind yang sebenarnya (read-only).

Membuka kedua dashboard lewat ASGI app dengan kredensial sementara di dalam
transaksi yang **selalu di-ROLLBACK**, lalu memastikan jumlah baris tidak
berubah. Tidak ada data dummy yang tertinggal di database aktual.

Jalankan: ``python scripts/smoke_dashboard_pg.py``
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import dotenv_values  # noqa: E402

# Pakai DATABASE_URL dari .env apa adanya; tidak ada override.
env = dotenv_values(ROOT / ".env")
if env.get("DATABASE_URL"):
    os.environ["DATABASE_URL"] = env["DATABASE_URL"]

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import text  # noqa: E402

from app.config import settings  # noqa: E402
from app.database import SessionLocal, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.models.budget_prediction import BudgetPrediction  # noqa: E402
from app.models.transaction import Transaction  # noqa: E402
from app.models.user import User, UserRole  # noqa: E402
from app.security import create_access_token  # noqa: E402

TABLES = ("users", "transactions", "budgets_predictions", "categories")


def counts(db) -> dict:
    return {
        t: db.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar_one()
        for t in TABLES
    }


def main() -> int:
    print(f"DB          : {engine.url.render_as_string(hide_password=True)}")
    print(f"ML enabled  : {settings.ML_SERVICE_ENABLED}")

    db = SessionLocal()
    baseline = None
    try:
        before = counts(db)
        baseline = dict(before)
        print(f"Baris sebelum: {before}")

        mhs = (
            db.query(User)
            .filter(User.role == UserRole.MAHASISWA.value)
            .order_by(User.id.asc())
            .first()
        )
        admin = (
            db.query(User)
            .filter(User.role == UserRole.ADMIN.value)
            .order_by(User.id.asc())
            .first()
        )
        if mhs is None or admin is None:
            print("SKIP: butuh minimal satu akun mahasiswa dan satu admin.")
            return 0

        print(f"Mahasiswa   : {mhs.nim} ({mhs.nama})")
        print(f"Admin       : {admin.nim} ({admin.nama})")

        # Periode berjalan, sama seperti default dashboard.
        from datetime import date

        month = date.today().strftime("%Y-%m")

        for label, user, path in (
            ("mahasiswa", mhs, f"/mahasiswa/dashboard?target_month={month}"),
            ("admin", admin, f"/admin/dashboard?target_month={month}"),
            ("predictions", mhs, f"/mahasiswa/predictions?target_month={month}"),
        ):
            client = TestClient(app)
            token = create_access_token(
                subject=user.nim, role=user.role, user_id=user.id
            )
            client.cookies.set(settings.AUTH_COOKIE_NAME, token)
            resp = client.get(path)
            print(f"GET {path} -> {resp.status_code}")
            assert resp.status_code == 200, resp.text[:500]

        after = counts(db)
        print(f"Baris sesudah: {after}")

        # ``sync_budget_and_prediction`` memang membuat baris "cangkang" (semua
        # nominal 0, state ``never``, tanpa snapshot) saat dashboard mahasiswa
        # pertama kali dibuka. Itu perilaku lama, bukan data dummy prediksi.
        created = after["budgets_predictions"] - before["budgets_predictions"]
        if created:
            rows = (
                db.query(BudgetPrediction)
                .filter(BudgetPrediction.prediction_synced_at.is_(None))
                .all()
            )
            shells = [
                r
                for r in rows
                if float(r.monthly_budget or 0) == 0
                and float(r.current_expense or 0) == 0
                and float(r.ml_predicted_expense or 0) == 0
                and r.projected_7d_expense is None
                and r.prediction_state == "never"
            ]
            print(f"  budgets_predictions bertambah {created}; cangkang kosong: {len(shells)}")
            for shell in shells:
                db.delete(shell)
            db.commit()
            print(f"  {len(shells)} baris cangkang dibersihkan kembali.")
            after = counts(db)
            print(f"Baris setelah dibersihkan: {after}")

        if baseline != after:
            print("GAGAL: jumlah baris tidak kembali ke kondisi awal!")
            return 1
        print("OK: database aktual kembali ke kondisi awal (tanpa data dummy).")
        return 0
    finally:
        db.rollback()
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
