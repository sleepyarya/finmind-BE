"""Render ketiga kondisi freshness ke HTML untuk bukti visual (tanpa DB aktual).

Memakai SQLite sementara + template asli, lalu menulis hasilnya ke
``backups/dashboard_preview/`` supaya dapat dibuka di browser.

Jalankan: ``python scripts/preview_dashboard_states.py``
"""

import os
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_DB = os.path.join(tempfile.gettempdir(), "finmind_preview.db")
if os.path.exists(_DB):
    os.remove(_DB)
os.environ["DATABASE_URL"] = f"sqlite:///{_DB}"
os.environ["ML_SERVICE_ENABLED"] = "false"

from app.database import Base, SessionLocal, engine  # noqa: E402
from app.models.budget_prediction import BudgetPrediction  # noqa: E402
from app.models.transaction import Transaction, TransactionType  # noqa: E402
from app.models.user import User, UserRole  # noqa: E402
from app.security import hash_password  # noqa: E402
from app.templating import templates  # noqa: E402
from app.services.finance_sync import build_dashboard_summary  # noqa: E402

OUT = ROOT / "backups" / "dashboard_preview"
MONTH = "2026-11"


def main() -> int:
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    OUT.mkdir(parents=True, exist_ok=True)

    scenarios = [
        ("never", "Dewi Never", 250_000.0, None),
        ("fresh", "Agus Fresh", 700_000.0, "fresh"),
        ("stale", "Lina Stale", 400_000.0, "stale"),
    ]

    rendered = []
    for state, nama, expense, db_state in scenarios:
        nim = f"221051{len(rendered) + 1:04d}"
        user = User(
            nim=nim,
            nama=nama,
            password_hash=hash_password("x"),
            role=UserRole.MAHASISWA.value,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        db.add(
            Transaction(
                user_id=user.id,
                jenis=TransactionType.PENGELUARAN.value,
                kategori="Makanan & Minuman",
                nominal=expense,
                tanggal=date(2026, 11, 5),
            )
        )
        db.commit()

        if db_state:
            db.add(
                BudgetPrediction(
                    user_id=user.id,
                    periode_bulan=MONTH,
                    monthly_budget=2_000_000.0,
                    current_expense=expense,
                    ml_predicted_expense=(
                        1_300_000.0 if db_state == "fresh" else 1_500_000.0
                    ),
                    projected_7d_expense=600_000.0,
                    as_of_date=date(2026, 11, 5),
                    real_remaining_budget=2_000_000.0 - expense,
                    projected_end_balance=(
                        700_000.0 if db_state == "fresh" else 500_000.0
                    ),
                    risk_status="safe" if db_state == "fresh" else "warning",
                    prediction_state=db_state,
                    prediction_synced_at=date(2026, 11, 5),
                    prediction_basis_expense=expense,
                    prediction_basis_budget=2_000_000.0,
                )
            )
            db.commit()

        summary = build_dashboard_summary(
            db=db, user_id=user.id, target_month=MONTH
        )
        # Kunci state sesuai skenario: ``build_dashboard_summary`` menandai baris
        # bersnapshot sebagai STALE setiap kali dipanggil.
        summary["prediction_state"] = state

        html = templates.env.get_template("mahasiswa/dashboard.html").render(
            app_name="FinMind",
            user=user,
            active_page="dashboard",
            target_month=MONTH,
            summary=summary,
            categories=[],
            today_iso="2026-11-05",
            ml_enabled=False,
            flash_msg=None,
            flash_err=None,
        )
        path = OUT / f"mahasiswa_dashboard_{state}.html"
        path.write_text(html, encoding="utf-8")
        print(f"ditulis: {path}  ({len(html)} byte)")
        rendered.append(state)

    # Dashboard admin: satu tabel memuat ketiga state sekaligus.
    from app.routers.dashboard import _build_admin_overview

    admin = User(
        nim="admin001",
        nama="Administrator FinMind",
        password_hash=hash_password("x"),
        role=UserRole.ADMIN.value,
    )
    db.add(admin)
    db.commit()
    db.refresh(admin)

    admin_summary = _build_admin_overview(db=db, target_month=MONTH)
    admin_html = templates.env.get_template("admin/dashboard.html").render(
        app_name="FinMind",
        user=admin,
        active_page="admin_dashboard",
        target_month=MONTH,
        admin_summary=admin_summary,
        all_users=[],
        flash_msg=None,
        flash_err=None,
    )
    admin_path = OUT / "admin_dashboard_all_states.html"
    admin_path.write_text(admin_html, encoding="utf-8")
    print(f"ditulis: {admin_path}  ({len(admin_html)} byte)")

    db.rollback()
    db.close()
    Base.metadata.drop_all(bind=engine)
    print("OK: pratinjau dibuat, database sementara dibersihkan.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
