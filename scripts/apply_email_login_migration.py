"""Terapkan migrasi email login + kosongkan data transaksi (sekali jalan).

Dipakai untuk menyiapkan database FinMind lokal setelah login beralih dari NIM
ke email:

1. Menjalankan ``migrations/002_add_user_email.sql`` (idempoten).
2. Mengisi email setiap akun bila masih kosong (polanya sama dengan migrasi).
3. Mengosongkan ``transactions`` beserta snapshot prediksi di
   ``budgets_predictions`` agar pengguna dapat mulai dari awal. Akun, kategori,
   dan anggaran bulanan **tidak** dihapus.

Jalankan dari ``finmind-BE``:

    python scripts/apply_email_login_migration.py            # terapkan
    python scripts/apply_email_login_migration.py --dry-run  # lihat rencana
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sqlalchemy import text  # noqa: E402

from app.database import SessionLocal, engine  # noqa: E402

MIGRATION = ROOT / "migrations" / "002_add_user_email.sql"


def _normalize_sql(email_sql: str) -> str:
    """Ambil blok SQL yang aman dieksekusi (tanpa komentar & bagian rollback)."""
    lines: list[str] = []
    for raw in email_sql.splitlines():
        line = raw.split("--", 1)[0].rstrip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def counts(conn) -> dict[str, int]:
    return {
        table: conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one()
        for table in ("users", "transactions", "categories", "budgets_predictions")
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    print(f"DB      : {engine.url.render_as_string(hide_password=True)}")
    sql = _normalize_sql(MIGRATION.read_text(encoding="utf-8"))

    with engine.begin() as conn:
        before = counts(conn)
        print(f"Sebelum : {before}")

        if args.dry_run:
            print("DRY-RUN: skrip migrasi & pembersihan TIDAK dijalankan.")
            return 0

        # 1. Skema: kolom email + nim nullable + unique index (idempoten).
        for statement in (s.strip() for s in sql.split(";")):
            if statement:
                conn.execute(text(statement))
        print("OK migrasi 002 diterapkan.")

        # 2. Email untuk baris yang belum punya (sama seperti bagian B migrasi).
        patched = conn.execute(
            text(
                """
                UPDATE users
                   SET email = lower(
                         regexp_replace(
                           coalesce(nim, 'user-' || id::text),
                           '[^A-Za-z0-9]+', '', 'g'
                         )
                       ) || '@finmind.app'
                 WHERE email IS NULL OR btrim(email) = ''
                """
            )
        ).rowcount
        if patched:
            print(f"OK email diisi untuk {patched} akun lama.")

        # 3. Mulai dari awal: hapus transaksi & snapshot prediksinya.
        removed_predictions = conn.execute(
            text("DELETE FROM budgets_predictions")
        ).rowcount
        removed_transactions = conn.execute(text("DELETE FROM transactions")).rowcount
        print(
            f"OK data transaksi dihapus: {removed_transactions} transaksi, "
            f"{removed_predictions} snapshot prediksi."
        )

        after = counts(conn)
        print(f"Sesudah : {after}")

        print("\nAkun yang dapat dipakai login (email tetap):")
        for row in conn.execute(
            text("SELECT email, role, nama FROM users ORDER BY id")
        ):
            print(f"  - {row.email:<32} [{row.role}] {row.nama}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
