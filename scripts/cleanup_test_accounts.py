"""Bersihkan akun uji integrasi dari database lokal.

Akun dibuat otomatis oleh `test/integration` (`uji<kode>@finmind.app`) dan akun
uji lama (`<nim>@finmind.app`). Keduanya hanya alat pengujian, bukan data
aplikasi, sehingga dibersihkan agar daftar akun tidak menyesatkan.

Transaksi & anggaran milik akun tersebut ikut terhapus lewat cascade.

    python scripts/cleanup_test_accounts.py            # terapkan
    python scripts/cleanup_test_accounts.py --dry-run  # lihat rencana
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.database import SessionLocal  # noqa: E402
from app.models.user import User  # noqa: E402

#: Email yang dipertahankan; sisanya yang berpola uji akan dihapus.
KEEP_EMAILS = ("arya.ramadhan@finmind.app", "admin@finmind.app")


def _is_test_account(user: User) -> bool:
    email = (user.email or "").strip().lower()
    if not email or email in KEEP_EMAILS:
        return False
    return email.startswith("uji") or email.startswith("24410702")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        targets = [user for user in db.query(User).all() if _is_test_account(user)]
        if not targets:
            print("Tidak ada akun uji yang perlu dibersihkan.")
            return 0

        for user in targets:
            print(f"hapus: {user.email:<32} [{user.role}] {user.nama}")

        if args.dry_run:
            print(f"DRY-RUN: {len(targets)} akun TIDAK dihapus.")
            return 0

        for user in targets:
            db.delete(user)
        db.commit()
        print(f"\nOK {len(targets)} akun uji dihapus beserta datanya.")

        print("\nAkun yang tersisa (dapat dipakai login):")
        for user in db.query(User).order_by(User.id).all():
            print(f"  - {user.email:<32} [{user.role}] {user.nama}")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
