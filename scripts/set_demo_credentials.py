"""Perbarui email & password akun demo agar dapat dipakai login.

Dipakai sekali setelah migrasi email: dua akun utama (mahasiswa & admin)
diberi email yang mudah diketik beserta password baru, sehingga aplikasi dapat
dicoba dari awal. NIM tidak diubah dan tetap tersimpan sebagai identitas
akademik.

    python scripts/set_demo_credentials.py            # terapkan
    python scripts/set_demo_credentials.py --dry-run  # lihat rencana
"""

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.database import SessionLocal  # noqa: E402
from app.models.user import User  # noqa: E402
from app.security import hash_password  # noqa: E402

#: Akun yang dipakai untuk mencoba aplikasi dari awal.
#: ``nim`` dipakai hanya untuk mencari baris; login memakai ``email``.
ACCOUNTS = [
    {
        "nim": "244107020195",
        "email": "arya.ramadhan@finmind.app",
        "password": "FinMind123",
    },
    {
        "nim": "admin",
        "email": "admin@finmind.app",
        "password": "Admin123",
    },
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        for account in ACCOUNTS:
            user = db.query(User).filter(User.nim == account["nim"]).first()
            if user is None:
                print(f"LEWATI: akun dengan NIM {account['nim']} tidak ditemukan.")
                continue

            print(
                f"{user.email or '(tanpa email)'} -> {account['email']} "
                f"[{user.role}] {user.nama}"
            )
            if args.dry_run:
                continue

            user.email = account["email"]
            user.password_hash = hash_password(account["password"])

        if args.dry_run:
            print("DRY-RUN: tidak ada perubahan disimpan.")
            return 0

        db.commit()
        print("\nOK email & password akun uji diperbarui.")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
