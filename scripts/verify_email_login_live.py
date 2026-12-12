"""Verifikasi login email terhadap database & app FinMind yang sebenarnya.

Menjalankan ``POST /api/auth/login`` lewat ``TestClient`` (tanpa membuka port)
untuk akun demo, lalu memastikan NIM tidak lagi dapat dipakai masuk dan data
transaksi memang kosong. Dataset tidak diubah: hanya dibaca.

Jalankan dari ``finmind-BE``: ``python scripts/verify_email_login_live.py``
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import text  # noqa: E402

from app.database import engine  # noqa: E402
from app.main import app  # noqa: E402

#: Akun demo (lihat ``scripts/set_demo_credentials.py``).
DEMO = [
    ("arya.ramadhan@finmind.app", "FinMind123", "/mahasiswa/dashboard"),
    ("admin@finmind.app", "Admin123", "/admin/dashboard"),
]


def main() -> int:
    client = TestClient(app)
    ok = True

    for email, password, expected_redirect in DEMO:
        response = client.post(
            "/api/auth/login", json={"email": email, "password": password}
        )
        if response.status_code != 200:
            ok = False
            print(f"GAGAL {email}: {response.status_code} {response.text[:200]}")
            continue
        body = response.json()
        print(
            f"OK    {email} -> role={body['user']['role']}, "
            f"nim={body['user'].get('nim')}, "
            f"redirect={body['redirect_url']}"
        )
        if body["redirect_url"] != expected_redirect:
            ok = False
            print(f"      redirect tidak sesuai: {expected_redirect}")

    # NIM tidak boleh lagi menjadi kredensial.
    nim_login = client.post(
        "/api/auth/login",
        json={"email": "244107020195", "password": "FinMind123"},
    )
    print(f"OK    NIM sebagai email -> {nim_login.status_code} (harus 401)")
    ok = ok and nim_login.status_code == 401

    with engine.connect() as conn:
        counts = {
            table: conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one()
            for table in ("users", "transactions", "budgets_predictions")
        }
    print(f"OK    isi database: {counts}")
    if counts["transactions"] != 0 or counts["budgets_predictions"] != 0:
        ok = False
        print("GAGAL transaksi/prediksi seharusnya sudah kosong.")

    print("\nSEMUA PEMERIKSAAN LULUS" if ok else "\nADA PEMERIKSAAN YANG GAGAL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
