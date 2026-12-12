"""Uji kontrak login berbasis email.

Latar belakang: pendaftaran akun meminta **email**, tetapi login masih memakai
NIM/username. Akibatnya pengguna mendaftar dengan email lalu tidak bisa masuk
dengan data yang baru saja ia isi. Berkas ini mengunci perbaikannya:

1. ``POST /api/auth/login`` dan ``POST /login`` (web) menerima ``email`` +
   ``password``, dan NIM **tidak** lagi dapat dipakai untuk masuk.
2. Email dicocokkan tanpa memandang huruf besar/kecil maupun spasi tepi.
3. Token hasil login tetap dapat dipakai pada request berikutnya, termasuk untuk
   akun yang tidak punya NIM (``sub`` berisi email).
4. ``UserCreate`` mewajibkan email dan mengizinkan NIM kosong.

``DATABASE_URL`` wajib diset **sebelum** ``app.database`` diimpor, dan mengarah
ke SQLite sementara sehingga PostgreSQL FinMind tidak pernah disentuh.

Jalankan: ``python -m tests.test_auth_email_login``
"""

import os
import tempfile

_TMP_DB = os.path.join(tempfile.gettempdir(), "finmind_auth_email_login.db")
if os.path.exists(_TMP_DB):
    os.remove(_TMP_DB)

os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB}"
os.environ["ML_SERVICE_ENABLED"] = "false"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from app.config import settings  # noqa: E402
from app.database import Base, SessionLocal, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.models.user import User, UserRole  # noqa: E402
from app.schemas.auth import UserCreate  # noqa: E402
from app.security import create_access_token, hash_password  # noqa: E402

EMAIL = "arya.ramadhan@finmind.app"
PASSWORD = "FinMind123"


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
    db.query(User).delete()
    db.commit()


def _make_user(
    db,
    *,
    email: str = EMAIL,
    nim: str | None = "244107020195",
    password: str = PASSWORD,
    role: str = UserRole.MAHASISWA.value,
) -> User:
    user = User(
        email=email,
        nim=nim,
        nama="Arya Ramadhan",
        password_hash=hash_password(password),
        role=role,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def test_api_login_accepts_email(db) -> None:
    """Login API dengan email mengembalikan token dan profil."""
    _reset(db)
    _make_user(db)

    response = TestClient(app).post(
        "/api/auth/login", json={"email": EMAIL, "password": PASSWORD}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["access_token"], "token wajib ada"
    assert body["user"]["email"] == EMAIL
    assert body["user"]["role"] == UserRole.MAHASISWA.value
    print("OK API: login dengan email berhasil")


def test_api_login_normalizes_case_and_spaces(db) -> None:
    """`` BUDI@Mail.com `` harus dikenali sebagai email yang sama."""
    _reset(db)
    _make_user(db, email="budi@mail.com", nim=None)

    response = TestClient(app).post(
        "/api/auth/login", json={"email": "  BUDI@Mail.com  ", "password": PASSWORD}
    )

    assert response.status_code == 200, response.text
    assert response.json()["user"]["email"] == "budi@mail.com"
    print("OK API: email dinormalisasi (huruf kecil + tanpa spasi tepi)")


def test_api_login_rejects_nim(db) -> None:
    """NIM bukan lagi kredensial login."""
    _reset(db)
    _make_user(db)

    response = TestClient(app).post(
        "/api/auth/login",
        json={"email": "244107020195", "password": PASSWORD},
    )

    assert response.status_code == 401, response.text
    assert response.json()["detail"] == "Email atau password tidak valid."
    print("OK API: NIM ditolak sebagai kredensial login")


def test_api_login_wrong_password_rejected(db) -> None:
    _reset(db)
    _make_user(db)

    response = TestClient(app).post(
        "/api/auth/login", json={"email": EMAIL, "password": "salah-sekali"}
    )

    assert response.status_code == 401
    print("OK API: password salah ditolak 401")


def test_api_login_body_still_requires_password(db) -> None:
    """Body tanpa password ditolak validasi, bukan 500."""
    _reset(db)
    _make_user(db)

    response = TestClient(app).post("/api/auth/login", json={"email": EMAIL})

    assert response.status_code == 422, response.text
    print("OK API: body tanpa password -> 422")


def test_web_login_form_uses_email(db) -> None:
    """Form web memakai field ``email`` dan tidak lagi ``nim``."""
    _reset(db)
    _make_user(db)

    page = TestClient(app).get("/login")
    assert page.status_code == 200
    assert 'name="email"' in page.text
    assert 'name="nim"' not in page.text, "form login tidak boleh meminta NIM"

    response = TestClient(app).post(
        "/login",
        data={"email": EMAIL, "password": PASSWORD},
        follow_redirects=False,
    )
    assert response.status_code == 303, response.text
    assert response.headers["location"] == "/mahasiswa/dashboard"
    assert settings.AUTH_COOKIE_NAME in response.cookies
    print("OK web: form login memakai email dan mengalihkan sesuai peran")


def test_web_login_wrong_password_shows_email_error(db) -> None:
    _reset(db)
    _make_user(db)

    response = TestClient(app).post(
        "/login",
        data={"email": EMAIL, "password": "salah"},
        follow_redirects=False,
    )

    assert response.status_code == 401
    assert "Email atau password salah" in response.text
    print("OK web: pesan galat menyebut email, bukan NIM")


def test_token_resolves_user_without_nim(db) -> None:
    """``sub`` berisi email untuk akun tanpa NIM dan tetap dapat dipakai."""
    _reset(db)
    user = _make_user(
        db, email="admin@finmind.app", nim=None, role=UserRole.ADMIN.value
    )

    token = create_access_token(subject=user.email, role=user.role, user_id=user.id)
    client = TestClient(app)
    client.cookies.set(settings.AUTH_COOKIE_NAME, token)

    response = client.get("/api/auth/me")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["email"] == "admin@finmind.app"
    assert body["nim"] is None, "akun tanpa NIM tidak boleh mengarang NIM"
    print("OK token: sub berupa email tetap menemukan pengguna")


def test_token_resolves_user_with_nim(db) -> None:
    """``sub`` berupa NIM (perilaku lama) tetap berfungsi."""
    _reset(db)
    user = _make_user(db)

    token = create_access_token(subject=user.nim, role=user.role, user_id=user.id)
    client = TestClient(app)
    client.cookies.set(settings.AUTH_COOKIE_NAME, token)

    assert client.get("/api/auth/me").status_code == 200
    print("OK token: sub berupa NIM tetap berfungsi")


def test_user_create_requires_email_and_allows_empty_nim() -> None:
    payload = UserCreate(
        email="  Baru@Mail.com ",
        password="rahasia",
        nama="Akun Baru",
        role="admin",
    )
    assert payload.email == "baru@mail.com"
    assert payload.nim is None

    with pytest.raises(ValidationError):
        UserCreate(password="rahasia", nama="Tanpa Email", role="mahasiswa")

    with pytest.raises(ValidationError):
        UserCreate(email="bukan-email", password="rahasia", nama="X")
    print("OK skema: email wajib & dinormalisasi, NIM opsional")


def test_admin_create_user_api_returns_email(db) -> None:
    """Pembuatan akun admin memakai email; akun baru langsung dapat login."""
    _reset(db)
    admin = _make_user(
        db, email="admin@finmind.app", nim=None, role=UserRole.ADMIN.value
    )
    token = create_access_token(subject=admin.email, role=admin.role, user_id=admin.id)

    client = TestClient(app)
    client.headers.update({"Authorization": f"Bearer {token}"})
    response = client.post(
        "/api/dashboard/admin/users",
        json={
            "email": "Mahasiswa.Baru@Mail.com",
            "password": "Test1234",
            "nama": "Mahasiswa Baru",
            "role": "mahasiswa",
        },
    )

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["email"] == "mahasiswa.baru@mail.com"
    assert body["nim"] is None

    login = TestClient(app).post(
        "/api/auth/login",
        json={"email": "mahasiswa.baru@mail.com", "password": "Test1234"},
    )
    assert login.status_code == 200, login.text
    print("OK admin API: akun baru dibuat dengan email & dapat langsung login")


def test_admin_create_user_rejects_duplicate_email(db) -> None:
    _reset(db)
    admin = _make_user(
        db, email="admin@finmind.app", nim=None, role=UserRole.ADMIN.value
    )
    _make_user(db, email="sudah.ada@mail.com", nim="244107020999")
    token = create_access_token(subject=admin.email, role=admin.role, user_id=admin.id)

    client = TestClient(app)
    client.headers.update({"Authorization": f"Bearer {token}"})
    response = client.post(
        "/api/dashboard/admin/users",
        json={
            "email": "SUDAH.ADA@mail.com",
            "password": "Test1234",
            "nama": "Duplikat",
            "role": "mahasiswa",
        },
    )

    assert response.status_code == 409, response.text
    assert "sudah.ada@mail.com" in response.json()["detail"]
    print("OK admin API: email duplikat (beda huruf besar/kecil) ditolak 409")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
