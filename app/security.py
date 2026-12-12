from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
from fastapi import Depends, HTTPException, Request, status
from jose import JWTError, jwt
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models.user import User, UserRole


class WebAuthRedirect(Exception):
    """Exception used to redirect unauthenticated or wrong-role web view requests."""

    def __init__(self, target_url: str):
        self.target_url = target_url


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    password_bytes = plain_password.encode("utf-8")
    if len(password_bytes) > 72:
        raise ValueError("Password maksimal 72 byte.")
    hashed = bcrypt.hashpw(password_bytes, bcrypt.gensalt(rounds=12))
    return hashed.decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    if not plain_password or not password_hash:
        return False
    password_bytes = plain_password.encode("utf-8")
    if len(password_bytes) > 72:
        return False
    normalized_hash = (
        "$2b$" + password_hash[4:]
        if password_hash.startswith("$2y$")
        else password_hash
    )
    try:
        return bcrypt.checkpw(password_bytes, normalized_hash.encode("utf-8"))
    except ValueError:
        return False


def create_access_token(
    subject: str,
    role: str,
    user_id: int,
    expires_delta: Optional[timedelta] = None,
) -> str:
    """Create a signed JWT access token."""
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    payload = {
        "sub": subject,
        "role": role,
        "uid": user_id,
        "exp": expire,
    }
    return jwt.encode(payload, settings.SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def decode_access_token(token: str) -> Optional[dict]:
    """Decode and validate a JWT access token."""
    try:
        return jwt.decode(
            token, settings.SECRET_KEY, algorithms=[settings.JWT_ALGORITHM]
        )
    except JWTError:
        return None


def extract_token_from_request(request: Request) -> Optional[str]:
    """Extract JWT token from Authorization Bearer header or HttpOnly session cookie."""
    auth_header = request.headers.get("Authorization")
    if auth_header and auth_header.lower().startswith("bearer "):
        token = auth_header.split(" ", 1)[1].strip()
        if token:
            return token

    cookie_token = request.cookies.get(settings.AUTH_COOKIE_NAME)
    if cookie_token:
        return cookie_token.strip()
    return None


def _find_user_by_subject(db: Session, subject: str) -> Optional[User]:
    """Cari pengguna dari klaim ``sub`` token.

    ``sub`` berisi NIM bila pengguna memilikinya (identitas lama dipertahankan
    agar audit ML tidak berubah), dan berisi email untuk akun tanpa NIM. Karena
    itu kedua kolom dicoba; tanpa ini akun berbasis email akan lolos login
    tetapi setiap request berikutnya gagal 401.
    """
    clean = (subject or "").strip()
    if not clean:
        return None

    user = db.query(User).filter(User.nim == clean).first()
    if user:
        return user
    return db.query(User).filter(func.lower(User.email) == clean.lower()).first()


def get_optional_user(
    request: Request, db: Session = Depends(get_db)
) -> Optional[User]:
    """Return the authenticated User if a valid token exists, otherwise None."""
    token = extract_token_from_request(request)
    if not token:
        return None

    payload = decode_access_token(token)
    if not payload:
        return None

    subject = payload.get("sub")
    if not subject:
        return None

    return _find_user_by_subject(db, subject)


def get_current_user_api(
    user: Optional[User] = Depends(get_optional_user),
) -> User:
    """Require an authenticated user for JSON API endpoints."""
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Autentikasi diperlukan. Silakan login terlebih dahulu.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def require_api_admin(user: User = Depends(get_current_user_api)) -> User:
    """Require admin role for JSON API endpoints."""
    if user.role != UserRole.ADMIN.value:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Akses ditolak. Hanya admin yang diizinkan.",
        )
    return user


def require_api_mahasiswa(user: User = Depends(get_current_user_api)) -> User:
    """Require mahasiswa role for student JSON API endpoints."""
    if user.role != UserRole.MAHASISWA.value:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Akses ditolak. Endpoint ini khusus untuk akun mahasiswa.",
        )
    return user


def get_current_user_web(
    user: Optional[User] = Depends(get_optional_user),
) -> User:
    """Require an authenticated user for Jinja2 web views."""
    if not user:
        raise WebAuthRedirect("/login")
    return user


def require_web_mahasiswa(
    user: User = Depends(get_current_user_web),
) -> User:
    """Require mahasiswa role for web pages, redirecting admin to admin dashboard."""
    if user.role != UserRole.MAHASISWA.value:
        raise WebAuthRedirect("/admin/dashboard")
    return user


def require_web_admin(
    user: User = Depends(get_current_user_web),
) -> User:
    """Require admin role for web pages, redirecting mahasiswa to student dashboard."""
    if user.role != UserRole.ADMIN.value:
        raise WebAuthRedirect("/mahasiswa/dashboard")
    return user


def dashboard_url_for_role(role: str) -> str:
    """Resolve post-login redirect URL based on user role."""
    if role == UserRole.ADMIN.value:
        return "/admin/dashboard"
    return "/mahasiswa/dashboard"

