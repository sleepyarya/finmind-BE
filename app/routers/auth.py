from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy import func
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError

from app.config import settings
from app.database import get_db
from app.models.user import User, UserRole
from app.schemas.auth import LoginRequest, LoginResponse, RegisterRequest, UserOut, _normalize_email
from app.security import (
    create_access_token,
    dashboard_url_for_role,
    get_current_user_api,
    get_optional_user,
    verify_password,
    hash_password,
)
from app.templating import templates

router = APIRouter(tags=["Authentication"])


def _find_user_by_email(db: Session, email: str) -> User | None:
    """Cari pengguna berdasarkan email login.

    Email disimpan huruf kecil, tetapi perbandingan di sini tetap memakai
    ``lower()`` agar akun lama yang terlanjur tersimpan dengan huruf besar
    tidak mendadak tidak dapat masuk. Hanya satu kredensial ini yang dipakai:
    NIM tidak lagi bisa dipakai untuk login.
    """
    clean = _normalize_email(email)
    if not clean:
        return None
    return (
        db.query(User)
        .filter(func.lower(User.email) == clean)
        .first()
    )


def _set_auth_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=settings.AUTH_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=settings.is_production,
        max_age=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        path="/",
    )


@router.get("/", response_class=RedirectResponse)
def root_redirect(user: User | None = Depends(get_optional_user)):
    if user:
        return RedirectResponse(
            url=dashboard_url_for_role(user.role), status_code=status.HTTP_303_SEE_OTHER
        )
    return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request, user: User | None = Depends(get_optional_user)):
    if user:
        return RedirectResponse(
            url=dashboard_url_for_role(user.role), status_code=status.HTTP_303_SEE_OTHER
        )
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={
            "app_name": settings.APP_NAME,
            "app_debug": settings.APP_DEBUG,
            "error": None,
            "email": "",
        },
    )


@router.post("/login")
def login_submit(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    clean_email = _normalize_email(email) or ""
    user = _find_user_by_email(db, clean_email)

    if not user or not verify_password(password, user.password_hash):
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={
                "app_name": settings.APP_NAME,
                "app_debug": settings.APP_DEBUG,
                "error": "Email atau password salah. Silakan periksa kembali.",
                "email": clean_email,
            },
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    # ``sub`` tetap berisi NIM bila ada agar identitas JWT & audit ML tidak
    # berubah; akun tanpa NIM memakai emailnya. Pencarian pengguna dari token
    # menangani kedua bentuk tersebut (lihat ``get_optional_user``).
    token = create_access_token(
        subject=user.nim or user.email, role=user.role, user_id=user.id
    )
    redirect_target = dashboard_url_for_role(user.role)
    response = RedirectResponse(url=redirect_target, status_code=status.HTTP_303_SEE_OTHER)
    _set_auth_cookie(response, token)
    return response


@router.get("/logout")
def web_logout():
    response = RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
    response.delete_cookie(key=settings.AUTH_COOKIE_NAME, path="/")
    return response


@router.post("/api/auth/login", response_model=LoginResponse)
def api_login(
    payload: LoginRequest,
    response: Response,
    db: Session = Depends(get_db),
):
    user = _find_user_by_email(db, payload.email)

    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Email atau password tidak valid.",
        )

    token = create_access_token(
        subject=user.nim or user.email, role=user.role, user_id=user.id
    )
    _set_auth_cookie(response, token)

    return LoginResponse(
        access_token=token,
        token_type="bearer",
        redirect_url=dashboard_url_for_role(user.role),
        user=UserOut.model_validate(user),
    )


@router.post("/api/auth/logout")
def api_logout(response: Response):
    response.delete_cookie(key=settings.AUTH_COOKIE_NAME, path="/")
    return {"message": "Logout berhasil."}


@router.get("/api/auth/me", response_model=UserOut)
def api_me(current_user: User = Depends(get_current_user_api)):
    return UserOut.model_validate(current_user)



@router.post("/api/auth/register", response_model=UserOut, status_code=201)
def api_register(payload: RegisterRequest, db: Session = Depends(get_db)):
    if _find_user_by_email(db, payload.email):
        raise HTTPException(status_code=409, detail="Email sudah terdaftar. Silakan masuk.")
    if payload.nim and db.query(User).filter(User.nim == payload.nim).first():
        raise HTTPException(status_code=409, detail="NIM sudah terdaftar.")
    user = User(
        nama=payload.nama,
        nim=payload.nim,
        email=payload.email,
        password_hash=hash_password(payload.password),
        role=UserRole.MAHASISWA.value,
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="Email atau NIM sudah terdaftar.") from None
    db.refresh(user)
    return UserOut.model_validate(user)
