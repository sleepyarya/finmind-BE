from datetime import datetime
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


def _normalize_email(value: Optional[str]) -> Optional[str]:
    """Huruf kecil + tanpa spasi tepi, atau ``None`` bila kosong.

    Login dan pembuatan akun wajib memakai fungsi yang sama; kalau tidak,
    ``Budi@Mail.com`` saat daftar dan ``budi@mail.com`` saat login akan
    dianggap dua akun berbeda.
    """
    if value is None:
        return None
    clean = value.strip().lower()
    return clean or None


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=1, max_length=160, description="Email login")
    password: str = Field(..., min_length=1, max_length=72)

    @field_validator("email")
    @classmethod
    def _normalize(cls, value: str) -> str:
        clean = _normalize_email(value)
        if not clean:
            raise ValueError("Email wajib diisi.")
        return clean


class UserCreate(BaseModel):
    """Body pembuatan akun oleh admin.

    ``email`` adalah kredensial login dan wajib diisi; ``nim`` hanya identitas
    akademik sehingga boleh dikosongkan (mis. untuk akun admin).
    """

    email: str = Field(..., min_length=3, max_length=160)
    password: str = Field(..., min_length=4, max_length=72)
    nama: str = Field(..., min_length=2, max_length=120)
    role: Literal["admin", "mahasiswa"] = "mahasiswa"
    nim: Optional[str] = Field(default=None, max_length=50)

    @field_validator("email")
    @classmethod
    def _normalize_email_field(cls, value: str) -> str:
        clean = _normalize_email(value)
        if not clean or "@" not in clean:
            raise ValueError("Email tidak valid.")
        return clean

    @field_validator("nim")
    @classmethod
    def _normalize_nim(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        clean = value.strip()
        return clean or None


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    nim: Optional[str] = None
    email: str
    nama: str
    role: str
    created_at: Optional[datetime] = None


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    redirect_url: str
    user: UserOut



class RegisterRequest(BaseModel):
    """Public registration always creates a mahasiswa account."""

    model_config = ConfigDict(extra="forbid")

    nama: str = Field(min_length=2, max_length=120)
    email: str = Field(min_length=3, max_length=160)
    password: str = Field(min_length=8, max_length=72)
    nim: Optional[str] = Field(default=None, max_length=50)

    @field_validator("nama", "email", "nim", mode="before")
    @classmethod
    def trim_input(cls, value):
        return value.strip() if isinstance(value, str) else value

    @field_validator("email")
    @classmethod
    def valid_email(cls, value: str) -> str:
        import re
        clean = _normalize_email(value)
        if not clean or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", clean):
            raise ValueError("Email tidak valid.")
        return clean

    @field_validator("password")
    @classmethod
    def password_bytes(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 72:
            raise ValueError("Kata sandi maksimal 72 byte.")
        return value

    @field_validator("nim")
    @classmethod
    def optional_nim(cls, value: Optional[str]) -> Optional[str]:
        return value or None
