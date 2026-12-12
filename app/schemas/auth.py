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

