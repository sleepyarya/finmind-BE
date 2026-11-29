from datetime import datetime
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class LoginRequest(BaseModel):
    nim: str = Field(..., min_length=1, max_length=50, description="NIM atau username login")
    password: str = Field(..., min_length=1, max_length=72)


class UserCreate(BaseModel):
    nim: str = Field(..., min_length=2, max_length=50)
    password: str = Field(..., min_length=4, max_length=72)
    nama: str = Field(..., min_length=2, max_length=120)
    role: Literal["admin", "mahasiswa"] = "mahasiswa"


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    nim: str
    nama: str
    role: str
    created_at: Optional[datetime] = None


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    redirect_url: str
    user: UserOut

