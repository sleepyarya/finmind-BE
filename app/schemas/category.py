from datetime import datetime
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class CategoryBase(BaseModel):
    nama: str = Field(..., min_length=1, max_length=100)
    jenis: Literal["pemasukan", "pengeluaran"]
    ikon: str = Field(default="tag", max_length=30)
    warna: str = Field(default="#10b981", max_length=20)


class CategoryCreate(CategoryBase):
    pass


class CategoryUpdate(BaseModel):
    nama: Optional[str] = Field(default=None, min_length=1, max_length=100)
    jenis: Optional[Literal["pemasukan", "pengeluaran"]] = None
    ikon: Optional[str] = Field(default=None, max_length=30)
    warna: Optional[str] = Field(default=None, max_length=20)


class CategoryOut(CategoryBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: Optional[int] = None
    is_default: bool = False
    created_at: Optional[datetime] = None

