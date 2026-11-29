from datetime import date, datetime
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class TransactionBase(BaseModel):
    category_id: Optional[int] = None
    kategori: Optional[str] = Field(default=None, max_length=100)
    nominal: float = Field(..., gt=0, description="Nominal transaksi dalam Rupiah")
    tanggal: date
    jenis: Literal["pemasukan", "pengeluaran"]
    catatan: Optional[str] = Field(default="", max_length=255)

    @field_validator("jenis", mode="before")
    @classmethod
    def normalize_jenis(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip().lower()
        return v

    @field_validator("kategori", mode="before")
    @classmethod
    def strip_kategori(cls, v: object) -> object:
        if isinstance(v, str):
            cleaned = v.strip()
            return cleaned or None
        return v


class TransactionCreate(TransactionBase):
    pass


class TransactionUpdate(BaseModel):
    category_id: Optional[int] = None
    kategori: Optional[str] = Field(default=None, min_length=1, max_length=100)
    nominal: Optional[float] = Field(default=None, gt=0)
    tanggal: Optional[date] = None
    jenis: Optional[Literal["pemasukan", "pengeluaran"]] = None
    catatan: Optional[str] = Field(default=None, max_length=255)

    @field_validator("jenis", mode="before")
    @classmethod
    def normalize_jenis(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip().lower()
        return v

    @field_validator("kategori", mode="before")
    @classmethod
    def strip_kategori(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip()
        return v


class TransactionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    category_id: Optional[int] = None
    kategori: str
    nominal: float
    tanggal: date
    jenis: str
    catatan: Optional[str] = ""
    created_at: Optional[datetime] = None

