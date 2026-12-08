from datetime import date
from typing import Literal, Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models.budget_prediction import BudgetPrediction
from app.models.category import Category
from app.models.transaction import Transaction, TransactionType
from app.models.user import User
from app.schemas.transaction import (
    TransactionCreate,
    TransactionOut,
    TransactionUpdate,
)
from app.security import get_current_user_api, require_web_mahasiswa
from app.services.finance_sync import (
    MONTH_REGEX,
    get_default_month,
    resolve_effective_income,
    sync_budget_and_prediction,
    validate_target_month,
)
from app.templating import templates
from app.utils.month import parse_month_bounds

router = APIRouter(tags=["Transactions"])


def _resolve_category(
    db: Session,
    user_id: int,
    category_id: Optional[int],
    kategori: Optional[str],
    jenis: str,
) -> tuple[Optional[int], str]:
    if category_id is not None:
        cat = (
            db.query(Category)
            .filter(
                Category.id == category_id,
                (Category.user_id.is_(None)) | (Category.user_id == user_id),
            )
            .first()
        )
        if not cat:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Kategori tidak ditemukan.",
            )
        if cat.jenis != jenis:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Kategori '{cat.nama}' berjenis '{cat.jenis}', tidak sesuai dengan '{jenis}'.",
            )
        return cat.id, cat.nama

    clean_kat = (kategori or "").strip()
    if not clean_kat:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Kategori atau category_id wajib diisi.",
        )

    matched = (
        db.query(Category)
        .filter(
            Category.nama.ilike(clean_kat),
            Category.jenis == jenis,
            (Category.user_id.is_(None)) | (Category.user_id == user_id),
        )
        .order_by(Category.user_id.desc())
        .first()
    )
    if matched:
        return matched.id, matched.nama
    return None, clean_kat


@router.get("/mahasiswa/transactions", response_class=HTMLResponse)
def mahasiswa_transactions_page(
    request: Request,
    target_month: Optional[str] = Query(default=None),
    jenis: Optional[str] = Query(default=None),
    kategori: Optional[str] = Query(default=None),
    msg: Optional[str] = Query(default=None),
    err: Optional[str] = Query(default=None),
    user: User = Depends(require_web_mahasiswa),
    db: Session = Depends(get_db),
):
    selected_month = (
        target_month.strip()
        if target_month and MONTH_REGEX.match(target_month.strip())
        else get_default_month()
    )
    first_day, last_day, _ = parse_month_bounds(selected_month)

    clean_jenis = (jenis or "").strip().lower()
    clean_kategori = (kategori or "").strip()

    query = db.query(Transaction).filter(
        Transaction.user_id == user.id,
        Transaction.tanggal >= first_day,
        Transaction.tanggal <= last_day,
    )
    if clean_jenis in {TransactionType.PEMASUKAN.value, TransactionType.PENGELUARAN.value}:
        query = query.filter(Transaction.jenis == clean_jenis)
    if clean_kategori:
        query = query.filter(Transaction.kategori == clean_kategori)

    transactions = query.order_by(Transaction.tanggal.desc(), Transaction.id.desc()).all()

    # Compute monthly actual income & budget consistently with /mahasiswa/dashboard
    monthly_raw_income = float(
        db.query(func.coalesce(func.sum(Transaction.nominal), 0))
        .filter(
            Transaction.user_id == user.id,
            Transaction.jenis == TransactionType.PEMASUKAN.value,
            Transaction.tanggal >= first_day,
            Transaction.tanggal <= last_day,
        )
        .scalar()
        or 0
    )
    budget_row = (
        db.query(BudgetPrediction)
        .filter(
            BudgetPrediction.user_id == user.id,
            BudgetPrediction.periode_bulan == selected_month,
        )
        .first()
    )
    monthly_budget = float(budget_row.monthly_budget or 0) if budget_row else 0.0

    total_income, income_source = resolve_effective_income(
        monthly_raw_income, monthly_budget
    )
    total_expense = sum(
        float(tx.nominal)
        for tx in transactions
        if tx.jenis == TransactionType.PENGELUARAN.value
    )
    net_cashflow = round(total_income - total_expense, 2)

    categories = (
        db.query(Category)
        .filter((Category.user_id.is_(None)) | (Category.user_id == user.id))
        .order_by(Category.jenis.asc(), Category.nama.asc())
        .all()
    )

    default_tx_date = (
        date.today().isoformat()
        if selected_month == get_default_month()
        else f"{selected_month}-01"
    )

    return templates.TemplateResponse(
        request=request,
        name="mahasiswa/transactions.html",
        context={
            "app_name": settings.APP_NAME,
            "user": user,
            "active_page": "transactions",
            "target_month": selected_month,
            "filter_jenis": clean_jenis,
            "filter_kategori": clean_kategori,
            "transactions": transactions,
            "total_income": total_income,
            "income_source": income_source,
            "monthly_budget": round(monthly_budget, 2),
            "total_expense": round(total_expense, 2),
            "net_cashflow": net_cashflow,
            "categories": categories,
            "today_iso": default_tx_date,
            "flash_msg": msg,
            "flash_err": err,
        },
    )


@router.post("/mahasiswa/transactions")
def web_create_transaction(
    jenis: str = Form(...),
    kategori: str = Form(...),
    nominal: float = Form(...),
    tanggal: date = Form(...),
    catatan: str = Form(""),
    next_url: Optional[str] = Form(default=None),
    user: User = Depends(require_web_mahasiswa),
    db: Session = Depends(get_db),
):
    clean_jenis = jenis.strip().lower()
    tx_month = tanggal.strftime("%Y-%m")
    target_redirect = (
        next_url
        if next_url in {"/mahasiswa/dashboard", "/mahasiswa/transactions"}
        else "/mahasiswa/transactions"
    )

    if clean_jenis not in {
        TransactionType.PEMASUKAN.value,
        TransactionType.PENGELUARAN.value,
    }:
        qs = urlencode({"target_month": tx_month, "err": "Jenis transaksi tidak valid."})
        return RedirectResponse(url=f"{target_redirect}?{qs}", status_code=303)

    if nominal <= 0:
        qs = urlencode(
            {"target_month": tx_month, "err": "Nominal harus lebih besar dari 0."}
        )
        return RedirectResponse(url=f"{target_redirect}?{qs}", status_code=303)

    cat_id, cat_name = _resolve_category(db, user.id, None, kategori, clean_jenis)
    tx = Transaction(
        user_id=user.id,
        category_id=cat_id,
        kategori=cat_name,
        nominal=nominal,
        tanggal=tanggal,
        jenis=clean_jenis,
        catatan=catatan.strip(),
    )
    db.add(tx)
    db.commit()

    sync_budget_and_prediction(db=db, user_id=user.id, target_month=tx_month, include_prediction=False)

    qs = urlencode(
        {
            "target_month": tx_month,
            "msg": f"Transaksi {clean_jenis} ({cat_name}) berhasil disimpan & proyeksi ML disinkronkan.",
        }
    )
    return RedirectResponse(url=f"{target_redirect}?{qs}", status_code=303)


@router.post("/mahasiswa/transactions/{transaction_id}/update")
def web_update_transaction(
    transaction_id: int,
    jenis: str = Form(...),
    kategori: str = Form(...),
    nominal: float = Form(...),
    tanggal: date = Form(...),
    catatan: str = Form(""),
    user: User = Depends(require_web_mahasiswa),
    db: Session = Depends(get_db),
):
    tx = (
        db.query(Transaction)
        .filter(Transaction.id == transaction_id, Transaction.user_id == user.id)
        .first()
    )
    if not tx:
        qs = urlencode(
            {"target_month": get_default_month(), "err": "Transaksi tidak ditemukan."}
        )
        return RedirectResponse(url=f"/mahasiswa/transactions?{qs}", status_code=303)

    old_month = tx.tanggal.strftime("%Y-%m")
    new_month = tanggal.strftime("%Y-%m")
    clean_jenis = jenis.strip().lower()

    if clean_jenis not in {
        TransactionType.PEMASUKAN.value,
        TransactionType.PENGELUARAN.value,
    }:
        qs = urlencode({"target_month": old_month, "err": "Jenis transaksi tidak valid."})
        return RedirectResponse(url=f"/mahasiswa/transactions?{qs}", status_code=303)

    if nominal <= 0:
        qs = urlencode(
            {"target_month": old_month, "err": "Nominal harus lebih besar dari 0."}
        )
        return RedirectResponse(url=f"/mahasiswa/transactions?{qs}", status_code=303)

    cat_id, cat_name = _resolve_category(db, user.id, None, kategori, clean_jenis)
    tx.category_id = cat_id
    tx.kategori = cat_name
    tx.nominal = nominal
    tx.tanggal = tanggal
    tx.jenis = clean_jenis
    tx.catatan = catatan.strip()
    db.commit()

    sync_budget_and_prediction(db=db, user_id=user.id, target_month=old_month, include_prediction=False)
    if new_month != old_month:
        sync_budget_and_prediction(db=db, user_id=user.id, target_month=new_month, include_prediction=False)

    qs = urlencode(
        {
            "target_month": new_month,
            "msg": f"Transaksi ({cat_name}) berhasil diperbarui & proyeksi ML disinkronkan.",
        }
    )
    return RedirectResponse(url=f"/mahasiswa/transactions?{qs}", status_code=303)


@router.post("/mahasiswa/transactions/{transaction_id}/delete")
def web_delete_transaction(
    transaction_id: int,
    target_month: Optional[str] = Form(default=None),
    user: User = Depends(require_web_mahasiswa),
    db: Session = Depends(get_db),
):
    tx = (
        db.query(Transaction)
        .filter(Transaction.id == transaction_id, Transaction.user_id == user.id)
        .first()
    )
    month_to_redirect = target_month or get_default_month()
    if not tx:
        qs = urlencode({"target_month": month_to_redirect, "err": "Transaksi tidak ditemukan."})
        return RedirectResponse(url=f"/mahasiswa/transactions?{qs}", status_code=303)

    tx_month = tx.tanggal.strftime("%Y-%m")
    db.delete(tx)
    db.commit()

    sync_budget_and_prediction(db=db, user_id=user.id, target_month=tx_month, include_prediction=False)

    qs = urlencode(
        {
            "target_month": tx_month,
            "msg": "Transaksi berhasil dihapus & proyeksi anggaran diperbarui.",
        }
    )
    return RedirectResponse(url=f"/mahasiswa/transactions?{qs}", status_code=303)


@router.get("/api/transactions", response_model=list[TransactionOut])
def api_list_transactions(
    target_month: Optional[str] = Query(default=None, description="Filter YYYY-MM"),
    jenis: Optional[Literal["pemasukan", "pengeluaran"]] = Query(default=None),
    kategori: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user_api),
    db: Session = Depends(get_db),
):
    query = db.query(Transaction).filter(Transaction.user_id == current_user.id)

    if target_month and target_month.strip():
        validated = validate_target_month(target_month)
        first_day, last_day, _ = parse_month_bounds(validated)
        query = query.filter(
            Transaction.tanggal >= first_day, Transaction.tanggal <= last_day
        )

    if jenis:
        query = query.filter(Transaction.jenis == jenis)
    if kategori:
        query = query.filter(Transaction.kategori == kategori.strip())

    rows = (
        query.order_by(Transaction.tanggal.desc(), Transaction.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return [TransactionOut.model_validate(r) for r in rows]


@router.post(
    "/api/transactions",
    response_model=TransactionOut,
    status_code=status.HTTP_201_CREATED,
)
def api_create_transaction(
    payload: TransactionCreate,
    current_user: User = Depends(get_current_user_api),
    db: Session = Depends(get_db),
):
    cat_id, cat_name = _resolve_category(
        db=db,
        user_id=current_user.id,
        category_id=payload.category_id,
        kategori=payload.kategori,
        jenis=payload.jenis,
    )

    tx = Transaction(
        user_id=current_user.id,
        category_id=cat_id,
        kategori=cat_name,
        nominal=payload.nominal,
        tanggal=payload.tanggal,
        jenis=payload.jenis,
        catatan=(payload.catatan or "").strip(),
    )
    db.add(tx)
    db.commit()
    db.refresh(tx)

    sync_budget_and_prediction(
        db=db,
        user_id=current_user.id,
        target_month=tx.tanggal.strftime("%Y-%m"),
        include_prediction=False,
    )
    return TransactionOut.model_validate(tx)


@router.get("/api/transactions/{transaction_id}", response_model=TransactionOut)
def api_get_transaction(
    transaction_id: int,
    current_user: User = Depends(get_current_user_api),
    db: Session = Depends(get_db),
):
    tx = (
        db.query(Transaction)
        .filter(Transaction.id == transaction_id, Transaction.user_id == current_user.id)
        .first()
    )
    if not tx:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Transaksi tidak ditemukan."
        )
    return TransactionOut.model_validate(tx)


@router.put("/api/transactions/{transaction_id}", response_model=TransactionOut)
def api_update_transaction(
    transaction_id: int,
    payload: TransactionUpdate,
    current_user: User = Depends(get_current_user_api),
    db: Session = Depends(get_db),
):
    tx = (
        db.query(Transaction)
        .filter(Transaction.id == transaction_id, Transaction.user_id == current_user.id)
        .first()
    )
    if not tx:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Transaksi tidak ditemukan."
        )

    old_month = tx.tanggal.strftime("%Y-%m")
    new_jenis = payload.jenis or tx.jenis

    if payload.category_id is not None or payload.kategori is not None:
        cat_id, cat_name = _resolve_category(
            db=db,
            user_id=current_user.id,
            category_id=payload.category_id,
            kategori=payload.kategori if payload.kategori is not None else tx.kategori,
            jenis=new_jenis,
        )
        tx.category_id = cat_id
        tx.kategori = cat_name

    if payload.nominal is not None:
        tx.nominal = payload.nominal
    if payload.tanggal is not None:
        tx.tanggal = payload.tanggal
    if payload.jenis is not None:
        tx.jenis = payload.jenis
    if payload.catatan is not None:
        tx.catatan = payload.catatan.strip()

    db.commit()
    db.refresh(tx)

    new_month = tx.tanggal.strftime("%Y-%m")
    sync_budget_and_prediction(db=db, user_id=current_user.id, target_month=old_month, include_prediction=False)
    if new_month != old_month:
        sync_budget_and_prediction(db=db, user_id=current_user.id, target_month=new_month, include_prediction=False)

    return TransactionOut.model_validate(tx)


@router.delete("/api/transactions/{transaction_id}")
def api_delete_transaction(
    transaction_id: int,
    current_user: User = Depends(get_current_user_api),
    db: Session = Depends(get_db),
):
    tx = (
        db.query(Transaction)
        .filter(Transaction.id == transaction_id, Transaction.user_id == current_user.id)
        .first()
    )
    if not tx:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Transaksi tidak ditemukan."
        )

    tx_month = tx.tanggal.strftime("%Y-%m")
    db.delete(tx)
    db.commit()

    sync_budget_and_prediction(db=db, user_id=current_user.id, target_month=tx_month, include_prediction=False)
    return {"message": "Transaksi berhasil dihapus.", "id": transaction_id}

