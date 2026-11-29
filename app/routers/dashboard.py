from datetime import date
from typing import Literal, Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.ml.expense_forecaster import parse_month_bounds
from app.models.budget_prediction import BudgetPrediction
from app.models.category import Category
from app.models.transaction import Transaction, TransactionType
from app.models.user import User, UserRole
from app.schemas.auth import UserCreate, UserOut
from app.schemas.dashboard import (
    AdminDashboardSummaryResponse,
    DashboardSummaryResponse,
    StudentRiskRow,
)
from app.security import (
    get_current_user_api,
    hash_password,
    require_api_admin,
    require_web_admin,
    require_web_mahasiswa,
)
from app.services.finance_sync import (
    MONTH_REGEX,
    build_dashboard_summary,
    compute_risk_status,
    get_default_month,
    validate_target_month,
)
from app.templating import templates

router = APIRouter(tags=["Dashboard"])


def _safe_month_param(target_month: Optional[str]) -> str:
    if target_month and MONTH_REGEX.match(target_month.strip()):
        return target_month.strip()
    return get_default_month()


def _build_admin_overview(db: Session, target_month: str) -> AdminDashboardSummaryResponse:
    first_day, last_day, _ = parse_month_bounds(target_month)

    users = db.query(User).order_by(User.created_at.desc(), User.id.asc()).all()
    total_users = len(users)
    mahasiswa_users = [u for u in users if u.role == UserRole.MAHASISWA.value]
    total_mahasiswa = len(mahasiswa_users)
    total_admin = total_users - total_mahasiswa

    # Aggregate monthly transactions across all users
    tx_count_month = (
        db.query(func.count(Transaction.id))
        .filter(Transaction.tanggal >= first_day, Transaction.tanggal <= last_day)
        .scalar()
        or 0
    )
    tx_volume_month = float(
        db.query(func.coalesce(func.sum(Transaction.nominal), 0))
        .filter(Transaction.tanggal >= first_day, Transaction.tanggal <= last_day)
        .scalar()
        or 0
    )

    # Fetch expense sums per user for target_month
    expense_by_user = {
        uid: float(total or 0)
        for uid, total in db.query(
            Transaction.user_id, func.coalesce(func.sum(Transaction.nominal), 0)
        )
        .filter(
            Transaction.jenis == TransactionType.PENGELUARAN.value,
            Transaction.tanggal >= first_day,
            Transaction.tanggal <= last_day,
        )
        .group_by(Transaction.user_id)
        .all()
    }

    # Fetch stored budget predictions for target_month
    budgets_by_user = {
        bp.user_id: bp
        for bp in db.query(BudgetPrediction)
        .filter(BudgetPrediction.periode_bulan == target_month)
        .all()
    }

    risk_counts = {"safe": 0, "warning": 0, "overbudget": 0}
    student_monitor: list[StudentRiskRow] = []

    for mhs in mahasiswa_users:
        bp = budgets_by_user.get(mhs.id)
        actual_exp = round(expense_by_user.get(mhs.id, 0.0), 2)
        budget_amt = round(float(bp.monthly_budget), 2) if bp else 0.0
        pred_exp = (
            round(max(actual_exp, float(bp.ml_predicted_expense)), 2)
            if bp
            else actual_exp
        )
        real_rem = round(budget_amt - actual_exp, 2)
        proj_bal = round(budget_amt - pred_exp, 2)
        risk = compute_risk_status(budget_amt, actual_exp, pred_exp)
        risk_counts[risk] = risk_counts.get(risk, 0) + 1

        student_monitor.append(
            StudentRiskRow(
                user_id=mhs.id,
                nim=mhs.nim,
                nama=mhs.nama,
                monthly_budget=budget_amt,
                current_expense=actual_exp,
                ml_predicted_expense=pred_exp,
                real_remaining_budget=real_rem,
                projected_end_balance=proj_bal,
                risk_status=risk,
                spending_cluster=bp.spending_cluster if bp else "Belum Dianalisis",
            )
        )

    return AdminDashboardSummaryResponse(
        target_month=target_month,
        total_users=total_users,
        total_mahasiswa=total_mahasiswa,
        total_admin=total_admin,
        total_transactions_month=int(tx_count_month),
        total_volume_month=round(tx_volume_month, 2),
        risk_counts=risk_counts,
        student_monitor=student_monitor,
    )


@router.get("/mahasiswa/dashboard", response_class=HTMLResponse)
def mahasiswa_dashboard_page(
    request: Request,
    target_month: Optional[str] = Query(default=None),
    msg: Optional[str] = Query(default=None),
    err: Optional[str] = Query(default=None),
    user: User = Depends(require_web_mahasiswa),
    db: Session = Depends(get_db),
):
    selected_month = _safe_month_param(target_month)
    summary = build_dashboard_summary(db=db, user_id=user.id, target_month=selected_month)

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
        name="mahasiswa/dashboard.html",
        context={
            "app_name": settings.APP_NAME,
            "user": user,
            "active_page": "dashboard",
            "target_month": selected_month,
            "summary": summary,
            "categories": categories,
            "today_iso": default_tx_date,
            "flash_msg": msg,
            "flash_err": err,
        },
    )


@router.get("/admin/dashboard", response_class=HTMLResponse)
def admin_dashboard_page(
    request: Request,
    target_month: Optional[str] = Query(default=None),
    msg: Optional[str] = Query(default=None),
    err: Optional[str] = Query(default=None),
    user: User = Depends(require_web_admin),
    db: Session = Depends(get_db),
):
    selected_month = _safe_month_param(target_month)
    admin_summary = _build_admin_overview(db=db, target_month=selected_month)
    all_users = db.query(User).order_by(User.id.asc()).all()

    return templates.TemplateResponse(
        request=request,
        name="admin/dashboard.html",
        context={
            "app_name": settings.APP_NAME,
            "user": user,
            "active_page": "admin_dashboard",
            "target_month": selected_month,
            "admin_summary": admin_summary,
            "all_users": all_users,
            "flash_msg": msg,
            "flash_err": err,
        },
    )


@router.post("/admin/users")
def admin_create_user_web(
    nim: str = Form(...),
    nama: str = Form(...),
    password: str = Form(...),
    role: Literal["admin", "mahasiswa"] = Form("mahasiswa"),
    target_month: Optional[str] = Form(default=None),
    admin_user: User = Depends(require_web_admin),
    db: Session = Depends(get_db),
):
    month_param = _safe_month_param(target_month)
    clean_nim = nim.strip()
    if db.query(User).filter(User.nim == clean_nim).first():
        qs = urlencode(
            {"target_month": month_param, "err": f"NIM '{clean_nim}' sudah terdaftar."}
        )
        return RedirectResponse(url=f"/admin/dashboard?{qs}", status_code=303)

    new_user = User(
        nim=clean_nim,
        nama=nama.strip(),
        password_hash=hash_password(password),
        role=role,
    )
    db.add(new_user)
    db.commit()

    qs = urlencode(
        {
            "target_month": month_param,
            "msg": f"Akun {role} '{clean_nim}' berhasil ditambahkan.",
        }
    )
    return RedirectResponse(url=f"/admin/dashboard?{qs}", status_code=303)


@router.get("/api/dashboard/summary", response_model=DashboardSummaryResponse)
def api_dashboard_summary(
    target_month: Optional[str] = Query(default=None, description="Format YYYY-MM"),
    current_user: User = Depends(get_current_user_api),
    db: Session = Depends(get_db),
):
    validated_month = validate_target_month(target_month)
    summary = build_dashboard_summary(
        db=db, user_id=current_user.id, target_month=validated_month
    )
    return DashboardSummaryResponse.model_validate(summary)


@router.get("/api/dashboard/admin/summary", response_model=AdminDashboardSummaryResponse)
def api_admin_dashboard_summary(
    target_month: Optional[str] = Query(default=None, description="Format YYYY-MM"),
    admin_user: User = Depends(require_api_admin),
    db: Session = Depends(get_db),
):
    validated_month = validate_target_month(target_month)
    return _build_admin_overview(db=db, target_month=validated_month)


@router.post(
    "/api/dashboard/admin/users",
    response_model=UserOut,
    status_code=status.HTTP_201_CREATED,
)
def api_admin_create_user(
    payload: UserCreate,
    admin_user: User = Depends(require_api_admin),
    db: Session = Depends(get_db),
):
    clean_nim = payload.nim.strip()
    if db.query(User).filter(User.nim == clean_nim).first():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"NIM '{clean_nim}' sudah digunakan.",
        )

    new_user = User(
        nim=clean_nim,
        nama=payload.nama.strip(),
        password_hash=hash_password(payload.password),
        role=payload.role,
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return UserOut.model_validate(new_user)
