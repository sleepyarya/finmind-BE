from datetime import date
from typing import Literal, Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import ValidationError
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models.budget_prediction import BudgetPrediction, PredictionState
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
    compute_real_risk_status,
    compute_risk_status,
    get_default_month,
    validate_target_month,
)
from app.templating import templates
from app.utils.month import parse_month_bounds

router = APIRouter(tags=["Dashboard"])


def _safe_month_param(target_month: Optional[str]) -> str:
    if target_month and MONTH_REGEX.match(target_month.strip()):
        return target_month.strip()
    return get_default_month()


def _first_validation_message(error: ValidationError) -> str:
    """Pesan validasi pertama dalam bahasa manusia untuk flash web.

    Form HTML tidak punya jalur 422 seperti API JSON, jadi kegagalan
    ``UserCreate`` (mis. email tanpa ``@``) harus diubah menjadi ``err=`` agar
    pengguna melihat sebabnya, bukan halaman error mentah.
    """
    for item in error.errors():
        message = str(item.get("msg", "")).replace("Value error, ", "").strip()
        if message:
            return message
    return "Data akun tidak valid."


def _count_prediction_states(rows: list[StudentRiskRow]) -> dict[str, int]:
    """Distribusi kesegaran snapshot prediksi (``never`` / ``fresh`` / ``stale``).

    Dipisahkan dari ``risk_counts`` supaya dua pertanyaan berbeda tidak
    tercampur: "seberapa berisiko mahasiswa ini **sekarang**" (``risk_counts``)
    dan "apakah angka prediksinya masih bisa dipercaya"
    (``prediction_state_counts``).
    """
    counts = {"never": 0, "fresh": 0, "stale": 0}
    for row in rows:
        state = row.prediction_state or PredictionState.NEVER.value
        counts[state] = counts.get(state, 0) + 1
    return counts


def _has_risk_basis(row: StudentRiskRow) -> bool:
    """True bila risiko aktual mahasiswa **dapat** dihitung dari data nyata.

    Dasar perhitungannya adalah anggaran bulanan: tanpa anggaran tidak ada
    pembanding, sehingga mahasiswa tidak boleh dimasukkan ke ``safe`` (yang
    berarti "dinilai aman") maupun ``warning``. Mereka masuk ``unrated``.

    Realisasi **tidak** boleh menjadi dasar pengganti: belanja tanpa anggaran
    bukan "aman", dan belanja nol tanpa anggaran juga bukan "aman" — keduanya
    hanya tidak dapat dinilai.
    """
    return round(float(row.monthly_budget or 0), 2) > 0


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

    risk_counts = {
        "safe": 0,
        "warning": 0,
        "overbudget": 0,
        #: Mahasiswa yang tidak punya dasar perhitungan risiko (anggaran 0).
        #: Bukan ``safe``: "tidak dapat dinilai" berbeda dari "dinilai aman".
        "unrated": 0,
    }
    student_monitor: list[StudentRiskRow] = []
    total_budget_month = 0.0
    total_expense_month = 0.0

    for mhs in mahasiswa_users:
        bp = budgets_by_user.get(mhs.id)
        actual_exp = round(expense_by_user.get(mhs.id, 0.0), 2)

        # Anggaran & snapshot prediksi dibaca **apa adanya** dari baris tersimpan.
        # Sebelumnya prediksi di sini ditimpa ``max(realisasi, prediksi)`` sehingga
        # angka ML yang lebih kecil dari realisasi hilang dan dashboard admin
        # menampilkan sesuatu yang bukan keluaran model.
        budget_amt = round(float(bp.monthly_budget), 2) if bp else 0.0
        pred_exp = round(float(bp.ml_predicted_expense), 2) if bp else 0.0
        # ``projected_end_balance`` adalah kolom snapshot: nilainya dihitung saat
        # prediksi dibuat, memakai anggaran saat itu. Menghitung ulang di sini
        # dengan anggaran terbaru akan mencampur dua basis yang berbeda.
        proj_bal = round(float(bp.projected_end_balance), 2) if bp else 0.0
        real_rem = round(budget_amt - actual_exp, 2)

        # Dua risiko dengan basis berbeda dan sengaja tidak saling menimpa:
        # ``predicted_risk_status`` dari snapshot prediksi (bisa basi),
        # ``real_risk_status`` selalu dari realisasi terbaru.
        predicted_risk = compute_risk_status(
            monthly_budget=budget_amt,
            current_expense=actual_exp,
            ml_predicted_expense=pred_exp,
            projected_expense=pred_exp,
        )
        real_risk = compute_real_risk_status(
            monthly_budget=budget_amt,
            current_expense=actual_exp,
        )

        total_budget_month += budget_amt
        total_expense_month += actual_exp

        monitor_row = StudentRiskRow(
            user_id=mhs.id,
            email=mhs.email or '',
            nim=mhs.nim,
            nama=mhs.nama,
            monthly_budget=budget_amt,
            current_expense=actual_exp,
            ml_predicted_expense=pred_exp,
            real_remaining_budget=real_rem,
            projected_end_balance=proj_bal,
            risk_status=predicted_risk,
            # State & basis snapshot. Baris tanpa BudgetPrediction belum
            # pernah punya snapshot, jadi ``never``.
            prediction_state=bp.prediction_state if bp else "never",
            prediction_basis_expense=(
                round(float(bp.prediction_basis_expense), 2)
                if bp and bp.prediction_basis_expense is not None
                else None
            ),
            prediction_basis_budget=(
                round(float(bp.prediction_basis_budget), 2)
                if bp and bp.prediction_basis_budget is not None
                else None
            ),
            prediction_synced_at=(
                bp.prediction_synced_at.isoformat()
                if bp and bp.prediction_synced_at
                else None
            ),
            # ``risk_status`` di atas diturunkan dari snapshot prediksi,
            # jadi nama eksplisitnya adalah ``predicted_risk_status``.
            predicted_risk_status=predicted_risk,
            real_risk_status=real_risk,
        )
        student_monitor.append(monitor_row)

        # ``risk_counts`` = risiko **aktual** mahasiswa, bukan campuran dengan
        # estimasi ML. Estimasi yang basi atau belum ada tidak boleh membuat
        # mahasiswa terlihat lebih aman/berisiko daripada kenyataannya, dan
        # ``prediction_state`` tidak boleh menentukan bucket risiko.
        #
        # Mahasiswa tanpa anggaran tidak dimasukkan ke ``safe``: tidak punya
        # dasar pembanding berarti **tidak dapat dinilai**, bukan aman.
        if _has_risk_basis(monitor_row):
            bucket = monitor_row.real_risk_status or "unrated"
        else:
            bucket = "unrated"
        risk_counts[bucket] = risk_counts.get(bucket, 0) + 1

    total_budget_month = round(total_budget_month, 2)
    total_expense_month = round(total_expense_month, 2)

    return AdminDashboardSummaryResponse(
        target_month=target_month,
        total_users=total_users,
        total_mahasiswa=total_mahasiswa,
        total_admin=total_admin,
        total_transactions_month=int(tx_count_month),
        total_volume_month=round(tx_volume_month, 2),
        total_budget_month=total_budget_month,
        total_expense_month=total_expense_month,
        total_real_remaining_month=round(
            total_budget_month - total_expense_month, 2
        ),
        risk_counts=risk_counts,
        prediction_state_counts=_count_prediction_states(student_monitor),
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
            # Template memakai ini untuk tidak menampilkan tombol "Perbarui
            # Prediksi" yang pasti gagal saat layanan ML dimatikan.
            "ml_enabled": settings.ML_SERVICE_ENABLED,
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
    email: str = Form(...),
    nama: str = Form(...),
    password: str = Form(...),
    role: Literal["admin", "mahasiswa"] = Form("mahasiswa"),
    nim: Optional[str] = Form(default=None),
    target_month: Optional[str] = Form(default=None),
    admin_user: User = Depends(require_web_admin),
    db: Session = Depends(get_db),
):
    month_param = _safe_month_param(target_month)
    try:
        payload = UserCreate(
            email=email,
            nama=nama,
            password=password,
            role=role,
            nim=nim,
        )
    except ValidationError as error:
        qs = urlencode(
            {"target_month": month_param, "err": _first_validation_message(error)}
        )
        return RedirectResponse(url=f"/admin/dashboard?{qs}", status_code=303)

    existing = db.query(User).filter(func.lower(User.email) == payload.email).first()
    if existing:
        qs = urlencode(
            {
                "target_month": month_param,
                "err": f"Email '{payload.email}' sudah terdaftar.",
            }
        )
        return RedirectResponse(url=f"/admin/dashboard?{qs}", status_code=303)

    if payload.nim and db.query(User).filter(User.nim == payload.nim).first():
        qs = urlencode(
            {"target_month": month_param, "err": f"NIM '{payload.nim}' sudah terdaftar."}
        )
        return RedirectResponse(url=f"/admin/dashboard?{qs}", status_code=303)

    new_user = User(
        email=payload.email,
        nim=payload.nim,
        nama=payload.nama.strip(),
        password_hash=hash_password(payload.password),
        role=payload.role,
    )
    db.add(new_user)
    db.commit()

    qs = urlencode(
        {
            "target_month": month_param,
            "msg": f"Akun {payload.role} '{payload.email}' berhasil ditambahkan.",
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
    if db.query(User).filter(func.lower(User.email) == payload.email).first():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Email '{payload.email}' sudah digunakan.",
        )

    if payload.nim and db.query(User).filter(User.nim == payload.nim).first():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"NIM '{payload.nim}' sudah digunakan.",
        )

    new_user = User(
        email=payload.email,
        nim=payload.nim,
        nama=payload.nama.strip(),
        password_hash=hash_password(payload.password),
        role=payload.role,
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return UserOut.model_validate(new_user)
