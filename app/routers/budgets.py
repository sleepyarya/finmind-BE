from typing import Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, Form, Query, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models.budget_prediction import BudgetPrediction
from app.models.user import User
from app.schemas.budget import BudgetPredictionOut, BudgetUpdate, BudgetUpsert
from app.security import get_current_user_api, require_web_mahasiswa
from app.services.finance_sync import (
    MONTH_REGEX,
    get_default_month,
    read_budget_and_prediction,
    sync_budget_and_prediction,
    validate_target_month,
)
from app.templating import templates

router = APIRouter(tags=["Budgets"])


@router.get("/mahasiswa/budgets", response_class=HTMLResponse)
def mahasiswa_budgets_page(
    request: Request,
    target_month: Optional[str] = Query(default=None),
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

    current_budget, forecast, total_income = read_budget_and_prediction(
        db=db, user_id=user.id, target_month=selected_month
    )

    history_rows = (
        db.query(BudgetPrediction)
        .filter(BudgetPrediction.user_id == user.id)
        .order_by(BudgetPrediction.periode_bulan.desc())
        .all()
    )

    return templates.TemplateResponse(
        request=request,
        name="mahasiswa/budgets.html",
        context={
            "app_name": settings.APP_NAME,
            "user": user,
            "active_page": "budgets",
            "target_month": selected_month,
            "current_budget": current_budget,
            "forecast": forecast,
            "total_income": total_income,
            "history_rows": history_rows,
            "flash_msg": msg,
            "flash_err": err,
        },
    )


@router.post("/mahasiswa/budgets")
def web_upsert_budget(
    periode_bulan: str = Form(...),
    monthly_budget: float = Form(...),
    next_url: Optional[str] = Form(default=None),
    user: User = Depends(require_web_mahasiswa),
    db: Session = Depends(get_db),
):
    target_redirect = (
        next_url
        if next_url in {"/mahasiswa/dashboard", "/mahasiswa/budgets"}
        else "/mahasiswa/budgets"
    )
    clean_month = periode_bulan.strip()
    if not MONTH_REGEX.match(clean_month):
        qs = urlencode({"err": "Format periode bulan harus YYYY-MM."})
        return RedirectResponse(url=f"{target_redirect}?{qs}", status_code=303)

    if monthly_budget < 0:
        qs = urlencode(
            {"target_month": clean_month, "err": "Anggaran bulanan tidak boleh negatif."}
        )
        return RedirectResponse(url=f"{target_redirect}?{qs}", status_code=303)

    sync_budget_and_prediction(
        db=db,
        user_id=user.id,
        target_month=clean_month,
        monthly_budget_override=monthly_budget,
        include_prediction=False,
    )

    qs = urlencode(
        {
            "target_month": clean_month,
            "msg": f"Anggaran periode {clean_month} berhasil disimpan & status risiko diperbarui.",
        }
    )
    return RedirectResponse(url=f"{target_redirect}?{qs}", status_code=303)


@router.get("/api/budgets", response_model=list[BudgetPredictionOut])
def api_list_budgets(
    current_user: User = Depends(get_current_user_api),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(BudgetPrediction)
        .filter(BudgetPrediction.user_id == current_user.id)
        .order_by(BudgetPrediction.periode_bulan.desc())
        .all()
    )
    return [BudgetPredictionOut.model_validate(r) for r in rows]


@router.get("/api/budgets/{periode_bulan}", response_model=BudgetPredictionOut)
def api_get_budget_by_month(
    periode_bulan: str,
    current_user: User = Depends(get_current_user_api),
    db: Session = Depends(get_db),
):
    validated_month = validate_target_month(periode_bulan)
    budget_row, _, _ = read_budget_and_prediction(db, current_user.id, validated_month)
    if budget_row.id is None:
        # Preserve the existing budget response contract for an unset period.
        # This creates only an empty budget record; inference is POST /ml/predict.
        budget_row, _, _ = sync_budget_and_prediction(
            db, current_user.id, validated_month, monthly_budget_override=0,
            include_prediction=False,
        )
    return BudgetPredictionOut.model_validate(budget_row)


@router.post(
    "/api/budgets",
    response_model=BudgetPredictionOut,
    status_code=status.HTTP_200_OK,
)
def api_upsert_budget(
    payload: BudgetUpsert,
    current_user: User = Depends(get_current_user_api),
    db: Session = Depends(get_db),
):
    budget_row, _, _ = sync_budget_and_prediction(
        db=db,
        user_id=current_user.id,
        target_month=payload.periode_bulan,
        monthly_budget_override=payload.monthly_budget,
        include_prediction=False,
    )
    return BudgetPredictionOut.model_validate(budget_row)


@router.put("/api/budgets/{periode_bulan}", response_model=BudgetPredictionOut)
def api_update_budget_month(
    periode_bulan: str,
    payload: BudgetUpdate,
    current_user: User = Depends(get_current_user_api),
    db: Session = Depends(get_db),
):
    validated_month = validate_target_month(periode_bulan)
    budget_row, _, _ = sync_budget_and_prediction(
        db=db,
        user_id=current_user.id,
        target_month=validated_month,
        monthly_budget_override=payload.monthly_budget,
        include_prediction=False,
    )
    return BudgetPredictionOut.model_validate(budget_row)

