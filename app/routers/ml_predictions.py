from typing import Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Body, Depends, Form, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models.user import User
from app.schemas.ml_prediction import (
    CategoryPredictionItem,
    ClusterAnalysis,
    MLPredictionResponse,
    MLPredictRequest,
)
from app.security import get_current_user_api, require_web_mahasiswa
from app.services.finance_sync import (
    MONTH_REGEX,
    get_default_month,
    sync_budget_and_prediction,
    validate_target_month,
)
from app.templating import templates

router = APIRouter(tags=["ML Predictions"])


def _build_ml_response(
    db: Session, user_id: int, periode_bulan: str
) -> MLPredictionResponse:
    budget_row, forecast, _ = sync_budget_and_prediction(
        db=db, user_id=user_id, target_month=periode_bulan
    )

    return MLPredictionResponse(
        periode_bulan=periode_bulan,
        model_mode=forecast.model_mode,
        training_samples=forecast.training_samples,
        ml_confidence=forecast.ml_confidence,
        monthly_budget=round(float(budget_row.monthly_budget or 0), 2),
        current_expense=round(float(budget_row.current_expense or 0), 2),
        ml_predicted_expense=round(float(budget_row.ml_predicted_expense or 0), 2),
        real_remaining_budget=round(float(budget_row.real_remaining_budget or 0), 2),
        projected_end_balance=round(float(budget_row.projected_end_balance or 0), 2),
        risk_status=budget_row.risk_status,
        category_predictions=[
            CategoryPredictionItem.model_validate(item)
            for item in forecast.category_predictions
        ],
        cluster_analysis=ClusterAnalysis.model_validate(forecast.cluster_analysis),
    )


@router.get("/mahasiswa/predictions", response_class=HTMLResponse)
def mahasiswa_predictions_page(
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
    budget_row, forecast, _ = sync_budget_and_prediction(
        db=db, user_id=user.id, target_month=selected_month
    )

    return templates.TemplateResponse(
        request=request,
        name="mahasiswa/predictions.html",
        context={
            "app_name": settings.APP_NAME,
            "user": user,
            "active_page": "predictions",
            "target_month": selected_month,
            "budget_row": budget_row,
            "forecast": forecast,
            "flash_msg": msg,
            "flash_err": err,
        },
    )


@router.post("/mahasiswa/predictions/run")
def web_run_ml_prediction(
    target_month: Optional[str] = Form(default=None),
    user: User = Depends(require_web_mahasiswa),
    db: Session = Depends(get_db),
):
    selected_month = (
        target_month.strip()
        if target_month and MONTH_REGEX.match(target_month.strip())
        else get_default_month()
    )
    sync_budget_and_prediction(db=db, user_id=user.id, target_month=selected_month)
    qs = urlencode(
        {
            "target_month": selected_month,
            "msg": f"Model Random Forest & K-Means berhasil dijalankan ulang untuk {selected_month}.",
        }
    )
    return RedirectResponse(url=f"/mahasiswa/predictions?{qs}", status_code=303)


@router.post("/api/ml/predict", response_model=MLPredictionResponse)
def api_run_ml_prediction(
    target_month: Optional[str] = Query(default=None, description="Format YYYY-MM"),
    payload: Optional[MLPredictRequest] = Body(default=None),
    current_user: User = Depends(get_current_user_api),
    db: Session = Depends(get_db),
):
    chosen_month = target_month or (payload.target_month if payload else None)
    validated_month = validate_target_month(chosen_month)
    return _build_ml_response(db=db, user_id=current_user.id, periode_bulan=validated_month)


@router.get("/api/ml/predictions/{periode_bulan}", response_model=MLPredictionResponse)
def api_get_ml_prediction(
    periode_bulan: str,
    current_user: User = Depends(get_current_user_api),
    db: Session = Depends(get_db),
):
    validated_month = validate_target_month(periode_bulan)
    return _build_ml_response(db=db, user_id=current_user.id, periode_bulan=validated_month)
