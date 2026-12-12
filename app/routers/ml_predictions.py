from typing import Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Body, Depends, Form, Query, Request, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models.user import User
from app.schemas.ml_prediction import (
    CategoryPredictionItem,
    MLPredictionResponse,
    MLPredictRequest,
)
from app.security import get_current_user_api, require_web_mahasiswa
from app.services.finance_sync import (
    MONTH_REGEX,
    compute_real_risk_status,
    get_default_month,
    read_budget_and_prediction,
    sync_budget_and_prediction,
    validate_target_month,
)
from app.templating import templates

router = APIRouter(tags=["ML Predictions"])


def _build_ml_response(
    db: Session, user_id: int, periode_bulan: str, generate: bool = False,
) -> MLPredictionResponse:
    reader = sync_budget_and_prediction if generate else read_budget_and_prediction
    budget_row, forecast, _ = reader(
        db=db, user_id=user_id, target_month=periode_bulan
    )

    return MLPredictionResponse(
        periode_bulan=periode_bulan,
        model_mode=forecast.model_status,
        # Nama algoritma dari artefak ML yang menjawab; kosong pada fallback.
        algorithm=forecast.algorithm,
        training_samples=forecast.training_samples,
        monthly_budget=round(float(budget_row.monthly_budget or 0), 2),
        current_expense=round(float(budget_row.current_expense or 0), 2),
        ml_predicted_expense=round(float(budget_row.ml_predicted_expense or 0), 2),
        projected_7d_expense=forecast.predicted_7d_expense,
        lower_bound=forecast.lower_bound,
        upper_bound=forecast.upper_bound,
        tolerance=forecast.tolerance,
        recent_weekly_pace=forecast.recent_weekly_pace,
        deviation_pct=forecast.deviation_pct,
        level=forecast.level,
        level_rule=forecast.level_rule,
        recent_window_days=forecast.recent_window_days,
        rules_version=forecast.rules_version,
        real_remaining_budget=round(float(budget_row.real_remaining_budget or 0), 2),
        projected_end_balance=round(float(budget_row.projected_end_balance or 0), 2),
        risk_status=budget_row.risk_status,
        prediction_state=budget_row.prediction_state,
        prediction_basis_expense=(
            round(float(budget_row.prediction_basis_expense), 2)
            if budget_row.prediction_basis_expense is not None
            else None
        ),
        prediction_basis_budget=(
            round(float(budget_row.prediction_basis_budget), 2)
            if budget_row.prediction_basis_budget is not None
            else None
        ),
        prediction_synced_at=(
            budget_row.prediction_synced_at.isoformat()
            if budget_row.prediction_synced_at
            else None
        ),
        # ``risk_status`` adalah risiko dari snapshot prediksi; nama eksplisitnya
        # dikirim berdampingan dengan risiko realisasi terbaru.
        predicted_risk_status=budget_row.risk_status,
        real_risk_status=compute_real_risk_status(
            monthly_budget=float(budget_row.monthly_budget or 0),
            current_expense=float(budget_row.current_expense or 0),
        ),
        model_status=forecast.model_status,
        usage_warning=forecast.usage_warning,
        as_of_date=forecast.as_of.isoformat() if forecast.as_of else None,
        history_days=forecast.history_days,
        transaction_count=forecast.transaction_count,
        amounts_consistent=forecast.amounts_consistent,
        category_predictions=[
            CategoryPredictionItem.model_validate(item)
            for item in forecast.category_predictions
        ],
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
    budget_row, forecast, _ = read_budget_and_prediction(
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
            # Tanpa ini template akan menawarkan tombol "Perbarui Prediksi" yang
            # pasti gagal ketika layanan ML dimatikan lewat konfigurasi.
            "ml_enabled": settings.ML_SERVICE_ENABLED,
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
    if selected_month != get_default_month():
        qs = urlencode({"target_month": selected_month,
                        "err": "Prediksi baru hanya tersedia untuk bulan berjalan."})
        return RedirectResponse(url=f"/mahasiswa/predictions?{qs}", status_code=303)
    _, forecast, _ = sync_budget_and_prediction(db=db, user_id=user.id, target_month=selected_month)
    qs = urlencode(
        {
            "target_month": selected_month,
            "msg" if forecast.available else "err": (
                "Proyeksi FinMind-ML berhasil diperbarui untuk "
                f"{selected_month}."
            ) if forecast.available else (forecast.error_message or "Prediksi belum tersedia. Periksa status layanan dan histori transaksi."),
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
    if validated_month != get_default_month():
        raise HTTPException(status_code=409, detail=(
            "Prediksi baru hanya dapat dibuat untuk bulan berjalan. "
            "Gunakan GET untuk membaca snapshot periode lain."
        ))
    return _build_ml_response(db=db, user_id=current_user.id,
                              periode_bulan=validated_month, generate=True)


@router.get("/api/ml/predictions/{periode_bulan}", response_model=MLPredictionResponse)
def api_get_ml_prediction(
    periode_bulan: str,
    current_user: User = Depends(get_current_user_api),
    db: Session = Depends(get_db),
):
    validated_month = validate_target_month(periode_bulan)
    return _build_ml_response(db=db, user_id=current_user.id, periode_bulan=validated_month)
